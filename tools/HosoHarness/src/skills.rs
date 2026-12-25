//! Skills: `SKILL.md` bundles following the Agent Skills specification.
//!
//! Each skill advertises `name` + `description` in the system prompt; the body
//! loads only when the model reads it (or the user forces `/skill:<name>`).

use std::path::{Path, PathBuf};

use crate::frontmatter;
use crate::paths;

#[derive(Debug, Clone)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub version: Option<String>,
    /// SKILL.md (or standalone markdown) path.
    pub path: PathBuf,
    pub dir: PathBuf,
    pub disable_model_invocation: bool,
    pub allowed_tools: Vec<String>,
    pub source: SkillSource,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkillSource {
    User,
    Project,
    Agents,
}

impl Skill {
    pub fn load_body(&self) -> anyhow::Result<String> {
        let raw = std::fs::read_to_string(&self.path)?;
        let (_, body) = frontmatter::parse(&raw);
        Ok(body.trim().to_string())
    }

    pub fn source_label(&self) -> &'static str {
        match self.source {
            SkillSource::User => "user",
            SkillSource::Project => "project",
            SkillSource::Agents => "agents",
        }
    }
}

fn is_repo_root(d: &Path) -> bool {
    d.join(".git").exists()
}

/// Discover skills from user, project (`.hoso/skills`), and `.agents/skills`.
pub fn discover(cwd: &Path, project_trusted: bool) -> Vec<Skill> {
    let mut roots: Vec<(PathBuf, SkillSource)> = vec![(paths::skills_dir(), SkillSource::User)];
    if let Some(home) = dirs::home_dir() {
        roots.push((home.join(".agents").join("skills"), SkillSource::Agents));
    }
    if project_trusted {
        roots.push((paths::project_paths(cwd).skills, SkillSource::Project));
    }
    // `.agents/skills` from cwd up to the repo root
    let mut cur = Some(cwd.to_path_buf());
    while let Some(d) = cur {
        let candidate = d.join(".agents").join("skills");
        if candidate.is_dir() {
            roots.push((candidate, SkillSource::Agents));
        }
        if is_repo_root(&d) {
            break;
        }
        cur = d.parent().map(|p| p.to_path_buf());
    }

    let mut found: Vec<Skill> = Vec::new();
    for (root, source) in roots {
        let mut files = Vec::new();
        collect(&root, &mut files, 0);
        files.sort();
        for f in files {
            if let Some(skill) = load_skill(&f, source) {
                // Project skill overrides a user skill with the same name.
                if let Some(existing) = found.iter_mut().find(|s| s.name == skill.name) {
                    if source == SkillSource::Project {
                        *existing = skill;
                    }
                } else {
                    found.push(skill);
                }
            }
        }
    }
    found.sort_by(|a, b| a.name.cmp(&b.name));
    found
}

fn collect(dir: &Path, out: &mut Vec<PathBuf>, depth: usize) {
    if depth > 4 || !dir.is_dir() {
        return;
    }
    let rd = match std::fs::read_dir(dir) {
        Ok(r) => r,
        Err(_) => return,
    };
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            if p.file_name().and_then(|s| s.to_str()) == Some("node_modules") {
                continue;
            }
            let skill_md = p.join("SKILL.md");
            if skill_md.is_file() {
                out.push(skill_md);
            } else {
                collect(&p, out, depth + 1);
            }
        } else if p.extension().and_then(|s| s.to_str()) == Some("md")
            && p.file_name().and_then(|s| s.to_str()) != Some("SKILL.md")
        {
            out.push(p);
        }
    }
}

fn load_skill(path: &Path, source: SkillSource) -> Option<Skill> {
    let raw = std::fs::read_to_string(path).ok()?;
    let (fields, _body) = frontmatter::parse(&raw);
    let name = fields
        .get("name")
        .cloned()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            path.parent()
                .filter(|p| p.join("SKILL.md") == path)
                .and_then(|p| p.file_name())
                .or_else(|| path.file_stem())
                .and_then(|s| s.to_str())
                .unwrap_or("skill")
                .to_string()
        });
    let description = fields
        .get("description")
        .cloned()
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| format!("Skill at {}", path.display()));
    let disable_model_invocation = fields
        .get("disable-model-invocation")
        .map(|v| v == "true")
        .unwrap_or(false);
    let allowed_tools = fields
        .get("allowed-tools")
        .map(|v| frontmatter::list(v))
        .unwrap_or_default();
    Some(Skill {
        name,
        description,
        version: fields.get("version").cloned(),
        path: path.to_path_buf(),
        dir: path.parent().unwrap_or(path).to_path_buf(),
        disable_model_invocation,
        allowed_tools,
        source,
    })
}

/// Section of the system prompt advertising available skills.
pub fn render_index(skills: &[Skill], cwd: &Path) -> String {
    if skills.is_empty() {
        return String::new();
    }
    let mut s = String::from("\n# Skills\n\n");
    s.push_str(
        "Skills bundle detailed instructions. When a task matches a skill's description, \
         read its `SKILL.md` with the `read_file` tool (or use `load_skill`) before acting.\n",
    );
    for skill in skills {
        if skill.disable_model_invocation {
            continue;
        }
        let p = skill
            .path
            .strip_prefix(cwd)
            .map(|p| p.to_string_lossy().replace('\\', "/"))
            .unwrap_or_else(|_| skill.path.to_string_lossy().replace('\\', "/"));
        s.push_str(&format!(
            "- **{}** — {} (scope: {}, path: {})\n",
            skill.name,
            skill.description,
            skill.source_label(),
            p
        ));
    }
    s
}

/// Expand a `/skill:<name> [args]` invocation into a user prompt.
pub fn expand_invocation(skill: &Skill, args: &str) -> String {
    let body = skill.load_body().unwrap_or_default();
    let mut out = String::new();
    out.push_str(&format!("# Skill: {}\n\n{}\n", skill.name, body));
    if !args.trim().is_empty() {
        out.push_str(&format!("\n## User request\n\n{}\n", args.trim()));
    }
    out
}

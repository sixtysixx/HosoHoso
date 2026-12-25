//! Filesystem snapshots in a private Git object database.
//!
//! Capture stores eligible files under the session's active directory (tracked
//! files, plus non-ignored untracked files up to 2 MiB) as Git blobs inside
//! `~/.hosoharness/snapshots.git`. It never commits, moves branches, or writes
//! the repository's own index. Rollback restores only the paths attributed to
//! the reverted assistant steps.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};

use crate::paths;

pub const MAX_UNTRACKED_BYTES: u64 = 2 * 1024 * 1024;
pub const MAX_TRACKED_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct Snapshot {
    pub tree: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepSnapshot {
    /// Assistant message entry id that owns this step.
    pub entry_id: String,
    pub before: Option<Snapshot>,
    pub after: Option<Snapshot>,
    #[serde(default)]
    pub changed: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RestoreReport {
    pub restored: Vec<String>,
    pub removed: Vec<String>,
    pub failed: Vec<String>,
}

impl RestoreReport {
    pub fn render(&self) -> String {
        let mut s = String::new();
        if !self.restored.is_empty() {
            s.push_str(&format!("restored: {}\n", self.restored.join(", ")));
        }
        if !self.removed.is_empty() {
            s.push_str(&format!("removed: {}\n", self.removed.join(", ")));
        }
        if !self.failed.is_empty() {
            s.push_str(&format!("failed: {}\n", self.failed.join(", ")));
        }
        if s.is_empty() {
            s.push_str("no files changed\n");
        }
        s
    }
}

#[derive(Debug, Clone)]
struct TreeEntry {
    mode: String,
    blob: String,
}

pub struct Snapshots {
    git_dir: PathBuf,
    repo_root: PathBuf,
    active: PathBuf,
}

impl Snapshots {
    /// Open snapshot support for `cwd`. Returns `Ok(None)` outside a Git worktree.
    pub fn open(cwd: &Path) -> Result<Option<Snapshots>> {
        let root = match git_output(cwd, &["rev-parse", "--show-toplevel"]) {
            Ok(out) => PathBuf::from(String::from_utf8_lossy(&out).trim().to_string()),
            Err(_) => return Ok(None),
        };
        if root.as_os_str().is_empty() {
            return Ok(None);
        }
        let git_dir = paths::snapshots_git_dir();
        if !git_dir.join("HEAD").exists() {
            if let Some(parent) = git_dir.parent() {
                std::fs::create_dir_all(parent)?;
            }
            let out = Command::new("git")
                .args(["init", "--bare", "--quiet"])
                .arg(&git_dir)
                .output()
                .context("initialising snapshot object database")?;
            if !out.status.success() {
                bail!(
                    "git init --bare failed: {}",
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        }
        Ok(Some(Snapshots {
            git_dir,
            repo_root: root,
            active: cwd.to_path_buf(),
        }))
    }

    pub fn repo_root(&self) -> &Path {
        &self.repo_root
    }

    pub fn active_dir(&self) -> &Path {
        &self.active
    }

    fn git(&self, args: &[&str], stdin: Option<&[u8]>, index: Option<&Path>) -> Result<Vec<u8>> {
        let mut cmd = Command::new("git");
        cmd.arg("--git-dir").arg(&self.git_dir);
        cmd.args(args);
        if let Some(idx) = index {
            cmd.env("GIT_INDEX_FILE", idx);
        }
        cmd.stdin(if stdin.is_some() {
            Stdio::piped()
        } else {
            Stdio::null()
        });
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        let mut child = cmd.spawn().context("spawning git")?;
        if let Some(input) = stdin {
            if let Some(mut si) = child.stdin.take() {
                let _ = si.write_all(input);
            }
        }
        let out = child.wait_with_output()?;
        if !out.status.success() {
            bail!(
                "git {} failed: {}",
                args.join(" "),
                String::from_utf8_lossy(&out.stderr).trim()
            );
        }
        Ok(out.stdout)
    }

    /// Capture the current state of eligible files under the active directory.
    pub fn capture(&self) -> Result<Snapshot> {
        let tracked: BTreeSet<String> = git_z_list(&self.active, &["ls-files", "-z"])
            .unwrap_or_default()
            .into_iter()
            .collect();
        let candidates: Vec<String> = git_z_list(
            &self.active,
            &["ls-files", "-co", "--exclude-standard", "-z"],
        )?
        .into_iter()
        .collect();

        let mut eligible: Vec<(String, PathBuf)> = Vec::new();
        for rel in candidates {
            if rel.starts_with(".hoso/") || rel.contains("/.hoso/") {
                continue;
            }
            let abs = self.active.join(&rel);
            let meta = match std::fs::symlink_metadata(&abs) {
                Ok(m) => m,
                Err(_) => continue,
            };
            if meta.is_dir() || meta.file_type().is_symlink() {
                continue;
            }
            let is_tracked = tracked.contains(&rel);
            let limit = if is_tracked {
                MAX_TRACKED_BYTES
            } else {
                MAX_UNTRACKED_BYTES
            };
            if meta.len() > limit {
                continue;
            }
            eligible.push((rel, abs));
        }

        if eligible.is_empty() {
            // Empty tree object.
            let empty = self.git(
                &["hash-object", "-t", "tree", "-w", "--stdin"],
                Some(b""),
                None,
            )?;
            return Ok(Snapshot {
                tree: String::from_utf8_lossy(&empty).trim().to_string(),
            });
        }

        // Batch-hash all files into the private object database.
        let mut input = String::new();
        for (_, abs) in &eligible {
            input.push_str(&abs.to_string_lossy().replace('\\', "/"));
            input.push('\n');
        }
        let hashed = self.git(
            &["hash-object", "-w", "--stdin-paths"],
            Some(input.as_bytes()),
            None,
        )?;
        let hashes: Vec<String> = String::from_utf8_lossy(&hashed)
            .lines()
            .map(|l| l.trim().to_string())
            .collect();
        if hashes.len() != eligible.len() {
            bail!(
                "hash-object returned {} hashes for {} files",
                hashes.len(),
                eligible.len()
            );
        }

        // Build a temporary index and write a tree.
        let index_path = self.git_dir.join("tmp-index");
        let _ = std::fs::remove_file(&index_path);
        let mut index_info = String::new();
        for ((rel, abs), hash) in eligible.iter().zip(hashes.iter()) {
            let mode = file_mode(abs);
            index_info.push_str(&format!("{mode} {hash}\t{rel}\n"));
        }
        self.git(
            &["update-index", "--index-info"],
            Some(index_info.as_bytes()),
            Some(&index_path),
        )?;
        let tree = self.git(&["write-tree"], None, Some(&index_path))?;
        let _ = std::fs::remove_file(&index_path);
        Ok(Snapshot {
            tree: String::from_utf8_lossy(&tree).trim().to_string(),
        })
    }

    fn tree_entries(&self, tree: &str) -> Result<BTreeMap<String, TreeEntry>> {
        let out = self.git(&["ls-tree", "-r", "-z", tree], None, None)?;
        let text = String::from_utf8_lossy(&out);
        let mut map = BTreeMap::new();
        for rec in text.split('\0') {
            if rec.trim().is_empty() {
                continue;
            }
            let Some((meta, path)) = rec.split_once('\t') else {
                continue;
            };
            let mut parts = meta.split_whitespace();
            let mode = parts.next().unwrap_or("100644").to_string();
            let _kind = parts.next();
            let blob = parts.next().unwrap_or("").to_string();
            map.insert(path.to_string(), TreeEntry { mode, blob });
        }
        Ok(map)
    }

    /// Paths that differ between two snapshots (either side may be absent).
    pub fn changed_paths(&self, a: Option<&Snapshot>, b: Option<&Snapshot>) -> Result<Vec<String>> {
        let ea = match a {
            Some(s) => self.tree_entries(&s.tree)?,
            None => BTreeMap::new(),
        };
        let eb = match b {
            Some(s) => self.tree_entries(&s.tree)?,
            None => BTreeMap::new(),
        };
        let mut changed = Vec::new();
        for (path, entry) in &eb {
            match ea.get(path) {
                Some(prev) if prev.blob == entry.blob => {}
                _ => changed.push(path.clone()),
            }
        }
        for path in ea.keys() {
            if !eb.contains_key(path) {
                changed.push(path.clone());
            }
        }
        changed.sort();
        changed.dedup();
        Ok(changed)
    }

    /// Restore `paths` to their state in `target` (deleting those absent there).
    pub fn restore(&self, target: &Snapshot, paths: &[String]) -> Result<RestoreReport> {
        let entries = self.tree_entries(&target.tree)?;
        let mut report = RestoreReport::default();
        for rel in paths {
            if rel.starts_with('/') || rel.contains("..") {
                report.failed.push(rel.clone());
                continue;
            }
            let abs = self.active.join(rel);
            match entries.get(rel) {
                Some(entry) => {
                    let bytes = self.git(&["cat-file", "blob", &entry.blob], None, None)?;
                    match std::fs::write(&abs, &bytes) {
                        Ok(_) => report.restored.push(rel.clone()),
                        Err(e) => {
                            if let Some(parent) = abs.parent() {
                                let _ = std::fs::create_dir_all(parent);
                                match std::fs::write(&abs, &bytes) {
                                    Ok(_) => report.restored.push(rel.clone()),
                                    Err(_) => report.failed.push(format!("{rel} ({e})")),
                                }
                            } else {
                                report.failed.push(format!("{rel} ({e})"));
                            }
                        }
                    }
                    #[cfg(unix)]
                    if entry.mode == "100755" {
                        use std::os::unix::fs::PermissionsExt;
                        let _ =
                            std::fs::set_permissions(&abs, std::fs::Permissions::from_mode(0o755));
                    }
                    #[cfg(not(unix))]
                    let _ = &entry.mode;
                }
                None => {
                    if abs.exists() {
                        match std::fs::remove_file(&abs) {
                            Ok(_) => report.removed.push(rel.clone()),
                            Err(e) => report.failed.push(format!("{rel} ({e})")),
                        }
                    }
                }
            }
        }
        Ok(report)
    }
}

fn file_mode(path: &Path) -> &'static str {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if let Ok(m) = std::fs::metadata(path) {
            if m.permissions().mode() & 0o111 != 0 {
                return "100755";
            }
        }
    }
    #[cfg(not(unix))]
    let _ = path;
    "100644"
}

fn git_output(cwd: &Path, args: &[&str]) -> Result<Vec<u8>> {
    let out = Command::new("git").arg("-C").arg(cwd).args(args).output()?;
    if !out.status.success() {
        return Err(anyhow!("git {} failed", args.join(" ")));
    }
    Ok(out.stdout)
}

fn git_z_list(cwd: &Path, args: &[&str]) -> Result<Vec<String>> {
    let out = git_output(cwd, args)?;
    Ok(String::from_utf8_lossy(&out)
        .split('\0')
        .filter(|s| !s.trim().is_empty())
        .map(|s| s.to_string())
        .collect())
}

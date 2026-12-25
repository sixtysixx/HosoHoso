//! Shared message, content-block, tool and streaming types.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    Text {
        text: String,
    },
    Thinking {
        thinking: String,
    },
    /// Base64-encoded image payload (used by `@` attachments and snapcompact frames).
    Image {
        media_type: String,
        data: String,
    },
    ToolUse {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    ToolResult {
        tool_use_id: String,
        content: String,
        #[serde(default)]
        is_error: bool,
    },
}

impl ContentBlock {
    pub fn text(s: impl Into<String>) -> Self {
        ContentBlock::Text { text: s.into() }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    pub content: Vec<ContentBlock>,
}

impl Message {
    pub fn user(text: impl Into<String>) -> Self {
        Message {
            role: Role::User,
            content: vec![ContentBlock::text(text)],
        }
    }
    pub fn assistant(text: impl Into<String>) -> Self {
        Message {
            role: Role::Assistant,
            content: vec![ContentBlock::text(text)],
        }
    }
    pub fn system(text: impl Into<String>) -> Self {
        Message {
            role: Role::System,
            content: vec![ContentBlock::text(text)],
        }
    }

    /// Concatenate every text block.
    pub fn text(&self) -> String {
        self.content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    pub fn thinking(&self) -> String {
        self.content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::Thinking { thinking } => Some(thinking.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    pub fn tool_uses(&self) -> Vec<(String, String, serde_json::Value)> {
        self.content
            .iter()
            .filter_map(|b| match b {
                ContentBlock::ToolUse { id, name, input } => {
                    Some((id.clone(), name.clone(), input.clone()))
                }
                _ => None,
            })
            .collect()
    }
}

/// A tool advertised to the model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    /// JSON Schema for the arguments object.
    pub parameters: serde_json::Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StopReason {
    EndTurn,
    ToolUse,
    MaxTokens,
    Refused,
    Error,
}

/// Incremental events produced while a model response streams in.
#[derive(Debug, Clone)]
pub enum StreamEvent {
    TextDelta(String),
    ThinkingDelta(String),
    ToolUseStart {
        id: String,
        name: String,
    },
    ToolUseDelta {
        id: String,
        partial_json: String,
    },
    ToolUseEnd {
        id: String,
        name: String,
        input: serde_json::Value,
    },
    Done {
        stop: StopReason,
        usage: Usage,
    },
    Failed(String),
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct Usage {
    pub input_tokens: u64,
    pub output_tokens: u64,
}

impl Usage {
    pub fn total(&self) -> u64 {
        self.input_tokens + self.output_tokens
    }
}

/// Collects streamed deltas into a single assistant message.
#[derive(Debug, Default)]
pub struct MessageBuilder {
    pub blocks: Vec<ContentBlock>,
    pub stop: Option<StopReason>,
    pub usage: Usage,
}

impl MessageBuilder {
    pub fn apply(&mut self, ev: StreamEvent) {
        match ev {
            StreamEvent::TextDelta(t) => match self.blocks.last_mut() {
                Some(ContentBlock::Text { text }) => text.push_str(&t),
                _ => self.blocks.push(ContentBlock::Text { text: t }),
            },
            StreamEvent::ThinkingDelta(t) => match self.blocks.last_mut() {
                Some(ContentBlock::Thinking { thinking }) => thinking.push_str(&t),
                _ => self.blocks.push(ContentBlock::Thinking { thinking: t }),
            },
            StreamEvent::ToolUseEnd { id, name, input } => {
                self.blocks.push(ContentBlock::ToolUse { id, name, input });
            }
            StreamEvent::Done { stop, usage } => {
                self.stop = Some(stop);
                self.usage = usage;
            }
            StreamEvent::Failed(msg) => {
                self.stop = Some(StopReason::Error);
                self.blocks.push(ContentBlock::Text {
                    text: format!("\n[error] {msg}"),
                });
            }
            _ => {}
        }
    }

    pub fn finish(self, role: Role) -> Message {
        Message {
            role,
            content: self.blocks,
        }
    }
}

/// Approximate token count (rough chars/4 heuristic used for context accounting).
pub fn estimate_tokens(text: &str) -> u64 {
    (text.chars().count() as u64 / 4).max(1)
}

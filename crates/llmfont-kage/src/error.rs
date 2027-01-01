use thiserror::Error;

/// Unified error type returned by `llmfont-kage`.
#[derive(Debug, Error)]
pub enum KageError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("invalid index or dump format: {0}")]
    InvalidFormat(String),

    #[error("invalid KAGE data for `{name}`: {reason}")]
    InvalidKage { name: String, reason: String },

    #[error("glyph or component not found: `{0}`")]
    MissingEntry(String),

    #[error("pinned version not found: `{0}`")]
    MissingPinnedVersion(String),

    #[error("component cycle detected: {}", chain.join(" -> "))]
    Cycle { chain: Vec<String> },

    #[error("expansion depth limit ({limit}) exceeded at `{name}`")]
    DepthLimit { name: String, limit: usize },

    #[error("expansion size limit ({limit}) exceeded at `{name}`")]
    SizeLimit { name: String, limit: usize },

    #[error("invalid brush profile input: {0}")]
    InvalidBrushProfile(String),
}

pub type KageResult<T> = Result<T, KageError>;

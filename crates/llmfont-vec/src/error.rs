use llmfont_core::CoreError;
use llmfont_pathops::PathOpsError;
use thiserror::Error;

use crate::pipeline::VectorizeMode;

/// Structured errors returned by `llmfont-vec`.
#[derive(Debug, Error)]
pub enum VecError {
    #[error("invalid vectorization config: {0}")]
    InvalidConfig(String),

    #[error("source sample '{source_id}' (rank {rank}) is unusable: {reason}")]
    SourceUnusable {
        source_id: String,
        rank: u32,
        reason: String,
    },

    #[error("vectorization failed for '{source_id}' (rank {rank}): {reason}")]
    VectorizationFailed {
        source_id: String,
        rank: u32,
        reason: String,
    },

    #[error("vectorization backend unavailable for mode {mode:?}: {detail}")]
    BackendUnavailable { mode: VectorizeMode, detail: String },

    #[error(
        "downstream cleanup failed for confirmed Sample Glyph U+{:04X} ('{source_id}', rank {rank}): {reason}",
        *codepoint as u32
    )]
    DownstreamCleanupError {
        codepoint: char,
        source_id: String,
        rank: u32,
        reason: String,
    },

    #[error("model load failed: {0}")]
    ModelLoad(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error(transparent)]
    Mlx(#[from] llmfont_mlx::MlxError),

    #[error(transparent)]
    PathOps(#[from] PathOpsError),

    #[error(transparent)]
    Core(#[from] CoreError),

    #[error(transparent)]
    Io(#[from] std::io::Error),

    #[error(transparent)]
    Json(#[from] serde_json::Error),
}

pub type VecResult<T> = Result<T, VecError>;

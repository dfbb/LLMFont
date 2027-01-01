use crate::codec::GenerationFailure;
use llmfont_core::CoreError;
use llmfont_kage::KageError;
use llmfont_mlx::MlxError;
use llmfont_pathops::PathOpsError;
use thiserror::Error;

/// Errors returned by `llmfont-gen`.
#[derive(Debug, Error)]
pub enum GenError {
    #[error("insufficient style references: found {available}, required {required}")]
    InsufficientStyleReferences { available: usize, required: usize },

    #[error("missing content reference for U+{:04X}: all four sources unavailable", *.codepoint as u32)]
    MissingContentReference { codepoint: char },

    #[error("sequence overflow ({role}): raw token length {raw_len} exceeds max_len {max_len}")]
    SequenceOverflow {
        role: &'static str,
        raw_len: usize,
        max_len: usize,
    },

    #[error("generation failure ({:?}): {}", .0.kind, .0.detail)]
    GenerationFailed(GenerationFailure),

    #[error("unsupported model checkpoint: {0}")]
    UnsupportedModel(String),

    #[error("weight mismatch: {0}")]
    WeightMismatch(String),

    #[error("invalid config: {0}")]
    InvalidConfig(String),

    #[error("invalid input outline: {0}")]
    InvalidOutline(String),

    #[error(transparent)]
    Core(#[from] CoreError),

    #[error(transparent)]
    Kage(#[from] KageError),

    #[error(transparent)]
    Mlx(#[from] MlxError),

    #[error(transparent)]
    PathOps(#[from] PathOpsError),

    #[error(transparent)]
    Io(#[from] std::io::Error),
}

pub type GenResult<T> = Result<T, GenError>;

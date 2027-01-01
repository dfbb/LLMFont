use crate::DType;

/// Structured errors returned by `llmfont-mlx`.
#[derive(Debug, thiserror::Error)]
pub enum MlxError {
    #[error("MLX native runtime is unsupported on platform: {0}")]
    UnsupportedPlatform(&'static str),
    #[error("mlx-c runtime error (code {code}): {message}")]
    Runtime { code: i32, message: String },
    #[error("Metal out of memory: {message}")]
    OutOfMemory { message: String },
    #[error("invalid MLX argument: {0}")]
    InvalidArgument(String),
    #[error("shape mismatch: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    #[error("dtype mismatch: expected {expected:?}, got {actual:?}")]
    DTypeMismatch { expected: DType, actual: DType },
    #[error(
        "memory pressure exhausted after {attempts} attempts at min_batch_size={min_batch_size}: {last_error}"
    )]
    MemoryPressureExhausted {
        min_batch_size: usize,
        attempts: usize,
        last_error: String,
    },
    #[error("checkpoint error: {0}")]
    Checkpoint(String),
    #[error("pickle security violation: {0}")]
    PickleSecurity(String),
    #[error("safetensors error: {0}")]
    Safetensors(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type MlxResult<T> = Result<T, MlxError>;

/// Returns true when `err` represents Metal/MLX memory exhaustion or allocation pressure.
pub fn is_memory_pressure_error(err: &MlxError) -> bool {
    match err {
        MlxError::OutOfMemory { .. } => true,
        MlxError::Runtime { message, .. } => is_memory_pressure_message(message),
        _ => false,
    }
}

pub(crate) fn is_memory_pressure_message(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    lower.contains("out of memory")
        || lower.contains("oom")
        || lower.contains("memory limit")
        || lower.contains("insufficient memory")
        || lower.contains("allocation failed")
        || lower.contains("metal buffer")
}

use thiserror::Error;

/// Unified error type returned by `llmfont-img`.
#[derive(Debug, Error)]
pub enum ImgError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("image decode error: {0}")]
    Decode(String),

    #[error("unsupported image format: {0}")]
    UnsupportedFormat(String),

    #[error("invalid manifest: {0}")]
    InvalidManifest(String),

    #[error("invalid preprocess config: {0}")]
    InvalidConfig(String),

    #[error("empty foreground ink after preprocessing")]
    EmptyForeground,
}

pub type ImgResult<T> = Result<T, ImgError>;

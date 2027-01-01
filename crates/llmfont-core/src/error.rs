use thiserror::Error;

/// Unified error type returned by `llmfont-core`.
#[derive(Debug, Error)]
pub enum CoreError {
    #[error("invalid glyph: {0}")]
    InvalidGlyph(String),

    #[error("invalid target charset manifest: {0}")]
    CharsetManifest(String),

    #[error("font loading error: {0}")]
    FontLoad(String),

    #[error("SVG parse error: {0}")]
    SvgParse(String),

    #[error("SVG lookup error: {0}")]
    SvgLookup(String),

    #[error("rasterization error: {0}")]
    Raster(String),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

pub type CoreResult<T> = Result<T, CoreError>;

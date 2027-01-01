use std::io;

use llmfont_core::CoreError;
use llmfont_pathops::PathOpsError;
use thiserror::Error;

pub type TtfResult<T> = Result<T, TtfError>;

#[derive(Debug, Error)]
pub enum TtfError {
    #[error("cu2qu conversion failed: {0}")]
    Cu2Qu(String),

    #[error("missing required Noto fallback asset: {0}")]
    MissingFallbackAsset(String),

    #[error("Noto fallback bundle missing {} required Fallback Symbol(s): {missing:?}", missing.len())]
    MissingFallbackCoverage { missing: Vec<char> },

    #[error("invalid Noto fallback style or metrics: {0}")]
    InvalidFallbackStyle(String),

    #[error("refusing to fill Han Character U+{:04X} with Noto fallback outline", *codepoint as u32)]
    HanNotoForbidden { codepoint: char },

    #[error("coordinate {value} exceeds TrueType i16 range for {codepoint:?}")]
    CoordinateOutOfRange { codepoint: Option<char>, value: f64 },

    #[error("duplicate codepoint U+{:04X} in font input", *codepoint as u32)]
    DuplicateCodepoint { codepoint: char },

    #[error("missing required Target Charset codepoint U+{:04X}", *codepoint as u32)]
    MissingCodepoint { codepoint: char },

    #[error("non-space glyph U+{:04X} has empty outline", *codepoint as u32)]
    EmptyGlyphOutline { codepoint: char },

    #[error("invalid font metadata or options: {0}")]
    InvalidMetadata(String),

    #[error("TTF build failed: {0}")]
    Build(String),

    #[error("TTF read-back verification failed: {0}")]
    Verification(String),

    #[error(transparent)]
    Core(#[from] CoreError),

    #[error(transparent)]
    PathOps(#[from] PathOpsError),

    #[error(transparent)]
    Io(#[from] io::Error),
}

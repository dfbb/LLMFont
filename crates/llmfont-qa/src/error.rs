use llmfont_core::CoreError;
use llmfont_kage::KageError;
use llmfont_pathops::PathOpsError;
use thiserror::Error;

/// Unified error type returned by `llmfont-qa`.
#[derive(Debug, Error)]
pub enum QaError {
    #[error("invalid QA input: {0}")]
    InvalidInput(String),

    #[error("blocked Astra call for cleared RoutineGlyph U+{codepoint:04X}: {reason}", codepoint = *.codepoint as u32)]
    RoutineGlyphEscalationBlocked { codepoint: char, reason: String },

    #[error("blocked Astra or repair mutation for confirmed SampleGlyph U+{codepoint:04X}: {reason}", codepoint = *.codepoint as u32)]
    SampleGlyphImmutable { codepoint: char, reason: String },

    #[error("invalid Astra response JSON: {0}")]
    InvalidAstraResponse(String),

    #[error("Astra invocation failed: {0}")]
    AstraInvocation(String),

    #[error("recoverable repair execution failure for U+{codepoint:04X}: {reason}", codepoint = *.codepoint as u32)]
    RepairRecoverable { codepoint: char, reason: String },

    #[error("missing required asset: {0}")]
    AssetMissing(String),

    #[error("internal invariant violation: {0}")]
    InvariantViolation(String),

    #[error("image rendering/encoding error: {0}")]
    Image(#[from] image::ImageError),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("core error: {0}")]
    Core(#[from] CoreError),

    #[error("kage error: {0}")]
    Kage(#[from] KageError),

    #[error("pathops error: {0}")]
    PathOps(#[from] PathOpsError),
}

impl QaError {
    /// Returns `true` strictly for unrecoverable I/O, missing assets, or invariant corruption.
    pub fn is_fatal(&self) -> bool {
        matches!(
            self,
            Self::Io(_)
                | Self::AssetMissing(_)
                | Self::InvariantViolation(_)
                | Self::SampleGlyphImmutable { .. }
        )
    }
}

pub type QaResult<T> = Result<T, QaError>;

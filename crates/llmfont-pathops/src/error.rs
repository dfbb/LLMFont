use llmfont_core::{BBox, CoreError, FillRule};
use thiserror::Error;

/// Diagnostic snapshot of the input outline preserved on cleanup failure.
#[derive(Debug, Clone, PartialEq)]
pub struct CleanupDiagnostics {
    pub codepoint: Option<char>,
    pub input_contours: usize,
    pub input_segments: usize,
    pub input_fill_rule: FillRule,
    pub input_bbox: Option<BBox>,
    pub stage: String,
}

/// Unified error type returned by `llmfont-pathops`.
#[derive(Debug, Error)]
pub enum PathOpsError {
    #[error("non-finite coordinate in contour {contour_index}: {detail}")]
    NonFinite {
        contour_index: usize,
        detail: String,
    },

    #[error("empty outline after cleanup")]
    EmptyOutline,

    #[error("missing codepoint on RawOutline")]
    MissingCodepoint,

    #[error("invalid metrics policy: {0}")]
    InvalidMetrics(String),

    #[error("invalid cleanup configuration: {0}")]
    InvalidConfig(String),

    #[error("unrecoverable numerical degeneracy during {stage}: {reason}", stage = diagnostics.stage)]
    Degeneracy {
        reason: String,
        diagnostics: CleanupDiagnostics,
    },

    #[error("post-cleanup validation failed during {stage}: {reason}", stage = diagnostics.stage)]
    ValidationFailed {
        reason: String,
        diagnostics: CleanupDiagnostics,
    },

    #[error(transparent)]
    Core(#[from] CoreError),
}

pub type PathOpsResult<T> = Result<T, PathOpsError>;

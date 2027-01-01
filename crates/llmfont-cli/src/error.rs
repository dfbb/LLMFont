use std::path::PathBuf;
use thiserror::Error;

use crate::store::{GlyphPath, GlyphStage};

/// Process exit codes mandated by the CLI specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ExitCode {
    Success = 0,
    RuntimeError = 1,
    Unresolved = 2,
    InputError = 3,
}

impl ExitCode {
    pub fn as_process_exit(self) -> std::process::ExitCode {
        std::process::ExitCode::from(self as u8)
    }
}

/// Errors produced by `llmfont-cli`.
#[derive(Debug, Error)]
pub enum CliError {
    #[error("input/configuration error: {0}")]
    Input(String),

    #[error("workspace is locked by another writer: {}", path.display())]
    WorkspaceLocked { path: PathBuf },

    #[error("invalid checkpoint transition for U+{codepoint:04X} ({path:?}): {from:?} -> {to:?}")]
    InvalidTransition {
        codepoint: u32,
        path: GlyphPath,
        from: GlyphStage,
        to: GlyphStage,
    },

    #[error("offline mode forbids network download: {0}")]
    OfflineViolation(String),

    #[error("asset verification failed for {asset}: {reason}")]
    AssetVerification { asset: String, reason: String },

    #[error("cache corruption detected for {digest}: {reason}")]
    CacheCorrupt { digest: String, reason: String },

    #[error("Astra budget exhausted: reserved {reserved} of {max} calls")]
    AstraBudgetExhausted { max: u64, reserved: u64 },

    #[error("command `{command}` is not yet implemented ({ticket})")]
    Unimplemented {
        command: &'static str,
        ticket: &'static str,
    },

    #[error("SQLite error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("core error: {0}")]
    Core(#[from] llmfont_core::CoreError),

    #[error("kage error: {0}")]
    Kage(#[from] llmfont_kage::KageError),

    #[error("mlx error: {0}")]
    Mlx(#[from] llmfont_mlx::MlxError),

    #[error("ttf error: {0}")]
    Ttf(#[from] llmfont_ttf::TtfError),

    #[error("qa error: {0}")]
    Qa(#[from] llmfont_qa::QaError),

    #[error("image error: {0}")]
    Img(#[from] llmfont_img::ImgError),

    #[error("vectorization error: {0}")]
    Vec(#[from] llmfont_vec::VecError),

    #[error("generation error: {0}")]
    Gen(#[from] llmfont_gen::GenError),

    #[error("pathops error: {0}")]
    PathOps(#[from] llmfont_pathops::PathOpsError),
}

impl CliError {
    pub fn exit_code(&self) -> ExitCode {
        match self {
            Self::Input(_)
            | Self::OfflineViolation(_)
            | Self::AssetVerification { .. }
            | Self::InvalidTransition { .. }
            | Self::Unimplemented { .. } => ExitCode::InputError,
            Self::WorkspaceLocked { .. }
            | Self::CacheCorrupt { .. }
            | Self::AstraBudgetExhausted { .. }
            | Self::Sqlite(_)
            | Self::Io(_)
            | Self::Json(_)
            | Self::Core(_)
            | Self::Kage(_)
            | Self::Mlx(_) => ExitCode::RuntimeError,
            Self::Ttf(err) => match err {
                llmfont_ttf::TtfError::MissingCodepoint { .. }
                | llmfont_ttf::TtfError::HanNotoForbidden { .. }
                | llmfont_ttf::TtfError::DuplicateCodepoint { .. }
                | llmfont_ttf::TtfError::InvalidMetadata(_) => ExitCode::InputError,
                _ => ExitCode::RuntimeError,
            },
            Self::Qa(err) => match err {
                llmfont_qa::QaError::InvalidInput(_)
                | llmfont_qa::QaError::RoutineGlyphEscalationBlocked { .. }
                | llmfont_qa::QaError::SampleGlyphImmutable { .. } => ExitCode::InputError,
                _ => ExitCode::RuntimeError,
            },
            Self::Img(_) | Self::Vec(_) | Self::Gen(_) | Self::PathOps(_) => ExitCode::RuntimeError,
        }
    }
}

pub type CliResult<T> = Result<T, CliError>;

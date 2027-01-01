//! Deterministic Quality Gate, Contact Sheet rendering, AstraReviewer port,
//! and anti-regression repair orchestration (Tier 3, zero MLX/CLI/SQLite deps).

pub mod astra;
pub mod audit;
pub mod contact_sheet;
pub mod error;
pub mod gate;
pub mod repair;

pub use astra::{
    astra_response_schema, parse_astra_response, parse_astra_response_for_codepoints,
    review_hard_glyph, review_validation_sheet, AstraGlyphDiagnosis, AstraPurpose,
    AstraReviewOutcome, AstraReviewRequest, AstraReviewer, AstraSuggestedAction,
    AstraValidationReport, AstraVerdict,
};
pub use audit::{
    audit_glyph, audit_outline, audit_sample_glyph_warning_only, DefectKind, DefectSeverity,
    GlyphAuditDisposition, GlyphAuditMetrics, GlyphAuditReport, GlyphDefect, QualityGateConfig,
    SampleAuditDisposition, SampleAuditReport, StyleStats,
};
pub use contact_sheet::{
    render_contact_sheet, ContactSheetEntry, ContactSheetImage, ContactSheetOptions,
};
pub use error::{QaError, QaResult};
pub use gate::{
    run_quality_gate, MissingGlyphExecutor, QualityGateOutcome, QualityGateRequest,
    QualityGateResolution,
};
pub use repair::{
    compare_candidates, repair_hard_glyph, CandidateScore, ExecutorFailure, GlyphRepairExecutor,
    RepairAction, RepairContext, RepairDirective, RepairOutcome, RepairRequest, RepairRoundRecord,
    RepairStatus, MAX_REPAIR_ROUNDS,
};

use std::cmp::Ordering;

use llmfont_core::{
    CanonicalGlyph, FillRule, GlyphProvenance, RawOutline, RepairDirective, HAN_ADVANCE_WIDTH,
};
use llmfont_kage::StructuralSkeleton;
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};
use serde::{Deserialize, Serialize};

use crate::astra::{AstraReviewer, AstraValidationReport};
use crate::audit::{
    audit_glyph, audit_outline, GlyphAuditDisposition, GlyphAuditReport, QualityGateConfig,
    StyleStats,
};
use crate::contact_sheet::ContactSheetOptions;
use crate::error::{QaError, QaResult};
use crate::repair::{
    compare_candidates, run_tier3_repair, CandidateScore, ExecutorFailure, FatalPolicy,
    RepairRequest, RepairRoundRecord, Tier3Input, MAX_REPAIR_ROUNDS,
};

const LOCAL_RETRY_SEED_STRIDE: u64 = 101;

/// Unified synthesis and **Local Glyph Repair** seam for one **Missing Glyph**.
pub trait MissingGlyphExecutor {
    fn synthesize_initial(
        &mut self,
        codepoint: char,
        seed: u64,
    ) -> Result<CanonicalGlyph, ExecutorFailure>;

    fn execute_repair(
        &mut self,
        request: &RepairRequest<'_>,
    ) -> Result<CanonicalGlyph, ExecutorFailure>;
}

/// Inputs for the unified 3-tier **Quality Gate** funnel (`run_quality_gate`).
#[derive(Debug, Clone)]
pub struct QualityGateRequest<'a> {
    pub codepoint: char,
    pub base_seed: u64,
    pub skeleton: Option<&'a StructuralSkeleton>,
    pub style_stats: &'a StyleStats,
    pub config: &'a QualityGateConfig,
    pub cleanup_config: CleanupConfig,
    pub raw_content_references: &'a [RawOutline],
    pub style_refs: &'a [CanonicalGlyph],
    pub contact_sheet_options: ContactSheetOptions,
    pub max_repair_rounds: u8,
}

impl<'a> QualityGateRequest<'a> {
    pub fn new(
        codepoint: char,
        base_seed: u64,
        skeleton: Option<&'a StructuralSkeleton>,
        style_stats: &'a StyleStats,
        config: &'a QualityGateConfig,
    ) -> Self {
        Self {
            codepoint,
            base_seed,
            skeleton,
            style_stats,
            config,
            cleanup_config: CleanupConfig::default(),
            raw_content_references: &[],
            style_refs: &[],
            contact_sheet_options: ContactSheetOptions::default(),
            max_repair_rounds: MAX_REPAIR_ROUNDS,
        }
    }
}

/// Terminal resolution emitted by `run_quality_gate`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QualityGateResolution {
    /// Cleared in Tier 1 or Tier 2 with zero Astra calls.
    RoutineCleared,
    /// Escalated to Tier 3 and repaired to pass local QA.
    Repaired,
    /// Escalated to Tier 3, failed local QA after max rounds, retained a valid non-empty glyph.
    BestEffortAccepted,
    /// Escalated to Tier 3 and produced no valid non-empty glyph.
    Unresolved,
}

/// Full outcome returned by `run_quality_gate`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityGateOutcome {
    pub final_glyph: Option<CanonicalGlyph>,
    pub final_audit: GlyphAuditReport,
    pub resolution: QualityGateResolution,
    pub local_retries_used: u32,
    pub repair_rounds_used: u8,
    pub astra_invoked: bool,
    pub astra_diagnosis: Option<AstraValidationReport>,
    pub common_rule_flagged: bool,
    pub escalated_to_hard: bool,
    pub history: Vec<RepairRoundRecord>,
    pub warnings: Vec<String>,
}

/// Execute the full 3-tier **Quality Gate** for one **Missing Glyph**:
///
/// 1. **Tier 1 (Initial Synthesis & Routine Gate)**: runs `synthesize_initial` and audits locally.
///    Cleared `RoutineGlyph`s exit immediately with 0 retries and 0 Astra calls.
/// 2. **Tier 2 (Zero-Astra Local Retry Loop)**: if initial synthesis failed recoverably or
///    audited as `LocalRetry`, runs up to `config.max_local_retries` deterministic
///    `RepairDirective::Resample` attempts, keeping the best lexicographic `CandidateScore`.
///    Any retry clearing as `RoutineGlyph` exits immediately with 0 Astra calls.
/// 3. **Tier 3 (Hard Glyph Contact Sheet & Local Glyph Repair)**: internally cleans
///    `raw_content_references`, renders the **Contact Sheet** when a candidate exists, invokes
///    optional `AstraReviewer` at most once, and executes up to `max_repair_rounds` (max 3) of
///    anti-regression repair (`Resample` -> `Reassemble` -> `BrushFallback`).
///
/// Confirmed `SampleGlyph` provenance and `ExecutorFailure::Fatal` abort immediately without
/// invoking Astra.
pub fn run_quality_gate(
    request: &QualityGateRequest<'_>,
    reviewer: Option<&mut dyn AstraReviewer>,
    executor: &mut dyn MissingGlyphExecutor,
) -> QaResult<QualityGateOutcome> {
    let mut warnings = Vec::new();
    let mut local_retries_used = 0u32;

    // Tier 1: initial synthesis & Routine Glyph gate.
    let (mut best_glyph, mut best_audit) = match executor
        .synthesize_initial(request.codepoint, request.base_seed)
    {
        Ok(glyph) => {
            if matches!(glyph.provenance(), GlyphProvenance::SampleGlyph { .. }) {
                return Err(QaError::SampleGlyphImmutable {
                    codepoint: request.codepoint,
                    reason: "confirmed SampleGlyph cannot enter the quality gate".into(),
                });
            }
            let audit = audit_glyph(
                &glyph,
                request.skeleton,
                request.style_stats,
                request.config,
                0,
            );
            (Some(glyph), audit)
        }
        Err(ExecutorFailure::Fatal(err)) => return Err(err),
        Err(ExecutorFailure::Recoverable(reason)) => {
            warnings.push(format!("initial synthesis failed recoverably: {reason}"));
            let empty = RawOutline::new(
                Some(request.codepoint),
                Vec::new(),
                FillRule::NonZero,
                Some(HAN_ADVANCE_WIDTH),
            );
            let audit = audit_outline(
                &empty,
                request.skeleton,
                request.style_stats,
                request.config,
                0,
            );
            (None, audit)
        }
    };

    if best_glyph.is_some() && best_audit.disposition == GlyphAuditDisposition::RoutineGlyph {
        return Ok(QualityGateOutcome {
            final_glyph: best_glyph,
            final_audit: best_audit,
            resolution: QualityGateResolution::RoutineCleared,
            local_retries_used: 0,
            repair_rounds_used: 0,
            astra_invoked: false,
            astra_diagnosis: None,
            common_rule_flagged: false,
            escalated_to_hard: false,
            history: Vec::new(),
            warnings,
        });
    }

    let mut best_score = CandidateScore::from_audit(&best_audit);

    // Tier 2: zero-Astra deterministic Resample retries.
    while local_retries_used < request.config.max_local_retries
        && (best_glyph.is_none() || best_audit.disposition == GlyphAuditDisposition::LocalRetry)
    {
        local_retries_used += 1;
        let retry_req = RepairRequest {
            codepoint: request.codepoint,
            action: RepairDirective::Resample {
                round: u8::try_from(local_retries_used).unwrap_or(u8::MAX),
                seed_offset: u64::from(local_retries_used) * LOCAL_RETRY_SEED_STRIDE,
                guidance_scale_delta: 0.0,
                reinforce_content_refs: false,
                alternate_style_ref: false,
            },
            skeleton: request.skeleton,
            current_audit: &best_audit,
            astra_diagnosis: None,
        };

        match executor.execute_repair(&retry_req) {
            Ok(cand) => {
                if matches!(cand.provenance(), GlyphProvenance::SampleGlyph { .. }) {
                    return Err(QaError::InvariantViolation(format!(
                        "executor returned SampleGlyph provenance during local retry for U+{:04X}",
                        request.codepoint as u32
                    )));
                }
                let cand_audit = audit_glyph(
                    &cand,
                    request.skeleton,
                    request.style_stats,
                    request.config,
                    local_retries_used,
                );
                let cand_score = CandidateScore::from_audit(&cand_audit);
                if compare_candidates(&best_score, &cand_score) == Ordering::Less {
                    best_glyph = Some(cand);
                    best_audit = cand_audit;
                    best_score = cand_score;
                } else {
                    best_audit =
                        audit_with_retry_count(best_audit, request.config, local_retries_used);
                }
            }
            Err(ExecutorFailure::Fatal(err)) => return Err(err),
            Err(ExecutorFailure::Recoverable(reason)) => {
                warnings.push(format!(
                    "local retry {local_retries_used} failed recoverably: {reason}"
                ));
                best_audit = audit_with_retry_count(best_audit, request.config, local_retries_used);
            }
        }

        if best_glyph.is_some() && best_audit.disposition == GlyphAuditDisposition::RoutineGlyph {
            return Ok(QualityGateOutcome {
                final_glyph: best_glyph,
                final_audit: best_audit,
                resolution: QualityGateResolution::RoutineCleared,
                local_retries_used,
                repair_rounds_used: 0,
                astra_invoked: false,
                astra_diagnosis: None,
                common_rule_flagged: false,
                escalated_to_hard: false,
                history: Vec::new(),
                warnings,
            });
        }
    }

    // Tier 3: Hard Glyph Contact Sheet cleanup/render, optional Astra diagnosis, and bounded repair.
    best_audit = audit_with_retry_count(best_audit, request.config, local_retries_used);
    let cleaned_content_refs =
        clean_content_references(request.raw_content_references, &request.cleanup_config);
    let repair_outcome = run_tier3_repair(
        Tier3Input {
            codepoint: request.codepoint,
            initial_glyph: best_glyph,
            initial_audit: best_audit,
            skeleton: request.skeleton,
            style_stats: request.style_stats,
            config: request.config,
            content_refs: &cleaned_content_refs,
            style_refs: request.style_refs,
            contact_sheet_options: request.contact_sheet_options,
            max_rounds: request.max_repair_rounds,
            local_retries_used,
            fatal_policy: FatalPolicy::ReturnErr,
        },
        reviewer,
        |req| executor.execute_repair(req),
    )?;

    if let Some(ref reason) = repair_outcome.failure_reason {
        warnings.push(reason.clone());
    }

    let resolution = if repair_outcome.best_glyph.is_some()
        && repair_outcome.best_audit.passed_local_gate
    {
        QualityGateResolution::Repaired
    } else if repair_outcome.best_glyph.is_some()
        && repair_outcome.best_audit.is_valid_non_empty
    {
        QualityGateResolution::BestEffortAccepted
    } else {
        QualityGateResolution::Unresolved
    };

    Ok(QualityGateOutcome {
        final_glyph: repair_outcome.best_glyph,
        final_audit: repair_outcome.best_audit,
        resolution,
        local_retries_used,
        repair_rounds_used: repair_outcome.rounds_executed,
        astra_invoked: repair_outcome.astra_invoked,
        astra_diagnosis: repair_outcome.astra_report,
        common_rule_flagged: repair_outcome.common_rule_flagged,
        escalated_to_hard: true,
        history: repair_outcome.history,
        warnings,
    })
}

fn clean_content_references(
    raw_refs: &[RawOutline],
    cleanup_config: &CleanupConfig,
) -> Vec<CanonicalGlyph> {
    raw_refs
        .iter()
        .filter_map(|outline| {
            cleanup_outline(
                outline,
                GlyphProvenance::NotoFallback,
                MetricsPolicy::HanCentered1000,
                cleanup_config,
            )
            .ok()
        })
        .collect()
}

fn audit_with_retry_count(
    mut report: GlyphAuditReport,
    config: &QualityGateConfig,
    local_retries_used: u32,
) -> GlyphAuditReport {
    report.local_retries_used = local_retries_used;
    report.disposition = if report.complexity_exceeded {
        GlyphAuditDisposition::HardGlyph
    } else if report.passed_local_gate {
        GlyphAuditDisposition::RoutineGlyph
    } else if local_retries_used < config.max_local_retries {
        GlyphAuditDisposition::LocalRetry
    } else {
        GlyphAuditDisposition::HardGlyph
    };
    report
}

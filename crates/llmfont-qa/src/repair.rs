use std::cmp::Ordering;

use llmfont_core::{CanonicalGlyph, GlyphProvenance};
use llmfont_kage::StructuralSkeleton;
use serde::{Deserialize, Serialize};

use crate::astra::{
    review_hard_glyph, AstraReviewOutcome, AstraReviewer, AstraSuggestedAction,
    AstraValidationReport,
};
use crate::audit::{
    audit_glyph, DefectKind, GlyphAuditDisposition, GlyphAuditReport, QualityGateConfig,
    StyleStats,
};
use crate::contact_sheet::{render_contact_sheet, ContactSheetEntry, ContactSheetOptions};
use crate::error::{QaError, QaResult};

/// Hard ceiling on repair rounds executed per **Hard Glyph** (`docs/spec/llmfont-spec.md` §11).
pub const MAX_REPAIR_ROUNDS: u8 = 3;

/// Deterministic repair strategy dispatched to `GlyphRepairExecutor` by `repair_hard_glyph`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RepairAction {
    Resample {
        round: u8,
        seed_offset: u64,
        guidance_scale_delta: f32,
        reinforce_content_refs: bool,
        alternate_style_ref: bool,
    },
    Reassemble {
        round: u8,
        component_ids: Vec<String>,
    },
    BrushFallback {
        round: u8,
    },
}

/// Request passed to `GlyphRepairExecutor::execute_repair`.
#[derive(Debug, Clone)]
pub struct RepairRequest<'a> {
    pub codepoint: char,
    pub action: RepairAction,
    pub skeleton: Option<&'a StructuralSkeleton>,
    pub current_audit: &'a GlyphAuditReport,
    pub astra_diagnosis: Option<&'a AstraValidationReport>,
}

/// Injectable port trait executing candidate synthesis for `(Resample, Reassemble, BrushFallback)`.
/// Implemented by `llmfont-gen` / `llmfont-cli` without adding MLX/gen dependencies to `llmfont-qa`.
pub trait GlyphRepairExecutor {
    fn execute_repair(&mut self, request: &RepairRequest<'_>) -> QaResult<CanonicalGlyph>;
}

/// Lexicographic comparison tuple: `is_valid_non_empty > passed_local_gate > composite_score`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CandidateScore {
    pub is_valid_non_empty: bool,
    pub passed_local_gate: bool,
    pub composite_score: f64,
}

impl CandidateScore {
    pub fn from_audit(report: &GlyphAuditReport) -> Self {
        Self {
            is_valid_non_empty: report.is_valid_non_empty,
            passed_local_gate: report.passed_local_gate,
            composite_score: report.composite_score,
        }
    }
}

/// Compare two candidates strictly lexicographically.
/// Returning `Ordering::Greater` means `candidate` strictly beats `incumbent`;
/// `Ordering::Equal` MUST keep the incumbent (anti-regression tie-breaking).
pub fn compare_candidates(incumbent: &CandidateScore, candidate: &CandidateScore) -> Ordering {
    match incumbent.is_valid_non_empty.cmp(&candidate.is_valid_non_empty) {
        Ordering::Equal => {}
        ord => return ord,
    }
    match incumbent.passed_local_gate.cmp(&candidate.passed_local_gate) {
        Ordering::Equal => {}
        ord => return ord,
    }
    let a = if incumbent.composite_score.is_finite() {
        incumbent.composite_score
    } else {
        f64::NEG_INFINITY
    };
    let b = if candidate.composite_score.is_finite() {
        candidate.composite_score
    } else {
        f64::NEG_INFINITY
    };
    a.total_cmp(&b)
}

/// Terminal disposition returned by `repair_hard_glyph`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RepairStatus {
    Accepted,
    Unresolved,
    Failed,
}

/// Audit trail entry for a single repair round.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepairRoundRecord {
    pub round: u8,
    pub action: RepairAction,
    pub score: Option<CandidateScore>,
    pub adopted: bool,
    pub defects: Vec<DefectKind>,
    pub error: Option<String>,
}

/// Full result returned by `repair_hard_glyph`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepairOutcome {
    pub status: RepairStatus,
    pub best_glyph: Option<CanonicalGlyph>,
    pub best_audit: GlyphAuditReport,
    pub rounds_executed: u8,
    pub astra_invoked: bool,
    pub astra_report: Option<AstraValidationReport>,
    pub common_rule_flagged: bool,
    pub history: Vec<RepairRoundRecord>,
    pub failure_reason: Option<String>,
}

/// Caller-supplied inputs and bounds for `repair_hard_glyph`.
#[derive(Debug, Clone)]
pub struct RepairContext<'a> {
    pub skeleton: Option<&'a StructuralSkeleton>,
    pub style_stats: &'a StyleStats,
    pub config: &'a QualityGateConfig,
    pub content_refs: &'a [CanonicalGlyph],
    pub style_refs: &'a [CanonicalGlyph],
    pub contact_sheet_options: ContactSheetOptions,
    pub max_rounds: u8,
    pub local_retries_used: u32,
}

impl<'a> RepairContext<'a> {
    pub fn new(
        skeleton: Option<&'a StructuralSkeleton>,
        style_stats: &'a StyleStats,
        config: &'a QualityGateConfig,
    ) -> Self {
        Self {
            skeleton,
            style_stats,
            config,
            content_refs: &[],
            style_refs: &[],
            contact_sheet_options: ContactSheetOptions::default(),
            max_rounds: MAX_REPAIR_ROUNDS,
            local_retries_used: config.max_local_retries,
        }
    }
}

/// Bounded (max 3 rounds) **Hard Glyph** repair loop with strict lexicographic anti-regression.
///
/// - Confirmed `SampleGlyph`s are refused (`QaError::SampleGlyphImmutable`).
/// - Cleared `RoutineGlyph`s return `Accepted` immediately with ZERO Astra and ZERO executor calls.
/// - Local retries (`LocalRetry`) never invoke Astra.
/// - After `max_rounds` (capped at `3`), if still failing local QA, returns `Unresolved` with the
///   best valid historical candidate (`BrushFallback` is guaranteed to run by the final round).
/// - `Failed` is reserved strictly for unrecoverable I/O, missing assets, or invariant corruption.
pub fn repair_hard_glyph(
    initial_glyph: CanonicalGlyph,
    ctx: &RepairContext<'_>,
    reviewer: Option<&mut dyn AstraReviewer>,
    executor: &mut dyn GlyphRepairExecutor,
) -> QaResult<RepairOutcome> {
    let codepoint = initial_glyph.codepoint();
    if matches!(initial_glyph.provenance(), GlyphProvenance::SampleGlyph { .. }) {
        return Err(QaError::SampleGlyphImmutable {
            codepoint,
            reason: "confirmed SampleGlyph cannot enter the repair loop".into(),
        });
    }

    let initial_audit = audit_glyph(
        &initial_glyph,
        ctx.skeleton,
        ctx.style_stats,
        ctx.config,
        ctx.local_retries_used,
    );
    let mut best_glyph = initial_glyph;
    let mut best_audit = initial_audit.clone();
    let mut best_score = CandidateScore::from_audit(&best_audit);

    // Cleared RoutineGlyphs exit immediately without touching Astra or the repair executor.
    if initial_audit.disposition == GlyphAuditDisposition::RoutineGlyph {
        return Ok(RepairOutcome {
            status: RepairStatus::Accepted,
            best_glyph: Some(best_glyph),
            best_audit,
            rounds_executed: 0,
            astra_invoked: false,
            astra_report: None,
            common_rule_flagged: false,
            history: Vec::new(),
            failure_reason: None,
        });
    }

    let mut astra_invoked = false;
    let mut astra_report: Option<AstraValidationReport> = None;
    let mut common_rule_flagged = false;
    let mut failure_reason: Option<String> = None;

    if initial_audit.should_invoke_astra() {
        if let Some(rev) = reviewer {
            let entry = ContactSheetEntry {
                codepoint,
                candidate: best_glyph.clone(),
                content_refs: ctx.content_refs.to_vec(),
                style_refs: ctx.style_refs.to_vec(),
                label: Some("HARD".into()),
            };
            let sheet = render_contact_sheet(&[entry], &ctx.contact_sheet_options)?;
            astra_invoked = true;
            match review_hard_glyph(rev, &initial_audit, sheet.png_bytes, None) {
                Ok(AstraReviewOutcome::Report(report)) => {
                    common_rule_flagged = report
                        .items
                        .iter()
                        .any(|i| i.suggested_action == AstraSuggestedAction::CommonRule);
                    astra_report = Some(report);
                }
                Ok(AstraReviewOutcome::OfflineBypass { .. }) => {}
                Err(err) if err.is_fatal() => {
                    return Ok(RepairOutcome {
                        status: RepairStatus::Failed,
                        best_glyph: Some(best_glyph),
                        best_audit,
                        rounds_executed: 0,
                        astra_invoked,
                        astra_report,
                        common_rule_flagged,
                        history: Vec::new(),
                        failure_reason: Some(err.to_string()),
                    });
                }
                Err(err) => {
                    // Non-fatal Astra timeout/exit/invalid JSON falls back cleanly to local repair.
                    failure_reason = Some(err.to_string());
                }
            }
        }
    }

    let max_rounds = ctx.max_rounds.clamp(1, MAX_REPAIR_ROUNDS);
    let reliable_decomp = ctx
        .skeleton
        .map(|s| s.has_reliable_decomposition && !s.root_component_ids.is_empty())
        .unwrap_or(false);
    let suggested = astra_report.as_ref().and_then(|r| {
        r.items
            .iter()
            .find(|i| i.parse_codepoint().ok() == Some(codepoint))
            .map(|i| i.suggested_action)
    });

    let mut tried_resample = false;
    let mut tried_reassemble = false;
    let mut tried_brush = false;
    let mut history = Vec::with_capacity(max_rounds as usize);
    let mut rounds_executed = 0u8;

    for round in 1..=max_rounds {
        let action = next_repair_action(
            round,
            max_rounds,
            ctx.skeleton,
            reliable_decomp,
            suggested,
            tried_resample,
            tried_reassemble,
            tried_brush,
        );
        match &action {
            RepairAction::Resample { .. } => tried_resample = true,
            RepairAction::Reassemble { .. } => tried_reassemble = true,
            RepairAction::BrushFallback { .. } => tried_brush = true,
        }

        let req = RepairRequest {
            codepoint,
            action: action.clone(),
            skeleton: ctx.skeleton,
            current_audit: &best_audit,
            astra_diagnosis: astra_report.as_ref(),
        };
        rounds_executed = round;

        match executor.execute_repair(&req) {
            Ok(candidate) => {
                if matches!(candidate.provenance(), GlyphProvenance::SampleGlyph { .. }) {
                    return Err(QaError::InvariantViolation(format!(
                        "repair executor returned SampleGlyph provenance for U+{:04X}",
                        codepoint as u32
                    )));
                }
                let cand_audit = audit_glyph(
                    &candidate,
                    ctx.skeleton,
                    ctx.style_stats,
                    ctx.config,
                    ctx.local_retries_used,
                );
                let cand_score = CandidateScore::from_audit(&cand_audit);
                // Strictly greater only: ties keep the incumbent to prevent regression churn.
                let adopted = compare_candidates(&best_score, &cand_score) == Ordering::Less;
                let defects = cand_audit.defects.iter().map(|d| d.kind).collect();
                if adopted {
                    best_glyph = candidate;
                    best_audit = cand_audit;
                    best_score = cand_score;
                }
                history.push(RepairRoundRecord {
                    round,
                    action,
                    score: Some(cand_score),
                    adopted,
                    defects,
                    error: None,
                });
                if best_audit.passed_local_gate {
                    break;
                }
            }
            Err(err) if err.is_fatal() => {
                let msg = err.to_string();
                history.push(RepairRoundRecord {
                    round,
                    action,
                    score: None,
                    adopted: false,
                    defects: Vec::new(),
                    error: Some(msg.clone()),
                });
                return Ok(RepairOutcome {
                    status: RepairStatus::Failed,
                    best_glyph: Some(best_glyph),
                    best_audit,
                    rounds_executed,
                    astra_invoked,
                    astra_report,
                    common_rule_flagged,
                    history,
                    failure_reason: Some(msg),
                });
            }
            Err(err) => {
                history.push(RepairRoundRecord {
                    round,
                    action,
                    score: None,
                    adopted: false,
                    defects: Vec::new(),
                    error: Some(err.to_string()),
                });
            }
        }
    }

    let status = if best_audit.passed_local_gate {
        RepairStatus::Accepted
    } else if best_audit.is_valid_non_empty {
        RepairStatus::Unresolved
    } else {
        RepairStatus::Failed
    };

    Ok(RepairOutcome {
        status,
        best_glyph: Some(best_glyph),
        best_audit,
        rounds_executed,
        astra_invoked,
        astra_report,
        common_rule_flagged,
        history,
        failure_reason,
    })
}

#[allow(clippy::too_many_arguments)]
fn next_repair_action(
    round: u8,
    max_rounds: u8,
    skeleton: Option<&StructuralSkeleton>,
    reliable_decomp: bool,
    suggested: Option<AstraSuggestedAction>,
    tried_resample: bool,
    tried_reassemble: bool,
    tried_brush: bool,
) -> RepairAction {
    let component_ids = skeleton
        .map(|s| s.root_component_ids.clone())
        .unwrap_or_default();

    // Always guarantee BrushFallback runs by the final round if no accepted candidate yet.
    if round == max_rounds && !tried_brush {
        return RepairAction::BrushFallback { round };
    }

    if round == 1 {
        return match suggested {
            Some(AstraSuggestedAction::Reassemble) if reliable_decomp => RepairAction::Reassemble {
                round,
                component_ids,
            },
            Some(AstraSuggestedAction::BrushFallback) => RepairAction::BrushFallback { round },
            _ => RepairAction::Resample {
                round,
                seed_offset: 1,
                guidance_scale_delta: 0.5,
                reinforce_content_refs: true,
                alternate_style_ref: false,
            },
        };
    }

    if reliable_decomp && !tried_reassemble {
        return RepairAction::Reassemble {
            round,
            component_ids,
        };
    }

    if !tried_brush {
        return RepairAction::BrushFallback { round };
    }

    RepairAction::Resample {
        round,
        seed_offset: u64::from(round),
        guidance_scale_delta: if tried_resample { 1.0 } else { 0.5 },
        reinforce_content_refs: true,
        alternate_style_ref: tried_resample,
    }
}

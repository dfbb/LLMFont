use std::cmp::Ordering;

use llmfont_img::{NormalizedSampleImage, RankedSample};
use serde::{Deserialize, Serialize};

use crate::error::{VecError, VecResult};
use crate::pipeline::{
    validate_config, vectorize_with_backend, AcceptedSample, FailureStage, SampleAttemptFailure,
    SampleExtractionOutcome, VectorizeConfig, VectorizeMode, VectorizeResult, VectorizerBackend,
};

/// Versioned thresholds controlling when `hybrid` escalates from Path B (`geometric`)
/// to Path A (`StarVector-8B`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridPolicyConfig {
    pub version: String,
    pub escalation_min_iou: f64,
    pub escalate_on_low_confidence: bool,
    pub escalate_on_missing_components: bool,
    pub escalate_on_missing_counters: bool,
}

impl Default for HybridPolicyConfig {
    fn default() -> Self {
        Self {
            version: "hybrid-v1".into(),
            escalation_min_iou: 0.90,
            escalate_on_low_confidence: true,
            escalate_on_missing_components: true,
            escalate_on_missing_counters: true,
        }
    }
}

impl HybridPolicyConfig {
    pub fn validate(&self) -> VecResult<()> {
        if self.version.trim().is_empty() {
            return Err(VecError::InvalidConfig(
                "hybrid policy version must not be empty".into(),
            ));
        }
        if !self.escalation_min_iou.is_finite() || !(0.0..=1.0).contains(&self.escalation_min_iou) {
            return Err(VecError::InvalidConfig(format!(
                "escalation_min_iou must be in [0.0, 1.0], got {}",
                self.escalation_min_iou
            )));
        }
        Ok(())
    }
}

/// Evaluation record for one vectorization path during `hybrid` orchestration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CandidateEvaluation {
    pub mode: VectorizeMode,
    pub valid: bool,
    pub failure_reason: Option<String>,
    pub iou: Option<f64>,
    pub detached_components_preserved: Option<bool>,
    pub counters_preserved: Option<bool>,
    pub segment_count: Option<usize>,
}

/// Audit record describing whether `hybrid` escalated and which candidate won.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HybridDecision {
    pub policy_version: String,
    pub escalated: bool,
    pub escalation_reasons: Vec<String>,
    pub winner: Option<VectorizeMode>,
    pub geometric: CandidateEvaluation,
    pub starvector: Option<CandidateEvaluation>,
}

fn is_valid_candidate(res: &VectorizeResult) -> bool {
    res.glyph.contour_count() > 0
        && res.metrics.self_intersections == 0
        && res.metrics.missing_extrema == 0
        && res.metrics.iou.is_finite()
        && res.glyph.validate().is_ok()
}

fn eval_ok_with_min_iou(res: &VectorizeResult, min_iou: f64) -> CandidateEvaluation {
    let geo_valid = is_valid_candidate(res);
    let iou_ok = res.metrics.iou >= min_iou;
    let valid = geo_valid && iou_ok;
    let failure_reason = if !geo_valid {
        Some("failed geometric validity invariants".into())
    } else if !iou_ok {
        Some(format!(
            "IoU {:.4} below min_iou {:.4}",
            res.metrics.iou, min_iou
        ))
    } else {
        None
    };
    CandidateEvaluation {
        mode: res.mode,
        valid,
        failure_reason,
        iou: Some(res.metrics.iou),
        detached_components_preserved: Some(res.metrics.detached_components_preserved),
        counters_preserved: Some(res.metrics.counters_preserved),
        segment_count: Some(res.metrics.segment_count),
    }
}

fn eval_err(mode: VectorizeMode, reason: String) -> CandidateEvaluation {
    CandidateEvaluation {
        mode,
        valid: false,
        failure_reason: Some(reason),
        iou: None,
        detached_components_preserved: None,
        counters_preserved: None,
        segment_count: None,
    }
}

fn compare_valid_candidates(a: &VectorizeResult, b: &VectorizeResult) -> Ordering {
    let ma = &a.metrics;
    let mb = &b.metrics;

    // 1. Preserve detached dots/strokes first.
    ma.detached_components_preserved
        .cmp(&mb.detached_components_preserved)
        // 2. Preserve interior/micro-counters.
        .then_with(|| ma.counters_preserved.cmp(&mb.counters_preserved))
        // 3. Exact outer-component and hole counts penalize spurious fragments or merges.
        .then_with(|| {
            (ma.outer_contour_count == ma.input_components)
                .cmp(&(mb.outer_contour_count == mb.input_components))
        })
        .then_with(|| {
            (ma.hole_contour_count == ma.input_holes)
                .cmp(&(mb.hole_contour_count == mb.input_holes))
        })
        // 4. Higher back-rendered IoU wins.
        .then_with(|| ma.iou.total_cmp(&mb.iou))
        // 5. Deterministic tie-breakers: fewer segments, then Geometric.
        .then_with(|| mb.segment_count.cmp(&ma.segment_count))
        .then_with(|| match (a.mode, b.mode) {
            (VectorizeMode::Geometric, VectorizeMode::StarVector) => Ordering::Greater,
            (VectorizeMode::StarVector, VectorizeMode::Geometric) => Ordering::Less,
            _ => Ordering::Equal,
        })
}

/// Select the stronger valid candidate using invalid-first elimination, then
/// `detached_components_preserved > counters_preserved > exact component/hole counts > IoU > fewer segments`.
pub fn select_best_candidate(
    geometric: Option<VectorizeResult>,
    starvector: Option<VectorizeResult>,
) -> Option<VectorizeResult> {
    let g_valid = geometric.filter(is_valid_candidate);
    let s_valid = starvector.filter(is_valid_candidate);
    match (g_valid, s_valid) {
        (Some(g), Some(s)) => {
            if compare_valid_candidates(&g, &s).is_ge() {
                Some(g)
            } else {
                Some(s)
            }
        }
        (Some(g), None) => Some(g),
        (None, Some(s)) => Some(s),
        (None, None) => None,
    }
}

fn select_best_candidate_with_min_iou(
    geometric: Option<VectorizeResult>,
    starvector: Option<VectorizeResult>,
    min_iou: f64,
) -> Option<VectorizeResult> {
    let g_valid = geometric.filter(is_valid_candidate);
    let s_valid = starvector.filter(is_valid_candidate);
    let g_ok = g_valid.as_ref().is_some_and(|r| r.metrics.iou >= min_iou);
    let s_ok = s_valid.as_ref().is_some_and(|r| r.metrics.iou >= min_iou);
    match (g_ok, s_ok, g_valid, s_valid) {
        (true, true, Some(g), Some(s)) => {
            if compare_valid_candidates(&g, &s).is_ge() {
                Some(g)
            } else {
                Some(s)
            }
        }
        (true, false, Some(g), _) => Some(g),
        (false, true, _, Some(s)) => Some(s),
        (_, _, Some(g), Some(s)) => {
            if compare_valid_candidates(&g, &s).is_ge() {
                Some(g)
            } else {
                Some(s)
            }
        }
        (_, _, Some(g), None) => Some(g),
        (_, _, None, Some(s)) => Some(s),
        (_, _, None, None) => None,
    }
}

/// Run working-default `hybrid` vectorization (Path B first; escalate to Path A on invalid/degraded).
#[allow(clippy::too_many_arguments)]
pub fn vectorize_hybrid(
    sample: &NormalizedSampleImage,
    codepoint: char,
    source_id: impl Into<String>,
    rank: u32,
    geometric_backend: &dyn VectorizerBackend,
    starvector_backend: &dyn VectorizerBackend,
    config: &VectorizeConfig,
    policy: &HybridPolicyConfig,
) -> VecResult<(VectorizeResult, HybridDecision)> {
    validate_config(config)?;
    policy.validate()?;
    let source_id = source_id.into();
    if source_id.is_empty() {
        return Err(VecError::InvalidConfig(
            "source_id must not be empty".into(),
        ));
    }
    if sample.width == 0 || sample.height == 0 || !sample.is_usable() {
        return Err(VecError::SourceUnusable {
            source_id,
            rank,
            reason: "sample image is empty or has zero dimensions".into(),
        });
    }

    let (geo_res, geo_eval, mut reasons) =
        match vectorize_with_backend(sample, codepoint, &source_id, rank, geometric_backend, config)
        {
            Ok(res) => {
                let eval = eval_ok_with_min_iou(&res, config.min_iou);
                let mut r = Vec::new();
                if !is_valid_candidate(&res) {
                    r.push("geometric_invalid".to_string());
                }
                if policy.escalate_on_low_confidence && sample.diagnostics.low_confidence {
                    r.push("low_preprocess_confidence".to_string());
                }
                if policy.escalate_on_missing_components && !res.metrics.detached_components_preserved
                {
                    r.push("missing_components".to_string());
                }
                if policy.escalate_on_missing_counters && !res.metrics.counters_preserved {
                    r.push("missing_counters".to_string());
                }
                if res.metrics.iou < config.min_iou {
                    r.push(format!(
                        "below_min_iou:{:.4}<{:.4}",
                        res.metrics.iou, config.min_iou
                    ));
                } else if res.metrics.iou < policy.escalation_min_iou {
                    r.push(format!(
                        "low_iou:{:.4}<{:.4}",
                        res.metrics.iou, policy.escalation_min_iou
                    ));
                }
                (Some(res), eval, r)
            }
            Err(VecError::VectorizationFailed { reason, .. }) => (
                None,
                eval_err(geometric_backend.mode(), reason),
                vec!["geometric_failed".to_string()],
            ),
            Err(VecError::PathOps(e)) => (
                None,
                eval_err(geometric_backend.mode(), e.to_string()),
                vec!["geometric_cleanup_failed".to_string()],
            ),
            Err(VecError::Core(e)) => (
                None,
                eval_err(geometric_backend.mode(), e.to_string()),
                vec!["geometric_core_failed".to_string()],
            ),
            Err(err) => return Err(err),
        };

    if reasons.is_empty() {
        let winner = geo_res.expect("valid geometric result");
        let decision = HybridDecision {
            policy_version: policy.version.clone(),
            escalated: false,
            escalation_reasons: Vec::new(),
            winner: Some(winner.mode),
            geometric: geo_eval,
            starvector: None,
        };
        return Ok((winner, decision));
    }

    let (sv_res, sv_eval) = match vectorize_with_backend(
        sample,
        codepoint,
        &source_id,
        rank,
        starvector_backend,
        config,
    ) {
        Ok(res) => {
            let eval = eval_ok_with_min_iou(&res, config.min_iou);
            (Some(res), eval)
        }
        Err(VecError::VectorizationFailed { reason, .. }) => {
            (None, eval_err(starvector_backend.mode(), reason))
        }
        Err(VecError::PathOps(e)) => (None, eval_err(starvector_backend.mode(), e.to_string())),
        Err(VecError::Core(e)) => (None, eval_err(starvector_backend.mode(), e.to_string())),
        Err(err) => return Err(err),
    };

    reasons.sort();
    reasons.dedup();
    if let Some(winner) = select_best_candidate_with_min_iou(geo_res, sv_res, config.min_iou) {
        let decision = HybridDecision {
            policy_version: policy.version.clone(),
            escalated: true,
            escalation_reasons: reasons,
            winner: Some(winner.mode),
            geometric: geo_eval,
            starvector: Some(sv_eval),
        };
        Ok((winner, decision))
    } else {
        let geo_reason = geo_eval
            .failure_reason
            .unwrap_or_else(|| "invalid".into());
        let sv_reason = sv_eval.failure_reason.unwrap_or_else(|| "invalid".into());
        Err(VecError::VectorizationFailed {
            source_id,
            rank,
            reason: format!(
                "both geometric and starvector failed (geometric: {geo_reason}; starvector: {sv_reason})"
            ),
        })
    }
}

/// Extract a Sample Glyph across ranked candidates in `hybrid` mode; advances to the next
/// ranked Sample Image only when both Path B and Path A fail on a candidate.
pub fn extract_sample_glyph_hybrid(
    codepoint: char,
    candidates: &[RankedSample],
    geometric_backend: &dyn VectorizerBackend,
    starvector_backend: &dyn VectorizerBackend,
    config: &VectorizeConfig,
    policy: &HybridPolicyConfig,
) -> VecResult<SampleExtractionOutcome> {
    validate_config(config)?;
    policy.validate()?;
    for cand in candidates {
        if cand.character != codepoint {
            return Err(VecError::InvalidConfig(format!(
                "candidate '{}' belongs to U+{:04X}, expected U+{:04X}",
                cand.source_id, cand.character as u32, codepoint as u32
            )));
        }
    }

    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by_key(|&i| (!candidates[i].pinned_primary, candidates[i].rank));

    let mut failures = Vec::new();
    for idx in order {
        let cand = &candidates[idx];
        let rank = u32::try_from(cand.rank).map_err(|_| {
            VecError::InvalidConfig(format!(
                "rank {} for '{}' exceeds u32::MAX",
                cand.rank, cand.source_id
            ))
        })?;
        match vectorize_hybrid(
            &cand.normalized,
            codepoint,
            &cand.source_id,
            rank,
            geometric_backend,
            starvector_backend,
            config,
            policy,
        ) {
            Ok((res, _decision)) => {
                if res.metrics.iou < config.min_iou {
                    failures.push(SampleAttemptFailure {
                        source_id: cand.source_id.clone(),
                        rank,
                        stage: FailureStage::QualityCheck,
                        reason: format!(
                            "hybrid winner {:?} IoU {:.4} below threshold {:.4}",
                            res.mode, res.metrics.iou, config.min_iou
                        ),
                    });
                    continue;
                }
                return Ok(SampleExtractionOutcome::Accepted(Box::new(AcceptedSample {
                    glyph: res.glyph,
                    source_id: cand.source_id.clone(),
                    rank,
                    mode: res.mode,
                    metrics: res.metrics,
                    cleanup: res.cleanup,
                    prior_failures: failures,
                })));
            }
            Err(VecError::SourceUnusable { reason, .. }) => {
                failures.push(SampleAttemptFailure {
                    source_id: cand.source_id.clone(),
                    rank,
                    stage: FailureStage::SourceUnusable,
                    reason,
                });
            }
            Err(VecError::VectorizationFailed { reason, .. }) => {
                failures.push(SampleAttemptFailure {
                    source_id: cand.source_id.clone(),
                    rank,
                    stage: FailureStage::Vectorization,
                    reason,
                });
            }
            Err(err) => return Err(err),
        }
    }

    Ok(SampleExtractionOutcome::FallbackToMissing {
        codepoint,
        failures,
    })
}

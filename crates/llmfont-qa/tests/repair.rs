use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, FillRule, GlyphProvenance, Point, RawOutline,
    HAN_ADVANCE_WIDTH,
};
use llmfont_kage::{
    ExpandedStroke, KageStrokeKind, LayoutKind, PlacementBox, ResolvedVariant, StrokePrimitive,
    StructuralSkeleton, VariantRegion,
};
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};
use llmfont_qa::{
    compare_candidates, repair_hard_glyph, AstraGlyphDiagnosis, AstraReviewOutcome,
    AstraReviewRequest, AstraReviewer, AstraSuggestedAction, AstraValidationReport, AstraVerdict,
    CandidateScore, DefectSeverity, GlyphRepairExecutor, QaError, QaResult, QualityGateConfig,
    RepairAction, RepairContext, RepairRequest, RepairStatus, StyleStats, MAX_REPAIR_ROUNDS,
};
use std::cmp::Ordering;
use std::collections::{BTreeMap, VecDeque};

fn rect_glyph_preserved(ch: char, rects: &[(f64, f64, f64, f64)], prov: GlyphProvenance) -> CanonicalGlyph {
    let contours = rects
        .iter()
        .map(|&(x0, y0, x1, y1)| {
            let p0 = Point::new(x0, y0);
            let p1 = Point::new(x0, y1);
            let p2 = Point::new(x1, y1);
            let p3 = Point::new(x1, y0);
            CubicContour::new(vec![
                CubicSegment::from_line(p0, p1),
                CubicSegment::from_line(p1, p2),
                CubicSegment::from_line(p2, p3),
                CubicSegment::from_line(p3, p0),
            ])
        })
        .collect();
    let raw = RawOutline::new(Some(ch), contours, FillRule::NonZero, Some(HAN_ADVANCE_WIDTH));
    cleanup_outline(
        &raw,
        prov,
        MetricsPolicy::PreserveMetrics {
            advance_width: HAN_ADVANCE_WIDTH,
        },
        &CleanupConfig::default(),
    )
    .expect("cleanup")
}

fn gen_prov(round: u8) -> GlyphProvenance {
    GlyphProvenance::Generated {
        model: "fvf".into(),
        refs: vec!["u6728".into()],
        repair_round: round,
    }
}

fn lin_skeleton(reliable: bool) -> StructuralSkeleton {
    let mut stroke_counts_by_kind = BTreeMap::new();
    stroke_counts_by_kind.insert(KageStrokeKind::Line, 2);
    let strokes = (0..2)
        .map(|i| ExpandedStroke {
            kind: KageStrokeKind::Line,
            primitive: StrokePrimitive {
                a1: 1,
                a2: 0,
                a3: 0,
                p1: [20.0, 40.0 + i as f64 * 40.0],
                p2: [180.0, 40.0 + i as f64 * 40.0],
                p3: [180.0, 40.0 + i as f64 * 40.0],
                p4: [180.0, 40.0 + i as f64 * 40.0],
            },
        })
        .collect();
    StructuralSkeleton {
        codepoint: Some('林'),
        variant: ResolvedVariant {
            requested_name: "u6797".into(),
            selected_candidate: "u6797-g".into(),
            alias_chain: vec!["u6797-g".into()],
            final_name: "u6797-g".into(),
            region: VariantRegion::Gb,
            used_japan_fallback: false,
        },
        stroke_count: 2,
        stroke_counts_by_kind,
        strokes,
        component_tree: Vec::new(),
        root_component_ids: vec!["u6728-l".into(), "u6728-r".into()],
        component_ids: Vec::new(),
        placement_boxes: vec![
            ("u6728-l".into(), PlacementBox::new(20.0, 20.0, 95.0, 180.0)),
            ("u6728-r".into(), PlacementBox::new(105.0, 20.0, 180.0, 180.0)),
        ],
        layout: LayoutKind::LeftRight,
        expected_bbox: PlacementBox::new(20.0, 20.0, 180.0, 180.0),
        aspect_ratio: 1.0,
        total_stroke_length: 240.0,
        stroke_density: 0.01,
        expected_connected_components: 0,
        top_level_inline_strokes: 0,
        has_valid_top_level_partition: reliable,
        has_reliable_decomposition: reliable,
        structural_basis_available: true,
        subcomponent_japan_fallbacks: Vec::new(),
        explicit_japan_component_refs: Vec::new(),
        missing_pinned_versions: Vec::new(),
        missing_components: Vec::new(),
    }
}

struct SpyAstra {
    calls: usize,
    outcome: AstraReviewOutcome,
}

impl AstraReviewer for SpyAstra {
    fn review(&mut self, _request: &AstraReviewRequest) -> QaResult<AstraReviewOutcome> {
        self.calls += 1;
        Ok(self.outcome.clone())
    }
}

struct ScriptedExecutor {
    actions: Vec<RepairAction>,
    responses: VecDeque<QaResult<CanonicalGlyph>>,
}

impl ScriptedExecutor {
    fn new(responses: Vec<QaResult<CanonicalGlyph>>) -> Self {
        Self {
            actions: Vec::new(),
            responses: responses.into(),
        }
    }
}

impl GlyphRepairExecutor for ScriptedExecutor {
    fn execute_repair(&mut self, request: &RepairRequest<'_>) -> QaResult<CanonicalGlyph> {
        self.actions.push(request.action.clone());
        self.responses
            .pop_front()
            .expect("scripted executor ran out of responses")
    }
}

#[test]
fn lexicographic_score_orders_validity_then_gate_then_score_and_ties_equal() {
    let invalid = CandidateScore {
        is_valid_non_empty: false,
        passed_local_gate: false,
        composite_score: 0.99,
    };
    let valid_fail = CandidateScore {
        is_valid_non_empty: true,
        passed_local_gate: false,
        composite_score: 0.95,
    };
    let valid_pass_low = CandidateScore {
        is_valid_non_empty: true,
        passed_local_gate: true,
        composite_score: 0.60,
    };
    let valid_pass_high = CandidateScore {
        is_valid_non_empty: true,
        passed_local_gate: true,
        composite_score: 0.85,
    };
    assert_eq!(compare_candidates(&invalid, &valid_fail), Ordering::Less);
    assert_eq!(compare_candidates(&valid_fail, &valid_pass_low), Ordering::Less);
    assert_eq!(compare_candidates(&valid_pass_low, &valid_pass_high), Ordering::Less);
    assert_eq!(compare_candidates(&valid_pass_high, &valid_pass_high), Ordering::Equal);
}

#[test]
fn routine_glyph_accepts_immediately_with_zero_astra_and_zero_repair_calls() {
    let good = rect_glyph_preserved('林', &[(120.0, 80.0, 440.0, 680.0), (560.0, 80.0, 880.0, 680.0)], gen_prov(0));
    let skel = lin_skeleton(true);
    let stats = StyleStats::default();
    let cfg = QualityGateConfig::default();
    let ctx = RepairContext::new(Some(&skel), &stats, &cfg);
    let mut astra = SpyAstra {
        calls: 0,
        outcome: AstraReviewOutcome::Report(AstraValidationReport {
            verdict: AstraVerdict::Pass,
            items: Vec::new(),
        }),
    };
    let mut exec = ScriptedExecutor::new(Vec::new());

    let out = repair_hard_glyph(good.clone(), &ctx, Some(&mut astra), &mut exec).expect("repair");
    assert_eq!(out.status, RepairStatus::Accepted);
    assert_eq!(out.rounds_executed, 0);
    assert!(!out.astra_invoked);
    assert_eq!(astra.calls, 0);
    assert!(exec.actions.is_empty());
    assert_eq!(out.best_glyph, Some(good));
}

#[test]
fn sample_glyph_is_refused_from_repair_loop() {
    let sample = rect_glyph_preserved(
        '林',
        &[(120.0, 80.0, 440.0, 680.0)],
        GlyphProvenance::SampleGlyph {
            source_id: "rubbing".into(),
            rank: 1,
        },
    );
    let skel = lin_skeleton(true);
    let stats = StyleStats::default();
    let cfg = QualityGateConfig::default();
    let ctx = RepairContext::new(Some(&skel), &stats, &cfg);
    let mut astra = SpyAstra {
        calls: 0,
        outcome: AstraReviewOutcome::OfflineBypass {
            reason: "offline".into(),
        },
    };
    let mut exec = ScriptedExecutor::new(Vec::new());

    let err = repair_hard_glyph(sample, &ctx, Some(&mut astra), &mut exec)
        .expect_err("sample glyph must be immutable");
    assert!(matches!(err, QaError::SampleGlyphImmutable { codepoint: '林', .. }));
    assert_eq!(astra.calls, 0);
    assert!(exec.actions.is_empty());
}

#[test]
fn hard_glyph_caps_at_three_rounds_keeps_incumbent_on_regression_or_tie_and_returns_valid_unresolved() {
    // Initial: left component only (valid non-empty, fails local QA MissingComponent).
    let initial = rect_glyph_preserved('林', &[(120.0, 80.0, 440.0, 680.0)], gen_prov(0));
    // Round 1 (Resample): exact tie with initial -> must keep initial!
    let round1_tie = rect_glyph_preserved('林', &[(120.0, 80.0, 440.0, 680.0)], gen_prov(1));
    // Round 2 (Reassemble): worse (tiny far corner box) -> must keep initial!
    let round2_worse = rect_glyph_preserved('林', &[(10.0, -95.0, 80.0, -25.0)], gen_prov(2));
    // Round 3 (BrushFallback): still fails QA (only left component, slightly narrower = worse),
    // yet we guarantee BrushFallback ran and return valid Unresolved keeping incumbent.
    let round3_brush = rect_glyph_preserved(
        '林',
        &[(140.0, 120.0, 380.0, 600.0)],
        GlyphProvenance::BrushFallback,
    );

    let skel = lin_skeleton(true);
    let stats = StyleStats::default();
    let cfg = QualityGateConfig::default();
    let ctx = RepairContext::new(Some(&skel), &stats, &cfg);
    let mut astra = SpyAstra {
        calls: 0,
        // Astra falsely says pass, proving local QA remains authoritative.
        outcome: AstraReviewOutcome::Report(AstraValidationReport {
            verdict: AstraVerdict::Pass,
            items: Vec::new(),
        }),
    };
    let mut exec = ScriptedExecutor::new(vec![
        Ok(round1_tie),
        Ok(round2_worse),
        Ok(round3_brush),
    ]);

    let out = repair_hard_glyph(initial.clone(), &ctx, Some(&mut astra), &mut exec).expect("repair");
    assert_eq!(out.status, RepairStatus::Unresolved);
    assert_eq!(out.rounds_executed, MAX_REPAIR_ROUNDS);
    assert!(out.astra_invoked);
    assert_eq!(astra.calls, 1);
    assert_eq!(out.best_glyph, Some(initial), "tie and regressions must keep incumbent");
    assert!(matches!(exec.actions[0], RepairAction::Resample { round: 1, .. }));
    assert!(matches!(exec.actions[1], RepairAction::Reassemble { round: 2, .. }));
    assert!(matches!(exec.actions[2], RepairAction::BrushFallback { round: 3 }));
    assert!(out.history.iter().all(|h| !h.adopted));
}

#[test]
fn skips_reassemble_when_decomposition_unreliable_and_accepts_improved_candidate() {
    let initial = rect_glyph_preserved('林', &[(120.0, 80.0, 440.0, 680.0)], gen_prov(0));
    let fixed = rect_glyph_preserved(
        '林',
        &[(120.0, 80.0, 440.0, 680.0), (560.0, 80.0, 880.0, 680.0)],
        GlyphProvenance::BrushFallback,
    );
    let skel = lin_skeleton(false);
    let stats = StyleStats::default();
    let cfg = QualityGateConfig::default();
    let ctx = RepairContext::new(Some(&skel), &stats, &cfg);
    let mut astra = SpyAstra {
        calls: 0,
        outcome: AstraReviewOutcome::Report(AstraValidationReport {
            verdict: AstraVerdict::Defect,
            items: vec![AstraGlyphDiagnosis {
                codepoint: "U+6797".into(),
                defect_type: "missing_component".into(),
                region: Some("right".into()),
                severity: DefectSeverity::Error,
                suggested_action: AstraSuggestedAction::CommonRule,
            }],
        }),
    };
    let mut exec = ScriptedExecutor::new(vec![
        Err(QaError::RepairRecoverable {
            codepoint: '林',
            reason: "seed collapsed".into(),
        }),
        Ok(fixed.clone()),
    ]);

    let out = repair_hard_glyph(initial, &ctx, Some(&mut astra), &mut exec).expect("repair");
    assert_eq!(out.status, RepairStatus::Accepted);
    assert_eq!(out.rounds_executed, 2);
    assert!(out.common_rule_flagged);
    assert_eq!(out.best_glyph, Some(fixed));
    assert!(matches!(exec.actions[0], RepairAction::Resample { round: 1, .. }));
    assert!(
        !matches!(exec.actions[1], RepairAction::Reassemble { .. }),
        "must skip Reassemble when has_reliable_decomposition == false"
    );
}

#[test]
fn fatal_executor_error_returns_failed_status() {
    let initial = rect_glyph_preserved('林', &[(120.0, 80.0, 440.0, 680.0)], gen_prov(0));
    let skel = lin_skeleton(true);
    let stats = StyleStats::default();
    let cfg = QualityGateConfig::default();
    let ctx = RepairContext::new(Some(&skel), &stats, &cfg);
    let mut exec = ScriptedExecutor::new(vec![Err(QaError::AssetMissing("kage index missing".into()))]);

    let out = repair_hard_glyph(initial, &ctx, None, &mut exec).expect("fatal returns Failed outcome");
    assert_eq!(out.status, RepairStatus::Failed);
    assert!(out.failure_reason.unwrap_or_default().contains("kage index missing"));
}

#[test]
fn brush_fallback_replaces_invalid_empty_bbox_initial_to_yield_valid_unresolved() {
    // 20x20 collapsed bbox -> is_valid_non_empty == false (EmptyBBox Critical).
    let collapsed = rect_glyph_preserved('林', &[(490.0, 370.0, 510.0, 390.0)], gen_prov(0));
    let valid_brush = rect_glyph_preserved(
        '林',
        &[(120.0, 80.0, 440.0, 680.0)],
        GlyphProvenance::BrushFallback,
    );
    let skel = lin_skeleton(true);
    let stats = StyleStats::default();
    let cfg = QualityGateConfig::default();
    let ctx = RepairContext::new(Some(&skel), &stats, &cfg);
    let mut exec = ScriptedExecutor::new(vec![
        Err(QaError::RepairRecoverable {
            codepoint: '林',
            reason: "resample empty".into(),
        }),
        Err(QaError::RepairRecoverable {
            codepoint: '林',
            reason: "reassemble failed".into(),
        }),
        Ok(valid_brush.clone()),
    ]);

    let out = repair_hard_glyph(collapsed, &ctx, None, &mut exec).expect("repair");
    assert_eq!(out.status, RepairStatus::Unresolved);
    assert_eq!(out.rounds_executed, MAX_REPAIR_ROUNDS);
    assert!(out.best_audit.is_valid_non_empty);
    assert!(!out.best_audit.passed_local_gate);
    assert_eq!(out.best_glyph, Some(valid_brush));
    assert!(matches!(exec.actions[2], RepairAction::BrushFallback { round: 3 }));
    assert!(out.history[2].adopted);
}

#[test]
fn mismatched_astra_codepoint_falls_back_to_local_repair_without_committing_diagnosis() {
    let initial = rect_glyph_preserved('林', &[(120.0, 80.0, 440.0, 680.0)], gen_prov(0));
    let fixed = rect_glyph_preserved(
        '林',
        &[(120.0, 80.0, 440.0, 680.0), (560.0, 80.0, 880.0, 680.0)],
        gen_prov(1),
    );
    let skel = lin_skeleton(true);
    let stats = StyleStats::default();
    let cfg = QualityGateConfig::default();
    let ctx = RepairContext::new(Some(&skel), &stats, &cfg);
    let mut astra = SpyAstra {
        calls: 0,
        outcome: AstraReviewOutcome::Report(AstraValidationReport {
            verdict: AstraVerdict::Defect,
            items: vec![AstraGlyphDiagnosis {
                codepoint: "U+6C34".into(), // wrong glyph '水' instead of '林'
                defect_type: "missing_component".into(),
                region: None,
                severity: DefectSeverity::Error,
                suggested_action: AstraSuggestedAction::BrushFallback,
            }],
        }),
    };
    let mut exec = ScriptedExecutor::new(vec![Ok(fixed.clone())]);

    let out = repair_hard_glyph(initial, &ctx, Some(&mut astra), &mut exec).expect("local fallback");
    assert_eq!(out.status, RepairStatus::Accepted);
    assert!(out.astra_report.is_none(), "foreign diagnosis must not be adopted");
    assert!(out.failure_reason.is_some());
    assert!(matches!(exec.actions[0], RepairAction::Resample { round: 1, .. }));
    assert_eq!(out.best_glyph, Some(fixed));
}

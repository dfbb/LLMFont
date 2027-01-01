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
    render_contact_sheet, run_quality_gate, AstraGlyphDiagnosis, AstraPurpose, AstraReviewOutcome,
    AstraReviewRequest, AstraReviewer, AstraSuggestedAction, AstraValidationReport, AstraVerdict,
    ContactSheetEntry, ContactSheetOptions, DefectSeverity, ExecutorFailure, MissingGlyphExecutor,
    QaError, QaResult, QualityGateConfig, QualityGateRequest, QualityGateResolution,
    RepairDirective, RepairRequest, StyleStats, MAX_REPAIR_ROUNDS,
};
use std::collections::{BTreeMap, VecDeque};

fn raw_rect_outline(ch: char, rects: &[(f64, f64, f64, f64)]) -> RawOutline {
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
    RawOutline::new(Some(ch), contours, FillRule::NonZero, Some(HAN_ADVANCE_WIDTH))
}

fn rect_glyph(ch: char, rects: &[(f64, f64, f64, f64)], prov: GlyphProvenance) -> CanonicalGlyph {
    cleanup_outline(
        &raw_rect_outline(ch, rects),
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
    requests: Vec<AstraReviewRequest>,
    outcome: AstraReviewOutcome,
}

impl AstraReviewer for SpyAstra {
    fn review(&mut self, request: &AstraReviewRequest) -> QaResult<AstraReviewOutcome> {
        self.requests.push(request.clone());
        Ok(self.outcome.clone())
    }
}

struct ScriptedMissingGlyphExecutor {
    initial_calls: Vec<(char, u64)>,
    initial_result: Option<Result<CanonicalGlyph, ExecutorFailure>>,
    repair_requests: Vec<RepairRequestLog>,
    repair_responses: VecDeque<Result<CanonicalGlyph, ExecutorFailure>>,
}

#[derive(Debug, Clone)]
struct RepairRequestLog {
    action: RepairDirective,
    local_retries_used: u32,
    has_astra_diagnosis: bool,
}

impl ScriptedMissingGlyphExecutor {
    fn new(
        initial_result: Result<CanonicalGlyph, ExecutorFailure>,
        repair_responses: Vec<Result<CanonicalGlyph, ExecutorFailure>>,
    ) -> Self {
        Self {
            initial_calls: Vec::new(),
            initial_result: Some(initial_result),
            repair_requests: Vec::new(),
            repair_responses: repair_responses.into(),
        }
    }
}

impl MissingGlyphExecutor for ScriptedMissingGlyphExecutor {
    fn synthesize_initial(
        &mut self,
        codepoint: char,
        seed: u64,
    ) -> Result<CanonicalGlyph, ExecutorFailure> {
        self.initial_calls.push((codepoint, seed));
        self.initial_result
            .take()
            .expect("synthesize_initial called more than once")
    }

    fn execute_repair(
        &mut self,
        request: &RepairRequest<'_>,
    ) -> Result<CanonicalGlyph, ExecutorFailure> {
        self.repair_requests.push(RepairRequestLog {
            action: request.action.clone(),
            local_retries_used: request.current_audit.local_retries_used,
            has_astra_diagnosis: request.astra_diagnosis.is_some(),
        });
        self.repair_responses
            .pop_front()
            .expect("scripted executor ran out of repair responses")
    }
}

#[test]
fn tier1_routine_glyph_clears_with_zero_retries_and_zero_astra_calls() {
    let good = rect_glyph(
        '林',
        &[(120.0, 80.0, 440.0, 680.0), (560.0, 80.0, 880.0, 680.0)],
        gen_prov(0),
    );
    let skel = lin_skeleton(true);
    let stats = StyleStats::default();
    let cfg = QualityGateConfig::default();
    let req = QualityGateRequest::new('林', 42, Some(&skel), &stats, &cfg);
    let mut astra = SpyAstra {
        requests: Vec::new(),
        outcome: AstraReviewOutcome::Report(AstraValidationReport {
            verdict: AstraVerdict::Pass,
            items: Vec::new(),
        }),
    };
    let mut exec = ScriptedMissingGlyphExecutor::new(Ok(good.clone()), Vec::new());

    let outcome = run_quality_gate(&req, Some(&mut astra), &mut exec).expect("gate");
    assert_eq!(outcome.resolution, QualityGateResolution::RoutineCleared);
    assert_eq!(outcome.final_glyph, Some(good));
    assert_eq!(outcome.local_retries_used, 0);
    assert_eq!(outcome.repair_rounds_used, 0);
    assert!(!outcome.escalated_to_hard);
    assert!(!outcome.astra_invoked);
    assert!(outcome.astra_diagnosis.is_none());
    assert_eq!(exec.initial_calls, vec![('林', 42)]);
    assert!(exec.repair_requests.is_empty());
    assert!(astra.requests.is_empty());
}

#[test]
fn tier2_local_retry_clears_on_second_retry_with_zero_astra_calls() {
    let left_only = rect_glyph('林', &[(120.0, 80.0, 440.0, 680.0)], gen_prov(0));
    let good = rect_glyph(
        '林',
        &[(120.0, 80.0, 440.0, 680.0), (560.0, 80.0, 880.0, 680.0)],
        gen_prov(0),
    );
    let skel = lin_skeleton(true);
    let stats = StyleStats::default();
    let cfg = QualityGateConfig::default();
    let req = QualityGateRequest::new('林', 42, Some(&skel), &stats, &cfg);
    let mut astra = SpyAstra {
        requests: Vec::new(),
        outcome: AstraReviewOutcome::Report(AstraValidationReport {
            verdict: AstraVerdict::Pass,
            items: Vec::new(),
        }),
    };
    let mut exec = ScriptedMissingGlyphExecutor::new(
        Ok(left_only.clone()),
        vec![Ok(left_only), Ok(good.clone())],
    );

    let outcome = run_quality_gate(&req, Some(&mut astra), &mut exec).expect("gate");
    assert_eq!(outcome.resolution, QualityGateResolution::RoutineCleared);
    assert_eq!(outcome.final_glyph, Some(good));
    assert_eq!(outcome.local_retries_used, 2);
    assert_eq!(outcome.repair_rounds_used, 0);
    assert!(!outcome.escalated_to_hard);
    assert!(!outcome.astra_invoked);
    assert!(outcome.astra_diagnosis.is_none());
    assert!(astra.requests.is_empty());
    assert_eq!(exec.repair_requests.len(), 2);
    assert_eq!(
        exec.repair_requests[0].action,
        RepairDirective::Resample {
            round: 1,
            seed_offset: 101,
            guidance_scale_delta: 0.0,
            reinforce_content_refs: false,
            alternate_style_ref: false,
        }
    );
    assert_eq!(
        exec.repair_requests[1].action,
        RepairDirective::Resample {
            round: 2,
            seed_offset: 202,
            guidance_scale_delta: 0.0,
            reinforce_content_refs: false,
            alternate_style_ref: false,
        }
    );
    assert!(exec.repair_requests.iter().all(|r| !r.has_astra_diagnosis));
}

#[test]
fn recoverable_initial_failure_enters_tier2_and_recovers_without_astra() {
    let good = rect_glyph(
        '林',
        &[(120.0, 80.0, 440.0, 680.0), (560.0, 80.0, 880.0, 680.0)],
        gen_prov(0),
    );
    let skel = lin_skeleton(true);
    let stats = StyleStats::default();
    let cfg = QualityGateConfig::default();
    let req = QualityGateRequest::new('林', 7, Some(&skel), &stats, &cfg);
    let mut astra = SpyAstra {
        requests: Vec::new(),
        outcome: AstraReviewOutcome::Report(AstraValidationReport {
            verdict: AstraVerdict::Pass,
            items: Vec::new(),
        }),
    };
    let mut exec = ScriptedMissingGlyphExecutor::new(
        Err(ExecutorFailure::Recoverable("pathops cleanup failed".into())),
        vec![
            Err(ExecutorFailure::Recoverable("invalid outline".into())),
            Ok(good.clone()),
        ],
    );

    let outcome = run_quality_gate(&req, Some(&mut astra), &mut exec).expect("gate");
    assert_eq!(outcome.resolution, QualityGateResolution::RoutineCleared);
    assert_eq!(outcome.final_glyph, Some(good));
    assert_eq!(outcome.local_retries_used, 2);
    assert_eq!(outcome.repair_rounds_used, 0);
    assert!(!outcome.escalated_to_hard);
    assert!(!outcome.astra_invoked);
    assert!(astra.requests.is_empty());
    assert_eq!(outcome.warnings.len(), 2);
}

#[test]
fn recoverable_initial_and_retries_escalate_to_tier3_and_recover_via_brush_fallback() {
    let brush = rect_glyph(
        '林',
        &[(120.0, 80.0, 440.0, 680.0)],
        GlyphProvenance::BrushFallback,
    );
    let skel = lin_skeleton(true);
    let stats = StyleStats::default();
    let cfg = QualityGateConfig::default();
    let req = QualityGateRequest::new('林', 7, Some(&skel), &stats, &cfg);
    let mut astra = SpyAstra {
        requests: Vec::new(),
        outcome: AstraReviewOutcome::Report(AstraValidationReport {
            verdict: AstraVerdict::Pass,
            items: Vec::new(),
        }),
    };
    let mut exec = ScriptedMissingGlyphExecutor::new(
        Err(ExecutorFailure::Recoverable("generation failed".into())),
        vec![
            Err(ExecutorFailure::Recoverable("retry 1 failed".into())),
            Err(ExecutorFailure::Recoverable("retry 2 failed".into())),
            Err(ExecutorFailure::Recoverable("repair resample failed".into())),
            Err(ExecutorFailure::Recoverable("reassemble failed".into())),
            Ok(brush.clone()),
        ],
    );

    let outcome = run_quality_gate(&req, Some(&mut astra), &mut exec).expect("gate");
    assert_eq!(outcome.resolution, QualityGateResolution::BestEffortAccepted);
    assert_eq!(outcome.final_glyph, Some(brush));
    assert_eq!(outcome.local_retries_used, 2);
    assert_eq!(outcome.repair_rounds_used, MAX_REPAIR_ROUNDS);
    assert!(outcome.escalated_to_hard);
    assert!(!outcome.astra_invoked, "no candidate exists to render a contact sheet");
    assert!(astra.requests.is_empty());
    assert_eq!(outcome.warnings.len(), 3);
    assert!(matches!(exec.repair_requests[2].action, RepairDirective::Resample { round: 1, .. }));
    assert!(matches!(exec.repair_requests[3].action, RepairDirective::Reassemble { round: 2, .. }));
    assert!(matches!(exec.repair_requests[4].action, RepairDirective::BrushFallback { round: 3 }));
}

#[test]
fn tier3_exhausts_retries_cleans_content_refs_calls_astra_once_and_never_regresses() {
    let initial = rect_glyph('林', &[(120.0, 80.0, 440.0, 680.0)], gen_prov(0));
    let worse = rect_glyph('林', &[(10.0, -95.0, 80.0, -25.0)], gen_prov(1));
    let tie = rect_glyph('林', &[(120.0, 80.0, 440.0, 680.0)], gen_prov(1));
    let worse_brush = rect_glyph(
        '林',
        &[(140.0, 120.0, 380.0, 600.0)],
        GlyphProvenance::BrushFallback,
    );
    let raw_valid_ref = raw_rect_outline('木', &[(120.0, 80.0, 880.0, 680.0)]);
    let raw_empty_ref = RawOutline::new(Some('木'), Vec::new(), FillRule::NonZero, Some(HAN_ADVANCE_WIDTH));
    let raw_refs = [raw_valid_ref, raw_empty_ref];
    let skel = lin_skeleton(true);
    let stats = StyleStats::default();
    let cfg = QualityGateConfig::default();
    let sheet_opts = ContactSheetOptions::default();
    let mut req = QualityGateRequest::new('林', 9, Some(&skel), &stats, &cfg);
    req.raw_content_references = &raw_refs;
    req.contact_sheet_options = sheet_opts;

    let mut astra = SpyAstra {
        requests: Vec::new(),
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
    let mut exec = ScriptedMissingGlyphExecutor::new(
        Ok(initial.clone()),
        vec![
            Ok(worse.clone()),
            Ok(tie.clone()),
            Ok(tie),
            Ok(worse),
            Ok(worse_brush),
        ],
    );

    let outcome = run_quality_gate(&req, Some(&mut astra), &mut exec).expect("gate");
    assert_eq!(outcome.resolution, QualityGateResolution::BestEffortAccepted);
    assert_eq!(outcome.final_glyph, Some(initial.clone()));
    assert_eq!(outcome.local_retries_used, 2);
    assert_eq!(outcome.repair_rounds_used, MAX_REPAIR_ROUNDS);
    assert!(outcome.escalated_to_hard);
    assert!(outcome.astra_invoked);
    assert!(outcome.common_rule_flagged);
    assert!(outcome.astra_diagnosis.is_some());
    assert!(outcome.history.iter().all(|h| !h.adopted));

    assert_eq!(astra.requests.len(), 1);
    assert_eq!(astra.requests[0].purpose, AstraPurpose::HardGlyph);
    assert_eq!(astra.requests[0].codepoints, vec!['林']);
    let no_ref_sheet = render_contact_sheet(
        &[ContactSheetEntry {
            codepoint: '林',
            candidate: initial,
            content_refs: Vec::new(),
            style_refs: Vec::new(),
            label: Some("HARD".into()),
        }],
        &sheet_opts,
    )
    .expect("sheet without refs");
    let astra_sheet = image::load_from_memory(&astra.requests[0].contact_sheet_png).expect("png");
    assert!(
        astra_sheet.width() > no_ref_sheet.width,
        "cleaned raw content ref must widen the contact sheet"
    );

    assert_eq!(exec.repair_requests.len(), 5);
    assert!(exec.repair_requests[..2].iter().all(|r| !r.has_astra_diagnosis));
    assert!(
        exec.repair_requests[2..]
            .iter()
            .all(|r| r.local_retries_used == 2 && r.has_astra_diagnosis)
    );
    assert!(matches!(exec.repair_requests[2].action, RepairDirective::Resample { round: 1, .. }));
    assert!(matches!(exec.repair_requests[3].action, RepairDirective::Reassemble { round: 2, .. }));
    assert!(matches!(exec.repair_requests[4].action, RepairDirective::BrushFallback { round: 3 }));
}

#[test]
fn fatal_executor_error_aborts_immediately_without_invoking_astra() {
    let skel = lin_skeleton(true);
    let stats = StyleStats::default();
    let cfg = QualityGateConfig::default();
    let req = QualityGateRequest::new('林', 1, Some(&skel), &stats, &cfg);
    let mut astra = SpyAstra {
        requests: Vec::new(),
        outcome: AstraReviewOutcome::Report(AstraValidationReport {
            verdict: AstraVerdict::Pass,
            items: Vec::new(),
        }),
    };

    let mut exec_t1 = ScriptedMissingGlyphExecutor::new(
        Err(ExecutorFailure::Fatal(QaError::AssetMissing("weights missing".into()))),
        Vec::new(),
    );
    let err = run_quality_gate(&req, Some(&mut astra), &mut exec_t1)
        .expect_err("tier 1 fatal must abort");
    assert!(matches!(err, QaError::AssetMissing(_)));
    assert!(exec_t1.repair_requests.is_empty());
    assert!(astra.requests.is_empty());

    let left_only = rect_glyph('林', &[(120.0, 80.0, 440.0, 680.0)], gen_prov(0));
    let mut exec_t2 = ScriptedMissingGlyphExecutor::new(
        Ok(left_only),
        vec![Err(ExecutorFailure::Fatal(QaError::AssetMissing("kage missing".into())))],
    );
    let err = run_quality_gate(&req, Some(&mut astra), &mut exec_t2)
        .expect_err("tier 2 fatal must abort");
    assert!(matches!(err, QaError::AssetMissing(_)));
    assert_eq!(exec_t2.repair_requests.len(), 1);
    assert!(astra.requests.is_empty());
}

#[test]
fn all_recoverable_failures_return_unresolved_with_no_glyph() {
    let skel = lin_skeleton(true);
    let stats = StyleStats::default();
    let cfg = QualityGateConfig::default();
    let req = QualityGateRequest::new('林', 1, Some(&skel), &stats, &cfg);
    let mut exec = ScriptedMissingGlyphExecutor::new(
        Err(ExecutorFailure::Recoverable("init failed".into())),
        vec![
            Err(ExecutorFailure::Recoverable("retry 1".into())),
            Err(ExecutorFailure::Recoverable("retry 2".into())),
            Err(ExecutorFailure::Recoverable("round 1".into())),
            Err(ExecutorFailure::Recoverable("round 2".into())),
            Err(ExecutorFailure::Recoverable("round 3".into())),
        ],
    );

    let outcome = run_quality_gate(&req, None, &mut exec).expect("gate");
    assert_eq!(outcome.resolution, QualityGateResolution::Unresolved);
    assert!(outcome.final_glyph.is_none());
    assert_eq!(outcome.local_retries_used, 2);
    assert_eq!(outcome.repair_rounds_used, MAX_REPAIR_ROUNDS);
    assert!(outcome.escalated_to_hard);
    assert!(!outcome.astra_invoked);
}

#[test]
fn complexity_exceeded_escalates_directly_to_tier3_and_sample_glyph_is_rejected() {
    let good = rect_glyph(
        '林',
        &[(120.0, 80.0, 440.0, 680.0), (560.0, 80.0, 880.0, 680.0)],
        gen_prov(0),
    );
    let skel = lin_skeleton(true);
    let stats = StyleStats::default();
    let cfg = QualityGateConfig {
        max_routine_segments: 4,
        ..QualityGateConfig::default()
    };
    let req = QualityGateRequest::new('林', 5, Some(&skel), &stats, &cfg);
    let mut astra = SpyAstra {
        requests: Vec::new(),
        outcome: AstraReviewOutcome::OfflineBypass {
            reason: "offline".into(),
        },
    };
    let mut exec = ScriptedMissingGlyphExecutor::new(Ok(good.clone()), vec![Ok(good)]);

    let outcome = run_quality_gate(&req, Some(&mut astra), &mut exec).expect("gate");
    assert_eq!(outcome.resolution, QualityGateResolution::Repaired);
    assert_eq!(outcome.local_retries_used, 0);
    assert_eq!(outcome.repair_rounds_used, 1);
    assert!(outcome.escalated_to_hard);
    assert!(outcome.astra_invoked);
    assert_eq!(astra.requests.len(), 1);

    let sample = rect_glyph(
        '林',
        &[(120.0, 80.0, 440.0, 680.0)],
        GlyphProvenance::SampleGlyph {
            source_id: "rubbing".into(),
            rank: 1,
        },
    );
    let mut sample_exec = ScriptedMissingGlyphExecutor::new(Ok(sample), Vec::new());
    let err = run_quality_gate(&req, Some(&mut astra), &mut sample_exec)
        .expect_err("sample glyph must be rejected");
    assert!(matches!(err, QaError::SampleGlyphImmutable { codepoint: '林', .. }));
    assert_eq!(astra.requests.len(), 1);
}

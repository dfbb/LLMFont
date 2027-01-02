use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, FillRule, GlyphProvenance, Point, RawOutline,
    HAN_ADVANCE_WIDTH,
};
use llmfont_kage::{
    ExpandedStroke, GlyphStandard, KageStrokeKind, LayoutKind, PlacementBox, ResolvedVariant,
    StrokePrimitive, StructuralSkeleton, VariantRegion,
};
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};
use llmfont_qa::{
    audit_glyph, DefectKind, GlyphAuditDisposition, QualityGateConfig, StyleStats,
};
use std::collections::BTreeMap;

fn rect_contour(x0: f64, y0: f64, x1: f64, y1: f64) -> CubicContour {
    // Clockwise in Y-up space (outer contour).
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
}

fn clean_glyph(ch: char, rects: &[(f64, f64, f64, f64)]) -> CanonicalGlyph {
    let contours = rects.iter().map(|&(x0, y0, x1, y1)| rect_contour(x0, y0, x1, y1)).collect();
    let raw = RawOutline::new(Some(ch), contours, FillRule::NonZero, Some(HAN_ADVANCE_WIDTH));
    cleanup_outline(
        &raw,
        GlyphProvenance::Generated {
            model: "test-model".into(),
            refs: vec!["u6c38".into()],
            repair_round: 0,
        },
        MetricsPolicy::HanCentered1000,
        &CleanupConfig::default(),
    )
    .expect("cleanup fixture")
}

fn make_skeleton(
    ch: char,
    stroke_count: usize,
    boxes: Vec<(&str, PlacementBox)>,
    layout: LayoutKind,
    reliable: bool,
) -> StructuralSkeleton {
    let mut stroke_counts_by_kind = BTreeMap::new();
    stroke_counts_by_kind.insert(KageStrokeKind::Line, stroke_count);
    let strokes: Vec<ExpandedStroke> = (0..stroke_count)
        .map(|i| {
            let y = 50.0 + (i as f64) * (100.0 / (stroke_count.saturating_sub(1).max(1) as f64));
            ExpandedStroke {
                kind: KageStrokeKind::Line,
                primitive: StrokePrimitive {
                    a1: 1,
                    a2: 0,
                    a3: 0,
                    p1: [20.0, y],
                    p2: [180.0, y],
                    p3: [180.0, y],
                    p4: [180.0, y],
                },
            }
        })
        .collect();
    let expected_connected_components = llmfont_kage::estimate_connected_components(&strokes);
    let expected_bbox = boxes
        .iter()
        .map(|&(_, b)| b)
        .reduce(|a, b| {
            PlacementBox::new(a.x1.min(b.x1), a.y1.min(b.y1), a.x2.max(b.x2), a.y2.max(b.y2))
        })
        .unwrap_or_else(|| PlacementBox::new(20.0, 20.0, 180.0, 180.0));
    let w = expected_bbox.width().max(1.0);
    let h = expected_bbox.height().max(1.0);
    let root_component_ids = boxes.iter().map(|&(id, _)| id.to_string()).collect();
    let placement_boxes = boxes.into_iter().map(|(id, b)| (id.to_string(), b)).collect();
    let _ = GlyphStandard::Gb;
    StructuralSkeleton {
        codepoint: Some(ch),
        variant: ResolvedVariant {
            requested_name: format!("u{:04x}", ch as u32),
            selected_candidate: format!("u{:04x}-g", ch as u32),
            alias_chain: vec![format!("u{:04x}-g", ch as u32)],
            final_name: format!("u{:04x}-g", ch as u32),
            region: VariantRegion::Gb,
            used_japan_fallback: false,
        },
        stroke_count,
        stroke_counts_by_kind,
        strokes,
        component_tree: Vec::new(),
        root_component_ids,
        component_ids: Vec::new(),
        placement_boxes,
        layout,
        expected_bbox,
        aspect_ratio: w / h,
        total_stroke_length: stroke_count as f64 * 120.0,
        stroke_density: stroke_count as f64 * 120.0 / (w * h),
        expected_connected_components,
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

#[test]
fn clean_balanced_glyph_clears_as_routine_without_defects() {
    // Two balanced vertical blocks matching a left-right skeleton.
    let glyph = clean_glyph(
        '林',
        &[(120.0, 80.0, 440.0, 680.0), (560.0, 80.0, 880.0, 680.0)],
    );
    let skeleton = make_skeleton(
        '林',
        2,
        vec![
            ("u6728-l", PlacementBox::new(20.0, 20.0, 95.0, 180.0)),
            ("u6728-r", PlacementBox::new(105.0, 20.0, 180.0, 180.0)),
        ],
        LayoutKind::LeftRight,
        true,
    );
    let cfg = QualityGateConfig::default();
    let report = audit_glyph(&glyph, Some(&skeleton), &StyleStats::default(), &cfg, 0);

    assert_eq!(report.disposition, GlyphAuditDisposition::RoutineGlyph);
    assert!(report.passed_local_gate);
    assert!(report.is_valid_non_empty);
    assert!(!report.should_invoke_astra());
    assert!(report.defects.is_empty(), "unexpected defects: {:?}", report.defects);
    assert!(report.composite_score > 0.5 && report.composite_score <= 1.0);
}

#[test]
fn missing_component_region_and_retries_exhausted_escalates_to_hard_glyph() {
    // Only the left component is drawn in canonical space; right component placement box is empty.
    let raw = RawOutline::new(
        Some('林'),
        vec![rect_contour(120.0, 80.0, 440.0, 680.0)],
        FillRule::NonZero,
        Some(HAN_ADVANCE_WIDTH),
    );
    let glyph = cleanup_outline(
        &raw,
        GlyphProvenance::Generated {
            model: "test-model".into(),
            refs: vec!["u6c38".into()],
            repair_round: 0,
        },
        MetricsPolicy::PreserveMetrics {
            advance_width: HAN_ADVANCE_WIDTH,
        },
        &CleanupConfig::default(),
    )
    .expect("cleanup left-only fixture");
    let skeleton = make_skeleton(
        '林',
        2,
        vec![
            ("u6728-l", PlacementBox::new(20.0, 20.0, 95.0, 180.0)),
            ("u6728-r", PlacementBox::new(105.0, 20.0, 180.0, 180.0)),
        ],
        LayoutKind::LeftRight,
        true,
    );
    let cfg = QualityGateConfig::default();

    let retry_report = audit_glyph(&glyph, Some(&skeleton), &StyleStats::default(), &cfg, 0);
    assert_eq!(retry_report.disposition, GlyphAuditDisposition::LocalRetry);
    assert!(!retry_report.should_invoke_astra());
    assert!(retry_report
        .defects
        .iter()
        .any(|d| d.kind == DefectKind::MissingComponent));

    let hard_report = audit_glyph(
        &glyph,
        Some(&skeleton),
        &StyleStats::default(),
        &cfg,
        cfg.max_local_retries,
    );
    assert_eq!(hard_report.disposition, GlyphAuditDisposition::HardGlyph);
    assert!(hard_report.should_invoke_astra());
    assert!(!hard_report.passed_local_gate);
}

#[test]
fn extreme_complexity_escalates_immediately_even_at_zero_retries() {
    let glyph = clean_glyph(
        '齉',
        &[(120.0, 80.0, 440.0, 680.0), (560.0, 80.0, 880.0, 680.0)],
    );
    let skeleton = make_skeleton(
        '齉',
        40,
        vec![
            ("part-l", PlacementBox::new(20.0, 20.0, 95.0, 180.0)),
            ("part-r", PlacementBox::new(105.0, 20.0, 180.0, 180.0)),
        ],
        LayoutKind::LeftRight,
        true,
    );
    let cfg = QualityGateConfig {
        max_routine_strokes: 36,
        ..QualityGateConfig::default()
    };

    let report = audit_glyph(&glyph, Some(&skeleton), &StyleStats::default(), &cfg, 0);
    assert_eq!(report.disposition, GlyphAuditDisposition::HardGlyph);
    assert!(report.complexity_exceeded);
    assert!(report.should_invoke_astra());
}

#[test]
fn detects_detached_fragment_and_exploded_bbox_and_optical_imbalance() {
    // Tiny far-off dot fragment + oversized main bar extending beyond em-box.
    let glyph = clean_glyph(
        '一',
        &[
            (-400.0, 300.0, 1450.0, 460.0),
            (920.0, 820.0, 932.0, 832.0),
        ],
    );
    let cfg = QualityGateConfig::default();
    let report = audit_glyph(&glyph, None, &StyleStats::default(), &cfg, cfg.max_local_retries);
    let kinds: Vec<DefectKind> = report.defects.iter().map(|d| d.kind).collect();
    assert!(kinds.contains(&DefectKind::ExplodedBBox), "kinds={kinds:?}");
    assert!(kinds.contains(&DefectKind::DetachedFragment), "kinds={kinds:?}");
    assert_eq!(report.disposition, GlyphAuditDisposition::HardGlyph);
}

#[test]
fn detects_self_intersection_and_missing_extrema_via_raw_outline_audit() {
    use llmfont_qa::audit_outline;

    // Bowtie self-intersecting contour + diagonal curve lacking extrema.
    let bowtie = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(150.0, 100.0), Point::new(850.0, 700.0)),
        CubicSegment::from_line(Point::new(850.0, 700.0), Point::new(850.0, 100.0)),
        CubicSegment::from_line(Point::new(850.0, 100.0), Point::new(150.0, 700.0)),
        CubicSegment::from_line(Point::new(150.0, 700.0), Point::new(150.0, 100.0)),
    ]);
    let raw = RawOutline::new(Some('中'), vec![bowtie], FillRule::NonZero, Some(1000.0));
    let cfg = QualityGateConfig::default();
    let report = audit_outline(&raw, None, &StyleStats::default(), &cfg, cfg.max_local_retries);

    assert!(!report.is_valid_non_empty);
    assert!(report
        .defects
        .iter()
        .any(|d| d.kind == DefectKind::SelfIntersection));
    assert_eq!(report.disposition, GlyphAuditDisposition::HardGlyph);
}

#[test]
fn detects_reversed_inner_hole_and_classifies_concave_bay_topology_via_raw_outline_audit() {
    use llmfont_qa::{audit_outline, DefectSeverity};

    let rect_cw = |x0: f64, y0: f64, x1: f64, y1: f64| {
        CubicContour::new(vec![
            CubicSegment::from_line(Point::new(x0, y0), Point::new(x0, y1)),
            CubicSegment::from_line(Point::new(x0, y1), Point::new(x1, y1)),
            CubicSegment::from_line(Point::new(x1, y1), Point::new(x1, y0)),
            CubicSegment::from_line(Point::new(x1, y0), Point::new(x0, y0)),
        ])
    };

    // CW outer + CW reversed inner hole: previously misclassified as 2 outers and missed!
    let outer = rect_cw(100.0, 0.0, 900.0, 800.0);
    let reversed_hole = rect_cw(250.0, 150.0, 750.0, 650.0);
    let bad_raw = RawOutline::new(
        Some('回'),
        vec![outer.clone(), reversed_hole],
        FillRule::NonZero,
        Some(1000.0),
    );
    let cfg = QualityGateConfig::default();
    let bad_report = audit_outline(&bad_raw, None, &StyleStats::default(), &cfg, cfg.max_local_retries);

    assert!(!bad_report.is_valid_non_empty);
    assert!(!bad_report.passed_local_gate);
    assert_eq!(bad_report.metrics.outer_contour_count, 1);
    assert_eq!(bad_report.metrics.hole_contour_count, 1);
    assert!(
        bad_report.defects.iter().any(|d| {
            d.kind == DefectKind::InvalidGeometry
                && d.severity == DefectSeverity::Critical
                && d.message.contains("depth 1")
        }),
        "expected critical winding defect at depth 1, got {:?}",
        bad_report.defects
    );

    // Valid CW outer + CCW hole emits zero InvalidGeometry defects.
    let mut valid_hole = rect_cw(250.0, 150.0, 750.0, 650.0);
    valid_hole.reverse();
    let ok_raw = RawOutline::new(
        Some('回'),
        vec![outer, valid_hole],
        FillRule::NonZero,
        Some(1000.0),
    );
    let ok_report = audit_outline(&ok_raw, None, &StyleStats::default(), &cfg, cfg.max_local_retries);
    assert_eq!(ok_report.metrics.outer_contour_count, 1);
    assert_eq!(ok_report.metrics.hole_contour_count, 1);
    assert!(
        !ok_report.defects.iter().any(|d| d.kind == DefectKind::InvalidGeometry),
        "unexpected InvalidGeometry on valid ring: {:?}",
        ok_report.defects
    );

    // Concave C-shape with CW island inside its open bay and CCW hole inside its spine.
    let c_shape = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(100.0, 100.0), Point::new(100.0, 700.0)),
        CubicSegment::from_line(Point::new(100.0, 700.0), Point::new(800.0, 700.0)),
        CubicSegment::from_line(Point::new(800.0, 700.0), Point::new(800.0, 540.0)),
        CubicSegment::from_line(Point::new(800.0, 540.0), Point::new(300.0, 540.0)),
        CubicSegment::from_line(Point::new(300.0, 540.0), Point::new(300.0, 260.0)),
        CubicSegment::from_line(Point::new(300.0, 260.0), Point::new(800.0, 260.0)),
        CubicSegment::from_line(Point::new(800.0, 260.0), Point::new(800.0, 100.0)),
        CubicSegment::from_line(Point::new(800.0, 100.0), Point::new(100.0, 100.0)),
    ]);
    let bay_island = rect_cw(420.0, 330.0, 680.0, 470.0);
    let mut spine_hole = rect_cw(150.0, 300.0, 250.0, 500.0);
    spine_hole.reverse();
    let c_raw = RawOutline::new(
        Some('匸'),
        vec![c_shape, bay_island, spine_hole],
        FillRule::NonZero,
        Some(1000.0),
    );
    let c_report = audit_outline(&c_raw, None, &StyleStats::default(), &cfg, cfg.max_local_retries);
    assert_eq!(c_report.metrics.outer_contour_count, 2);
    assert_eq!(c_report.metrics.hole_contour_count, 1);
    assert!(
        !c_report.defects.iter().any(|d| d.kind == DefectKind::InvalidGeometry),
        "unexpected InvalidGeometry on concave C-shape: {:?}",
        c_report.defects
    );
}

#[test]
fn detects_optical_imbalance_and_sparse_ink_ratio() {
    // Tiny square shoved into the far bottom-left corner.
    let glyph = clean_glyph('口', &[(20.0, -90.0, 90.0, -20.0)]);
    let cfg = QualityGateConfig::default();
    let report = audit_glyph(&glyph, None, &StyleStats::default(), &cfg, cfg.max_local_retries);
    let kinds: Vec<DefectKind> = report.defects.iter().map(|d| d.kind).collect();
    assert!(kinds.contains(&DefectKind::InkRatioOutOfRange), "kinds={kinds:?}");
    assert!(kinds.contains(&DefectKind::OpticalImbalance), "kinds={kinds:?}");
    assert_eq!(report.disposition, GlyphAuditDisposition::HardGlyph);
}

#[test]
fn style_aware_cursive_tolerance_allows_connected_strokes_without_relaxing_real_defects() {
    let skeleton = make_skeleton(
        '林',
        8,
        vec![
            ("u6728-l", PlacementBox::new(20.0, 20.0, 95.0, 180.0)),
            ("u6728-r", PlacementBox::new(105.0, 20.0, 180.0, 180.0)),
        ],
        LayoutKind::LeftRight,
        true,
    );

    // Regular (kaishu-like) samples: 6 distinct contours for 8 skeleton strokes.
    let regular_sample = clean_glyph(
        '林',
        &[
            (120.0, 560.0, 420.0, 620.0),
            (120.0, 340.0, 420.0, 400.0),
            (120.0, 120.0, 420.0, 180.0),
            (580.0, 560.0, 880.0, 620.0),
            (580.0, 340.0, 880.0, 400.0),
            (580.0, 120.0, 880.0, 180.0),
        ],
    );
    let regular_stats = StyleStats::from_samples(&[(&regular_sample, Some(&skeleton))]);
    assert!(regular_stats.cursive_connectivity < 0.2);

    // Cursive (xingshu-like) samples: 2 flowing contours spanning both components of 8 strokes.
    let cursive_sample = clean_glyph(
        '林',
        &[(120.0, 100.0, 440.0, 660.0), (560.0, 100.0, 880.0, 660.0)],
    );
    let cursive_stats = StyleStats::from_samples(&[(&cursive_sample, Some(&skeleton))]);
    assert!(cursive_stats.cursive_connectivity >= 0.45);

    let cfg = QualityGateConfig::default();

    // Candidate with 2 connected contours covering both placement boxes.
    let regular_report = audit_glyph(&cursive_sample, Some(&skeleton), &regular_stats, &cfg, cfg.max_local_retries);
    assert!(regular_report
        .defects
        .iter()
        .any(|d| d.kind == DefectKind::MergedStrokes));
    assert_eq!(regular_report.disposition, GlyphAuditDisposition::HardGlyph);

    let cursive_report = audit_glyph(&cursive_sample, Some(&skeleton), &cursive_stats, &cfg, cfg.max_local_retries);
    assert_eq!(cursive_report.disposition, GlyphAuditDisposition::RoutineGlyph);
    assert!(!cursive_report
        .defects
        .iter()
        .any(|d| d.kind == DefectKind::MergedStrokes));

    // Even in cursive style, missing a component region MUST still fail and escalate.
    let raw_missing = RawOutline::new(
        Some('林'),
        vec![rect_contour(120.0, 100.0, 440.0, 660.0)],
        FillRule::NonZero,
        Some(HAN_ADVANCE_WIDTH),
    );
    let broken_cursive = cleanup_outline(
        &raw_missing,
        GlyphProvenance::Generated {
            model: "test-model".into(),
            refs: vec!["u6728".into()],
            repair_round: 0,
        },
        MetricsPolicy::PreserveMetrics {
            advance_width: HAN_ADVANCE_WIDTH,
        },
        &CleanupConfig::default(),
    )
    .expect("cleanup broken cursive");
    let broken_report = audit_glyph(&broken_cursive, Some(&skeleton), &cursive_stats, &cfg, cfg.max_local_retries);
    assert_eq!(broken_report.disposition, GlyphAuditDisposition::HardGlyph);
    assert!(broken_report
        .defects
        .iter()
        .any(|d| d.kind == DefectKind::MissingComponent));
}

#[test]
fn sample_glyph_audit_is_warning_only_and_never_downgrades_or_escalates() {
    use llmfont_qa::{audit_sample_glyph_warning_only, DefectSeverity, SampleAuditDisposition};

    // Confirmed ancient variant SampleGlyph covering only left region vs 8-stroke left-right skeleton.
    let raw = RawOutline::new(
        Some('林'),
        vec![rect_contour(120.0, 100.0, 440.0, 660.0)],
        FillRule::NonZero,
        Some(HAN_ADVANCE_WIDTH),
    );
    let sample = cleanup_outline(
        &raw,
        GlyphProvenance::SampleGlyph {
            source_id: "rubbing-001".into(),
            rank: 1,
        },
        MetricsPolicy::PreserveMetrics {
            advance_width: HAN_ADVANCE_WIDTH,
        },
        &CleanupConfig::default(),
    )
    .expect("cleanup sample fixture");
    let skeleton = make_skeleton(
        '林',
        8,
        vec![
            ("u6728-l", PlacementBox::new(20.0, 20.0, 95.0, 180.0)),
            ("u6728-r", PlacementBox::new(105.0, 20.0, 180.0, 180.0)),
        ],
        LayoutKind::LeftRight,
        true,
    );
    let report = audit_sample_glyph_warning_only(
        &sample,
        Some(&skeleton),
        &StyleStats::default(),
        &QualityGateConfig::default(),
    )
    .expect("sample audit succeeds");

    assert!(report.preserved);
    assert_eq!(report.disposition, SampleAuditDisposition::PreservedWithWarnings);
    assert!(!report.warnings.is_empty());
    assert!(report
        .warnings
        .iter()
        .all(|w| w.severity <= DefectSeverity::Warning));

    // Non-SampleGlyph provenance must be rejected from the sample-only audit path.
    let generated = clean_glyph('林', &[(120.0, 80.0, 440.0, 680.0)]);
    let err = audit_sample_glyph_warning_only(
        &generated,
        Some(&skeleton),
        &StyleStats::default(),
        &QualityGateConfig::default(),
    )
    .expect_err("generated glyph rejected from sample audit");
    assert!(matches!(err, llmfont_qa::QaError::InvalidInput(_)));
}

#[test]
fn missing_or_unavailable_structural_basis_blocks_routine_clearance_but_preserves_sample_warning_only() {
    use llmfont_qa::{audit_sample_glyph_warning_only, DefectSeverity, SampleAuditDisposition};

    let glyph = clean_glyph(
        '林',
        &[(120.0, 80.0, 440.0, 680.0), (560.0, 80.0, 880.0, 680.0)],
    );
    let cfg = QualityGateConfig::default();

    // 1) skeleton == None must never clear a generated glyph as RoutineGlyph.
    let none_retry = audit_glyph(&glyph, None, &StyleStats::default(), &cfg, 0);
    assert!(!none_retry.passed_local_gate);
    assert_eq!(none_retry.disposition, GlyphAuditDisposition::LocalRetry);
    assert!(none_retry
        .defects
        .iter()
        .any(|d| d.kind == DefectKind::MissingStructuralBasis && d.severity == DefectSeverity::Error));

    let none_hard = audit_glyph(
        &glyph,
        None,
        &StyleStats::default(),
        &cfg,
        cfg.max_local_retries,
    );
    assert!(!none_hard.passed_local_gate);
    assert_eq!(none_hard.disposition, GlyphAuditDisposition::HardGlyph);

    // 2) structural_basis_available == false must likewise block RoutineGlyph clearance.
    let mut unavail = make_skeleton(
        '林',
        2,
        vec![
            ("u6728-l", PlacementBox::new(20.0, 20.0, 95.0, 180.0)),
            ("u6728-r", PlacementBox::new(105.0, 20.0, 180.0, 180.0)),
        ],
        LayoutKind::LeftRight,
        false,
    );
    unavail.structural_basis_available = false;
    let unavail_report = audit_glyph(&glyph, Some(&unavail), &StyleStats::default(), &cfg, 0);
    assert!(!unavail_report.passed_local_gate);
    assert_eq!(unavail_report.disposition, GlyphAuditDisposition::LocalRetry);
    assert!(unavail_report
        .defects
        .iter()
        .any(|d| d.kind == DefectKind::MissingStructuralBasis && d.severity == DefectSeverity::Error));

    // 3) Confirmed SampleGlyph stays warning-only and preserves diagnostic.
    let sample_raw = RawOutline::new(
        Some('林'),
        vec![
            rect_contour(120.0, 80.0, 440.0, 680.0),
            rect_contour(560.0, 80.0, 880.0, 680.0),
        ],
        FillRule::NonZero,
        Some(HAN_ADVANCE_WIDTH),
    );
    let sample = cleanup_outline(
        &sample_raw,
        GlyphProvenance::SampleGlyph {
            source_id: "rubbing-002".into(),
            rank: 0,
        },
        MetricsPolicy::HanCentered1000,
        &CleanupConfig::default(),
    )
    .expect("sample cleanup");
    let s_rep = audit_sample_glyph_warning_only(&sample, Some(&unavail), &StyleStats::default(), &cfg)
        .expect("sample warning-only");
    assert!(s_rep.preserved);
    assert_eq!(s_rep.disposition, SampleAuditDisposition::PreservedWithWarnings);
    assert!(s_rep
        .warnings
        .iter()
        .any(|w| w.kind == DefectKind::MissingStructuralBasis && w.severity == DefectSeverity::Warning));
}

fn real_kage_index() -> llmfont_kage::GlyphWikiIndex {
    let entries: BTreeMap<String, String> = [
        ("u4e2d-j", "1:12:13:35:58:35:121$1:2:2:35:58:165:58$1:22:23:165:58:165:121$1:2:2:35:121:165:121$1:0:0:100:16:100:184"),
        ("u4e2d-g", "99:0:0:0:0:200:200:u4e2d-j"),
        ("u56d7-j", "1:12:13:30:28:30:172$1:2:2:30:28:170:28$1:22:23:170:28:170:172$1:2:2:30:172:170:172"),
        ("u738b-j", "1:0:0:24:32:176:32$1:0:0:33:101:167:101$1:32:32:100:32:100:171$1:0:0:14:171:186:171"),
        ("u7389-j", "99:0:0:0:0:200:200:u738b-j$2:7:8:124:115:146:129:160:152"),
        ("u56fd-j", "99:0:0:0:0:200:200:u56d7-j$99:0:0:35:30:165:170:u7389-j"),
        ("u56fd-g", "99:0:0:0:0:200:200:u56fd-j"),
        ("u5927-g", "1:0:0:17:73:183:73$7:0:7:100:16:100:49:100:153:14:185$2:7:0:110:73:118:147:177:177"),
        ("u5929-g", "1:0:0:27:32:173:32$1:0:0:17:88:183:88$7:32:7:100:32:100:71:100:153:14:185$2:7:0:106:88:119:150:177:177"),
        ("u5c71-g", "1:0:32:100:18:100:165$1:0:413:34:58:34:165$1:2:2:34:165:166:165$1:0:23:166:58:166:165"),
        ("u6c34-g", "1:0:4:100:15:100:182$1:0:2:18:70:73:70$2:22:7:73:70:64:137:13:168$2:0:7:172:56:154:74:120:97$2:7:0:103:37:112:130:181:163"),
        ("u6c38-g", "2:7:8:66:13:102:23:120:43$1:0:2:34:60:100:60$1:22:4:100:60:100:183$1:0:2:16:93:71:93$2:22:7:71:93:61:145:13:174$2:0:7:171:64:152:81:119:104$2:7:0:108:60:121:135:180:166"),
        ("u201a2-03", "2:0:7:102:16:68:71:11:97$2:7:0:98:19:133:66:179:85"),
        ("cdp-8de3-14-var-001", "1:0:0:57:84:143:84$1:0:0:33:117:167:117$1:32:32:100:84:100:178$2:7:8:47:132:66:146:70:167$2:0:7:147:132:138:149:120:178$1:0:0:19:178:181:178"),
        ("u91d1-g", "99:0:0:0:0:200:206:u201a2-03$99:0:0:0:0:200:200:cdp-8de3-14-var-001"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect();
    let diag = llmfont_kage::IndexDiagnostics {
        indexed_entries: entries.len(),
        ..Default::default()
    };
    llmfont_kage::GlyphWikiIndex::from_entries(entries, diag)
}

#[test]
fn intersecting_regular_script_han_glyphs_do_not_false_positive_merged_strokes_and_true_blobs_still_fail() {
    use llmfont_kage::{extract_skeleton, render_skeleton, ExpansionLimits, KageStyle};

    let idx = real_kage_index();
    let cfg = QualityGateConfig::default();
    let kaishu_stats = StyleStats {
        sample_count: 64,
        mean_ink_ratio: 0.24,
        std_ink_ratio: 0.06,
        mean_centroid_offset_x: 0.0,
        mean_centroid_offset_y: 0.0,
        cursive_connectivity: 0.0,
    };

    for ch in ['中', '国', '大', '天', '山', '水', '永', '金'] {
        let skel = extract_skeleton(&idx, ch, GlyphStandard::Gb, ExpansionLimits::default())
            .unwrap_or_else(|e| panic!("skeleton for {ch}: {e}"));
        let raw = render_skeleton(&skel, Some(ch), KageStyle::Gothic)
            .unwrap_or_else(|e| panic!("render {ch}: {e}"));
        let glyph = cleanup_outline(
            &raw,
            GlyphProvenance::Generated {
                model: "test-model".into(),
                refs: vec!["u6c38".into()],
                repair_round: 0,
            },
            MetricsPolicy::PreserveMetrics {
                advance_width: HAN_ADVANCE_WIDTH,
            },
            &CleanupConfig::default(),
        )
        .unwrap_or_else(|e| panic!("cleanup {ch}: {e}"));

        let report = audit_glyph(&glyph, Some(&skel), &kaishu_stats, &cfg, cfg.max_local_retries);
        assert!(
            !report.defects.iter().any(|d| d.kind == DefectKind::MergedStrokes),
            "false positive MergedStrokes on regular-script `{ch}` (outer={}, strokes={}, expected_cc={}, ink={:.3}): {:?}",
            report.metrics.outer_contour_count,
            skel.stroke_count,
            skel.expected_connected_components,
            report.metrics.ink_ratio,
            report.defects
        );
        assert!(
            !report.defects.iter().any(|d| d.kind == DefectKind::BrokenStrokes),
            "false positive BrokenStrokes on regular-script `{ch}`: {:?}",
            report.defects
        );
    }

    // Truly merged solid ink blob covering 国 (expected_connected_components >= 2, 1 outer contour, high ink).
    let guo_skel = extract_skeleton(&idx, '国', GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    assert!(guo_skel.expected_connected_components >= 2);
    let blob = clean_glyph('国', &[(100.0, 20.0, 900.0, 740.0)]);
    let blob_report = audit_glyph(&blob, Some(&guo_skel), &kaishu_stats, &cfg, cfg.max_local_retries);
    assert!(
        blob_report.defects.iter().any(|d| d.kind == DefectKind::MergedStrokes),
        "merged ink blob must trigger MergedStrokes, got {:?}",
        blob_report.defects
    );

    // Broken/shattered outline (16 separate tiny bars for 5-stroke 中) must still trigger BrokenStrokes.
    let zhong_skel = extract_skeleton(&idx, '中', GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    let shards: Vec<(f64, f64, f64, f64)> = (0..16)
        .map(|i| {
            let col = (i % 4) as f64;
            let row = (i / 4) as f64;
            let x0 = 200.0 + col * 160.0;
            let y0 = 100.0 + row * 150.0;
            (x0, y0, x0 + 80.0, y0 + 60.0)
        })
        .collect();
    let broken = clean_glyph('中', &shards);
    let broken_report = audit_glyph(&broken, Some(&zhong_skel), &kaishu_stats, &cfg, cfg.max_local_retries);
    assert!(
        broken_report.defects.iter().any(|d| d.kind == DefectKind::BrokenStrokes),
        "shattered glyph must trigger BrokenStrokes, got {:?}",
        broken_report.defects
    );
}

#[test]
fn stroke_centerline_coverage_catches_tao_missing_inline_tiger_component() {
    use llmfont_kage::{extract_skeleton, render_skeleton, ExpansionLimits, KageStyle};

    let entries: BTreeMap<String, String> = [
        ("u53e3-j", "1:12:13:42:46:42:154$1:2:2:42:46:158:46$1:22:23:158:46:158:154$1:2:2:42:154:158:154"),
        ("u53f7-g", "99:0:0:21:10:180:82:u53e3-j$1:0:0:16:93:187:93$1:32:413:76:93:65:124$1:2:2:65:124:149:124$2:22:4:149:124:146:163:118:182"),
        ("u98df-g04", "2:0:7:106:63:73:107:15:132$2:7:0:101:71:132:100:176:116$2:7:8:91:85:103:95:106:104$1:12:413:62:112:62:178$1:2:2:62:112:136:112$1:22:23:136:112:136:145$1:2:2:62:145:136:145$1:0:2:62:128:136:128$2:32:7:62:178:74:175:102:169$2:0:7:160:145:150:153:128:165$2:7:8:80:154:137:164:163:179"),
        // Full real u9955-g (饕): 号 + 10 inline 虎 strokes + 食
        ("u9955-g", "99:0:0:5:10:102:102:u53f7-g:0:0:0$1:2:0:138:24:176:24$1:0:32:138:12:138:34$1:2:2:106:34:178:34$7:12:7:106:34:106:53:106:73:86:88$2:22:7:178:34:176:39:171:47$1:0:0:106:52:165:47$3:0:5:133:37:133:61:169:61$2:12:7:130:71:126:88:109:97$3:22:5:150:71:150:94:182:94$99:0:0:-2:30:202:199:u98df-g04:0:0:0$1:2:2:130:71:150:71"),
        // Buggy Stage-3 assembly keeping only 99: components (号 + 食), silently dropping 虎!
        ("u9955-dropped", "99:0:0:5:10:102:102:u53f7-g:0:0:0$99:0:0:-2:30:202:199:u98df-g04:0:0:0"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect();
    let diag = llmfont_kage::IndexDiagnostics {
        indexed_entries: entries.len(),
        ..Default::default()
    };
    let idx = llmfont_kage::GlyphWikiIndex::from_entries(entries, diag);

    let full_skel = extract_skeleton(&idx, '饕', GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    let dropped_skel = llmfont_kage::extract_skeleton_by_name(&idx, "u9955-dropped", GlyphStandard::Gb, ExpansionLimits::default()).unwrap();

    let render_clean = |sk: &StructuralSkeleton, prov: GlyphProvenance| {
        let raw = render_skeleton(sk, Some('饕'), KageStyle::Gothic).unwrap();
        cleanup_outline(
            &raw,
            prov,
            MetricsPolicy::PreserveMetrics {
                advance_width: HAN_ADVANCE_WIDTH,
            },
            &CleanupConfig::default(),
        )
        .unwrap()
    };

    let complete = render_clean(
        &full_skel,
        GlyphProvenance::Generated {
            model: "test-model".into(),
            refs: vec!["u9955-g".into()],
            repair_round: 0,
        },
    );
    let incomplete = render_clean(
        &dropped_skel,
        GlyphProvenance::ComponentAssembled {
            parts: vec!["u53f7-g".into(), "u98df-g04".into()],
        },
    );

    let cfg = QualityGateConfig::default();
    let stats = StyleStats::default();

    let ok_report = audit_glyph(&complete, Some(&full_skel), &stats, &cfg, cfg.max_local_retries);
    assert!(
        !ok_report.defects.iter().any(|d| d.kind == DefectKind::MissingComponent),
        "complete 饕 must not report MissingComponent: {:?}",
        ok_report.defects
    );

    let bad_report = audit_glyph(&incomplete, Some(&full_skel), &stats, &cfg, cfg.max_local_retries);
    assert!(
        bad_report.defects.iter().any(|d| d.kind == DefectKind::MissingComponent),
        "饕 missing inline 虎 component must trigger MissingComponent even when placement_boxes have ink: {:?}",
        bad_report.defects
    );
    assert!(!bad_report.passed_local_gate);
    assert_eq!(bad_report.disposition, GlyphAuditDisposition::HardGlyph);
}

#[test]
fn aligned_stroke_centerline_coverage_accepts_padded_shifted_calligraphy_and_catches_missing_bar() {
    use llmfont_kage::{extract_skeleton, render_skeleton, ExpansionLimits, KageStyle};

    let entries: BTreeMap<String, String> = [
        ("u4e09-j", "1:0:0:25:39:175:39$1:0:0:42:99:158:99$1:0:0:14:163:186:163"),
        ("u4e09-g", "99:0:0:0:0:200:200:u4e09-j"),
        // Missing middle horizontal bar of 三!
        ("u4e09-nomid", "1:0:0:25:39:175:39$1:0:0:14:163:186:163"),
        ("u4e0a-j", "1:0:32:96:16:96:170$1:2:0:96:86:172:86$1:0:0:16:170:184:170"),
        ("u4e0a-g", "99:0:0:0:0:200:200:u4e0a-j"),
        ("u4e0b-j", "1:0:0:16:33:184:33$1:32:0:96:33:96:184$2:7:8:96:74:137:90:159:115"),
        ("u4e0b-g", "99:0:0:0:0:200:200:u4e0b-j"),
        ("u65e5-j", "1:12:13:46:32:46:168$1:2:2:46:32:154:32$1:22:23:154:32:154:168$1:2:2:46:98:154:98$1:2:2:46:168:154:168"),
        ("u65e5-g", "99:0:0:0:0:200:200:u65e5-j"),
        ("u6728-g", "1:0:0:18:62:182:62$1:0:0:100:15:100:186$2:32:7:85:62:70:132:14:164$2:7:0:110:62:132:128:179:155"),
        ("u706b-g", "2:7:8:55:51:57:98:30:115$2:0:7:167:53:160:65:131:105$2:0:7:100:18:100:156:15:185$2:7:0:104:33:104:146:176:177"),
        ("u571f-j", "1:0:0:35:85:165:85$1:32:32:100:20:100:168$1:0:0:15:168:185:168"),
        ("u571f-g", "99:0:0:0:0:200:200:u571f-j"),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_string(), v.to_string()))
    .collect();
    let diag = llmfont_kage::IndexDiagnostics {
        indexed_entries: entries.len(),
        ..Default::default()
    };
    let idx = llmfont_kage::GlyphWikiIndex::from_entries(entries, diag);

    let transform_calligraphic = |raw: &RawOutline, sx: f64, sy: f64, dx: f64, dy: f64| {
        let cx = 500.0;
        let cy = 380.0;
        let xf = |p: Point| Point::new(cx + (p.x - cx) * sx + dx, cy + (p.y - cy) * sy + dy);
        let contours = raw
            .contours
            .iter()
            .map(|c| {
                let segs = c
                    .segments
                    .iter()
                    .map(|s| CubicSegment::new(xf(s.p0), xf(s.p1), xf(s.p2), xf(s.p3)))
                    .collect();
                CubicContour::new(segs)
            })
            .collect();
        let shifted = RawOutline::new(raw.codepoint, contours, raw.fill_rule, raw.advance_width);
        cleanup_outline(
            &shifted,
            GlyphProvenance::Generated {
                model: "fvf-xl".into(),
                refs: vec!["u6c38".into()],
                repair_round: 0,
            },
            MetricsPolicy::PreserveMetrics {
                advance_width: HAN_ADVANCE_WIDTH,
            },
            &CleanupConfig::default(),
        )
        .unwrap()
    };

    let cfg = QualityGateConfig::default();
    let stats = StyleStats::default();

    // Simulate calligraphic padding_ratio=0.10, compact vertical compression, and slight shift
    // matching real 楷-多宝塔 三 and FlowVecFont 三/上/下/日/木/火/土.
    for ch in ['三', '上', '下', '日', '木', '火', '土'] {
        let skel = extract_skeleton(&idx, ch, GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
        let raw = render_skeleton(&skel, Some(ch), KageStyle::Gothic).unwrap();
        let glyph = transform_calligraphic(&raw, 0.78, 0.62, 35.0, -30.0);
        let rep = audit_glyph(&glyph, Some(&skel), &stats, &cfg, cfg.max_local_retries);
        assert!(
            !rep.defects.iter().any(|d| d.kind == DefectKind::MissingComponent),
            "false positive MissingComponent on padded/shifted calligraphic `{ch}`: {:?}",
            rep.defects
        );
    }

    // Real defect: 三 missing its middle bar must still trigger MissingComponent.
    let san_skel = extract_skeleton(&idx, '三', GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    let nomid_skel = llmfont_kage::extract_skeleton_by_name(&idx, "u4e09-nomid", GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    let nomid_raw = render_skeleton(&nomid_skel, Some('三'), KageStyle::Gothic).unwrap();
    let nomid = transform_calligraphic(&nomid_raw, 0.80, 0.80, 0.0, 0.0);
    let nomid_rep = audit_glyph(&nomid, Some(&san_skel), &stats, &cfg, cfg.max_local_retries);
    assert!(
        nomid_rep.defects.iter().any(|d| d.kind == DefectKind::MissingComponent),
        "三 missing middle bar must trigger MissingComponent: {:?}",
        nomid_rep.defects
    );
}

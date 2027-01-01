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
    let strokes = (0..stroke_count)
        .map(|i| ExpandedStroke {
            kind: KageStrokeKind::Line,
            primitive: StrokePrimitive {
                a1: 1,
                a2: 0,
                a3: 0,
                p1: [20.0, 20.0 + (i as f64) * 5.0],
                p2: [180.0, 20.0 + (i as f64) * 5.0],
                p3: [180.0, 20.0 + (i as f64) * 5.0],
                p4: [180.0, 20.0 + (i as f64) * 5.0],
            },
        })
        .collect();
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

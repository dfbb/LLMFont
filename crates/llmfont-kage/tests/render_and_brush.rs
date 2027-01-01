use std::collections::BTreeMap;

use llmfont_core::{
    rasterize_outline, CanonicalGlyph, CubicContour, CubicSegment, FillRule, GlyphMetrics,
    GlyphProvenance, Point, RasterOptions, Winding, CANONICAL_ASCENDER, CANONICAL_DESCENDER,
    CONTOUR_CLOSURE_TOL, HAN_ADVANCE_WIDTH,
};
use llmfont_kage::{
    extract_skeleton_by_name, render_brush_fallback, render_kage, render_skeleton, BrushProfile,
    ExpansionLimits, GlyphStandard, GlyphWikiIndex, IndexDiagnostics, KageError, KageStyle,
};

fn index_from(rows: &[(&str, &str)]) -> GlyphWikiIndex {
    let entries: BTreeMap<String, String> = rows
        .iter()
        .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
        .collect();
    let diag = IndexDiagnostics {
        indexed_entries: entries.len(),
        ..Default::default()
    };
    GlyphWikiIndex::from_entries(entries, diag)
}

#[test]
fn kage_renderer_outputs_canonical_1000_upm_y_up_contours_for_all_primitives_and_stretch() {
    // Includes 0 (transform no-op), 1 (line + hook), 2 (curve + na/pie), 3 (bend + hook),
    // 4 (otsu + hook), 6 (cubic bezier + hook), 7 (vertical slash), 12 (curve+line), and nested 99 with stretch (sx > 100).
    let idx = index_from(&[
        (
            "all_prims",
            "0:0:0:0$\
             1:0:0:20:30:180:30$\
             1:0:4:100:20:100:170$\
             2:7:8:40:20:60:40:70:60$\
             2:7:0:100:70:120:130:180:170$\
             3:0:5:30:90:30:160:110:160$\
             4:0:5:120:80:120:150:185:150$\
             6:0:4:50:40:70:80:60:130:40:170$\
             7:0:7:150:30:150:110:145:145:120:175$\
             12:0:0:20:120:40:140:60:150:90:150$\
             99:110:10:120:10:195:85:sub:20:20",
        ),
        ("sub", "99:0:0:10:10:190:190:leaf"),
        ("leaf", "1:0:0:20:40:180:40$1:0:0:100:20:100:180"),
    ]);

    let mincho = render_kage(
        &idx,
        "all_prims",
        Some('永'),
        GlyphStandard::Gb,
        KageStyle::Mincho,
        ExpansionLimits::default(),
    )
    .expect("render mincho");

    let gothic = render_kage(
        &idx,
        "all_prims",
        Some('永'),
        GlyphStandard::Gb,
        KageStyle::Gothic,
        ExpansionLimits::default(),
    )
    .expect("render gothic");

    for outline in [&mincho, &gothic] {
        assert_eq!(outline.codepoint, Some('永'));
        assert_eq!(outline.fill_rule, FillRule::NonZero);
        assert_eq!(outline.metrics, GlyphMetrics::canonical());
        assert_eq!(outline.advance_width, Some(HAN_ADVANCE_WIDTH));
        assert!(outline.is_finite());
        assert!(outline.has_contours());
        for c in &outline.contours {
            assert!(c.is_closed(CONTOUR_CLOSURE_TOL), "contour must be closed");
            assert_eq!(c.winding(), Some(Winding::Clockwise), "stroke contour must be CW in Y-up");
        }
        let bb = outline.bbox().expect("bbox");
        assert!(bb.min_x >= -150.0 && bb.max_x <= 1150.0);
        assert!(bb.min_y >= CANONICAL_DESCENDER - 150.0 && bb.max_y <= CANONICAL_ASCENDER + 150.0);
    }

    let opts = RasterOptions::new(64, 64);
    let r_mincho = rasterize_outline(&mincho, &opts).expect("raster mincho");
    let r_gothic = rasterize_outline(&gothic, &opts).expect("raster gothic");
    assert!(r_mincho.ink_count(128) > 200);
    assert!(r_gothic.ink_count(128) > 200);
    // Mincho (thin horizontal + serifs) and Gothic (uniform bold) must be visibly distinct.
    let iou = r_mincho.iou(&r_gothic, 128).expect("iou");
    assert!(
        iou < 0.90,
        "expected Mincho vs Gothic IoU < 0.90, got {iou}"
    );

    // Check Y-down -> Y-up orientation: a single top bar at KAGE y=20..20 must appear near Y=780 (top of bitmap, row < 20).
    let top_idx = index_from(&[("top_bar", "1:0:0:20:20:180:20")]);
    let top_sk = extract_skeleton_by_name(&top_idx, "top_bar", GlyphStandard::Gb, ExpansionLimits::default())
        .expect("top sk");
    let top_outline = render_skeleton(&top_sk, Some('一'), KageStyle::Gothic).expect("render top");
    let top_bb = top_outline.bbox().expect("top bbox");
    let mid_y = (top_bb.min_y + top_bb.max_y) * 0.5;
    assert!(
        (mid_y - 780.0).abs() < 15.0,
        "KAGE y=20 should map to Y-up 880 - 20*5 = 780, got {mid_y}"
    );
}

fn cross_sample(codepoint: char, thickness: f64) -> CanonicalGlyph {
    let half = thickness * 0.5;
    let cx = 500.0;
    let cy = 400.0;
    let lx = 120.0;
    let rx = 880.0;
    let by = 60.0;
    let ty = 740.0;
    let pts = [
        Point::new(lx, cy - half),
        Point::new(lx, cy + half),
        Point::new(cx - half, cy + half),
        Point::new(cx - half, ty),
        Point::new(cx + half, ty),
        Point::new(cx + half, cy + half),
        Point::new(rx, cy + half),
        Point::new(rx, cy - half),
        Point::new(cx + half, cy - half),
        Point::new(cx + half, by),
        Point::new(cx - half, by),
        Point::new(cx - half, cy - half),
    ];
    let mut segs = Vec::with_capacity(pts.len());
    for i in 0..pts.len() {
        segs.push(CubicSegment::from_line(pts[i], pts[(i + 1) % pts.len()]));
    }
    let mut c = CubicContour::new(segs);
    if c.winding() == Some(Winding::CounterClockwise) {
        c.reverse();
    }
    CanonicalGlyph::try_new(
        codepoint,
        vec![c],
        HAN_ADVANCE_WIDTH,
        GlyphProvenance::SampleGlyph {
            source_id: "test".into(),
            rank: 0,
        },
    )
    .expect("valid sample glyph")
}

#[test]
fn brush_profile_fits_sample_weight_and_fallback_avoids_raw_mincho() {
    assert!(matches!(
        BrushProfile::fit_from_samples(&[]),
        Err(KageError::InvalidBrushProfile(_))
    ));

    let thin_samples = [cross_sample('十', 32.0)];
    let bold_samples = [cross_sample('十', 96.0)];

    let thin_profile = BrushProfile::fit_from_samples(&thin_samples).expect("thin profile");
    let bold_profile = BrushProfile::fit_from_samples(&bold_samples).expect("bold profile");

    assert!(
        bold_profile.vertical_half_width > thin_profile.vertical_half_width * 1.8,
        "bold v_hw {} should exceed thin v_hw {}",
        bold_profile.vertical_half_width,
        thin_profile.vertical_half_width
    );
    assert!(
        bold_profile.horizontal_half_width > thin_profile.horizontal_half_width * 1.8,
        "bold h_hw {} should exceed thin h_hw {}",
        bold_profile.horizontal_half_width,
        thin_profile.horizontal_half_width
    );

    let idx = index_from(&[("hbar", "1:0:0:20:100:180:100")]);
    let sk = extract_skeleton_by_name(&idx, "hbar", GlyphStandard::Gb, ExpansionLimits::default())
        .expect("hbar skeleton");

    let mincho = render_skeleton(&sk, Some('一'), KageStyle::Mincho).expect("mincho");
    let brush_thin =
        render_brush_fallback(&sk, &thin_profile, Some('一')).expect("brush thin");
    let brush_bold =
        render_brush_fallback(&sk, &bold_profile, Some('一')).expect("brush bold");

    // Mincho emits a separate uroko serif polygon; BrushFallback emits one organic brush contour.
    assert!(mincho.contours.len() >= 2);
    assert_eq!(brush_bold.contours.len(), 1);
    assert!(brush_bold.contours[0].is_closed(CONTOUR_CLOSURE_TOL));
    assert_eq!(brush_bold.contours[0].winding(), Some(Winding::Clockwise));

    let opts = RasterOptions::new(64, 64);
    let r_mincho = rasterize_outline(&mincho, &opts).expect("r mincho");
    let r_thin = rasterize_outline(&brush_thin, &opts).expect("r thin");
    let r_bold = rasterize_outline(&brush_bold, &opts).expect("r bold");

    assert!(
        r_bold.ink_count(128) > r_thin.ink_count(128),
        "bold brush fallback must have more ink than thin ({} vs {})",
        r_bold.ink_count(128),
        r_thin.ink_count(128)
    );
    let iou = r_bold.iou(&r_mincho, 128).expect("iou");
    assert!(
        iou < 0.85,
        "BrushFallback must not copy raw Mincho (IoU={iou})"
    );
}

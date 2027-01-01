use std::path::PathBuf;

use llmfont_core::{
    parse_generative_svg, parse_svg, parse_svg_with_mode, FillRule, KangxiSvgIndex, SvgParseMode,
    Winding,
};

fn assert_close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected}, got {actual} (diff={})",
        (actual - expected).abs()
    );
}

#[test]
fn svg_maps_viewbox_em_box_with_pinned_880_ascender_and_no_baseline_shift() {
    let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="10 20 200 400">
        <path fill="black" d="M10 20 L210 20 L210 420 L10 372 Z"/>
    </svg>"#;
    let outline = parse_svg(svg, Some('口')).expect("parse valid svg");
    assert_eq!(outline.codepoint, Some('口'));
    assert_eq!(outline.fill_rule, FillRule::NonZero);
    assert_eq!(outline.contours.len(), 1);
    let segs = &outline.contours[0].segments;
    assert_eq!(segs.len(), 4);

    // (min_x=10, min_y=20) -> (0, 880)
    assert_close(segs[0].p0.x, 0.0, 1e-9);
    assert_close(segs[0].p0.y, 880.0, 1e-9);
    // (210, 20) -> (1000, 880)
    assert_close(segs[0].p3.x, 1000.0, 1e-9);
    assert_close(segs[0].p3.y, 880.0, 1e-9);
    // (210, 420) -> (1000, -120)
    assert_close(segs[1].p3.x, 1000.0, 1e-9);
    assert_close(segs[1].p3.y, -120.0, 1e-9);
    // (10, 372) -> (0, 0) (exact baseline: 880 - (372 - 20) * 1000 / 400 = 0)
    assert_close(segs[2].p3.x, 0.0, 1e-9);
    assert_close(segs[2].p3.y, 0.0, 1e-9);
}

#[test]
fn svg_handles_compound_paths_fill_rule_commands_and_affine_transforms() {
    let svg = r#"<?xml version="1.0" encoding="UTF-8"?>
    <!-- compound path with nested group transform -->
    <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1000 1000" fill-rule="evenodd">
      <g transform="translate(100 50) scale(2)">
        <path fill="black" d="M0 0h100v100H0z m20 20 l60 0 l0 60 l-60 0 Z"/>
      </g>
      <path transform="matrix(1 0 0 1 0 0)" d="M500 100 C550 100 600 150 600 200 S700 300 750 250 Q800 200 750 150 T650 100 Z"/>
    </svg>"#;
    let outline = parse_svg(svg, None).expect("parse compound svg");
    assert_eq!(outline.fill_rule, FillRule::EvenOdd);
    assert_eq!(outline.contours.len(), 3);

    // Outer transformed rect: (0,0)->(100,50) in SVG -> (100, 830) in UPM; (100,100)->(300,250) -> (300, 630).
    let b0 = outline.contours[0].bbox().unwrap();
    assert_close(b0.min_x, 100.0, 1e-9);
    assert_close(b0.max_x, 300.0, 1e-9);
    assert_close(b0.min_y, 630.0, 1e-9);
    assert_close(b0.max_y, 830.0, 1e-9);

    // Inner transformed rect: (20,20)->(140,90) in SVG -> (140, 790); (80,80)->(260,210) -> (260, 670).
    let b1 = outline.contours[1].bbox().unwrap();
    assert_close(b1.min_x, 140.0, 1e-9);
    assert_close(b1.max_x, 260.0, 1e-9);
    assert_close(b1.min_y, 670.0, 1e-9);
    assert_close(b1.max_y, 790.0, 1e-9);

    // Compact number syntax (no space before minus sign or leading dot).
    let compact = r#"<svg viewBox="0 0 100 100"><path d="M10.5 10.5l20-5.5.5 20Z"/></svg>"#;
    let c_out = parse_svg(compact, None).expect("parse compact numbers");
    assert_eq!(c_out.contours.len(), 1);
    assert_eq!(c_out.contours[0].segments.len(), 3);
}

#[test]
fn svg_rejects_unsupported_external_truncated_and_unclosable_inputs() {
    let invalid_cases = [
        // Unsupported element
        r#"<svg viewBox="0 0 100 100"><rect x="0" y="0" width="10" height="10"/></svg>"#,
        r#"<svg viewBox="0 0 100 100"><text>hi</text></svg>"#,
        r#"<svg viewBox="0 0 100 100"><image href="x.png"/></svg>"#,
        r##"<svg viewBox="0 0 100 100"><use xlink:href="#a"/></svg>"##,
        // External references / DTD / entity
        r#"<!DOCTYPE svg SYSTEM "http://example.com/svg.dtd"><svg viewBox="0 0 100 100"/>"#,
        r##"<svg viewBox="0 0 100 100"><path fill="url(#grad)" d="M0 0 L10 0 L10 10 Z"/></svg>"##,
        // Unsupported attributes / fill=none / stroke
        r#"<svg viewBox="0 0 100 100"><path fill="none" stroke="black" d="M0 0 L10 0 L10 10 Z"/></svg>"#,
        r#"<svg viewBox="0 0 100 100"><path style="fill:black" d="M0 0 L10 0 L10 10 Z"/></svg>"#,
        // Arc command
        r#"<svg viewBox="0 0 100 100"><path d="M0 0 A10 10 0 0 1 20 0 Z"/></svg>"#,
        // Mixed fill-rule
        r#"<svg viewBox="0 0 100 100"><path fill-rule="nonzero" d="M0 0 L10 0 L10 10 Z"/><path fill-rule="evenodd" d="M20 20 L30 20 L30 30 Z"/></svg>"#,
        // Overlapping independent paths (cannot preserve per-path fill semantics in one RawOutline)
        r#"<svg viewBox="0 0 100 100" fill-rule="evenodd"><path d="M10 10 L60 10 L60 60 L10 60 Z"/><path d="M30 30 L80 30 L80 80 L30 80 Z"/></svg>"#,
        r#"<svg viewBox="0 0 100 100" fill-rule="nonzero"><path d="M10 10 L60 10 L60 60 L10 60 Z"/><path d="M20 20 L20 50 L50 50 L50 20 Z"/></svg>"#,
        // Truncated XML
        r#"<svg viewBox="0 0 100 100"><path d="M0 0 L10 0 L10 10 Z""#,
        // Unclosed / unclosable path
        r#"<svg viewBox="0 0 100 100"><path d="M0 0 L10 0 L10 10"/></svg>"#,
        // Empty subpath
        r#"<svg viewBox="0 0 100 100"><path d="M10 10 Z"/></svg>"#,
        // Missing / invalid viewBox
        r#"<svg><path d="M0 0 L10 0 L10 10 Z"/></svg>"#,
        r#"<svg viewBox="0 0 0 100"><path d="M0 0 L10 0 L10 10 Z"/></svg>"#,
    ];

    for (i, case) in invalid_cases.iter().enumerate() {
        assert!(
            parse_svg(case, None).is_err(),
            "case #{i} should be rejected: {case}"
        );
    }
}

#[test]
fn kangxi_svg_index_resolves_alias_and_loads_real_dataset_svgs() {
    let dataset_root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../tests/kangxi-1716");
    if !dataset_root.join("font-config.json").exists() {
        return;
    }

    let index = KangxiSvgIndex::from_dataset_root(&dataset_root).expect("load font-config.json");
    assert_eq!(index.resolve_codepoint('\u{7384}'), '\u{248E5}');
    assert!(index.svg_path('\u{7384}').ends_with("u248E5.svg"));

    // Load aliased 玄 (7384 -> u248E5.svg).
    let xuan = index.load_svg('\u{7384}').expect("load aliased svg");
    assert_eq!(xuan.codepoint, Some('\u{7384}'));
    assert!(!xuan.contours.is_empty());
    assert!(xuan.is_finite());

    // Load 一 (u04E00.svg): single closed contour.
    let yi = index.load_svg('\u{4E00}').expect("load u04E00.svg");
    assert_eq!(yi.contours.len(), 1);
    let yi_bb = yi.bbox().unwrap();
    assert!(yi_bb.min_x > 50.0 && yi_bb.max_x < 950.0);
    assert!(yi_bb.min_y > 200.0 && yi_bb.max_y < 550.0);

    // Load ⺝ (u02E9D.svg): outer contour + 2 holes; raw y~925 maps near -45 (NOT +75).
    let r2e9d = index.load_svg('\u{2E9D}').expect("load u02E9D.svg");
    assert_eq!(r2e9d.contours.len(), 3);
    let bb = r2e9d.bbox().unwrap();
    assert!(
        bb.min_y < 0.0 && bb.min_y > -120.0,
        "expected descender-relative min_y without +120 shift, got {}",
        bb.min_y
    );
    assert!(bb.max_y < 880.0 && bb.max_y > 700.0);
}

#[test]
fn generative_svg_infers_viewbox_allows_overlaps_and_converts_primitives() {
    let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="200px" height="100px" preserveAspectRatio="xMidYMid meet" xml:space="preserve" class="glyph" data-src="sv">
        <g style="fill:#000000;stroke:none" fill-opacity="1" opacity="1">
            <path fill-rule="nonzero" d="M20 10 L180 10 L180 30 L20 30 Z"/>
            <path fill-rule="evenodd" stroke="#000" stroke-width="0" d="M90 0 L110 0 L110 90 L90 90 Z"/>
            <rect x="10" y="10" width="40" height="20" rx="5" ry="5" fill="#010101"/>
            <circle cx="150" cy="50" r="10"/>
            <ellipse cx="50" cy="70" rx="12" ry="6"/>
            <polygon points="100,20 120,40 80,40"/>
            <polyline points="140,70 160,70 150,90"/>
            <path fill="none" stroke="none" d="M0 0 L5 0 L5 5 Z"/>
            <rect x="0" y="0" width="0" height="10"/>
            <circle cx="10" cy="10" r="0"/>
            <polygon points="10,10 20,20"/>
        </g>
    </svg>"##;

    let outline = parse_generative_svg(svg, Some('十')).expect("parse generative svg");
    assert_eq!(outline.codepoint, Some('十'));
    assert_eq!(outline.fill_rule, FillRule::NonZero);
    // 2 paths + rect + circle + ellipse + polygon + polyline = 7 contours; skipped 4 no-ops.
    assert_eq!(outline.contours.len(), 7);
    assert!(outline.is_finite());

    // First path spans x=[20, 180] in width=200 -> [100, 900], y=[10, 30] in height=100 -> [580, 780].
    let p0 = outline.contours[0].bbox().unwrap();
    assert_close(p0.min_x, 100.0, 1e-6);
    assert_close(p0.max_x, 900.0, 1e-6);
    assert_close(p0.min_y, 580.0, 1e-6);
    assert_close(p0.max_y, 780.0, 1e-6);

    // Circle cx=150, cy=50, r=10 in (200x100) -> x=[700, 800], y=[280, 480].
    let circle = outline.contours[3].bbox().unwrap();
    assert_close(circle.min_x, 700.0, 1e-3);
    assert_close(circle.max_x, 800.0, 1e-3);
    assert_close(circle.min_y, 280.0, 1e-3);
    assert_close(circle.max_y, 480.0, 1e-3);

    // Strict mode still rejects the same generative SVG.
    assert!(parse_svg(svg, Some('十')).is_err());
    assert!(parse_svg_with_mode(svg, Some('十'), SvgParseMode::StrictAsset).is_err());
    assert!(parse_svg_with_mode(svg, Some('十'), SvgParseMode::Generative).is_ok());

    // Security invariants remain strict in generative mode.
    let invalid = [
        r#"<!DOCTYPE svg SYSTEM "http://example.com/a.dtd"><svg width="100" height="100"/>"#,
        r#"<svg width="100" height="100"><image href="x.png"/></svg>"#,
        r##"<svg width="100" height="100"><use xlink:href="#a"/></svg>"##,
        r##"<svg width="100" height="100"><path fill="url(#g)" d="M0 0 L10 0 L10 10 Z"/></svg>"##,
        r#"<svg width="100" height="100"><path style="fill:url(#g)" d="M0 0 L10 0 L10 10 Z"/></svg>"#,
        r#"<svg width="100" height="100"><script>alert(1)</script></svg>"#,
        r#"<svg xmlns:xlink="https://evil.example/ns" width="100" height="100"><path d="M0 0 L10 0 L10 10 Z"/></svg>"#,
        r#"<svg width="100" height="100"><path d="M0 0 L10 0 L10 10"/></svg>"#,
        r#"<svg width="0" height="100"><path d="M0 0 L10 0 L10 10 Z"/></svg>"#,
        r#"<svg><path d="M0 0 L10 0 L10 10 Z"/></svg>"#,
        r#"<svg width="100" height="100"><polygon points="0,0 10,0 10"/></svg>"#,
        r#"<svg width="100" height="100"><path fill="none" stroke="black" d="M0 0 L10 0 L10 10 Z"/></svg>"#,
        r#"<svg width="100" height="100"><path style="fill:none;stroke:black" d="M0 0 L10 0 L10 10 Z"/></svg>"#,
    ];
    for (i, case) in invalid.iter().enumerate() {
        assert!(
            parse_generative_svg(case, None).is_err(),
            "generative security/invalid case #{i} should be rejected: {case}"
        );
    }
}

#[test]
fn generative_svg_normalizes_per_path_winding_and_evenodd_holes_to_nonzero() {
    // Path 1 (horizontal bar) wound CW in Y-up; Path 2 (vertical bar) wound CCW in Y-up;
    // Path 3 (evenodd square with same-direction inner hole) should emit CW outer + CCW hole.
    let svg = r#"<svg width="200" height="200">
        <path fill="black" d="M 10 40 L 110 40 L 110 60 L 10 60 Z"/>
        <path fill="black" d="M 50 10 L 50 90 L 70 90 L 70 10 Z"/>
        <path fill="black" fill-rule="evenodd" d="M 120 120 L 180 120 L 180 180 L 120 180 Z M 135 135 L 165 135 L 165 165 L 135 165 Z"/>
    </svg>"#;

    let outline = parse_generative_svg(svg, Some('十')).expect("parse opposite-winding paths");
    assert_eq!(outline.fill_rule, FillRule::NonZero);
    assert_eq!(outline.contours.len(), 4);
    assert_eq!(outline.contours[0].winding(), Some(Winding::Clockwise));
    assert_eq!(outline.contours[1].winding(), Some(Winding::Clockwise));
    assert_eq!(outline.contours[2].winding(), Some(Winding::Clockwise));
    assert_eq!(outline.contours[3].winding(), Some(Winding::CounterClockwise));
}

use font_types::{Fixed, GlyphId, LongDateTime};
use kurbo::{BezPath, Point as KPoint};
use llmfont_core::{FillRule, ReadOnlyFont};
use write_fonts::tables::cmap::Cmap;
use write_fonts::tables::glyf::{Glyph, GlyfLocaBuilder, SimpleGlyph};
use write_fonts::tables::head::Head;
use write_fonts::tables::hhea::Hhea;
use write_fonts::tables::hmtx::{Hmtx, LongMetric};
use write_fonts::tables::maxp::Maxp;
use write_fonts::FontBuilder;

fn assert_close(actual: f64, expected: f64, tol: f64) {
    assert!(
        (actual - expected).abs() <= tol,
        "expected {expected}, got {actual} (diff={})",
        (actual - expected).abs()
    );
}

fn build_test_ttf_2048_upm() -> Vec<u8> {
    let mut glyf_loca = GlyfLocaBuilder::new();
    // gid 0: .notdef (empty)
    glyf_loca.add_glyph(&Glyph::Empty).unwrap();
    // gid 1: ' ' (empty space)
    glyf_loca.add_glyph(&Glyph::Empty).unwrap();

    // gid 2: 'A' (simple CW square in 2048 UPM: [204, 0]..[1024, 1024])
    let mut a_path = BezPath::new();
    a_path.move_to(KPoint::new(204.0, 0.0));
    a_path.line_to(KPoint::new(204.0, 1024.0));
    a_path.line_to(KPoint::new(1024.0, 1024.0));
    a_path.line_to(KPoint::new(1024.0, 0.0));
    a_path.close_path();
    let a_glyph = SimpleGlyph::from_bezpath(&a_path).unwrap();
    glyf_loca.add_glyph(&Glyph::Simple(a_glyph)).unwrap();

    // gid 3: 'B' (closed quadratic curve contour)
    let mut b_path = BezPath::new();
    b_path.move_to(KPoint::new(0.0, 0.0));
    b_path.quad_to(KPoint::new(512.0, 1024.0), KPoint::new(1024.0, 0.0));
    b_path.close_path();
    let b_glyph = SimpleGlyph::from_bezpath(&b_path).unwrap();
    glyf_loca.add_glyph(&Glyph::Simple(b_glyph)).unwrap();

    // gid 4: Plane-2 GB 18030-2022 Han character U+20087
    let mut p2_path = BezPath::new();
    p2_path.move_to(KPoint::new(200.0, -100.0));
    p2_path.line_to(KPoint::new(200.0, 1500.0));
    p2_path.line_to(KPoint::new(1800.0, 1500.0));
    p2_path.line_to(KPoint::new(1800.0, -100.0));
    p2_path.close_path();
    let p2_glyph = SimpleGlyph::from_bezpath(&p2_path).unwrap();
    glyf_loca.add_glyph(&Glyph::Simple(p2_glyph)).unwrap();

    let (glyf, loca, loca_format) = glyf_loca.build();
    let num_glyphs = 5u16;

    let head = Head {
        font_revision: Fixed::from_f64(1.0),
        checksum_adjustment: 0,
        magic_number: 0x5F0F_3CF5,
        flags: Default::default(),
        units_per_em: 2048,
        created: LongDateTime::new(0),
        modified: LongDateTime::new(0),
        x_min: 0,
        y_min: -100,
        x_max: 1800,
        y_max: 1500,
        mac_style: Default::default(),
        lowest_rec_ppem: 8,
        font_direction_hint: 2,
        index_to_loc_format: loca_format as i16,
    };

    let hhea = Hhea {
        ascender: 1802.into(),
        descender: (-246).into(),
        line_gap: 0.into(),
        advance_width_max: 2048.into(),
        min_left_side_bearing: 0.into(),
        min_right_side_bearing: 0.into(),
        x_max_extent: 1800.into(),
        caret_slope_rise: 1,
        caret_slope_run: 0,
        caret_offset: 0,
        number_of_h_metrics: num_glyphs,
    };

    let hmtx = Hmtx::new(
        vec![
            LongMetric::new(1024, 0),
            LongMetric::new(512, 0),
            LongMetric::new(1280, 204),
            LongMetric::new(1200, 0),
            LongMetric::new(2048, 200),
        ],
        vec![],
    );

    let maxp = Maxp::new(num_glyphs);
    let cmap = Cmap::from_mappings(vec![
        (' ', GlyphId::new(1)),
        ('A', GlyphId::new(2)),
        ('B', GlyphId::new(3)),
        ('\u{20087}', GlyphId::new(4)),
    ])
    .unwrap();

    let mut builder = FontBuilder::new();
    builder.add_table(&head).unwrap();
    builder.add_table(&hhea).unwrap();
    builder.add_table(&hmtx).unwrap();
    builder.add_table(&maxp).unwrap();
    builder.add_table(&cmap).unwrap();
    builder.add_table(&loca).unwrap();
    builder.add_table(&glyf).unwrap();
    builder.build()
}

#[test]
fn read_only_font_normalizes_2048_upm_glyf_space_quad_and_plane2() {
    let bytes = build_test_ttf_2048_upm();
    let font = ReadOnlyFont::from_bytes(bytes).expect("parse minimal TTF");

    let info = font.info().expect("font info");
    assert_eq!(info.upem, 2048);
    assert_eq!(info.glyph_count, 5);
    assert_eq!(info.ascender, 1802);
    assert_eq!(info.descender, -246);

    assert!(font.has_char(' '));
    assert!(font.has_char('A'));
    assert!(font.has_char('B'));
    assert!(font.has_char('\u{20087}'));
    assert!(!font.has_char('永'));
    assert_eq!(
        font.cmap_codepoints().expect("cmap"),
        vec![' ', 'A', 'B', '\u{20087}']
    );
    assert_eq!(font.read_outline('永').unwrap(), None);

    // Space: empty contours, scaled advance_width = 512 * 1000 / 2048 = 250.
    let space = font.read_outline(' ').unwrap().expect("space outline");
    assert!(space.contours.is_empty());
    assert_close(space.advance_width.unwrap(), 250.0, 1e-6);

    // 'A': [204, 0]..[1024, 1024] scaled by 1000/2048, advance 1280 * 1000 / 2048 = 625.
    let a = font.read_outline('A').unwrap().expect("A outline");
    assert_eq!(a.codepoint, Some('A'));
    assert_eq!(a.fill_rule, FillRule::NonZero);
    assert_eq!(a.contours.len(), 1);
    assert!(a.contours[0].is_closed(1e-6));
    let bb = a.bbox().unwrap();
    assert_close(bb.min_x, 204.0 * 1000.0 / 2048.0, 1e-6);
    assert_close(bb.min_y, 0.0, 1e-6);
    assert_close(bb.max_x, 500.0, 1e-6);
    assert_close(bb.max_y, 500.0, 1e-6);
    assert_close(a.advance_width.unwrap(), 625.0, 1e-6);

    // 'B': quadratic elevated to exact cubic with apex at y = 0.5 * 1024 * 1000/2048 = 250.
    let b = font.read_outline('B').unwrap().expect("B outline");
    assert_eq!(b.contours.len(), 1);
    let apex = b.contours[0].segments[0].eval(0.5);
    assert_close(apex.x, 250.0, 1e-6);
    assert_close(apex.y, 250.0, 1e-6);

    // Plane-2 U+20087: mapped via cmap Format 12 and normalized to 1000 UPM.
    let p2 = font
        .read_outline('\u{20087}')
        .unwrap()
        .expect("Plane-2 outline");
    assert_eq!(p2.contours.len(), 1);
    assert_close(p2.advance_width.unwrap(), 1000.0, 1e-6);
    let p2_bb = p2.bbox().unwrap();
    assert_close(p2_bb.min_y, -100.0 * 1000.0 / 2048.0, 1e-6);
    assert_close(p2_bb.max_y, 1500.0 * 1000.0 / 2048.0, 1e-6);
}

#[test]
fn read_only_font_rejects_corrupt_or_truncated_bytes() {
    assert!(ReadOnlyFont::from_bytes(vec![]).is_err());
    assert!(ReadOnlyFont::from_bytes(b"not a font".to_vec()).is_err());
    let mut ttf = build_test_ttf_2048_upm();
    ttf.truncate(24);
    assert!(ReadOnlyFont::from_bytes(ttf).is_err());
}

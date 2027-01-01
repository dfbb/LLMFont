use image::ImageReader;
use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, FillRule, GlyphProvenance, Point, RawOutline,
    HAN_ADVANCE_WIDTH,
};
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};
use llmfont_qa::{render_contact_sheet, ContactSheetEntry, ContactSheetOptions, QaError};
use std::io::Cursor;

fn sample_rect_glyph(ch: char, x0: f64, y0: f64, x1: f64, y1: f64, prov: GlyphProvenance) -> CanonicalGlyph {
    let p0 = Point::new(x0, y0);
    let p1 = Point::new(x0, y1);
    let p2 = Point::new(x1, y1);
    let p3 = Point::new(x1, y0);
    let contour = CubicContour::new(vec![
        CubicSegment::from_line(p0, p1),
        CubicSegment::from_line(p1, p2),
        CubicSegment::from_line(p2, p3),
        CubicSegment::from_line(p3, p0),
    ]);
    let raw = RawOutline::new(Some(ch), vec![contour], FillRule::NonZero, Some(HAN_ADVANCE_WIDTH));
    cleanup_outline(&raw, prov, MetricsPolicy::HanCentered1000, &CleanupConfig::default())
        .expect("cleanup fixture")
}

fn gen_glyph(ch: char) -> CanonicalGlyph {
    sample_rect_glyph(
        ch,
        200.0,
        180.0,
        800.0,
        580.0,
        GlyphProvenance::Generated {
            model: "fvf-xl".into(),
            refs: vec!["u6c38".into()],
            repair_round: 0,
        },
    )
}

fn ref_glyph(ch: char, source_id: &str) -> CanonicalGlyph {
    sample_rect_glyph(
        ch,
        240.0,
        220.0,
        760.0,
        540.0,
        GlyphProvenance::SampleGlyph {
            source_id: source_id.into(),
            rank: 1,
        },
    )
}

#[test]
fn contact_sheet_renders_deterministic_png_with_candidate_content_and_style_cells() {
    let entries = vec![
        ContactSheetEntry {
            codepoint: '永',
            candidate: gen_glyph('永'),
            content_refs: vec![ref_glyph('永', "kage-0"), ref_glyph('水', "kage-1")],
            style_refs: vec![ref_glyph('氷', "style-0"), ref_glyph('求', "style-1")],
            label: Some("HARD".into()),
        },
        ContactSheetEntry {
            codepoint: '林',
            candidate: gen_glyph('林'),
            content_refs: vec![ref_glyph('林', "kage-0")],
            style_refs: vec![ref_glyph('木', "style-0")],
            label: None,
        },
    ];
    let opts = ContactSheetOptions {
        cell_size: 64,
        padding: 8,
        label_width: 96,
        header_height: 24,
        ..ContactSheetOptions::default()
    };

    let sheet_a = render_contact_sheet(&entries, &opts).expect("render first sheet");
    let sheet_b = render_contact_sheet(&entries, &opts).expect("render second sheet");

    assert_eq!(sheet_a.png_bytes, sheet_b.png_bytes, "PNG output must be byte-deterministic");
    assert_eq!(sheet_a.rows, 2);
    assert_eq!(sheet_a.content_cols, 2);
    assert_eq!(sheet_a.style_cols, 2);

    // Expected width: pad + label_width + pad + (1 cand + 2 content + 2 style) * (cell_size + pad)
    let expected_w = 8 + 96 + 8 + 5 * (64 + 8);
    let expected_h = 8 + 24 + 8 + 2 * (64 + 8);
    assert_eq!(sheet_a.width, expected_w);
    assert_eq!(sheet_a.height, expected_h);

    let img = ImageReader::new(Cursor::new(&sheet_a.png_bytes))
        .with_guessed_format()
        .expect("guess PNG format")
        .decode()
        .expect("decode PNG")
        .to_rgb8();
    assert_eq!(img.width(), expected_w);
    assert_eq!(img.height(), expected_h);

    // Verify ink (dark pixel) appears in label strip, candidate cell, content ref cell, and style ref cell of row 0.
    let row0_y = 8 + 24 + 8;
    let has_dark = |x0: u32, y0: u32, w: u32, h: u32| -> bool {
        (y0..y0 + h).any(|y| {
            (x0..x0 + w).any(|x| {
                let p = img.get_pixel(x, y);
                p[0] < 80 && p[1] < 80 && p[2] < 80
            })
        })
    };
    let cand_x = 8 + 96 + 8;
    let content0_x = cand_x + (64 + 8);
    let style0_x = cand_x + 3 * (64 + 8);

    assert!(has_dark(8, row0_y, 96, 64), "codepoint label strip missing ink");
    assert!(has_dark(cand_x + 2, row0_y + 2, 60, 60), "candidate cell missing ink");
    assert!(has_dark(content0_x + 2, row0_y + 2, 60, 60), "content ref cell missing ink");
    assert!(has_dark(style0_x + 2, row0_y + 2, 60, 60), "style ref cell missing ink");
}

#[test]
fn contact_sheet_rejects_empty_or_oversized_or_invalid_options() {
    let opts = ContactSheetOptions::default();
    let err = render_contact_sheet(&[], &opts).expect_err("empty entries must fail");
    assert!(matches!(err, QaError::InvalidInput(_)));

    let entry = ContactSheetEntry {
        codepoint: '一',
        candidate: gen_glyph('一'),
        content_refs: Vec::new(),
        style_refs: Vec::new(),
        label: None,
    };
    let bad_opts = ContactSheetOptions {
        cell_size: 0,
        ..ContactSheetOptions::default()
    };
    assert!(matches!(
        render_contact_sheet(std::slice::from_ref(&entry), &bad_opts),
        Err(QaError::InvalidInput(_))
    ));

    let capped = ContactSheetOptions {
        max_entries: 1,
        ..ContactSheetOptions::default()
    };
    assert!(matches!(
        render_contact_sheet(&[entry.clone(), entry], &capped),
        Err(QaError::InvalidInput(_))
    ));
}

#[test]
fn contact_sheet_deduplicates_label_matching_codepoint_tag() {
    let opts = ContactSheetOptions {
        cell_size: 64,
        padding: 8,
        label_width: 96,
        header_height: 24,
        ..ContactSheetOptions::default()
    };
    let base_entry = |label: Option<&str>| {
        vec![ContactSheetEntry {
            codepoint: '永',
            candidate: gen_glyph('永'),
            content_refs: Vec::new(),
            style_refs: Vec::new(),
            label: label.map(str::to_string),
        }]
    };

    let without_label = render_contact_sheet(&base_entry(None), &opts).expect("no label");
    let duplicate_label =
        render_contact_sheet(&base_entry(Some("U+6C38")), &opts).expect("duplicate label");
    let distinct_label =
        render_contact_sheet(&base_entry(Some("HARD")), &opts).expect("distinct label");

    assert_eq!(
        duplicate_label.png_bytes, without_label.png_bytes,
        "label equal to U+XXXX must not draw a duplicate second line"
    );
    assert_ne!(
        distinct_label.png_bytes, without_label.png_bytes,
        "distinct label must still be rendered below U+XXXX"
    );
}

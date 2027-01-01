use std::path::Path;

use llmfont_core::{
    parse_svg, CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, Point, TargetCharset,
    CANONICAL_UPEM, LEGACY_PUA_MAPPINGS,
};
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};
use llmfont_ttf::{
    compile_and_write_ttf, compile_ttf, verify_ttf_file, CompileOptions, PostTableFormat,
    ReadbackExpectations,
};
use read_fonts::tables::cmap::CmapSubtable;
use read_fonts::{FontRef, TableProvider};

fn load_kangxi_sample(filename: &str, ch: char) -> CanonicalGlyph {
    let svg_path =
        Path::new("/Users/dfbb/Sites/apps/LLMFont/tests/kangxi-1716/sources/svg").join(filename);
    let svg = std::fs::read_to_string(&svg_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", svg_path.display()));
    let raw = parse_svg(&svg, Some(ch)).expect("parse Kangxi SVG");
    cleanup_outline(
        &raw,
        GlyphProvenance::SampleGlyph {
            source_id: filename.into(),
            rank: 0,
        },
        MetricsPolicy::HanCentered1000,
        &CleanupConfig {
            // Sub-1 sq UPM trace slivers cannot survive integer i16 glyf quantization;
            // filter them explicitly at cleanup rather than silently dropping contours in cu2qu.
            min_contour_area: 1.0,
            ..CleanupConfig::default()
        },
    )
    .expect("cleanup Kangxi SVG")
}

#[test]
fn compiles_and_verifies_real_kangxi_complex_glyphs_with_holes_and_iou() {
    let samples = [
        ("u04E00.svg", '一'),
        ("u02E9D.svg", '\u{2E9D}'),
        ("u06C38.svg", '永'),
        ("u24709.svg", '\u{24709}'),
        ("u28768.svg", '\u{28768}'),
    ];
    let mut glyphs: Vec<CanonicalGlyph> = samples
        .iter()
        .map(|(file, ch)| load_kangxi_sample(file, *ch))
        .collect();
    glyphs.push(CanonicalGlyph::try_new(' ', vec![], 260.0, GlyphProvenance::NotoFallback).unwrap());

    let cs = TargetCharset::standard().unwrap();
    let out_path =
        std::env::temp_dir().join(format!("llmfont-kangxi-s5-{}.ttf", std::process::id()));
    let _ = std::fs::remove_file(&out_path);
    let opts = CompileOptions {
        cu2qu_max_error: 1.0,
        sample_iou_threshold: 0.97,
        ..CompileOptions::default()
    };

    let compiled = compile_and_write_ttf(&out_path, &glyphs, &cs, &opts)
        .expect("compile & verify real Kangxi glyphs");
    assert_eq!(compiled.report.verified_samples, 5);
    assert!(
        compiled.report.min_sample_iou.unwrap() >= 0.97,
        "Kangxi IoU too low: {:?}",
        compiled.report.min_sample_iou
    );
    assert!(compiled.report.checksum_valid);
    let _ = std::fs::remove_file(&out_path);
}

#[test]
fn compiles_full_21003_han_plus_963_fallback_with_long_loca_and_valid_cmap() {
    let cs = TargetCharset::standard().unwrap();
    let total_expected = cs.han_chars().len() + cs.fallback_chars().len();
    assert_eq!(total_expected, 21_966);

    // Build simple CW rectangle contours (distinct per codepoint size/position) so glyf > 131,070 B
    // and exercises real 21,967-glyph loca long-offset scaling (indexToLocFormat == 1).
    let make_rect = |ch: char, is_space: bool, prov: GlyphProvenance| -> CanonicalGlyph {
        if is_space {
            let adv = if ch == '\u{3000}' { 1000.0 } else { 260.0 };
            return CanonicalGlyph::try_new(ch, vec![], adv, prov).unwrap();
        }
        let d = ((ch as u32) % 200) as f64;
        let x0 = 100.0 + d * 0.5;
        let y0 = 20.0 + d * 0.25;
        let x1 = 800.0 - d * 0.5;
        let y1 = 760.0 - d * 0.25;
        let rect = CubicContour::new(vec![
            CubicSegment::from_line(Point::new(x0, y0), Point::new(x0, y1)),
            CubicSegment::from_line(Point::new(x0, y1), Point::new(x1, y1)),
            CubicSegment::from_line(Point::new(x1, y1), Point::new(x1, y0)),
            CubicSegment::from_line(Point::new(x1, y0), Point::new(x0, y0)),
        ]);
        CanonicalGlyph::try_new(ch, vec![rect], CANONICAL_UPEM, prov).unwrap()
    };

    let mut glyphs = Vec::with_capacity(total_expected);
    for &ch in cs.han_chars() {
        glyphs.push(make_rect(ch, false, GlyphProvenance::BrushFallback));
    }
    for &ch in cs.fallback_chars() {
        glyphs.push(make_rect(ch, cs.is_space(ch), GlyphProvenance::NotoFallback));
    }

    let opts = CompileOptions {
        post_format: PostTableFormat::Version3,
        include_legacy_pua_aliases: true,
        verify_readback: false, // Run targeted full-scale read-back right below without 21k O(N^2) checks.
        ..CompileOptions::default()
    };

    let compiled = compile_ttf(&glyphs, &cs, &opts).expect("compile full 21,966-glyph TTF");
    assert_eq!(compiled.num_glyphs, 21_967);
    assert_eq!(
        compiled.loca_format, 1,
        "21,967-glyph font must auto-select long 32-bit loca offsets (format 1)"
    );
    assert_eq!(
        compiled.cmap_count,
        total_expected + LEGACY_PUA_MAPPINGS.len()
    );

    let out_path =
        std::env::temp_dir().join(format!("llmfont-full-21k-s5-{}.ttf", std::process::id()));
    let _ = std::fs::remove_file(&out_path);
    std::fs::write(&out_path, &compiled.bytes).unwrap();

    // Verify full binary table headers, checksums, loca monotonicity, Format 4 16-bit length,
    // Format 12 parity, zero .notdef dropouts, and all 14 legacy PUA aliases!
    let exp = ReadbackExpectations {
        expected_codepoints: glyphs.iter().map(|g| g.codepoint()).collect(),
        legacy_pua_aliases: LEGACY_PUA_MAPPINGS
            .iter()
            .map(|m| (m.legacy_pua, m.gb18030_2022))
            .collect(),
        space_codepoints: vec![' ', '\u{3000}'],
        non_space_codepoints: Vec::new(),
        original_glyphs: Vec::new(),
        check_winding_and_intersections: false,
        ..ReadbackExpectations::default()
    };
    let report = verify_ttf_file(&out_path, &exp).expect("verify full 21,967-glyph TTF");
    assert_eq!(report.loca_format, 1);
    assert_eq!(report.num_glyphs, 21_967);
    assert!(report.checksum_valid);
    assert_eq!(report.cmap_format12_count, total_expected + 14);
    assert_eq!(report.cmap_format4_count, total_expected - 6 + 14);

    // Double-check Format 4 byte length fits well under 65,535 bytes.
    let font = FontRef::new(&compiled.bytes).unwrap();
    let cmap = font.cmap().unwrap();
    let f4_len = cmap
        .encoding_records()
        .iter()
        .filter_map(|r| match r.subtable(cmap.offset_data()).ok()? {
            CmapSubtable::Format4(f4) => Some(f4.length()),
            _ => None,
        })
        .next()
        .expect("Format 4 present");
    assert!(
        f4_len < u16::MAX,
        "Format 4 subtable length must fit in u16: {f4_len}"
    );
    let _ = std::fs::remove_file(&out_path);
}

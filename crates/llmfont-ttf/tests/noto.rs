use std::collections::BTreeMap;

use font_types::{Fixed, GlyphId, LongDateTime};
use kurbo::{BezPath, Point as KPoint};
use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, Point, ReadOnlyFont,
    TargetCharset, CANONICAL_UPEM,
};
use llmfont_pathops::CleanupConfig;
use llmfont_ttf::{
    NotoBundle, NotoFontSlot, StylePairing, TargetStyleMetrics, TtfError,
};
use write_fonts::tables::cmap::Cmap;
use write_fonts::tables::glyf::{Glyph, GlyfLocaBuilder, SimpleGlyph};
use write_fonts::tables::head::Head;
use write_fonts::tables::hhea::Hhea;
use write_fonts::tables::hmtx::{Hmtx, LongMetric};
use write_fonts::tables::maxp::Maxp;
use write_fonts::FontBuilder;

fn build_synthetic_noto_ttf(codepoints: &[char], upem: u16, stroke_width_ratio: f64) -> ReadOnlyFont {
    let mut glyf_loca = GlyfLocaBuilder::new();
    let mut hmtx_metrics = Vec::with_capacity(codepoints.len() + 1);
    let mut mappings = Vec::with_capacity(codepoints.len());

    // gid 0: .notdef
    glyf_loca.add_glyph(&Glyph::Empty).unwrap();
    hmtx_metrics.push(LongMetric::new(upem / 2, 0));

    let u = f64::from(upem);
    let w = (u * stroke_width_ratio).max(1.0);
    for (idx, &ch) in codepoints.iter().enumerate() {
        let gid = u16::try_from(idx + 1).expect("gid fits u16");
        let is_space = ch == ' ' || ch == '\u{3000}';
        if is_space {
            glyf_loca.add_glyph(&Glyph::Empty).unwrap();
            let adv = if ch == ' ' { upem / 4 } else { upem };
            hmtx_metrics.push(LongMetric::new(adv, 0));
        } else {
            // Simple CW rectangle within the em-box.
            let x0 = u * 0.1;
            let x1 = (x0 + w).min(u * 0.9);
            let y0 = 0.0;
            let y1 = u * 0.7;
            let mut path = BezPath::new();
            path.move_to(KPoint::new(x0, y0));
            path.line_to(KPoint::new(x0, y1));
            path.line_to(KPoint::new(x1, y1));
            path.line_to(KPoint::new(x1, y0));
            path.close_path();
            let sg = SimpleGlyph::from_bezpath(&path).unwrap();
            glyf_loca.add_glyph(&Glyph::Simple(sg)).unwrap();
            let adv = if ch.is_ascii() { upem / 2 } else { upem };
            hmtx_metrics.push(LongMetric::new(adv, x0.round() as i16));
        }
        mappings.push((ch, GlyphId::new(u32::from(gid))));
    }

    let (glyf, loca, loca_format) = glyf_loca.build();
    let num_glyphs = u16::try_from(codepoints.len() + 1).unwrap();
    let head = Head {
        font_revision: Fixed::from_f64(1.0),
        checksum_adjustment: 0,
        magic_number: 0x5F0F_3CF5,
        flags: Default::default(),
        units_per_em: upem,
        created: LongDateTime::new(0),
        modified: LongDateTime::new(0),
        x_min: 0,
        y_min: -(upem as i16 / 8),
        x_max: upem as i16,
        y_max: (upem as f64 * 0.88) as i16,
        mac_style: Default::default(),
        lowest_rec_ppem: 8,
        font_direction_hint: 2,
        index_to_loc_format: loca_format as i16,
    };
    let hhea = Hhea {
        ascender: ((upem as f64 * 0.88) as i16).into(),
        descender: (-(upem as f64 * 0.12) as i16).into(),
        line_gap: 0.into(),
        advance_width_max: upem.into(),
        min_left_side_bearing: 0.into(),
        min_right_side_bearing: 0.into(),
        x_max_extent: (upem as i16).into(),
        caret_slope_rise: 1,
        caret_slope_run: 0,
        caret_offset: 0,
        number_of_h_metrics: num_glyphs,
    };
    let hmtx = Hmtx::new(hmtx_metrics, vec![]);
    let maxp = Maxp::new(num_glyphs);
    let cmap = Cmap::from_mappings(mappings).unwrap();

    let mut builder = FontBuilder::new();
    builder.add_table(&head).unwrap();
    builder.add_table(&hhea).unwrap();
    builder.add_table(&hmtx).unwrap();
    builder.add_table(&maxp).unwrap();
    builder.add_table(&cmap).unwrap();
    builder.add_table(&loca).unwrap();
    builder.add_table(&glyf).unwrap();
    ReadOnlyFont::from_bytes(builder.build()).expect("valid synthetic Noto font")
}

fn split_fallback_fonts(
    charset: &TargetCharset,
    pairing: StylePairing,
    include_han_trap: bool,
) -> NotoBundle {
    let mut cjk = Vec::new();
    let mut latin = Vec::new();
    let mut symbols = Vec::new();

    for &ch in charset.fallback_chars() {
        let cp = ch as u32;
        if cp <= 0x04FF || ch == ' ' {
            latin.push(ch);
        } else if (0x2460..=0x25FF).contains(&cp) || ch == '\u{20AC}' {
            symbols.push(ch);
        } else {
            cjk.push(ch);
        }
    }
    if include_han_trap {
        cjk.push('永');
    }

    let mut fonts = BTreeMap::new();
    fonts.insert(NotoFontSlot::SerifSc, build_synthetic_noto_ttf(&cjk, 1000, 0.5));
    fonts.insert(NotoFontSlot::SansSc, build_synthetic_noto_ttf(&cjk, 1000, 0.4));
    fonts.insert(NotoFontSlot::Serif, build_synthetic_noto_ttf(&latin, 2048, 0.45));
    fonts.insert(NotoFontSlot::Sans, build_synthetic_noto_ttf(&latin, 2048, 0.35));
    fonts.insert(NotoFontSlot::Symbols, build_synthetic_noto_ttf(&symbols, 1000, 0.5));
    NotoBundle::from_fonts(pairing, fonts)
}

#[test]
fn noto_bundle_covers_all_963_and_964_fallback_symbols_with_deterministic_pairing() {
    let cs963 = TargetCharset::standard().unwrap();
    let bundle_serif = split_fallback_fonts(&cs963, StylePairing::Serif, false);
    let cov = bundle_serif.verify_fallback_coverage(&cs963).expect("all 963 covered");
    assert_eq!(cov.len(), 963);

    // ASCII 'A' prefers Serif over Sans under Serif pairing.
    let a_slot = cov.iter().find(|(ch, _)| *ch == 'A').unwrap().1;
    assert_eq!(a_slot, NotoFontSlot::Serif);
    // Box drawing U+2500 falls through to Symbols.
    let box_slot = cov.iter().find(|(ch, _)| *ch == '\u{2500}').unwrap().1;
    assert_eq!(box_slot, NotoFontSlot::Symbols);
    // Fullwidth space U+3000 resolves from SerifSc.
    let fw_slot = cov.iter().find(|(ch, _)| *ch == '\u{3000}').unwrap().1;
    assert_eq!(fw_slot, NotoFontSlot::SerifSc);

    let bundle_sans = split_fallback_fonts(&cs963, StylePairing::Sans, false);
    let cov_sans = bundle_sans.verify_fallback_coverage(&cs963).expect("all 963 covered sans");
    assert_eq!(
        cov_sans.iter().find(|(ch, _)| *ch == 'A').unwrap().1,
        NotoFontSlot::Sans
    );

    let cs964 = TargetCharset::with_cp936_euro(true).unwrap();
    let bundle964 = split_fallback_fonts(&cs964, StylePairing::Serif, false);
    assert_eq!(bundle964.verify_fallback_coverage(&cs964).unwrap().len(), 964);
}

#[test]
fn noto_bundle_fails_preflight_when_any_fallback_symbol_is_missing() {
    let cs = TargetCharset::standard().unwrap();
    let mut fonts = BTreeMap::new();
    // Provide only 'A' and ' ' — missing 961 symbols.
    fonts.insert(
        NotoFontSlot::Serif,
        build_synthetic_noto_ttf(&[' ', 'A'], 1000, 0.5),
    );
    let bundle = NotoBundle::from_fonts(StylePairing::Serif, fonts);

    let err = bundle.verify_fallback_coverage(&cs).unwrap_err();
    match err {
        TtfError::MissingFallbackCoverage { missing } => {
            assert_eq!(missing.len(), 961);
            assert!(missing.contains(&'B'));
            assert!(missing.contains(&'\u{3000}'));
        }
        other => panic!("expected MissingFallbackCoverage, got {other:?}"),
    }
}

#[test]
fn noto_materialization_preserves_space_metrics_and_refuses_han_characters() {
    let cs = TargetCharset::standard().unwrap();
    let bundle = split_fallback_fonts(&cs, StylePairing::Serif, true);

    // Strictly refuse filling any Han Character even when present in Noto cmap!
    let err = bundle
        .materialize_symbol(
            '永',
            &cs,
            &TargetStyleMetrics::default_1000_upm(),
            &CleanupConfig::default(),
        )
        .unwrap_err();
    assert!(matches!(err, TtfError::HanNotoForbidden { codepoint: '永' }));

    let han_sample = CanonicalGlyph::try_new(
        '一',
        vec![CubicContour::new(vec![
            CubicSegment::from_line(Point::new(100.0, 400.0), Point::new(100.0, 520.0)),
            CubicSegment::from_line(Point::new(100.0, 520.0), Point::new(900.0, 520.0)),
            CubicSegment::from_line(Point::new(900.0, 520.0), Point::new(900.0, 400.0)),
            CubicSegment::from_line(Point::new(900.0, 400.0), Point::new(100.0, 400.0)),
        ])],
        CANONICAL_UPEM,
        GlyphProvenance::SampleGlyph {
            source_id: "s1".into(),
            rank: 0,
        },
    )
    .unwrap();
    let style = TargetStyleMetrics::from_han_glyphs(&[han_sample]).unwrap();
    let (glyphs, sources) = bundle
        .materialize_fallbacks(&cs, &style, &CleanupConfig::default())
        .expect("materialize all 963");
    assert_eq!(glyphs.len(), 963);
    assert_eq!(sources.len(), 963);
    assert!(glyphs.iter().all(|g| *g.provenance() == GlyphProvenance::NotoFallback));

    // Space glyphs stay empty with positive advance width scaled to 1000 UPM.
    let space = glyphs.iter().find(|g| g.codepoint() == ' ').unwrap();
    assert!(space.contours().is_empty());
    assert!((space.advance_width() - 250.0).abs() < 1e-3);

    let fw_space = glyphs.iter().find(|g| g.codepoint() == '\u{3000}').unwrap();
    assert!(fw_space.contours().is_empty());
    assert!((fw_space.advance_width() - 1000.0).abs() < 1e-3);

    // Box drawing U+2500 stays unscaled (scale == 1.0) so lines join seamlessly.
    let box_src = sources.iter().find(|s| s.codepoint == '\u{2500}').unwrap();
    assert!((box_src.scale - 1.0).abs() < 1e-9);
}

#[test]
fn noto_bundle_loads_from_local_dir_manifest_and_rejects_missing_slot() {
    let dir = std::env::temp_dir().join(format!("llmfont-noto-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Missing slots must fail clearly.
    assert!(matches!(
        NotoBundle::from_dir(&dir, StylePairing::Serif),
        Err(TtfError::MissingFallbackAsset(_))
    ));

    let cs = TargetCharset::standard().unwrap();
    let mut dummy = vec![];
    for &ch in cs.fallback_chars() {
        dummy.push(ch);
    }
    let font = build_synthetic_noto_ttf(&dummy, 1000, 0.5);
    // Write raw bytes by reusing a temp helper font file written via FontBuilder directly.
    let bytes = write_minimal_bytes(&dummy);
    let _ = font;
    let names = [
        ("serif_sc", "NotoSerifSC-Regular.ttf"),
        ("sans_sc", "NotoSansSC-Regular.ttf"),
        ("serif", "NotoSerif-Regular.ttf"),
        ("sans", "NotoSans-Regular.ttf"),
        ("symbols", "NotoSansSymbols-Regular.ttf"),
    ];
    for (_, fname) in names {
        std::fs::write(dir.join(fname), &bytes).unwrap();
    }
    let bundle = NotoBundle::from_dir(&dir, StylePairing::Serif).expect("load dir");
    assert_eq!(bundle.verify_fallback_coverage(&cs).unwrap().len(), 963);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn noto_bundle_supports_optional_math_slot_and_hints_when_u2252_missing() {
    use llmfont_ttf::NotoPinManifest;

    assert_eq!(NotoFontSlot::Math.manifest_key(), "math");
    assert_eq!(NotoFontSlot::Math.asset_name(), "Noto Sans Math");
    assert!(NotoFontSlot::Math.is_optional());
    assert_eq!(NotoFontSlot::ALL.len(), 6);
    assert_eq!(NotoFontSlot::ALL[5], NotoFontSlot::Math);
    assert_eq!(StylePairing::Serif.fallback_order().len(), 6);
    assert_eq!(StylePairing::Serif.fallback_order()[5], NotoFontSlot::Math);
    assert_eq!(StylePairing::Sans.fallback_order()[5], NotoFontSlot::Math);

    // NotoPinManifest round-trips both 5-slot (math omitted) and 6-slot manifests.
    let five_json = r#"{
        "serif_sc": "NotoSerifSC-Regular.otf",
        "sans_sc": "NotoSansSC-Regular.otf",
        "serif": "NotoSerif-Regular.ttf",
        "sans": "NotoSans-Regular.ttf",
        "symbols": "NotoSansSymbols-Regular.ttf"
    }"#;
    let parsed_five: NotoPinManifest = serde_json::from_str(five_json).unwrap();
    assert_eq!(parsed_five.math, None);
    let serialized_five = serde_json::to_string(&parsed_five).unwrap();
    assert!(!serialized_five.contains("\"math\""));

    let cs = TargetCharset::standard().unwrap();
    let dir = std::env::temp_dir().join(format!("llmfont-noto-math-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Put U+2252 exclusively in NotoSansMath-Regular.ttf, mimicking real official Noto.
    let base_chars: Vec<char> = cs
        .fallback_chars()
        .iter()
        .copied()
        .filter(|&ch| ch != '\u{2252}')
        .collect();
    let base_bytes = write_minimal_bytes(&base_chars);
    let math_bytes = write_minimal_bytes(&['\u{2252}']);
    for fname in [
        "NotoSerifSC-Regular.otf",
        "NotoSansSC-Regular.otf",
        "NotoSerif-Regular.ttf",
        "NotoSans-Regular.ttf",
        "NotoSansSymbols-Regular.ttf",
    ] {
        std::fs::write(dir.join(fname), &base_bytes).unwrap();
    }

    // 5-slot directory loads cleanly but fails coverage with an actionable math hint.
    let bundle_five = NotoBundle::from_dir(&dir, StylePairing::Serif).expect("5-slot dir loads");
    let err = bundle_five.verify_fallback_coverage(&cs).unwrap_err();
    let msg = err.to_string();
    assert!(
        matches!(err, TtfError::MissingFallbackCoverage { ref missing } if missing == &vec!['\u{2252}']),
        "unexpected error: {err:?}"
    );
    assert!(
        msg.contains("math") && msg.contains("NotoSansMath"),
        "expected actionable math slot hint, got: {msg}"
    );

    // Adding NotoSansMath-Regular.ttf must match Math before Sans and satisfy all 963 symbols.
    std::fs::write(dir.join("NotoSansMath-Regular.ttf"), &math_bytes).unwrap();
    let bundle_six = NotoBundle::from_dir(&dir, StylePairing::Serif).expect("6-slot dir loads");
    let cov = bundle_six
        .verify_fallback_coverage(&cs)
        .expect("6-slot bundle covers U+2252");
    assert_eq!(cov.len(), 963);
    assert_eq!(
        cov.iter().find(|(ch, _)| *ch == '\u{2252}').unwrap().1,
        NotoFontSlot::Math
    );

    assert!(bundle_five.font(NotoFontSlot::Math).is_none());
    assert!(bundle_six.font(NotoFontSlot::Math).is_some());
    for slot in NotoFontSlot::REQUIRED {
        assert!(bundle_five.font(slot).is_some(), "missing required slot {slot:?}");
        assert!(bundle_six.font(slot).is_some(), "missing required slot {slot:?}");
    }
    assert!(bundle_six.serif_sc().is_some());
    assert!(bundle_six.sans_sc().is_some());
    assert!(bundle_six.serif_sc().unwrap().has_char('A'));
    assert!(bundle_six.sans_sc().unwrap().has_char('A'));
    assert!(bundle_six.font(NotoFontSlot::Math).unwrap().has_char('\u{2252}'));

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn noto_optical_scaling_locks_fullwidth_advance_and_ignores_sparse_ascii_punctuation() {
    // Legacy JSON without median_han_height must still deserialize cleanly.
    let legacy: TargetStyleMetrics =
        serde_json::from_str(r#"{"stroke_density":0.3,"baseline_y":0.0,"target_upem":1000.0}"#)
            .unwrap();
    assert!((legacy.median_han_height - 750.0).abs() < 1e-6);

    let build_custom_font = |specs: &[(char, u16, f64, f64, f64, f64)]| -> ReadOnlyFont {
        let mut glyf_loca = GlyfLocaBuilder::new();
        let mut hmtx_metrics = Vec::with_capacity(specs.len() + 1);
        let mut mappings = Vec::with_capacity(specs.len());
        glyf_loca.add_glyph(&Glyph::Empty).unwrap();
        hmtx_metrics.push(LongMetric::new(500, 0));
        for (idx, &(ch, adv, x0, y0, x1, y1)) in specs.iter().enumerate() {
            let gid = u16::try_from(idx + 1).unwrap();
            if ch == ' ' || ch == '\u{3000}' {
                glyf_loca.add_glyph(&Glyph::Empty).unwrap();
                hmtx_metrics.push(LongMetric::new(adv, 0));
            } else {
                let mut p = BezPath::new();
                p.move_to(KPoint::new(x0, y0));
                p.line_to(KPoint::new(x0, y1));
                p.line_to(KPoint::new(x1, y1));
                p.line_to(KPoint::new(x1, y0));
                p.close_path();
                glyf_loca
                    .add_glyph(&Glyph::Simple(SimpleGlyph::from_bezpath(&p).unwrap()))
                    .unwrap();
                hmtx_metrics.push(LongMetric::new(adv, x0.round() as i16));
            }
            mappings.push((ch, GlyphId::new(u32::from(gid))));
        }
        let (glyf, loca, loca_format) = glyf_loca.build();
        let n = u16::try_from(specs.len() + 1).unwrap();
        let mut b = FontBuilder::new();
        b.add_table(&Head {
            font_revision: Fixed::from_f64(1.0),
            checksum_adjustment: 0,
            magic_number: 0x5F0F_3CF5,
            flags: Default::default(),
            units_per_em: 1000,
            created: LongDateTime::new(3_850_070_400),
            modified: LongDateTime::new(3_850_070_400),
            x_min: 0,
            y_min: -120,
            x_max: 1000,
            y_max: 880,
            mac_style: Default::default(),
            lowest_rec_ppem: 8,
            font_direction_hint: 2,
            index_to_loc_format: loca_format as i16,
        })
        .unwrap();
        b.add_table(&Hhea {
            ascender: 880.into(),
            descender: (-120).into(),
            line_gap: 0.into(),
            advance_width_max: 1000.into(),
            min_left_side_bearing: 0.into(),
            min_right_side_bearing: 0.into(),
            x_max_extent: 1000.into(),
            caret_slope_rise: 1,
            caret_slope_run: 0,
            caret_offset: 0,
            number_of_h_metrics: n,
        })
        .unwrap();
        b.add_table(&Hmtx::new(hmtx_metrics, vec![])).unwrap();
        b.add_table(&Maxp::new(n)).unwrap();
        b.add_table(&Cmap::from_mappings(mappings).unwrap()).unwrap();
        b.add_table(&loca).unwrap();
        b.add_table(&glyf).unwrap();
        ReadOnlyFont::from_bytes(b.build()).unwrap()
    };

    let cs = TargetCharset::standard().unwrap();
    let mut latin_specs = Vec::new();
    let mut cjk_specs = Vec::new();
    for &ch in cs.fallback_chars() {
        let cp = ch as u32;
        if cp <= 0x04FF || ch == ' ' {
            if ch.is_ascii_uppercase() || ch.is_ascii_digit() {
                // Realistic Latin cap-height: 720 UPM, advance 560.
                latin_specs.push((ch, 560, 40.0, 0.0, 520.0, 720.0));
            } else {
                // Sparse tiny ASCII punctuation that previously inflated density scaling to 1.12x!
                latin_specs.push((ch, 280, 110.0, 0.0, 160.0, 90.0));
            }
        } else {
            // Fullwidth CJK punctuation/symbols: advance 1000, tall height 780.
            cjk_specs.push((ch, 1000, 100.0, 0.0, 900.0, 780.0));
        }
    }
    let mut fonts = BTreeMap::new();
    fonts.insert(NotoFontSlot::SerifSc, build_custom_font(&cjk_specs));
    fonts.insert(NotoFontSlot::Serif, build_custom_font(&latin_specs));
    let bundle = NotoBundle::from_fonts(StylePairing::Serif, fonts);

    // Dense calligraphy Han sample with real visual height 680 UPM (like 楷-多宝塔).
    let han_sample = CanonicalGlyph::try_new(
        '口',
        vec![CubicContour::new(vec![
            CubicSegment::from_line(Point::new(160.0, 40.0), Point::new(160.0, 720.0)),
            CubicSegment::from_line(Point::new(160.0, 720.0), Point::new(840.0, 720.0)),
            CubicSegment::from_line(Point::new(840.0, 720.0), Point::new(840.0, 40.0)),
            CubicSegment::from_line(Point::new(840.0, 40.0), Point::new(160.0, 40.0)),
        ])],
        CANONICAL_UPEM,
        GlyphProvenance::SampleGlyph {
            source_id: "s1".into(),
            rank: 0,
        },
    )
    .unwrap();
    let style = TargetStyleMetrics::from_han_glyphs(&[han_sample]).unwrap();
    assert!((style.median_han_height - 680.0).abs() < 1e-6);

    let (glyphs, sources) = bundle
        .materialize_fallbacks(&cs, &style, &CleanupConfig::default())
        .unwrap();

    // Fullwidth CJK punctuation MUST lock advance_width == 1000.0 and scale within [0.85, 1.00].
    for ch in ['，', '。', '！', '（', '）'] {
        let g = glyphs.iter().find(|g| g.codepoint() == ch).unwrap();
        let s = sources.iter().find(|s| s.codepoint == ch).unwrap();
        assert!(
            (g.advance_width() - 1000.0).abs() < 1e-6,
            "fullwidth U+{:04X} advance must stay 1000, got {}",
            ch as u32,
            g.advance_width()
        );
        assert!(
            (0.85..=1.00).contains(&s.scale),
            "fullwidth U+{:04X} scale {} out of [0.85, 1.00]",
            ch as u32,
            s.scale
        );
        let expected = (680.0 / 780.0_f64).clamp(0.85, 1.00);
        assert!(
            (s.scale - expected).abs() < 1e-3,
            "fullwidth U+{:04X} scale {} != expected {expected}",
            ch as u32,
            s.scale
        );
    }

    // Proportional Latin 'A' uses alphanumeric height 720 (not sparse punctuation), anchored at y=0.
    let a_glyph = glyphs.iter().find(|g| g.codepoint() == 'A').unwrap();
    let a_src = sources.iter().find(|s| s.codepoint == 'A').unwrap();
    assert!(
        (0.88..=1.02).contains(&a_src.scale),
        "Latin 'A' scale {} out of [0.88, 1.02]",
        a_src.scale
    );
    let expected_a = (680.0 / 720.0_f64).clamp(0.88, 1.02);
    assert!(
        (a_src.scale - expected_a).abs() < 1e-3,
        "Latin 'A' scale {} != expected {expected_a}",
        a_src.scale
    );
    let a_bbox = a_glyph.bbox().unwrap();
    assert!(
        a_bbox.min_y.abs() < 1e-3,
        "Latin 'A' must stay anchored on baseline y=0, got min_y={}",
        a_bbox.min_y
    );
}

fn write_minimal_bytes(codepoints: &[char]) -> Vec<u8> {
    let mut glyf_loca = GlyfLocaBuilder::new();
    let mut hmtx_metrics = Vec::with_capacity(codepoints.len() + 1);
    let mut mappings = Vec::with_capacity(codepoints.len());
    glyf_loca.add_glyph(&Glyph::Empty).unwrap();
    hmtx_metrics.push(LongMetric::new(500, 0));
    for (idx, &ch) in codepoints.iter().enumerate() {
        let gid = (idx + 1) as u16;
        if ch == ' ' || ch == '\u{3000}' {
            glyf_loca.add_glyph(&Glyph::Empty).unwrap();
            hmtx_metrics.push(LongMetric::new(if ch == ' ' { 250 } else { 1000 }, 0));
        } else {
            let mut p = BezPath::new();
            p.move_to(KPoint::new(100.0, 0.0));
            p.line_to(KPoint::new(100.0, 700.0));
            p.line_to(KPoint::new(600.0, 700.0));
            p.line_to(KPoint::new(600.0, 0.0));
            p.close_path();
            glyf_loca
                .add_glyph(&Glyph::Simple(SimpleGlyph::from_bezpath(&p).unwrap()))
                .unwrap();
            hmtx_metrics.push(LongMetric::new(1000, 100));
        }
        mappings.push((ch, GlyphId::new(u32::from(gid))));
    }
    let (glyf, loca, loca_format) = glyf_loca.build();
    let n = (codepoints.len() + 1) as u16;
    let mut b = FontBuilder::new();
    b.add_table(&Head {
        font_revision: Fixed::from_f64(1.0),
        checksum_adjustment: 0,
        magic_number: 0x5F0F_3CF5,
        flags: Default::default(),
        units_per_em: 1000,
        created: LongDateTime::new(0),
        modified: LongDateTime::new(0),
        x_min: 0,
        y_min: -120,
        x_max: 1000,
        y_max: 880,
        mac_style: Default::default(),
        lowest_rec_ppem: 8,
        font_direction_hint: 2,
        index_to_loc_format: loca_format as i16,
    })
    .unwrap();
    b.add_table(&Hhea {
        ascender: 880.into(),
        descender: (-120).into(),
        line_gap: 0.into(),
        advance_width_max: 1000.into(),
        min_left_side_bearing: 0.into(),
        min_right_side_bearing: 0.into(),
        x_max_extent: 1000.into(),
        caret_slope_rise: 1,
        caret_slope_run: 0,
        caret_offset: 0,
        number_of_h_metrics: n,
    })
    .unwrap();
    b.add_table(&Hmtx::new(hmtx_metrics, vec![])).unwrap();
    b.add_table(&Maxp::new(n)).unwrap();
    b.add_table(&Cmap::from_mappings(mappings).unwrap()).unwrap();
    b.add_table(&loca).unwrap();
    b.add_table(&glyf).unwrap();
    b.build()
}

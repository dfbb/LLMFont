use std::collections::{BTreeMap, BTreeSet};

use font_types::{Fixed, GlyphId, LongDateTime};
use kurbo::{BezPath, Point as KPoint};
use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, Point, ReadOnlyFont,
    TargetCharset, CANONICAL_UPEM, LEGACY_PUA_MAPPINGS,
};
use llmfont_ttf::{
    deliver_ttf_bytes, deliver_ttf_to_file, DeliveryOptions, NotoBundle, NotoFontSlot,
    StylePairing, TtfError,
};
use write_fonts::tables::cmap::Cmap;
use write_fonts::tables::glyf::{Glyph, GlyfLocaBuilder, SimpleGlyph};
use write_fonts::tables::head::Head;
use write_fonts::tables::hhea::Hhea;
use write_fonts::tables::hmtx::{Hmtx, LongMetric};
use write_fonts::tables::maxp::Maxp;
use write_fonts::FontBuilder;

fn rect_cw(x0: f64, y0: f64, x1: f64, y1: f64) -> CubicContour {
    CubicContour::new(vec![
        CubicSegment::from_line(Point::new(x0, y0), Point::new(x0, y1)),
        CubicSegment::from_line(Point::new(x0, y1), Point::new(x1, y1)),
        CubicSegment::from_line(Point::new(x1, y1), Point::new(x1, y0)),
        CubicSegment::from_line(Point::new(x1, y0), Point::new(x0, y0)),
    ])
}

fn rect_ccw(x0: f64, y0: f64, x1: f64, y1: f64) -> CubicContour {
    let mut c = rect_cw(x0, y0, x1, y1);
    c.reverse();
    c
}

fn circle_cw(cx: f64, cy: f64, r: f64) -> CubicContour {
    let k = 0.552_284_749_8_f64;
    let p0 = Point::new(cx, cy + r);
    let p1 = Point::new(cx + r, cy);
    let p2 = Point::new(cx, cy - r);
    let p3 = Point::new(cx - r, cy);
    CubicContour::new(vec![
        CubicSegment::new(
            p0,
            Point::new(cx + r * k, cy + r),
            Point::new(cx + r, cy + r * k),
            p1,
        ),
        CubicSegment::new(
            p1,
            Point::new(cx + r, cy - r * k),
            Point::new(cx + r * k, cy - r),
            p2,
        ),
        CubicSegment::new(
            p2,
            Point::new(cx - r * k, cy - r),
            Point::new(cx - r, cy - r * k),
            p3,
        ),
        CubicSegment::new(
            p3,
            Point::new(cx - r, cy + r * k),
            Point::new(cx - r * k, cy + r),
            p0,
        ),
    ])
}

fn sample_glyph(ch: char) -> CanonicalGlyph {
    CanonicalGlyph::try_new(
        ch,
        vec![
            rect_cw(150.0, 80.0, 850.0, 720.0),
            rect_ccw(280.0, 210.0, 720.0, 590.0),
        ],
        CANONICAL_UPEM,
        GlyphProvenance::SampleGlyph {
            source_id: format!("sample-{:04X}", ch as u32),
            rank: 0,
        },
    )
    .unwrap()
}

fn generated_glyph(ch: char) -> CanonicalGlyph {
    let d = ((ch as u32) % 180) as f64;
    CanonicalGlyph::try_new(
        ch,
        vec![rect_cw(100.0 + d * 0.5, 40.0 + d * 0.25, 860.0 - d * 0.5, 760.0 - d * 0.25)],
        CANONICAL_UPEM,
        GlyphProvenance::Generated {
            model: "test-gen".into(),
            refs: vec!["口".into()],
            repair_round: 0,
        },
    )
    .unwrap()
}

fn build_synthetic_noto_ttf(codepoints: &[char], upem: u16, stroke_width_ratio: f64) -> ReadOnlyFont {
    let mut glyf_loca = GlyfLocaBuilder::new();
    let mut hmtx_metrics = Vec::with_capacity(codepoints.len() + 1);
    let mut mappings = Vec::with_capacity(codepoints.len());

    glyf_loca.add_glyph(&Glyph::Empty).unwrap();
    hmtx_metrics.push(LongMetric::new(upem / 2, 0));

    let u = f64::from(upem);
    let w = (u * stroke_width_ratio).max(1.0);
    for (idx, &ch) in codepoints.iter().enumerate() {
        let gid = u16::try_from(idx + 1).expect("gid fits u16");
        if ch == ' ' || ch == '\u{3000}' {
            glyf_loca.add_glyph(&Glyph::Empty).unwrap();
            let adv = if ch == ' ' { upem / 4 } else { upem };
            hmtx_metrics.push(LongMetric::new(adv, 0));
        } else {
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

fn synthetic_noto_bundle(charset: &TargetCharset, pairing: StylePairing) -> NotoBundle {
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

    let mut fonts = BTreeMap::new();
    fonts.insert(NotoFontSlot::SerifSc, build_synthetic_noto_ttf(&cjk, 1000, 0.5));
    fonts.insert(NotoFontSlot::SansSc, build_synthetic_noto_ttf(&cjk, 1000, 0.4));
    fonts.insert(NotoFontSlot::Serif, build_synthetic_noto_ttf(&latin, 2048, 0.45));
    fonts.insert(NotoFontSlot::Sans, build_synthetic_noto_ttf(&latin, 2048, 0.35));
    fonts.insert(NotoFontSlot::Symbols, build_synthetic_noto_ttf(&symbols, 1000, 0.5));
    NotoBundle::from_fonts(pairing, fonts)
}

fn full_han_glyphs(charset: &TargetCharset, samples: &BTreeSet<char>) -> Vec<CanonicalGlyph> {
    charset
        .han_chars()
        .iter()
        .map(|&ch| {
            if samples.contains(&ch) {
                sample_glyph(ch)
            } else {
                generated_glyph(ch)
            }
        })
        .collect()
}

#[test]
fn full_delivery_populates_963_and_964_fallback_sources_and_verifies_samples() {
    let confirmed = BTreeSet::from(['口', '永']);

    for (include_euro, expected_fallbacks) in [(false, 963usize), (true, 964usize)] {
        let charset = TargetCharset::with_cp936_euro(include_euro).unwrap();
        let bundle = synthetic_noto_bundle(&charset, StylePairing::Serif);
        let han = full_han_glyphs(&charset, &confirmed);
        let opts = DeliveryOptions::default();

        let compiled = deliver_ttf_bytes(&han, &confirmed, &bundle, &charset, &opts)
            .expect("full delivery succeeds");

        let expected_total = charset.han_chars().len() + expected_fallbacks;
        assert_eq!(compiled.fallback_sources.len(), expected_fallbacks);
        let source_cps: BTreeSet<char> =
            compiled.fallback_sources.iter().map(|s| s.codepoint).collect();
        let charset_fallbacks: BTreeSet<char> = charset.fallback_chars().iter().copied().collect();
        assert_eq!(source_cps, charset_fallbacks);
        assert_eq!(source_cps.contains(&'\u{20AC}'), include_euro);

        assert_eq!(compiled.num_glyphs as usize, expected_total + 1);
        assert_eq!(compiled.loca_format, 1);
        assert_eq!(
            compiled.cmap_count,
            expected_total + LEGACY_PUA_MAPPINGS.len()
        );
        assert!(compiled.report.checksum_valid);
        assert_eq!(compiled.report.verified_samples, 2);
        assert!(compiled.report.min_sample_iou.unwrap() >= opts.sample_iou_threshold);
    }
}

#[test]
fn delivery_rejects_missing_non_sample_and_unconfirmed_sample_codepoints() {
    let charset = TargetCharset::standard().unwrap();
    let bundle = synthetic_noto_bundle(&charset, StylePairing::Serif);
    let han = vec![sample_glyph('口'), generated_glyph('永')];
    let opts = DeliveryOptions {
        allow_subset: true,
        ..DeliveryOptions::default()
    };

    // Missing glyph in confirmed_sample_codepoints.
    let err = deliver_ttf_bytes(
        &han,
        &BTreeSet::from(['口', '木']),
        &bundle,
        &charset,
        &opts,
    )
    .unwrap_err();
    assert!(matches!(err, TtfError::Verification(_)), "{err:?}");

    // Non-Sample-provenance glyph in confirmed_sample_codepoints.
    let err = deliver_ttf_bytes(
        &han,
        &BTreeSet::from(['口', '永']),
        &bundle,
        &charset,
        &opts,
    )
    .unwrap_err();
    assert!(matches!(err, TtfError::Verification(_)), "{err:?}");

    // SampleGlyph present in han_glyphs but omitted from confirmed_sample_codepoints.
    let err = deliver_ttf_bytes(&han, &BTreeSet::new(), &bundle, &charset, &opts).unwrap_err();
    assert!(matches!(err, TtfError::Verification(_)), "{err:?}");

    // Empty confirmed set succeeds when han_glyphs genuinely has zero Sample Glyphs.
    let gen_only = vec![generated_glyph('永')];
    let compiled =
        deliver_ttf_bytes(&gen_only, &BTreeSet::new(), &bundle, &charset, &opts)
            .expect("zero samples accepted when none exist");
    assert_eq!(compiled.report.verified_samples, 0);
    assert_eq!(compiled.fallback_sources.len(), 963);
}

#[test]
fn delivery_enforces_han_completeness_unless_allow_subset_and_applies_noto_pairing() {
    let charset = TargetCharset::standard().unwrap();
    let bundle = synthetic_noto_bundle(&charset, StylePairing::Serif);
    let han = vec![sample_glyph('口'), generated_glyph('永')];
    let confirmed = BTreeSet::from(['口']);

    // Empty han_glyphs fails even when allow_subset == true.
    let subset_opts = DeliveryOptions {
        allow_subset: true,
        ..DeliveryOptions::default()
    };
    let err = deliver_ttf_bytes(&[], &BTreeSet::new(), &bundle, &charset, &subset_opts)
        .unwrap_err();
    assert!(matches!(err, TtfError::Build(_)), "{err:?}");

    // Incomplete Han set fails when allow_subset == false.
    let full_opts = DeliveryOptions::default();
    let err = deliver_ttf_bytes(&han, &confirmed, &bundle, &charset, &full_opts).unwrap_err();
    assert!(matches!(err, TtfError::MissingCodepoint { .. }), "{err:?}");

    // Incomplete Han set succeeds when allow_subset == true, honoring noto_pairing override.
    let sans_override = DeliveryOptions {
        allow_subset: true,
        noto_pairing: Some(StylePairing::Sans),
        ..DeliveryOptions::default()
    };
    let compiled = deliver_ttf_bytes(&han, &confirmed, &bundle, &charset, &sans_override)
        .expect("subset delivery succeeds");
    assert_eq!(compiled.fallback_sources.len(), 963);
    assert_eq!(compiled.report.verified_samples, 1);
    let a_src = compiled
        .fallback_sources
        .iter()
        .find(|s| s.codepoint == 'A')
        .unwrap();
    assert_eq!(a_src.slot, NotoFontSlot::Sans);
}

#[test]
fn deliver_ttf_to_file_writes_atomically_and_cleans_up_on_readback_failure() {
    let charset = TargetCharset::standard().unwrap();
    let bundle = synthetic_noto_bundle(&charset, StylePairing::Serif);
    let dir = std::env::temp_dir().join(format!("llmfont-delivery-test-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let out_path = dir.join("font.ttf");

    let han = vec![sample_glyph('口'), generated_glyph('永')];
    let confirmed = BTreeSet::from(['口']);
    let opts = DeliveryOptions {
        allow_subset: true,
        ..DeliveryOptions::default()
    };
    let good = deliver_ttf_to_file(&out_path, &han, &confirmed, &bundle, &charset, &opts)
        .expect("atomic subset delivery");
    let before = std::fs::read(&out_path).unwrap();
    assert_eq!(before, good.bytes);
    assert_eq!(good.fallback_sources.len(), 963);
    assert_eq!(good.report.verified_samples, 1);
    assert!(good.report.checksum_valid);

    let list_dir = || {
        let mut names: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
            .collect();
        names.sort();
        names
    };
    assert_eq!(list_dir(), vec!["font.ttf"]);

    // Force a read-back verification failure via curved Sample Glyph + impossible IoU threshold.
    let bad_han = vec![
        CanonicalGlyph::try_new(
            '口',
            vec![circle_cw(500.0, 400.0, 300.0)],
            CANONICAL_UPEM,
            GlyphProvenance::SampleGlyph {
                source_id: "sample-kou-curve".into(),
                rank: 0,
            },
        )
        .unwrap(),
        generated_glyph('永'),
    ];
    let bad_opts = DeliveryOptions {
        allow_subset: true,
        cu2qu_max_error: 2.0,
        sample_iou_threshold: 0.999999,
        sample_raster_size: 256,
        ..DeliveryOptions::default()
    };
    let err = deliver_ttf_to_file(&out_path, &bad_han, &confirmed, &bundle, &charset, &bad_opts)
        .unwrap_err();
    assert!(matches!(err, TtfError::Verification(_)), "{err:?}");
    assert_eq!(std::fs::read(&out_path).unwrap(), before);
    assert_eq!(list_dir(), vec!["font.ttf"]);

    let _ = std::fs::remove_dir_all(&dir);
}

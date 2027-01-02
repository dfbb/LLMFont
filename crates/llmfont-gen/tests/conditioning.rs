use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, FillRule, GlyphProvenance, KangxiSvgIndex, Point,
    RawOutline, HAN_ADVANCE_WIDTH,
};
use llmfont_gen::{
    can_fit_glyph_in_budget, CodecConfig, ConditioningConfig, ConditioningSession,
    ContentRefSource, GenError, NUM_REFERENCES,
};
use llmfont_kage::{ExpansionLimits, GlyphStandard, GlyphWikiIndex, IndexDiagnostics};
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};

const KANGXI_ROOT: &str = "/Users/dfbb/Sites/apps/LLMFont/tests/kangxi-1716";

fn rect_sample(ch: char, x0: f64, y0: f64, x1: f64, y1: f64) -> CanonicalGlyph {
    let raw = RawOutline::new(
        Some(ch),
        vec![CubicContour::new(vec![
            CubicSegment::from_line(Point::new(x0, y0), Point::new(x0, y1)),
            CubicSegment::from_line(Point::new(x0, y1), Point::new(x1, y1)),
            CubicSegment::from_line(Point::new(x1, y1), Point::new(x1, y0)),
            CubicSegment::from_line(Point::new(x1, y0), Point::new(x0, y0)),
        ])],
        FillRule::NonZero,
        Some(HAN_ADVANCE_WIDTH),
    );
    cleanup_outline(
        &raw,
        GlyphProvenance::SampleGlyph {
            source_id: format!("sample-{:04X}", ch as u32),
            rank: 0,
        },
        MetricsPolicy::HanCentered1000,
        &CleanupConfig::default(),
    )
    .expect("valid rect sample")
}

/// Build an uncompressible zig-zag sample glyph with sharp 90-degree corners (> corner_angle_rad)
/// so its token count far exceeds a tight `max_len` budget even after compression.
fn overflowing_zigzag_sample(ch: char, teeth: usize) -> CanonicalGlyph {
    let mut segs = Vec::new();
    let step = 600.0 / (teeth as f64);
    let mut cur = Point::new(150.0, 100.0);
    for i in 0..teeth {
        let x_mid = 150.0 + (i as f64 + 0.5) * step;
        let x_end = 150.0 + (i as f64 + 1.0) * step;
        let p_top = Point::new(x_mid, 720.0);
        let p_bot = Point::new(x_end, 100.0);
        segs.push(CubicSegment::from_line(cur, p_top));
        segs.push(CubicSegment::from_line(p_top, p_bot));
        cur = p_bot;
    }
    let p_close_r = Point::new(750.0, 40.0);
    let p_close_l = Point::new(150.0, 40.0);
    segs.push(CubicSegment::from_line(cur, p_close_r));
    segs.push(CubicSegment::from_line(p_close_r, p_close_l));
    segs.push(CubicSegment::from_line(p_close_l, Point::new(150.0, 100.0)));

    CanonicalGlyph::try_new(
        ch,
        vec![CubicContour::new(segs)],
        HAN_ADVANCE_WIDTH,
        GlyphProvenance::SampleGlyph {
            source_id: format!("zigzag-{:04X}", ch as u32),
            rank: 0,
        },
    )
    .expect("valid zigzag sample")
}

fn synthetic_index() -> GlyphWikiIndex {
    let mut map = BTreeMap::new();
    map.insert(
        "u6728".to_string(),
        "1:0:0:20:70:180:70$1:0:0:100:20:100:180".to_string(),
    );
    map.insert(
        "u624d".to_string(),
        "1:0:0:30:60:170:60$1:0:0:110:20:110:180".to_string(),
    );
    map.insert(
        "u5f61".to_string(),
        "1:0:0:150:40:40:90$1:0:0:150:90:40:140$1:0:0:150:140:40:190".to_string(),
    );
    map.insert(
        "u5e72".to_string(),
        "1:0:0:30:40:170:40$1:0:0:20:100:180:100$1:0:0:100:40:100:180".to_string(),
    );
    map.insert(
        "u4ebb".to_string(),
        "1:0:0:140:30:40:120$1:0:0:100:80:100:180".to_string(),
    );
    map.insert("u4e00".to_string(), "1:0:0:20:100:180:100".to_string());
    map.insert(
        "u6750".to_string(),
        "99:0:0:10:10:95:190:u6728:0:0:0$99:0:0:100:10:190:190:u624d:0:0:0".to_string(),
    );
    map.insert(
        "u6797".to_string(),
        "99:0:0:10:10:95:190:u6728:0:0:0$99:0:0:100:10:190:190:u6728:0:0:0".to_string(),
    );
    map.insert(
        "u6749".to_string(),
        "99:0:0:10:10:95:190:u6728:0:0:0$99:0:0:100:10:190:190:u5f61:0:0:0".to_string(),
    );
    map.insert(
        "u6746".to_string(),
        "99:0:0:10:10:95:190:u6728:0:0:0$99:0:0:100:10:190:190:u5e72:0:0:0".to_string(),
    );
    map.insert(
        "u4f11".to_string(),
        "99:0:0:10:10:95:190:u4ebb:0:0:0$99:0:0:100:10:190:190:u6728:0:0:0".to_string(),
    );
    map.insert(
        "u6807".to_string(),
        "99:0:0:10:10:95:190:u6728:0:0:0$99:0:0:100:10:190:190:u624d:0:0:0".to_string(),
    );
    // Japan-fallback entry.
    map.insert(
        "u53e3".to_string(),
        "99:0:0:0:0:200:200:u53e3-j".to_string(),
    );
    map.insert("u53e3-j".to_string(), "1:0:0:20:160:180:160".to_string());
    // Kangxi alias target fixture.
    map.insert(
        "u7384".to_string(),
        "1:0:0:30:40:170:40$1:0:0:100:40:100:170".to_string(),
    );
    map.insert(
        "u248e5".to_string(),
        "1:0:0:30:40:170:40$1:0:0:100:40:100:170".to_string(),
    );
    GlyphWikiIndex::from_entries(map, IndexDiagnostics::default())
}

#[test]
fn conditioning_session_screens_overflow_samples_in_pure_rust_and_keeps_probe_eq_eff() {
    let index = synthetic_index();
    let samples = vec![
        rect_sample('一', 150.0, 100.0, 850.0, 700.0),
        rect_sample('林', 150.0, 100.0, 850.0, 700.0),
        rect_sample('杉', 150.0, 100.0, 850.0, 700.0),
        rect_sample('杆', 150.0, 100.0, 850.0, 700.0),
        rect_sample('休', 150.0, 100.0, 850.0, 700.0),
        // Structurally identical to target 材, but exceeds tight max_len=24!
        overflowing_zigzag_sample('标', 20),
    ];

    let mut hashes = BTreeMap::new();
    for g in &samples {
        hashes.insert(g.codepoint(), format!("hash-{:04X}", g.codepoint() as u32));
    }

    let mut cfg = ConditioningConfig::default().with_max_len(Some(24));
    cfg.compression.max_token_len = 24;
    let mut session = ConditioningSession::new(
        &index,
        None,
        None,
        None,
        None,
        &samples,
        cfg,
    )
    .with_artifact_hashes(&hashes);

    assert_eq!(session.style_pool().len(), 6, "all samples stay in brush pool");
    assert_eq!(session.style_candidates().len(), 6, "all skeleton-bearing samples retained");
    assert_eq!(session.screened_candidates().len(), 5, "overflow sample screened out in pure Rust");
    assert_eq!(session.screened_out_codepoints(), &['标']);
    assert_eq!(session.style_sample_pairs().len(), 6);

    let codec_24 = CodecConfig {
        max_len: 24,
        ..CodecConfig::default()
    };
    assert!(!can_fit_glyph_in_budget(
        &samples[5],
        &codec_24,
        &session.config().compression
    ));
    assert!(can_fit_glyph_in_budget(
        &samples[0],
        &codec_24,
        &session.config().compression
    ));

    // Cold probe style refs and hot resolve_character style refs must match identically.
    let skel = session.skeleton_for('材');
    let probe_refs = session.resolve_style_refs('材', skel.as_ref()).unwrap();
    let resolved = session.resolve_character('材').unwrap();
    assert_eq!(resolved.codepoint, '材');
    assert_eq!(resolved.style_ref_codepoints().len(), NUM_REFERENCES);
    assert!(!resolved.style_ref_codepoints().contains(&'标'));
    assert!(!resolved.style_ref_codepoints().contains(&'材'));
    assert_eq!(
        probe_refs.map(|r| r.codepoint),
        resolved.style_ref_codepoints()
    );
    for r in &resolved.style_refs {
        assert_eq!(
            r.source_id(),
            Some(format!("sample-{:04X}", r.codepoint as u32).as_str())
        );
        assert_eq!(
            r.artifact_hash.as_deref(),
            Some(format!("hash-{:04X}", r.codepoint as u32).as_str())
        );
    }
    assert!(!resolved.used_japan_fallback);
    assert_eq!(resolved.raw_content_outlines().len(), NUM_REFERENCES);
    let cleaned = resolved.cleaned_content_refs(&CleanupConfig::default());
    assert_eq!(cleaned.len(), NUM_REFERENCES);
    for g in &cleaned {
        g.validate().unwrap();
    }

    // Japan fallback flag propagated directly by resolve_character.
    let jp = session.resolve_character('口').unwrap();
    assert!(jp.used_japan_fallback);

    // FontDiffuser / raster-only mode (max_len = None) skips sequence-budget screening.
    let count_all = session.rescreen_for_max_len(None);
    assert_eq!(count_all, 6);
    assert!(session.screened_out_codepoints().is_empty());
    let resolved_all = session.resolve_character('材').unwrap();
    assert!(
        resolved_all.style_ref_codepoints().contains(&'标'),
        "unscreened mode includes exact-match component sample"
    );

    // Tightening back to 24 drops '标' again.
    let count_24 = session.rescreen_for_max_len(Some(24));
    assert_eq!(count_24, 5);
    assert_eq!(session.screened_out_codepoints(), &['标']);
}

#[test]
fn conditioning_session_supports_kangxi_exclusions_and_rejects_shortage() {
    let index = synthetic_index();
    let kangxi = KangxiSvgIndex::from_dataset_root(Path::new(KANGXI_ROOT)).unwrap();
    let samples = vec![
        rect_sample('林', 150.0, 100.0, 850.0, 700.0),
        rect_sample('杉', 150.0, 100.0, 850.0, 700.0),
        rect_sample('杆', 150.0, 100.0, 850.0, 700.0),
        rect_sample('休', 150.0, 100.0, 850.0, 700.0),
    ];
    let session = ConditioningSession::new(
        &index,
        None,
        None,
        Some(&kangxi),
        None,
        &samples,
        ConditioningConfig {
            glyph_standard: GlyphStandard::Gb,
            kage_limits: ExpansionLimits::default(),
            ..ConditioningConfig::default()
        },
    );

    let normal = session.resolve_character('\u{7384}').unwrap();
    assert_eq!(normal.content_refs.slots[2].actual_source, ContentRefSource::Kangxi1716);

    let mut extra_excl = BTreeSet::new();
    extra_excl.insert('\u{248E5}');
    let excluded = session
        .resolve_character_excluding('\u{7384}', Some(&extra_excl))
        .unwrap();
    assert_eq!(excluded.content_refs.slots[2].actual_source, ContentRefSource::Kage);
    assert!(excluded.content_refs.slots[2].substituted);

    // Excluding target '林' leaves only 3 eligible candidates -> explicit error.
    let err = session.resolve_character('林').unwrap_err();
    assert!(matches!(
        err,
        GenError::InsufficientStyleReferences {
            available: 3,
            required: 4
        }
    ));
}

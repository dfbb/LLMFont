use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, FillRule, GlyphProvenance, KangxiSvgIndex, Point,
    RawOutline, HAN_ADVANCE_WIDTH,
};
use llmfont_gen::{
    assemble_content_references, load_kangxi_excluded_codepoints, retrieve_style_references,
    ContentRefProviders, ContentRefSource, GenError, StyleReferenceCandidate,
};
use llmfont_kage::{
    extract_skeleton, ExpansionLimits, GlyphStandard, GlyphWikiIndex, IndexDiagnostics, KageStyle,
};

const KANGXI_ROOT: &str = "/Users/dfbb/Sites/apps/LLMFont/tests/kangxi-1716";

fn sample_glyph(ch: char) -> CanonicalGlyph {
    let raw = RawOutline::new(
        Some(ch),
        vec![CubicContour::new(vec![
            CubicSegment::from_line(Point::new(100.0, 0.0), Point::new(100.0, 700.0)),
            CubicSegment::from_line(Point::new(100.0, 700.0), Point::new(700.0, 700.0)),
            CubicSegment::from_line(Point::new(700.0, 700.0), Point::new(700.0, 0.0)),
            CubicSegment::from_line(Point::new(700.0, 0.0), Point::new(100.0, 0.0)),
        ])],
        FillRule::NonZero,
        Some(HAN_ADVANCE_WIDTH),
    );
    CanonicalGlyph::try_new(
        ch,
        raw.contours,
        HAN_ADVANCE_WIDTH,
        GlyphProvenance::SampleGlyph {
            source_id: format!("src-{:04X}", ch as u32),
            rank: 0,
        },
    )
    .expect("valid sample glyph")
}

fn synthetic_kage_index() -> GlyphWikiIndex {
    // Target: 材 = 木(left) + 才(right)
    // Similar: 林 = 木(left) + 木(right), 杉 = 木(left) + 彡(right), 杆 = 木(left) + 干(right), 休 = 亻(left) + 木(right)
    // Dissimilar: 一 = single horizontal stroke
    let entries = vec![
        ("u6728".to_string(), "1:0:0:20:70:180:70$1:0:0:100:20:100:180".to_string()),
        ("u624d".to_string(), "1:0:0:30:60:170:60$1:0:0:110:20:110:180".to_string()),
        ("u5f61".to_string(), "1:0:0:150:40:40:90$1:0:0:150:90:40:140$1:0:0:150:140:40:190".to_string()),
        ("u5e72".to_string(), "1:0:0:30:40:170:40$1:0:0:20:100:180:100$1:0:0:100:40:100:180".to_string()),
        ("u4ebb".to_string(), "1:0:0:140:30:40:120$1:0:0:100:80:100:180".to_string()),
        ("u4e00".to_string(), "1:0:0:20:100:180:100".to_string()),
        ("u6750".to_string(), "99:0:0:10:10:95:190:u6728:0:0:0$99:0:0:100:10:190:190:u624d:0:0:0".to_string()),
        ("u6797".to_string(), "99:0:0:10:10:95:190:u6728:0:0:0$99:0:0:100:10:190:190:u6728:0:0:0".to_string()),
        ("u6749".to_string(), "99:0:0:10:10:95:190:u6728:0:0:0$99:0:0:100:10:190:190:u5f61:0:0:0".to_string()),
        ("u6746".to_string(), "99:0:0:10:10:95:190:u6728:0:0:0$99:0:0:100:10:190:190:u5e72:0:0:0".to_string()),
        ("u4f11".to_string(), "99:0:0:10:10:95:190:u4ebb:0:0:0$99:0:0:100:10:190:190:u6728:0:0:0".to_string()),
        ("u7384".to_string(), "1:0:0:30:40:170:40$1:0:0:100:40:100:170".to_string()),
        ("u248e5".to_string(), "1:0:0:30:40:170:40$1:0:0:100:40:100:170".to_string()),
    ];
    let map: BTreeMap<String, String> = entries.into_iter().collect();
    GlyphWikiIndex::from_entries(map, IndexDiagnostics::default())
}

#[test]
fn style_reference_retrieval_is_deterministic_excludes_target_and_rejects_shortage() {
    let index = synthetic_kage_index();
    let limits = ExpansionLimits::default();
    let target = extract_skeleton(&index, '材', GlyphStandard::Gb, limits).unwrap();

    let candidates: Vec<StyleReferenceCandidate> = ['一', '林', '杉', '杆', '休', '材']
        .into_iter()
        .map(|ch| StyleReferenceCandidate {
            codepoint: ch,
            glyph: sample_glyph(ch),
            skeleton: extract_skeleton(&index, ch, GlyphStandard::Gb, limits).unwrap(),
            artifact_hash: None,
        })
        .collect();

    // Reversed input order must yield identical selection and ranking.
    let mut rev = candidates.clone();
    rev.reverse();

    let sel_a = retrieve_style_references(&target, '材', &candidates).unwrap();
    let sel_b = retrieve_style_references(&target, '材', &rev).unwrap();
    let chars_a: Vec<char> = sel_a.iter().map(|s| s.codepoint).collect();
    let chars_b: Vec<char> = sel_b.iter().map(|s| s.codepoint).collect();
    assert_eq!(chars_a, chars_b, "retrieval must be deterministic");
    assert!(!chars_a.contains(&'材'), "target char must be excluded");
    assert!(!chars_a.contains(&'一'), "unrelated single-stroke char ranks last");
    assert_eq!(chars_a.len(), 4);

    // Fewer than 4 eligible (after excluding target) must fail explicitly, never duplicate.
    let err = retrieve_style_references(&target, '材', &candidates[..3]).unwrap_err();
    match err {
        GenError::InsufficientStyleReferences { available, required } => {
            assert_eq!(required, 4);
            assert!(available < 4);
        }
        other => panic!("expected InsufficientStyleReferences, got {other:?}"),
    }
}

#[test]
fn content_reference_assembly_honors_kangxi_alias_exclusions_and_fallback_order() {
    let index = synthetic_kage_index();
    let kangxi = KangxiSvgIndex::from_dataset_root(Path::new(KANGXI_ROOT)).unwrap();
    let excluded = load_kangxi_excluded_codepoints(Path::new(KANGXI_ROOT)).unwrap();
    // '一' has a real 字头 entry in addition to 部首标题, so it must NOT be excluded.
    assert!(!excluded.contains(&'一'));

    // With only Kangxi + KAGE provided, NotoSerifSc & NotoSansSc slots must deterministically
    // fall back to KAGE (order: NotoSerifSc -> Kage -> NotoSansSc -> Kangxi1716).
    let providers = ContentRefProviders {
        noto_serif_sc: None,
        noto_sans_sc: None,
        kangxi: Some(&kangxi),
        kangxi_excluded: Some(&excluded),
        kage_index: Some(&index),
        kage_standard: GlyphStandard::Gb,
        kage_style: KageStyle::Mincho,
        kage_limits: ExpansionLimits::default(),
    };
    let refs = assemble_content_references('\u{7384}', &providers).unwrap();
    assert_eq!(refs.slots[0].slot_source, ContentRefSource::NotoSerifSc);
    assert_eq!(refs.slots[0].actual_source, ContentRefSource::Kage);
    assert!(refs.slots[0].substituted);
    assert_eq!(refs.slots[1].slot_source, ContentRefSource::NotoSansSc);
    assert_eq!(refs.slots[1].actual_source, ContentRefSource::Kage);
    assert!(refs.slots[1].substituted);
    assert_eq!(refs.slots[2].slot_source, ContentRefSource::Kangxi1716);
    assert_eq!(refs.slots[2].actual_source, ContentRefSource::Kangxi1716);
    assert!(!refs.slots[2].substituted);
    assert_eq!(refs.slots[3].slot_source, ContentRefSource::Kage);
    assert_eq!(refs.slots[3].actual_source, ContentRefSource::Kage);
    assert!(!refs.slots[3].substituted);
    assert_eq!(refs.substitution_records().len(), 2);

    // Excluding the resolved alias target (U+248E5) from Kangxi forces slot 2 to substitute with KAGE.
    let mut manual_excl = BTreeSet::new();
    manual_excl.insert('\u{248E5}');
    let providers_excl = ContentRefProviders {
        kangxi_excluded: Some(&manual_excl),
        ..providers
    };
    let refs_excl = assemble_content_references('\u{7384}', &providers_excl).unwrap();
    assert_eq!(refs_excl.slots[2].actual_source, ContentRefSource::Kage);
    assert!(refs_excl.slots[2].substituted);

    // All sources absent must return MissingContentReference.
    let empty_providers = ContentRefProviders {
        noto_serif_sc: None,
        noto_sans_sc: None,
        kangxi: None,
        kangxi_excluded: None,
        kage_index: None,
        kage_standard: GlyphStandard::Gb,
        kage_style: KageStyle::Mincho,
        kage_limits: ExpansionLimits::default(),
    };
    assert!(matches!(
        assemble_content_references('玄', &empty_providers),
        Err(GenError::MissingContentReference { codepoint: '玄' })
    ));
}

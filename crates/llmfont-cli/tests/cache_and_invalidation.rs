use std::fs;

use llmfont_cli::{
    CacheKeyInputs, CliError, ContentAddressedCache, GlyphPath, GlyphStage, WorkspaceConfig,
    WorkspaceStore,
};
use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, Point, TargetCharset,
};
use llmfont_kage::GlyphStandard;
use tempfile::tempdir;

fn cfg(standard: GlyphStandard, rule_ver: &str) -> WorkspaceConfig {
    WorkspaceConfig {
        glyph_standard: standard,
        include_cp936_euro: false,
        common_rule_version: rule_ver.into(),
        algorithm_version: "alg-1".into(),
        max_astra_calls: 5,
        astra_model: "gpt-6.3-astra".into(),
    }
}

fn rect_glyph(ch: char) -> CanonicalGlyph {
    let segs = vec![
        CubicSegment::from_line(Point::new(100.0, 100.0), Point::new(100.0, 600.0)),
        CubicSegment::from_line(Point::new(100.0, 600.0), Point::new(600.0, 600.0)),
        CubicSegment::from_line(Point::new(600.0, 600.0), Point::new(600.0, 100.0)),
        CubicSegment::from_line(Point::new(600.0, 100.0), Point::new(100.0, 100.0)),
    ];
    CanonicalGlyph::try_new(
        ch,
        vec![CubicContour::new(segs)],
        1000.0,
        GlyphProvenance::SampleGlyph {
            source_id: "src-1".into(),
            rank: 0,
        },
    )
    .unwrap()
}

#[test]
fn atomic_cache_round_trips_objects_rejects_corruption_and_cleans_orphan_tmp_files() {
    let dir = tempdir().unwrap();
    let cache = ContentAddressedCache::new(dir.path());
    let g = rect_glyph('永');

    let digest = cache.put_json(&g).unwrap();
    assert_eq!(digest.len(), 64);
    assert!(cache.exists(&digest));
    let round_tripped: CanonicalGlyph = cache.get_json(&digest).unwrap();
    assert_eq!(round_tripped, g);

    // Path traversal digests must be rejected.
    let err = cache.get_bytes("../workspace.sqlite").unwrap_err();
    assert!(matches!(err, CliError::Input(_)));

    // Orphan temp files from interrupted writes are cleaned without harming committed objects.
    let shard_dir = dir.path().join("objects").join(&digest[..2]);
    let orphan = shard_dir.join(format!(".{digest}.tmp.999.0"));
    fs::write(&orphan, b"partial").unwrap();
    let removed = cache.recover_orphans().unwrap();
    assert_eq!(removed, 1);
    assert!(!orphan.exists());
    assert_eq!(cache.get_json::<CanonicalGlyph>(&digest).unwrap(), g);

    // Corrupting stored object bytes must fail integrity check on read.
    let obj_path = shard_dir.join(&digest);
    fs::write(&obj_path, b"corrupted payload").unwrap();
    let err = cache.get_bytes(&digest).unwrap_err();
    assert!(matches!(err, CliError::CacheCorrupt { .. }));
}

#[test]
fn cache_key_changes_when_any_input_model_shard_standard_or_rule_version_changes() {
    let base = CacheKeyInputs {
        input_hash: "in-1".into(),
        upstream_hashes: vec!["b".into(), "a".into()],
        model_hashes: vec!["shard2".into(), "shard1".into()],
        algorithm_version: "alg-1".into(),
        glyph_standard: GlyphStandard::Gb,
        common_rule_version: "rule-1".into(),
    };
    let reordered = CacheKeyInputs {
        upstream_hashes: vec!["a".into(), "b".into()],
        model_hashes: vec!["shard1".into(), "shard2".into()],
        ..base.clone()
    };
    assert_eq!(base.compute_key(), reordered.compute_key());

    let diff_standard = CacheKeyInputs {
        glyph_standard: GlyphStandard::Traditional,
        ..base.clone()
    };
    let diff_rule = CacheKeyInputs {
        common_rule_version: "rule-2".into(),
        ..base.clone()
    };
    let diff_shard = CacheKeyInputs {
        model_hashes: vec!["shard1".into(), "shard2-modified".into()],
        ..base.clone()
    };
    let diff_alg = CacheKeyInputs {
        algorithm_version: "alg-2".into(),
        ..base.clone()
    };
    let base_k = base.compute_key();
    assert_ne!(base_k, diff_standard.compute_key());
    assert_ne!(base_k, diff_rule.compute_key());
    assert_ne!(base_k, diff_shard.compute_key());
    assert_ne!(base_k, diff_alg.compute_key());
}

#[test]
fn selective_invalidation_resets_only_affected_glyph_and_downstream_dependents() {
    let dir = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let cache = ContentAddressedCache::new(dir.path().join("cache"));
    let mut store = WorkspaceStore::open_writer(dir.path(), &cfg(GlyphStandard::Gb, "v1")).unwrap();

    for (ch, path) in [
        ('一', GlyphPath::Sample),
        ('永', GlyphPath::Sample),
        ('中', GlyphPath::Missing),
        ('田', GlyphPath::Missing),
    ] {
        store.init_glyph(ch, path, &charset, "in", "m1").unwrap();
        let intermediate = match path {
            GlyphPath::Sample => GlyphStage::SampleExtracted,
            GlyphPath::Missing => GlyphStage::GeneratedAudited,
        };
        store.transition_glyph(ch, intermediate, None, None, None, None).unwrap();
        store
            .record_accepted_glyph(&cache, ch, &rect_glyph(ch), &format!("k-{ch}"), None)
            .unwrap();
    }
    store.set_dependencies('中', &['一']).unwrap();
    store.set_dependencies('田', &['永']).unwrap();

    // Replacing Sample Glyph '一' invalidates '一' and dependent '中', NOT '永' or '田'.
    let invalidated = store.invalidate_glyph_and_dependents('一', "sample replaced").unwrap();
    assert_eq!(invalidated, 2);
    assert_eq!(store.get_glyph('一').unwrap().unwrap().stage, GlyphStage::Pending);
    assert_eq!(store.get_glyph('中').unwrap().unwrap().stage, GlyphStage::Pending);
    assert_eq!(store.get_glyph('永').unwrap().unwrap().stage, GlyphStage::Accepted);
    assert_eq!(store.get_glyph('田').unwrap().unwrap().stage, GlyphStage::Accepted);
    assert!(store.load_cached_glyph(&cache, '永').unwrap().is_some());

    // Changing --glyph-standard or common_rule_version invalidates only stale entries.
    drop(store);
    let mut reopened =
        WorkspaceStore::open_writer(dir.path(), &cfg(GlyphStandard::Traditional, "v2")).unwrap();
    let stale_count = reopened.invalidate_stale_config().unwrap();
    assert_eq!(stale_count, 2); // '永' and '田' were accepted under gb/v1
    assert_eq!(reopened.get_glyph('永').unwrap().unwrap().stage, GlyphStage::Pending);
    assert_eq!(reopened.get_glyph('田').unwrap().unwrap().stage, GlyphStage::Pending);
}

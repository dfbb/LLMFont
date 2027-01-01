use std::fs;

use llmfont_cli::{
    CacheKeyInputs, CliError, GlyphPath, GlyphStage, WorkspaceOverrides, WorkspaceSession,
};
use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, Point, TargetCharset,
};
use llmfont_kage::GlyphStandard;
use tempfile::tempdir;

fn overrides(standard: GlyphStandard, rule_ver: &str) -> WorkspaceOverrides {
    WorkspaceOverrides {
        glyph_standard: Some(standard),
        include_cp936_euro: Some(false),
        common_rule_version: Some(rule_ver.into()),
        algorithm_version: Some("alg-1".into()),
        max_astra_calls: Some(5),
        astra_model: Some("gpt-6.3-astra".into()),
        ..WorkspaceOverrides::default()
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
fn session_round_trips_objects_rejects_corruption_and_cleans_orphan_tmp_files() {
    let dir = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let g = rect_glyph('永');

    let digest = {
        let mut session =
            WorkspaceSession::open_writer(dir.path(), overrides(GlyphStandard::Gb, "v1")).unwrap();
        session
            .init_glyph('永', GlyphPath::Sample, &charset, "in", "m1")
            .unwrap();
        session
            .transition_glyph('永', GlyphStage::SampleExtracted, None, None, None, None)
            .unwrap();
        let d = session
            .record_accepted_glyph('永', &g, "k-y", Some(0.9))
            .unwrap();
        assert_eq!(d.len(), 64);
        assert_eq!(session.load_cached_glyph('永').unwrap(), Some(g.clone()));
        d
    };

    // Plant an orphan temp file; reopening WorkspaceSession cleans it without harming objects.
    let shard_dir = dir.path().join("cache/objects").join(&digest[..2]);
    let orphan = shard_dir.join(format!(".{digest}.tmp.999.0"));
    fs::write(&orphan, b"partial").unwrap();

    let session =
        WorkspaceSession::open_writer(dir.path(), WorkspaceOverrides::default()).unwrap();
    assert_eq!(session.recovery_stats().orphan_cache_files_removed, 1);
    assert!(!orphan.exists());
    assert_eq!(session.load_cached_glyph('永').unwrap(), Some(g));

    // Corrupting stored object bytes must fail integrity check on read.
    let obj_path = shard_dir.join(&digest);
    fs::write(&obj_path, b"corrupted payload").unwrap();
    let err = session.load_cached_glyph('永').unwrap_err();
    assert!(matches!(err, CliError::CacheCorrupt { .. }));
}

#[test]
fn cache_key_preserves_upstream_order_while_sorting_model_shards() {
    let base = CacheKeyInputs {
        input_hash: "in-1".into(),
        upstream_hashes: vec!["slot0-a".into(), "slot1-b".into()],
        model_hashes: vec!["shard2".into(), "shard1".into()],
        algorithm_version: "alg-1".into(),
        glyph_standard: GlyphStandard::Gb,
        common_rule_version: "rule-1".into(),
    };
    let reordered_shards = CacheKeyInputs {
        model_hashes: vec!["shard1".into(), "shard2".into()],
        ..base.clone()
    };
    let reordered_upstream = CacheKeyInputs {
        upstream_hashes: vec!["slot1-b".into(), "slot0-a".into()],
        ..base.clone()
    };
    assert_eq!(base.compute_key(), reordered_shards.compute_key());
    assert_ne!(base.compute_key(), reordered_upstream.compute_key());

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
fn selective_invalidation_and_config_override_invalidation_work_transactionally() {
    let dir = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let mut session =
        WorkspaceSession::open_writer(dir.path(), overrides(GlyphStandard::Gb, "v1")).unwrap();

    for (ch, path) in [
        ('一', GlyphPath::Sample),
        ('永', GlyphPath::Sample),
        ('中', GlyphPath::Missing),
        ('田', GlyphPath::Missing),
    ] {
        session
            .init_glyph(ch, path, &charset, "in", "m1")
            .unwrap();
        let intermediate = match path {
            GlyphPath::Sample => GlyphStage::SampleExtracted,
            GlyphPath::Missing => GlyphStage::GeneratedAudited,
        };
        session
            .transition_glyph(ch, intermediate, None, None, None, None)
            .unwrap();
        session
            .record_accepted_glyph(ch, &rect_glyph(ch), &format!("k-{ch}"), None)
            .unwrap();
    }
    session.set_dependencies('中', &['一']).unwrap();
    session.set_dependencies('田', &['永']).unwrap();

    // Replacing Sample Glyph '一' invalidates '一' and dependent '中', NOT '永' or '田'.
    let invalidated = session
        .invalidate_glyph_and_dependents('一', "sample replaced")
        .unwrap();
    assert_eq!(invalidated, 2);
    assert_eq!(
        session.get_glyph('一').unwrap().unwrap().stage,
        GlyphStage::Pending
    );
    assert_eq!(
        session.get_glyph('中').unwrap().unwrap().stage,
        GlyphStage::Pending
    );
    assert_eq!(
        session.get_glyph('永').unwrap().unwrap().stage,
        GlyphStage::Accepted
    );
    assert_eq!(
        session.get_glyph('田').unwrap().unwrap().stage,
        GlyphStage::Accepted
    );
    assert!(session.load_cached_glyph('永').unwrap().is_some());

    // Changing --glyph-standard or common_rule_version invalidates only stale entries atomically on open_writer.
    drop(session);
    let reopened =
        WorkspaceSession::open_writer(dir.path(), overrides(GlyphStandard::Traditional, "v2"))
            .unwrap();
    assert_eq!(reopened.recovery_stats().stale_config_invalidated, 2);
    assert_eq!(
        reopened.get_glyph('永').unwrap().unwrap().stage,
        GlyphStage::Pending
    );
    assert_eq!(
        reopened.get_glyph('田').unwrap().unwrap().stage,
        GlyphStage::Pending
    );
}

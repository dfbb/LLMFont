use llmfont_cli::{
    AstraAuditStatus, AstraPurpose, CliError, GlyphPath, GlyphStage, WorkspaceConfig,
    WorkspaceLock, WorkspaceStore,
};
use llmfont_core::TargetCharset;
use llmfont_kage::GlyphStandard;
use tempfile::tempdir;

fn sample_config(standard: GlyphStandard) -> WorkspaceConfig {
    WorkspaceConfig {
        glyph_standard: standard,
        include_cp936_euro: false,
        common_rule_version: "v1".into(),
        algorithm_version: "alg-1".into(),
        max_astra_calls: 5,
        astra_model: "gpt-6.3-astra".into(),
    }
}

#[test]
fn state_machine_enforces_sample_missing_and_hard_paths_and_rejects_fallback_symbols() {
    let dir = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let mut store = WorkspaceStore::open_writer(dir.path(), &sample_config(GlyphStandard::Gb)).unwrap();

    // Fallback Symbols must never enter the checkpoint DB.
    let err = store
        .init_glyph('A', GlyphPath::Missing, &charset, "in-a", "model-1")
        .unwrap_err();
    assert!(matches!(err, CliError::Input(_)));

    // Sample path: Pending -> SampleExtracted -> Accepted
    store
        .init_glyph('一', GlyphPath::Sample, &charset, "in-1", "model-1")
        .unwrap();
    store
        .transition_glyph('一', GlyphStage::SampleExtracted, None, Some(0.92), None, None)
        .unwrap();
    store
        .transition_glyph('一', GlyphStage::Accepted, Some("k-1"), Some(0.92), None, None)
        .unwrap();

    // Cannot jump backwards from terminal Accepted without explicit invalidation.
    let err = store
        .transition_glyph('一', GlyphStage::Hard, None, None, None, None)
        .unwrap_err();
    assert!(matches!(err, CliError::InvalidTransition { .. }));

    // Sample path fallback to Missing path: Pending -> SampleExtracted -> FallbackToMissing -> GeneratedAudited -> Hard -> Repaired(1..=3) -> Unresolved
    store
        .init_glyph('永', GlyphPath::Sample, &charset, "in-y", "model-1")
        .unwrap();
    store
        .transition_glyph('永', GlyphStage::SampleExtracted, None, None, None, None)
        .unwrap();
    store
        .transition_glyph(
            '永',
            GlyphStage::FallbackToMissing,
            None,
            None,
            None,
            Some("all sample sources unreadable"),
        )
        .unwrap();
    store
        .transition_glyph('永', GlyphStage::GeneratedAudited, None, None, None, None)
        .unwrap();
    store
        .transition_glyph('永', GlyphStage::Hard, None, None, None, None)
        .unwrap();
    // Skipping Repaired(1) straight to Repaired(2) is forbidden.
    let err = store
        .transition_glyph('永', GlyphStage::Repaired(2), None, None, None, None)
        .unwrap_err();
    assert!(matches!(err, CliError::InvalidTransition { .. }));
    store
        .transition_glyph('永', GlyphStage::Repaired(1), None, None, None, None)
        .unwrap();
    store
        .transition_glyph('永', GlyphStage::Repaired(2), None, None, None, None)
        .unwrap();
    store
        .transition_glyph('永', GlyphStage::Repaired(3), None, None, None, None)
        .unwrap();
    // Repaired(4) is out of range.
    let err = store
        .transition_glyph('永', GlyphStage::Repaired(4), None, None, None, None)
        .unwrap_err();
    assert!(matches!(err, CliError::InvalidTransition { .. }));
    store
        .transition_glyph('永', GlyphStage::Unresolved, None, None, None, Some("kept best"))
        .unwrap();

    let cp_y = store.get_glyph('永').unwrap().unwrap();
    assert_eq!(cp_y.path, GlyphPath::Missing);
    assert_eq!(cp_y.stage, GlyphStage::Unresolved);
    assert_eq!(cp_y.error_message.as_deref(), Some("kept best"));
}

#[test]
fn in_progress_recovery_rolls_back_without_refunding_reserved_astra_budget() {
    let dir = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let mut store = WorkspaceStore::open_writer(dir.path(), &sample_config(GlyphStandard::Gb)).unwrap();

    store
        .init_glyph('中', GlyphPath::Missing, &charset, "in-z", "model-1")
        .unwrap();
    store
        .transition_glyph('中', GlyphStage::GeneratedAudited, None, None, None, None)
        .unwrap();
    store
        .transition_glyph('中', GlyphStage::Hard, None, None, None, None)
        .unwrap();
    store.mark_in_progress('中', true).unwrap();

    let audit_id = store
        .reserve_astra_call(AstraPurpose::HardGlyph, &['中'], "diagnosis")
        .unwrap();
    let budget = store.astra_budget().unwrap();
    assert_eq!(budget.max_calls, 5);
    assert_eq!(budget.reserved_calls, 1);

    // Re-opening simulates process restart after crash:
    drop(store);
    let mut reopened = WorkspaceStore::open_writer(dir.path(), &sample_config(GlyphStandard::Gb)).unwrap();
    let recovered = reopened.recover_in_progress().unwrap();
    assert_eq!(recovered, 1);

    let cp = reopened.get_glyph('中').unwrap().unwrap();
    assert_eq!(cp.stage, GlyphStage::Hard);
    assert!(!cp.in_progress);

    // Astra budget MUST NOT be refunded on crash recovery.
    let budget_after = reopened.astra_budget().unwrap();
    assert_eq!(budget_after.reserved_calls, 1);

    let audit = reopened.get_astra_audit(audit_id).unwrap().unwrap();
    assert_eq!(audit.status, AstraAuditStatus::Reserved);

    reopened.fail_astra_audit(audit_id, AstraAuditStatus::Timeout, "timed out").unwrap();
    assert_eq!(reopened.astra_budget().unwrap().reserved_calls, 1);
}

#[test]
fn exclusive_write_lock_rejects_second_writer_while_allowing_concurrent_readonly_status() {
    let dir = tempdir().unwrap();
    let charset = TargetCharset::standard().unwrap();
    let mut store = WorkspaceStore::open_writer(dir.path(), &sample_config(GlyphStandard::Gb)).unwrap();
    store
        .init_glyph('田', GlyphPath::Missing, &charset, "in-t", "model-1")
        .unwrap();
    store
        .transition_glyph('田', GlyphStage::GeneratedAudited, None, None, None, None)
        .unwrap();
    store
        .transition_glyph('田', GlyphStage::Accepted, Some("k-t"), None, None, None)
        .unwrap();

    // Second writer lock MUST fail immediately.
    let lock_err = WorkspaceLock::try_acquire(dir.path()).unwrap_err();
    assert!(matches!(lock_err, CliError::WorkspaceLocked { .. }));

    // Concurrent read-only open MUST succeed while writer holds lock.
    let reader = WorkspaceStore::open_readonly(dir.path()).unwrap();
    let snap = reader.status_snapshot(&charset).unwrap();
    assert_eq!(snap.total_han, 21_003);
    assert_eq!(snap.stage_counts.accepted, 1);
    assert_eq!(snap.astra_budget.max_calls, 5);
    assert_eq!(snap.astra_budget.remaining_calls(), 5);
}

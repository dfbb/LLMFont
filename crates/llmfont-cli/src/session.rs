use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use llmfont_core::{CanonicalGlyph, TargetCharset};
use llmfont_gen::PROMOTION_STATUS_KEY;
use llmfont_gen::PROMOTION_PROMOTED;
use llmfont_kage::{extract_skeleton, ExpansionLimits, GlyphStandard, GlyphWikiIndex, StructuralSkeleton};
use llmfont_mlx::SafetensorsAsset;
use llmfont_qa::{
    audit_sample_glyph_warning_only, AstraPurpose, QualityGateConfig, QualityGateOutcome,
    QualityGateResolution, StyleStats,
};
use llmfont_vec::SampleExtractionOutcome;

use crate::assets::EXTENDED_VAE_ASSET_PREFIX;
use crate::cache::ContentAddressedCache;
use crate::error::{CliError, CliResult};
use crate::store::{
    AssetRecord, AstraAuditRecord, AstraAuditStatus, AstraBudgetSnapshot, FailedSampleCommit,
    GlyphCheckpoint, GlyphPath, GlyphStage, RecoveryStats, SampleOutcomeCommit, StatusSnapshot,
    WorkspaceConfig, WorkspaceOverrides, WorkspaceStore,
};

/// Result of checking whether a Sample Glyph can be reused from cache or needs extraction.
#[derive(Debug)]
pub enum SamplePrepAction {
    ReuseAccepted(CanonicalGlyph),
    ReuseFallbackToMissing,
    NeedsExtraction,
}

/// Consolidated output of atomic Stage 1 finalization (`commit_stage1_atomic` + `StyleStats`
/// + `audit_sample_glyph_warning_only` + merged warnings).
#[derive(Debug, Clone)]
pub struct Stage1FinalizeReport {
    pub committed: Vec<(char, Option<CanonicalGlyph>)>,
    pub confirmed_sample_glyphs: BTreeMap<char, CanonicalGlyph>,
    pub style_stats: StyleStats,
    pub sample_warnings: Vec<(char, Vec<String>)>,
    pub artifact_hashes: BTreeMap<char, String>,
}

/// Deep transactional workspace facade unifying `WorkspaceLock`, SQLite checkpoints,
/// content-addressed artifact storage, config merging, startup recovery, and Astra budgeting.
pub struct WorkspaceSession {
    store: WorkspaceStore,
    cache: ContentAddressedCache,
    config: WorkspaceConfig,
    recovery: RecoveryStats,
}

impl WorkspaceSession {
    /// Acquire the exclusive writer lock, open SQLite, merge optional CLI overrides onto persisted
    /// config, recover interrupted/intermediate checkpoints, invalidate stale config versions in
    /// one `IMMEDIATE` transaction, and remove orphan temp cache files.
    pub fn open_writer(
        work_dir: impl AsRef<Path>,
        overrides: WorkspaceOverrides,
    ) -> CliResult<Self> {
        let dir = work_dir.as_ref();
        let (store, config, mut recovery) =
            WorkspaceStore::open_writer_with_overrides(dir, &overrides)?;
        let cache = ContentAddressedCache::new(dir.join("cache"));
        recovery.orphan_cache_files_removed = cache.recover_orphans()?;
        Ok(Self {
            store,
            cache,
            config,
            recovery,
        })
    }

    /// Open an existing workspace strictly read-only without acquiring the writer lock.
    pub fn open_readonly(work_dir: impl AsRef<Path>) -> CliResult<Self> {
        let dir = work_dir.as_ref();
        let (store, config) = WorkspaceStore::open_readonly(dir)?;
        let cache = ContentAddressedCache::new(dir.join("cache"));
        Ok(Self {
            store,
            cache,
            config,
            recovery: RecoveryStats::default(),
        })
    }

    pub fn work_dir(&self) -> &Path {
        self.store.work_dir()
    }

    pub fn config(&self) -> &WorkspaceConfig {
        &self.config
    }

    pub fn recovery_stats(&self) -> RecoveryStats {
        self.recovery
    }

    pub fn charset(&self) -> CliResult<TargetCharset> {
        Ok(TargetCharset::with_cp936_euro(
            self.config.include_cp936_euro,
        )?)
    }

    pub fn status_snapshot(&self, charset: &TargetCharset) -> CliResult<StatusSnapshot> {
        self.store.status_snapshot(charset)
    }

    pub fn get_glyph(&self, ch: char) -> CliResult<Option<GlyphCheckpoint>> {
        self.store.get_glyph(ch)
    }

    pub fn init_glyph(
        &mut self,
        ch: char,
        path: GlyphPath,
        charset: &TargetCharset,
        input_hash: &str,
        model_hash: &str,
    ) -> CliResult<()> {
        self.store
            .init_glyph(ch, path, charset, input_hash, model_hash)
    }

    pub fn transition_glyph(
        &mut self,
        ch: char,
        next_stage: GlyphStage,
        cache_key: Option<&str>,
        sample_score: Option<f64>,
        provenance_json: Option<&str>,
        error_message: Option<&str>,
    ) -> CliResult<()> {
        self.store.transition_glyph(
            ch,
            next_stage,
            cache_key,
            sample_score,
            provenance_json,
            error_message,
        )
    }

    pub fn mark_in_progress(&mut self, ch: char, in_progress: bool) -> CliResult<()> {
        self.store.mark_in_progress(ch, in_progress)
    }

    pub fn set_dependencies(&mut self, dependent: char, refs: &[char]) -> CliResult<()> {
        self.store.set_dependencies(dependent, refs)
    }

    pub fn invalidate_glyph_and_dependents(
        &mut self,
        root: char,
        reason: &str,
    ) -> CliResult<usize> {
        self.store.invalidate_glyph_and_dependents(root, reason)
    }

    pub fn invalidate_glyph_and_dependents_with_path(
        &mut self,
        root: char,
        new_root_path: Option<GlyphPath>,
        reason: &str,
    ) -> CliResult<usize> {
        self.store
            .invalidate_glyph_and_dependents_with_path(root, new_root_path, reason)
    }

    pub fn record_accepted_glyph(
        &mut self,
        ch: char,
        glyph: &CanonicalGlyph,
        cache_key: &str,
        sample_score: Option<f64>,
    ) -> CliResult<String> {
        self.store
            .record_accepted_glyph(&self.cache, ch, glyph, cache_key, sample_score)
    }

    pub fn record_terminal_glyph(
        &mut self,
        ch: char,
        glyph: &CanonicalGlyph,
        stage: GlyphStage,
        cache_key: &str,
        sample_score: Option<f64>,
        error_message: Option<&str>,
    ) -> CliResult<String> {
        self.store.record_terminal_glyph(
            &self.cache,
            ch,
            glyph,
            stage,
            cache_key,
            sample_score,
            error_message,
        )
    }

    pub fn load_cached_glyph(&self, ch: char) -> CliResult<Option<CanonicalGlyph>> {
        self.store.load_cached_glyph(&self.cache, ch)
    }

    pub fn load_all_accepted_sample_glyphs(&self) -> CliResult<Vec<(char, CanonicalGlyph)>> {
        self.store.load_all_accepted_sample_glyphs(&self.cache)
    }

    pub fn load_sample_artifact_hashes(&self) -> CliResult<BTreeMap<char, String>> {
        self.store.load_sample_artifact_hashes()
    }

    pub fn load_all_sample_warnings(&self) -> CliResult<Vec<(char, Vec<String>)>> {
        self.store.load_all_sample_warnings()
    }

    /// Atomically finalize Stage 1: compute workspace-wide [`StyleStats`] once across all
    /// confirmed **Sample Glyphs** (reused + newly accepted), run
    /// [`audit_sample_glyph_warning_only`] on newly accepted glyphs, merge prior extraction
    /// failures and external manifest warnings (e.g. `DuplicatePrimary`) without overwriting,
    /// and commit failed groups, extracted outcomes, and warnings in ONE SQLite `IMMEDIATE`
    /// transaction.
    #[allow(clippy::too_many_arguments)]
    pub fn finalize_stage1_samples(
        &mut self,
        charset: &TargetCharset,
        existing_confirmed: &BTreeMap<char, CanonicalGlyph>,
        failed_groups: &[FailedSampleCommit],
        outcomes: &[SampleOutcomeCommit],
        extra_warnings_by_char: &BTreeMap<char, Vec<String>>,
        gw_index: &GlyphWikiIndex,
        glyph_standard: GlyphStandard,
        limits: ExpansionLimits,
        qa_cfg: &QualityGateConfig,
    ) -> CliResult<Stage1FinalizeReport> {
        let mut confirmed_sample_glyphs = existing_confirmed.clone();
        for item in outcomes {
            match &item.outcome {
                SampleExtractionOutcome::Accepted(sample) => {
                    confirmed_sample_glyphs.insert(item.ch, sample.glyph.clone());
                }
                SampleExtractionOutcome::FallbackToMissing { .. } => {
                    confirmed_sample_glyphs.remove(&item.ch);
                }
            }
        }
        for failed in failed_groups {
            confirmed_sample_glyphs.remove(&failed.ch);
        }

        let mut style_skeletons: BTreeMap<char, StructuralSkeleton> = BTreeMap::new();
        for (&ch, glyph) in &confirmed_sample_glyphs {
            if let Ok(skel) = extract_skeleton(gw_index, glyph.codepoint(), glyph_standard, limits)
            {
                style_skeletons.insert(ch, skel);
            }
        }
        let style_stat_refs: Vec<(&CanonicalGlyph, Option<&StructuralSkeleton>)> =
            confirmed_sample_glyphs
                .iter()
                .map(|(ch, g)| (g, style_skeletons.get(ch)))
                .collect();
        let style_stats = if style_stat_refs.is_empty() {
            StyleStats::default()
        } else {
            StyleStats::from_samples(&style_stat_refs)
        };

        let mut outcome_chars = BTreeSet::new();
        let mut finalized_outcomes = Vec::with_capacity(outcomes.len());
        for item in outcomes {
            outcome_chars.insert(item.ch);
            let warnings = match &item.outcome {
                SampleExtractionOutcome::Accepted(sample) => {
                    let audit = audit_sample_glyph_warning_only(
                        &sample.glyph,
                        style_skeletons.get(&item.ch),
                        &style_stats,
                        qa_cfg,
                    )?;
                    let mut merged: Vec<String> =
                        audit.warnings.iter().map(|w| w.message.clone()).collect();
                    merged.extend(item.warnings.iter().cloned());
                    if let Some(extra) = extra_warnings_by_char.get(&item.ch) {
                        merged.extend(extra.iter().cloned());
                    }
                    merged
                }
                SampleExtractionOutcome::FallbackToMissing { .. } => Vec::new(),
            };
            finalized_outcomes.push(SampleOutcomeCommit {
                ch: item.ch,
                sample_key: item.sample_key.clone(),
                outcome: item.outcome.clone(),
                winning_score: item.winning_score,
                warnings,
            });
        }

        let reused_warning_updates: Vec<(char, Vec<String>)> = extra_warnings_by_char
            .iter()
            .filter(|(ch, msgs)| {
                !msgs.is_empty()
                    && !outcome_chars.contains(ch)
                    && confirmed_sample_glyphs.contains_key(ch)
            })
            .map(|(ch, msgs)| (*ch, msgs.clone()))
            .collect();

        let committed = self.store.commit_stage1_atomic(
            &self.cache,
            charset,
            failed_groups,
            &finalized_outcomes,
            &reused_warning_updates,
        )?;
        let sample_warnings = self.store.load_all_sample_warnings()?;
        let artifact_hashes = self.store.load_sample_artifact_hashes()?;

        Ok(Stage1FinalizeReport {
            committed,
            confirmed_sample_glyphs,
            style_stats,
            sample_warnings,
            artifact_hashes,
        })
    }

    pub fn has_valid_missing_cache(&self, ch: char, eff_key: &str) -> CliResult<bool> {
        self.store.has_valid_missing_cache(&self.cache, ch, eff_key)
    }

    pub fn load_compilable_glyphs(&self) -> CliResult<(Vec<CanonicalGlyph>, usize)> {
        self.store.load_compilable_glyphs(&self.cache)
    }

    pub fn confirmed_sample_codepoints(&self) -> CliResult<BTreeSet<char>> {
        self.store.confirmed_sample_codepoints()
    }

    pub fn cleared_routine_codepoints(&self) -> CliResult<BTreeSet<char>> {
        self.store.cleared_routine_codepoints()
    }

    pub fn get_asset(&self, asset_id: &str) -> CliResult<Option<AssetRecord>> {
        self.store.get_asset(asset_id)
    }

    pub fn record_asset(&mut self, asset: &AssetRecord) -> CliResult<()> {
        self.store.record_asset(asset)
    }

    /// Resolve `--extended-vae` explicitly, or auto-discover the highest promoted `512`/`1024`
    /// extended VAE registered in workspace assets (falling back cleanly to `None` -> 256).
    pub fn resolve_promoted_extended_vae_path(
        &self,
        explicit: Option<&Path>,
    ) -> CliResult<Option<PathBuf>> {
        if let Some(path) = explicit {
            return Ok(Some(path.to_path_buf()));
        }
        let mut best: Option<(usize, PathBuf)> = None;
        for rec in self.store.list_assets_by_prefix(EXTENDED_VAE_ASSET_PREFIX)? {
            let p = PathBuf::from(&rec.path);
            if !p.is_file() {
                continue;
            }
            let Ok(asset) = SafetensorsAsset::open(&p) else {
                continue;
            };
            let meta = asset.metadata();
            if meta.get(PROMOTION_STATUS_KEY).map(String::as_str) != Some(PROMOTION_PROMOTED) {
                continue;
            }
            let Some(max_len) = meta.get("max_len").and_then(|s| s.parse::<usize>().ok()) else {
                continue;
            };
            if max_len <= 256 {
                continue;
            }
            if best.as_ref().is_none_or(|(cur, _)| max_len > *cur) {
                best = Some((max_len, p));
            }
        }
        Ok(best.map(|(_, p)| p))
    }

    /// Check cache/checkpoint state for a Sample Glyph and prepare SQLite for extraction on miss.
    pub fn check_or_prepare_sample(
        &mut self,
        ch: char,
        charset: &TargetCharset,
        input_hash: &str,
        sample_key: &str,
        model_id: &str,
    ) -> CliResult<SamplePrepAction> {
        let existing = self.store.get_glyph(ch)?;
        let needs_extract = match &existing {
            None => true,
            Some(cp) => {
                let input_changed = cp.input_hash.as_deref() != Some(input_hash);
                let key_changed = cp.cache_key.as_deref() != Some(sample_key);
                if input_changed || cp.path == GlyphPath::Missing {
                    let _ = self.store.invalidate_glyph_and_dependents_with_path(
                        ch,
                        Some(GlyphPath::Sample),
                        "sample image added/replaced",
                    )?;
                    true
                } else if cp.stage == GlyphStage::FallbackToMissing {
                    false
                } else {
                    cp.stage == GlyphStage::Pending || key_changed
                }
            }
        };

        if !needs_extract {
            if let Some(ref cp) = existing {
                if cp.stage == GlyphStage::Accepted && cp.path == GlyphPath::Sample {
                    if let Some(g) = self.store.load_cached_glyph(&self.cache, ch)? {
                        return Ok(SamplePrepAction::ReuseAccepted(g));
                    }
                } else if matches!(cp.stage, GlyphStage::FallbackToMissing)
                    || (cp.path == GlyphPath::Missing && cp.error_message.is_some())
                {
                    return Ok(SamplePrepAction::ReuseFallbackToMissing);
                }
            }
        }

        if existing.is_none() {
            self.store
                .init_glyph(ch, GlyphPath::Sample, charset, input_hash, model_id)?;
        } else {
            self.store.update_input_hash(ch, input_hash)?;
        }
        Ok(SamplePrepAction::NeedsExtraction)
    }

    /// Check cache/checkpoint state for a Missing Glyph and prepare dependencies on miss.
    /// Returns `true` when the cached glyph can be reused and generation should be skipped.
    pub fn check_or_prepare_missing(
        &mut self,
        ch: char,
        charset: &TargetCharset,
        eff_key: &str,
        ref_cps: &[char],
        model_id: &str,
    ) -> CliResult<bool> {
        if let Some(cp) = self.store.get_glyph(ch)? {
            if matches!(cp.stage, GlyphStage::Accepted | GlyphStage::Unresolved)
                && cp.cache_key.as_deref() == Some(eff_key)
                && self.store.load_cached_glyph(&self.cache, ch)?.is_some()
            {
                return Ok(true);
            }
            if matches!(cp.stage, GlyphStage::Accepted | GlyphStage::Unresolved)
                && cp.cache_key.as_deref() != Some(eff_key)
            {
                let _ = self
                    .store
                    .invalidate_glyph_and_dependents(ch, "cache key changed")?;
            }
        } else {
            self.store
                .init_glyph(ch, GlyphPath::Missing, charset, "missing", model_id)?;
        }
        self.store.set_dependencies(ch, ref_cps)?;
        Ok(false)
    }

    /// Commit the terminal outcome of `llmfont_qa::run_quality_gate` into cache and SQLite.
    pub fn commit_missing_outcome(
        &mut self,
        ch: char,
        eff_key: &str,
        outcome: &QualityGateOutcome,
    ) -> CliResult<()> {
        self.store
            .transition_glyph(ch, GlyphStage::GeneratedAudited, None, None, None, None)?;
        match outcome.resolution {
            QualityGateResolution::RoutineCleared => {
                let glyph = outcome.final_glyph.as_ref().ok_or_else(|| {
                    CliError::Input(format!(
                        "RoutineCleared outcome missing glyph for U+{:04X}",
                        ch as u32
                    ))
                })?;
                self.store
                    .record_accepted_glyph(&self.cache, ch, glyph, eff_key, None)?;
            }
            QualityGateResolution::Repaired
            | QualityGateResolution::BestEffortAccepted
            | QualityGateResolution::Unresolved => {
                self.store
                    .transition_glyph(ch, GlyphStage::Hard, None, None, None, None)?;
                for r in 1..=outcome.repair_rounds_used.min(3) {
                    self.store.transition_glyph(
                        ch,
                        GlyphStage::Repaired(r),
                        None,
                        None,
                        None,
                        None,
                    )?;
                }
                match (outcome.resolution, outcome.final_glyph.as_ref()) {
                    (QualityGateResolution::Repaired, Some(glyph)) => {
                        self.store
                            .record_accepted_glyph(&self.cache, ch, glyph, eff_key, None)?;
                    }
                    (QualityGateResolution::BestEffortAccepted, Some(glyph)) => {
                        let reason = outcome
                            .warnings
                            .last()
                            .map(String::as_str)
                            .unwrap_or("retained best valid candidate after repair");
                        self.store.record_terminal_glyph(
                            &self.cache,
                            ch,
                            glyph,
                            GlyphStage::Unresolved,
                            eff_key,
                            None,
                            Some(reason),
                        )?;
                    }
                    _ => {
                        let reason = outcome
                            .warnings
                            .last()
                            .map(String::as_str)
                            .unwrap_or("repair produced no valid glyph");
                        self.store.transition_glyph(
                            ch,
                            GlyphStage::Failed,
                            None,
                            None,
                            None,
                            Some(reason),
                        )?;
                    }
                }
            }
        }
        Ok(())
    }

    pub fn astra_budget(&self) -> CliResult<AstraBudgetSnapshot> {
        self.store.astra_budget()
    }

    pub fn list_astra_audits(&self) -> CliResult<Vec<AstraAuditRecord>> {
        self.store.list_astra_audits()
    }

    pub fn get_astra_audit(&self, audit_id: i64) -> CliResult<Option<AstraAuditRecord>> {
        self.store.get_astra_audit(audit_id)
    }

    pub fn reserve_astra_call(
        &mut self,
        purpose: AstraPurpose,
        codepoints: &[char],
        model_id: &str,
        contact_sheet_sha256: Option<&str>,
        note: &str,
    ) -> CliResult<i64> {
        self.store.reserve_astra_call_with_model_and_sheet(
            purpose,
            codepoints,
            model_id,
            contact_sheet_sha256,
            note,
        )
    }

    pub fn commit_astra_audit(
        &mut self,
        audit_id: i64,
        response_json: &str,
        verdict: &str,
        disposition: &str,
    ) -> CliResult<()> {
        self.store
            .commit_astra_audit_with_verdict(audit_id, response_json, verdict, disposition)
    }

    pub fn fail_astra_audit(
        &mut self,
        audit_id: i64,
        status: AstraAuditStatus,
        error_message: &str,
    ) -> CliResult<()> {
        self.store
            .fail_astra_audit(audit_id, status, error_message)
    }

    pub fn find_committed_astra_audit(
        &self,
        purpose: AstraPurpose,
        codepoints: &[char],
        contact_sheet_sha256: &str,
    ) -> CliResult<Option<AstraAuditRecord>> {
        self.store
            .find_committed_astra_audit(purpose, codepoints, contact_sheet_sha256)
    }
}

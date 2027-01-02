use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use llmfont_core::{CanonicalGlyph, GlyphProvenance, KangxiSvgIndex, TargetCharset};
use llmfont_gen::{
    load_kangxi_excluded_codepoints, CompressionConfig, ConditioningConfig, ConditioningSession,
    GenError, MissingGlyphSynthesizer, ResolvedConditioning, SamplingConfig, SynthesisOutcome,
    SynthesisParams, NUM_REFERENCES,
};
use llmfont_img::{
    ingest_ranked_samples, ImgError, ManifestDiagnosticKind, PreprocessConfig, QualityWeights,
    SampleIngestionRequest, SampleSource,
};
use llmfont_kage::{ExpansionLimits, GlyphStandard, GlyphWikiIndex, KageStyle};
use llmfont_mlx::{clear_cache, memory_stats};
use llmfont_pathops::CleanupConfig;
use llmfont_qa::{
    run_quality_gate, ExecutorFailure, MissingGlyphExecutor, QaError, QualityGateConfig,
    QualityGateRequest, RepairRequest,
};
use llmfont_ttf::{deliver_ttf_to_file, DeliveryOptions, FontMetadata, StylePairing};
use llmfont_vec::{
    HybridPolicyConfig, SampleExtractionOutcome, SampleGlyphExtractor, StarVectorGenConfig,
    StarVectorProvider, VectorizeConfig, VectorizeMode,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::assets::{
    verify_and_load_noto_bundle, verify_offline_preflight_for_mode, GLYPHWIKI_ASSET_ID,
    STARVECTOR_ASSET_ID,
};
use crate::astra::{
    validate_astra_model, BudgetedAstraGate, CodexAstraConfig, CodexTransport,
    SubprocessCodexAdapter,
};
use crate::cache::{atomic_write_bytes, sha256_file_streaming, CacheKeyInputs};
use crate::cli::{BuildArgs, BuildStage, VectorizerChoice};
use crate::commands::parse_char_list;
use crate::error::{CliError, CliResult, ExitCode};
use crate::session::{SamplePrepAction, WorkspaceSession};
use crate::store::{
    AssetRecord, AstraAuditRecord, AstraBudgetSnapshot, FailedSampleCommit, SampleOutcomeCommit,
    WorkspaceOverrides,
};
use crate::synth_launch::{
    load_synthesizer, probe_codec_max_len, resolve_synthesizer_target, SynthesizerLaunchRequest,
};

pub const EXCLUDED_MODELS: [&str; 2] = [
    "fontdiffuser (excluded in default build; non-commercial opt-in via --features fontdiffuser)",
    "flowvecfont-str-xl (excluded: no Unicode codepoint -> character_idx mapping table)",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SampleWarningSummary {
    pub codepoint: String,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeliveryReport {
    pub output_ttf: String,
    pub glyph_standard: GlyphStandard,
    pub total_target_han: usize,
    pub total_target_fallback: usize,
    pub compiled_han: usize,
    pub compiled_fallback: usize,
    pub fallback_sources_count: usize,
    pub sample_count: usize,
    pub fallback_to_missing_count: usize,
    pub generated_count: usize,
    pub component_assembled_count: usize,
    pub brush_fallback_count: usize,
    pub unresolved_count: usize,
    pub failed_count: usize,
    pub japan_fallbacks: Vec<String>,
    #[serde(default)]
    pub stage3_fallback_codepoints: Vec<String>,
    pub unresolved_codepoints: Vec<String>,
    pub sample_warnings: Vec<SampleWarningSummary>,
    pub provenance_counts: BTreeMap<String, usize>,
    pub astra_budget: AstraBudgetSnapshot,
    pub astra_audit_count: usize,
    pub assets: Vec<AssetRecord>,
    pub excluded_models: Vec<String>,
    pub max_cu2qu_error: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QaReviewReport {
    pub unresolved_codepoints: Vec<String>,
    pub sample_warnings: Vec<SampleWarningSummary>,
    pub common_rule_flagged_codepoints: Vec<String>,
    #[serde(default)]
    pub stage3_fallback_codepoints: Vec<String>,
    pub astra_audits: Vec<AstraAuditRecord>,
}

const TIER1_MICRO_BATCH_SIZE: usize = 8;
const MIN_STYLE_POOL_SUPPLEMENT_TARGET: usize = 8;

struct SynthesizerExecutor<'a> {
    synth: &'a mut dyn MissingGlyphSynthesizer,
    cond: &'a ResolvedConditioning,
    session: &'a ConditioningSession<'a>,
    params: &'a SynthesisParams,
    prefetched_initial: Option<Result<SynthesisOutcome, GenError>>,
    used_stage3_fallback: bool,
    used_japan_fallback: bool,
    fatal_error: Option<CliError>,
}

impl MissingGlyphExecutor for SynthesizerExecutor<'_> {
    fn synthesize_initial(
        &mut self,
        _codepoint: char,
        seed: u64,
    ) -> Result<CanonicalGlyph, ExecutorFailure> {
        let res = if let Some(prefetched) = self.prefetched_initial.take() {
            prefetched
        } else {
            let params = SynthesisParams {
                seed,
                sampling: SamplingConfig {
                    seed,
                    ..self.params.sampling
                },
                ..*self.params
            };
            self.synth.synthesize(self.cond, self.session, &params)
        };
        match res {
            Ok(outcome) => {
                self.used_stage3_fallback |= outcome.used_stage3_fallback;
                self.used_japan_fallback |= outcome.used_japan_fallback;
                Ok(outcome.glyph)
            }
            Err(err) => Err(self.classify_gen_error(err)),
        }
    }

    fn execute_repair(
        &mut self,
        request: &RepairRequest<'_>,
    ) -> Result<CanonicalGlyph, ExecutorFailure> {
        match self
            .synth
            .execute_repair(self.cond, self.session, self.params, &request.action)
        {
            Ok(glyph) => Ok(glyph),
            Err(err) => Err(self.classify_gen_error(err)),
        }
    }
}

impl SynthesizerExecutor<'_> {
    fn classify_gen_error(&mut self, err: GenError) -> ExecutorFailure {
        if matches!(err, GenError::SequenceOverflow { .. }) {
            self.used_stage3_fallback = true;
        }
        if matches!(
            err,
            GenError::GenerationFailed(_)
                | GenError::PathOps(_)
                | GenError::InvalidOutline(_)
                | GenError::SequenceOverflow { .. }
        ) {
            ExecutorFailure::Recoverable(err.to_string())
        } else {
            let msg = err.to_string();
            self.fatal_error = Some(CliError::Gen(err));
            ExecutorFailure::Fatal(QaError::InvalidInput(msg))
        }
    }
}

/// Production CLI entrypoint for `llmfont build`: holds `WorkspaceLock` across the entire
/// session, verifies offline assets before loading models, runs Stage 1 lazily with
/// `SampleGlyphExtractor`, releases Stage 1 before Stage 2 loads the synthesizer via
/// `synth_launch`, and delivers the verified `.ttf` through `llmfont_ttf::deliver_ttf_to_file`.
pub fn run_build(args: &BuildArgs) -> CliResult<(DeliveryReport, ExitCode)> {
    let model_id = validate_astra_model(&args.astra_model)?.to_string();
    let mut session = open_build_session(args, &model_id)?;
    let charset = session.charset()?;
    let pairing: StylePairing = session.config().noto_pairing;

    let require_starvector = !matches!(args.vectorizer, VectorizerChoice::Geometric);

    // Verify required offline assets BEFORE loading StarVector / FlowVecFont or preprocessing samples.
    // Geometric mode skips StarVector verification entirely (Perf #1).
    if args.offline {
        verify_offline_preflight_for_mode(&session, pairing, &charset, require_starvector)?;
    }

    let sv_rec = session.get_asset(STARVECTOR_ASSET_ID)?;
    let mode = match args.vectorizer {
        VectorizerChoice::Geometric => VectorizeMode::Geometric,
        VectorizerChoice::StarVector => VectorizeMode::StarVector,
        VectorizerChoice::Hybrid => VectorizeMode::Hybrid,
    };
    let sv_provider = match args.vectorizer {
        VectorizerChoice::Geometric => StarVectorProvider::Disabled,
        VectorizerChoice::StarVector | VectorizerChoice::Hybrid => match sv_rec {
            Some(rec) => StarVectorProvider::LazyModelDir {
                model_dir: PathBuf::from(rec.path),
                gen_config: StarVectorGenConfig::default(),
            },
            None => {
                return Err(CliError::AssetVerification {
                    asset: STARVECTOR_ASSET_ID.into(),
                    reason: format!(
                        "`--vectorizer {:?}` requires prepared StarVector-8B weights; run `llmfont prepare --starvector-dir <dir>` or use `--vectorizer geometric`",
                        args.vectorizer
                    ),
                });
            }
        },
    };
    let mut extractor = SampleGlyphExtractor::new(
        VectorizeConfig {
            mode,
            ..VectorizeConfig::default()
        },
        HybridPolicyConfig::default(),
        sv_provider,
    )?;

    let mut transport = SubprocessCodexAdapter::new(CodexAstraConfig {
        codex_bin: args.codex_bin.clone(),
        model_id,
        offline: args.offline,
        timeout: Duration::from_secs(120),
    });

    let launch_target = resolve_synthesizer_target(
        Some(&session),
        &SynthesizerLaunchRequest {
            flowvecfont_ckpt: None,
            extended_vae: args.extended_vae.as_deref(),
            #[cfg(feature = "fontdiffuser")]
            generator: args.generator,
            #[cfg(feature = "fontdiffuser")]
            fontdiffuser_dir: args.fontdiffuser_dir.as_deref(),
        },
    )?;

    let _mem = memory_stats();
    let res = run_build_inner(
        &mut session,
        args,
        &mut extractor,
        &mut transport,
        launch_target.model_name(),
        launch_target.model_hash(),
        || load_synthesizer(&launch_target, CleanupConfig::default()),
    );
    let _ = extractor.release();
    let _ = clear_cache();
    res
}

/// Core testable seam for `llmfont build` injecting Stage 1 `SampleGlyphExtractor`,
/// `CodexTransport`, known `(model_name, model_hash)` for zero-load cache hits, and a lazy
/// Stage 2 `MissingGlyphSynthesizer` factory invoked only on cache miss.
pub fn run_build_with_synthesizer<F>(
    args: &BuildArgs,
    extractor: &mut SampleGlyphExtractor,
    transport: &mut dyn CodexTransport,
    model_name: &str,
    model_hash: &str,
    load_synthesizer: F,
) -> CliResult<(DeliveryReport, ExitCode)>
where
    F: FnOnce() -> CliResult<Box<dyn MissingGlyphSynthesizer>>,
{
    let model_id = validate_astra_model(&args.astra_model)?.to_string();
    let mut session = open_build_session(args, &model_id)?;
    run_build_inner(
        &mut session,
        args,
        extractor,
        transport,
        model_name,
        model_hash,
        load_synthesizer,
    )
}

fn open_build_session(args: &BuildArgs, model_id: &str) -> CliResult<WorkspaceSession> {
    WorkspaceSession::open_writer(
        &args.work_dir,
        WorkspaceOverrides {
            glyph_standard: args.glyph_standard.map(Into::into),
            include_cp936_euro: args.include_cp936_euro.then_some(true),
            noto_pairing: args.noto_pairing.map(Into::into),
            common_rule_version: args.common_rule_version.clone(),
            algorithm_version: args.algorithm_version.clone(),
            max_astra_calls: args.max_astra_calls,
            astra_model: Some(model_id.to_string()),
            require_glyph_standard: true,
        },
    )
}

fn run_build_inner<F>(
    session: &mut WorkspaceSession,
    args: &BuildArgs,
    extractor: &mut SampleGlyphExtractor,
    transport: &mut dyn CodexTransport,
    model_name: &str,
    model_hash: &str,
    load_synthesizer: F,
) -> CliResult<(DeliveryReport, ExitCode)>
where
    F: FnOnce() -> CliResult<Box<dyn MissingGlyphSynthesizer>>,
{
    let ws_cfg = session.config().clone();
    let glyph_standard = ws_cfg.glyph_standard;
    let charset = session.charset()?;
    let pairing = ws_cfg.noto_pairing;
    let noto_bundle = verify_and_load_noto_bundle(session, pairing, &charset)?;

    let gw_rec = session
        .get_asset(GLYPHWIKI_ASSET_ID)?
        .ok_or_else(|| CliError::AssetVerification {
            asset: GLYPHWIKI_ASSET_ID.into(),
            reason: "GlyphWiki index missing; run `llmfont prepare`".into(),
        })?;
    let gw_index = GlyphWikiIndex::load_from_path(Path::new(&gw_rec.path))?;

    let kangxi_index = args
        .kangxi_dir
        .as_deref()
        .and_then(|d| KangxiSvgIndex::from_dataset_root(d).ok());
    let kangxi_excluded = args
        .kangxi_dir
        .as_deref()
        .and_then(|d| load_kangxi_excluded_codepoints(d).ok());

    let target_chars: Vec<char> = if let Some(raw) = &args.chars {
        parse_char_list(raw)?
    } else {
        charset.han_chars().to_vec()
    };
    let target_set: BTreeSet<char> = target_chars.iter().copied().collect();

    let qa_cfg = QualityGateConfig::default();
    let limits = ExpansionLimits::default();
    let cleanup_cfg = CleanupConfig::default();
    let compression = CompressionConfig::default();

    let mut japan_fallbacks = BTreeSet::new();
    let mut stage3_fallback_codepoints = BTreeSet::new();
    let mut common_rule_flagged = Vec::new();
    let existing_confirmed_samples: BTreeMap<char, CanonicalGlyph> =
        session.load_all_accepted_sample_glyphs()?.into_iter().collect();
    let mut sample_count = 0usize;
    let mut fallback_to_missing_count = 0usize;
    let mut force_missing_chars = BTreeSet::new();

    let sv_asset_hash = session
        .get_asset(STARVECTOR_ASSET_ID)?
        .map(|a| a.sha256);

    // Stage 1: Sample Image ingestion via unified `ingest_ranked_samples` + `SampleGlyphExtractor`.
    let skip_sample_extract = matches!(args.from_stage, Some(BuildStage::Generate | BuildStage::Compile));
    let mut reused_confirmed_samples = existing_confirmed_samples.clone();
    let mut failed_commits: Vec<FailedSampleCommit> = Vec::new();
    let mut outcome_commits: Vec<SampleOutcomeCommit> = Vec::new();
    let mut extra_warnings_by_char: BTreeMap<char, Vec<String>> = BTreeMap::new();
    if !skip_sample_extract {
        let (ranked_by_char, failed_sample_chars, manifest_warnings, selected_sample_set) =
            load_ranked_samples(args, &charset, &target_set, &existing_confirmed_samples)?;
        extra_warnings_by_char = manifest_warnings;
        for (ch, reasons) in &failed_sample_chars {
            if !selected_sample_set.contains(ch) || ranked_by_char.contains_key(ch) {
                continue;
            }
            let reason = reasons.join("; ");
            let input_hash = hash_str_slice(reasons);
            failed_commits.push(FailedSampleCommit {
                ch: *ch,
                input_hash,
                reason,
                model_id: "stage1".into(),
            });
            reused_confirmed_samples.remove(ch);
            if target_set.contains(ch) {
                fallback_to_missing_count += 1;
                force_missing_chars.insert(*ch);
            }
        }

        let mut needs_extract: Vec<(char, String, Vec<llmfont_img::RankedSample>)> = Vec::new();
        for (&ch, cands) in &ranked_by_char {
            if !selected_sample_set.contains(&ch) {
                continue;
            }
            let input_hash = compute_sample_group_hash(cands)?;
            let sample_key = sample_cache_key(
                &input_hash,
                args.vectorizer,
                sv_asset_hash.as_deref(),
                glyph_standard,
                &ws_cfg,
            );
            match session.check_or_prepare_sample(ch, &charset, &input_hash, &sample_key, "stage1")? {
                SamplePrepAction::ReuseAccepted(g) => {
                    reused_confirmed_samples.insert(ch, g);
                    if target_set.contains(&ch) {
                        sample_count += 1;
                    }
                }
                SamplePrepAction::ReuseFallbackToMissing => {
                    reused_confirmed_samples.remove(&ch);
                    if target_set.contains(&ch) {
                        fallback_to_missing_count += 1;
                        force_missing_chars.insert(ch);
                    }
                }
                SamplePrepAction::NeedsExtraction => {
                    reused_confirmed_samples.remove(&ch);
                    needs_extract.push((ch, sample_key, cands.clone()));
                }
            }
        }

        if args.vectorizer == VectorizerChoice::Geometric && needs_extract.len() > 1 {
            // Perf Stage 1: parallel geometric extraction feeding single atomic finalize.
            let extracted: Vec<CliResult<SampleOutcomeCommit>> = needs_extract
                .into_par_iter()
                .map(|(ch, sample_key, cands)| {
                    let mut local_extractor = SampleGlyphExtractor::new(
                        VectorizeConfig {
                            mode: VectorizeMode::Geometric,
                            ..VectorizeConfig::default()
                        },
                        HybridPolicyConfig::default(),
                        StarVectorProvider::Disabled,
                    )?;
                    let outcome = local_extractor.extract(ch, &cands)?;
                    let (winning_score, warnings) =
                        extract_score_and_prior_warnings(&outcome, &cands);
                    Ok(SampleOutcomeCommit {
                        ch,
                        sample_key,
                        outcome,
                        winning_score,
                        warnings,
                    })
                })
                .collect();
            for item in extracted {
                outcome_commits.push(item?);
            }
        } else {
            for (ch, sample_key, cands) in needs_extract {
                let outcome = extractor.extract(ch, &cands)?;
                let (winning_score, warnings) =
                    extract_score_and_prior_warnings(&outcome, &cands);
                outcome_commits.push(SampleOutcomeCommit {
                    ch,
                    sample_key,
                    outcome,
                    winning_score,
                    warnings,
                });
            }
        }
    } else {
        for &ch in &target_chars {
            if reused_confirmed_samples.contains_key(&ch) {
                sample_count += 1;
            }
        }
    }

    // Release Path A (StarVector-8B) Metal buffers strictly before Stage 2 loads synthesizer.
    extractor.release()?;
    let _ = clear_cache();

    // Atomic Stage 1 finalize: computes StyleStats ONCE across all confirmed samples, runs
    // `audit_sample_glyph_warning_only`, merges prior failures + manifest warnings without
    // overwriting `warnings_json`, and commits failures/outcomes/warnings in ONE transaction.
    let stage1 = session.finalize_stage1_samples(
        &charset,
        &reused_confirmed_samples,
        &failed_commits,
        &outcome_commits,
        &extra_warnings_by_char,
        &gw_index,
        glyph_standard,
        limits,
        &qa_cfg,
    )?;
    for (ch, maybe_glyph) in &stage1.committed {
        if !target_set.contains(ch) {
            continue;
        }
        if maybe_glyph.is_some() {
            sample_count += 1;
        } else {
            fallback_to_missing_count += 1;
            force_missing_chars.insert(*ch);
        }
    }
    let confirmed_sample_glyphs = stage1.confirmed_sample_glyphs;
    let style_stats = stage1.style_stats;
    let sample_warnings: Vec<SampleWarningSummary> = stage1
        .sample_warnings
        .into_iter()
        .filter(|(ch, _)| target_set.contains(ch))
        .map(|(ch, warnings)| SampleWarningSummary {
            codepoint: format!("U+{:04X}", ch as u32),
            warnings,
        })
        .collect();

    // Build workspace-scoped ConditioningSession BEFORE read-only cache preflight so `probe_key`
    // and `eff_key` share the exact same pure-Rust `max_len`-screened candidate pool.
    let style_glyphs_all: Vec<CanonicalGlyph> =
        confirmed_sample_glyphs.values().cloned().collect();
    let resolved_ext_vae =
        session.resolve_promoted_extended_vae_path(args.extended_vae.as_deref())?;
    let expected_max_len = probe_codec_max_len(model_name, resolved_ext_vae.as_deref());
    let mut cond_session = ConditioningSession::new(
        &gw_index,
        noto_bundle.serif_sc(),
        noto_bundle.sans_sc(),
        kangxi_index.as_ref(),
        kangxi_excluded.as_ref(),
        &style_glyphs_all,
        ConditioningConfig {
            glyph_standard,
            kage_style: KageStyle::Mincho,
            kage_limits: limits,
            cleanup_config: cleanup_cfg,
            compression,
            max_len: expected_max_len,
            upem: llmfont_core::CANONICAL_UPEM,
        },
    )
    .with_artifact_hashes(&stage1.artifact_hashes);

    for &ch in &target_chars {
        if let Some(skel) = cond_session.skeleton_for(ch) {
            if skel.variant.used_japan_fallback || !skel.subcomponent_japan_fallbacks.is_empty() {
                japan_fallbacks.insert(format!("U+{:04X}", ch as u32));
            }
        }
    }

    // Stage 2: Missing Glyph synthesis via unified 3-tier `llmfont_qa::run_quality_gate`
    // with pre-screened ConditioningSession, once-per-character resolution, and B=8 micro-batches.
    let skip_generate = matches!(args.from_stage, Some(BuildStage::Compile));
    if !skip_generate {
        let compute_missing_key =
            |ch: char,
             skel: Option<&llmfont_kage::StructuralSkeleton>,
             session_ref: &ConditioningSession<'_>|
             -> CliResult<(Vec<char>, String)> {
                let style_refs = session_ref.resolve_style_refs(ch, skel)?;
                let ref_cps: Vec<char> = style_refs.iter().map(|r| r.codepoint).collect();
                let upstream_hashes: Vec<String> = style_refs
                    .iter()
                    .map(|r| {
                        r.artifact_hash
                            .clone()
                            .unwrap_or_else(|| format!("missing:U+{:04X}", r.codepoint as u32))
                    })
                    .collect();
                let eff_key = CacheKeyInputs {
                    input_hash: format!("missing:U+{:04X}:seed={}", ch as u32, args.seed),
                    upstream_hashes,
                    model_hashes: vec![model_hash.to_string()],
                    algorithm_version: ws_cfg.algorithm_version.clone(),
                    glyph_standard,
                    common_rule_version: ws_cfg.common_rule_version.clone(),
                }
                .compute_key();
                Ok((ref_cps, eff_key))
            };

        // Read-only cache pre-check using the screened candidate pool so 100% cache hits
        // (even when overlong Sample Glyphs are present) never load MLX weights.
        struct ProbeItem {
            ch: char,
            skel: Option<llmfont_kage::StructuralSkeleton>,
            ref_cps: Vec<char>,
            key: String,
            cache_hit: bool,
        }
        let mut probe_items: Vec<ProbeItem> = Vec::new();
        let mut needs_synth = false;
        for &ch in &target_chars {
            if confirmed_sample_glyphs.contains_key(&ch) && !force_missing_chars.contains(&ch) {
                continue;
            }
            let skel = cond_session.skeleton_for(ch);
            let (ref_cps, key) = compute_missing_key(ch, skel.as_ref(), &cond_session)?;
            let cache_hit = session.has_valid_missing_cache(ch, &key)?;
            if !cache_hit {
                needs_synth = true;
            }
            probe_items.push(ProbeItem {
                ch,
                skel,
                ref_cps,
                key,
                cache_hit,
            });
        }

        if needs_synth {
            let mut synth = load_synthesizer()?;
            let rescreened = synth.codec_max_len() != cond_session.config().max_len;
            if rescreened {
                cond_session.rescreen_for_max_len(synth.codec_max_len());
            }
            let usable =
                synth.precache_style_candidates(cond_session.screened_candidates(), &compression);
            if usable.len() < NUM_REFERENCES {
                return Err(CliError::Gen(GenError::InsufficientStyleReferences {
                    available: usable.len(),
                    required: NUM_REFERENCES,
                }));
            }

            struct MissingWorkItem {
                cond: ResolvedConditioning,
                eff_key: String,
            }
            let mut missing_work = Vec::new();
            for item in probe_items {
                if !rescreened && item.cache_hit {
                    continue;
                }
                let (ref_cps, eff_key) = if rescreened {
                    compute_missing_key(item.ch, item.skel.as_ref(), &cond_session)?
                } else {
                    (item.ref_cps, item.key)
                };
                if session.check_or_prepare_missing(
                    item.ch,
                    &charset,
                    &eff_key,
                    &ref_cps,
                    model_name,
                )? {
                    continue;
                }
                let cond = cond_session.resolve_character_with_skeleton(item.ch, item.skel)?;
                missing_work.push(MissingWorkItem { cond, eff_key });
            }

            let params = SynthesisParams::new(args.seed)
                .with_sampling(SamplingConfig {
                    seed: args.seed,
                    ..SamplingConfig::default()
                })
                .with_compression(compression)
                .with_cleanup_config(cleanup_cfg);

            for chunk in missing_work.chunks(TIER1_MICRO_BATCH_SIZE) {
                let batch_items: Vec<(&ResolvedConditioning, &SynthesisParams)> =
                    chunk.iter().map(|item| (&item.cond, &params)).collect();
                let batch_outs = synth.synthesize_batch(&batch_items, &cond_session);

                for (item, initial_res) in chunk.iter().zip(batch_outs) {
                    let raw_content_outlines = item.cond.raw_content_outlines();
                    let style_glyphs = item.cond.style_ref_glyphs();

                    let mut exec = SynthesizerExecutor {
                        synth: synth.as_mut(),
                        cond: &item.cond,
                        session: &cond_session,
                        params: &params,
                        prefetched_initial: Some(initial_res),
                        used_stage3_fallback: false,
                        used_japan_fallback: item.cond.used_japan_fallback,
                        fatal_error: None,
                    };
                    let mut gate_req = QualityGateRequest::new(
                        item.cond.codepoint,
                        args.seed,
                        item.cond.skeleton.as_ref(),
                        &style_stats,
                        &qa_cfg,
                    );
                    gate_req.cleanup_config = cleanup_cfg;
                    gate_req.raw_content_references = &raw_content_outlines;
                    gate_req.style_refs = &style_glyphs;

                    let gate_res = {
                        let mut gate = BudgetedAstraGate::new(
                            session,
                            transport,
                            &ws_cfg.astra_model,
                            args.offline,
                        )?;
                        run_quality_gate(&gate_req, Some(&mut gate), &mut exec)
                    };
                    let outcome = match gate_res {
                        Ok(out) => out,
                        Err(qa_err) => {
                            return Err(exec.fatal_error.take().unwrap_or(CliError::Qa(qa_err)));
                        }
                    };

                    if exec.used_japan_fallback {
                        japan_fallbacks.insert(format!("U+{:04X}", item.cond.codepoint as u32));
                    }
                    if exec.used_stage3_fallback {
                        stage3_fallback_codepoints
                            .insert(format!("U+{:04X}", item.cond.codepoint as u32));
                    }
                    if outcome.common_rule_flagged {
                        common_rule_flagged.push(format!("U+{:04X}", item.cond.codepoint as u32));
                    }
                    session.commit_missing_outcome(item.cond.codepoint, &item.eff_key, &outcome)?;
                }
            }
        }
    }

    // Stage 3: Unified delivery via `llmfont_ttf::deliver_ttf_to_file`.
    let (han_glyphs, unresolved_count) = session.load_compilable_glyphs()?;
    let confirmed_sample_cps = session.confirmed_sample_codepoints()?;
    let delivery_opts = DeliveryOptions {
        metadata: FontMetadata {
            family_en: args.family_en.clone(),
            family_zh: args.family_zh.clone(),
            style_en: args.style_en.clone(),
            style_zh: args.style_zh.clone(),
            version: args.version.clone(),
            version_number: args.version.parse::<f64>().unwrap_or(1.0),
            ..FontMetadata::default()
        },
        noto_pairing: Some(pairing),
        allow_subset: args.allow_subset,
        cleanup_config: cleanup_cfg,
        verify_readback: true,
        ..DeliveryOptions::default()
    };
    let compiled = deliver_ttf_to_file(
        &args.output,
        &han_glyphs,
        &confirmed_sample_cps,
        &noto_bundle,
        &charset,
        &delivery_opts,
    )?;

    let mut provenance_counts: BTreeMap<String, usize> = BTreeMap::new();
    let (mut generated_count, mut component_assembled_count, mut brush_fallback_count) = (0, 0, 0);
    for g in &han_glyphs {
        let label = match g.provenance() {
            GlyphProvenance::SampleGlyph { .. } => "sample_glyph",
            GlyphProvenance::Generated { .. } => {
                generated_count += 1;
                "generated"
            }
            GlyphProvenance::ComponentAssembled { .. } => {
                component_assembled_count += 1;
                "component_assembled"
            }
            GlyphProvenance::BrushFallback => {
                brush_fallback_count += 1;
                "brush_fallback"
            }
            GlyphProvenance::NotoFallback => "noto_fallback",
        };
        *provenance_counts.entry(label.into()).or_insert(0) += 1;
    }

    let snap = session.status_snapshot(&charset)?;
    let astra_audits = session.list_astra_audits()?;
    let stage3_list: Vec<String> = stage3_fallback_codepoints.into_iter().collect();
    let delivery = DeliveryReport {
        output_ttf: args.output.to_string_lossy().into_owned(),
        glyph_standard,
        total_target_han: charset.han_chars().len(),
        total_target_fallback: charset.fallback_chars().len(),
        compiled_han: han_glyphs.len(),
        compiled_fallback: compiled.fallback_sources.len(),
        fallback_sources_count: compiled.fallback_sources.len(),
        sample_count,
        fallback_to_missing_count,
        generated_count,
        component_assembled_count,
        brush_fallback_count,
        unresolved_count,
        failed_count: snap.stage_counts.failed,
        japan_fallbacks: japan_fallbacks.into_iter().collect(),
        stage3_fallback_codepoints: stage3_list.clone(),
        unresolved_codepoints: snap.unresolved_codepoints.clone(),
        sample_warnings: sample_warnings.clone(),
        provenance_counts,
        astra_budget: snap.astra_budget,
        astra_audit_count: astra_audits.len(),
        assets: snap.assets,
        excluded_models: EXCLUDED_MODELS.iter().map(|s| (*s).to_string()).collect(),
        max_cu2qu_error: format!("{:.4}", compiled.max_cu2qu_error),
    };
    let qa_report = QaReviewReport {
        unresolved_codepoints: snap.unresolved_codepoints,
        sample_warnings,
        common_rule_flagged_codepoints: common_rule_flagged,
        stage3_fallback_codepoints: stage3_list,
        astra_audits,
    };

    if let Some(report_dir) = &args.report_dir {
        fs::create_dir_all(report_dir)?;
        atomic_write_bytes(
            &report_dir.join("delivery_report.json"),
            &serde_json::to_vec_pretty(&delivery)?,
        )?;
        atomic_write_bytes(
            &report_dir.join("qa_review_report.json"),
            &serde_json::to_vec_pretty(&qa_report)?,
        )?;
    }

    let exit_code = if unresolved_count > 0 {
        ExitCode::Unresolved
    } else {
        ExitCode::Success
    };
    Ok((delivery, exit_code))
}

fn extract_score_and_prior_warnings(
    outcome: &SampleExtractionOutcome,
    cands: &[llmfont_img::RankedSample],
) -> (Option<f64>, Vec<String>) {
    match outcome {
        SampleExtractionOutcome::Accepted(sample) => {
            let prior_msgs: Vec<String> = sample
                .prior_failures
                .iter()
                .map(|pf| {
                    format!(
                        "prior sample `{}` (rank {}) failed at {:?}: {}",
                        pf.source_id, pf.rank, pf.stage, pf.reason
                    )
                })
                .collect();
            let score = cands
                .iter()
                .find(|c| c.source_id == sample.source_id && c.rank == sample.rank as usize)
                .map(|c| c.score.composite);
            (score, prior_msgs)
        }
        SampleExtractionOutcome::FallbackToMissing { .. } => (None, Vec::new()),
    }
}

fn sample_cache_key(
    input_hash: &str,
    vectorizer: VectorizerChoice,
    starvector_asset_hash: Option<&str>,
    glyph_standard: GlyphStandard,
    ws_cfg: &crate::store::WorkspaceConfig,
) -> String {
    let mode_s = match vectorizer {
        VectorizerChoice::Geometric => "geometric",
        VectorizerChoice::StarVector => "starvector",
        VectorizerChoice::Hybrid => "hybrid",
    };
    let mut model_hashes = vec![format!("vectorizer:{mode_s}")];
    if !matches!(vectorizer, VectorizerChoice::Geometric) {
        if let Some(sv_hash) = starvector_asset_hash {
            model_hashes.push(format!("starvector:{sv_hash}"));
        }
    }
    CacheKeyInputs {
        input_hash: input_hash.to_string(),
        upstream_hashes: vec![],
        model_hashes,
        algorithm_version: ws_cfg.algorithm_version.clone(),
        glyph_standard,
        common_rule_version: ws_cfg.common_rule_version.clone(),
    }
    .compute_key()
}

type RankedSamplesLoad = (
    BTreeMap<char, Vec<llmfont_img::RankedSample>>,
    BTreeMap<char, Vec<String>>,
    BTreeMap<char, Vec<String>>,
    BTreeSet<char>,
);

fn load_ranked_samples(
    args: &BuildArgs,
    charset: &TargetCharset,
    target_set: &BTreeSet<char>,
    confirmed_sample_glyphs: &BTreeMap<char, CanonicalGlyph>,
) -> CliResult<RankedSamplesLoad> {
    let source = if let Some(manifest_path) = &args.samples_manifest {
        SampleSource::Manifest(manifest_path.clone())
    } else if let Some(dir) = &args.samples_dir {
        SampleSource::Directory {
            root: dir.clone(),
            style: None,
        }
    } else {
        return Ok((
            BTreeMap::new(),
            BTreeMap::new(),
            BTreeMap::new(),
            target_set.clone(),
        ));
    };

    let mut req = SampleIngestionRequest::new(source, charset);
    req.preprocess = PreprocessConfig::default();
    req.weights = QualityWeights::default();
    req.min_style_pool_target = MIN_STYLE_POOL_SUPPLEMENT_TARGET;
    if args.chars.is_some() {
        req.target_chars = Some(target_set.clone());
        req.existing_style_chars = confirmed_sample_glyphs.keys().copied().collect();
    }

    let ingested = ingest_ranked_samples(&req).map_err(|err| match err {
        ImgError::InvalidManifest(_) | ImgError::InvalidConfig(_) => CliError::Input(err.to_string()),
        other => CliError::Img(other),
    })?;

    let mut extra_warnings_by_char: BTreeMap<char, Vec<String>> = BTreeMap::new();
    for diag in ingested.warnings {
        if diag.kind == ManifestDiagnosticKind::DuplicatePrimary {
            if let Some(ch) = diag.character {
                extra_warnings_by_char
                    .entry(ch)
                    .or_default()
                    .push(diag.message);
            } else {
                eprintln!("sample manifest warning: {}", diag.message);
            }
        }
    }

    Ok((
        ingested.ranked_by_char,
        ingested.failed_by_char,
        extra_warnings_by_char,
        ingested.selected_chars,
    ))
}

fn hash_str_slice(items: &[String]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"sample-failed-v1\0");
    for s in items {
        hasher.update(s.as_bytes());
        hasher.update(b"\n");
    }
    hex::encode(hasher.finalize())
}

fn compute_sample_group_hash(cands: &[llmfont_img::RankedSample]) -> CliResult<String> {
    let mut hasher = Sha256::new();
    hasher.update(b"sample-group-v1\0");
    for c in cands {
        hasher.update(c.source_id.as_bytes());
        hasher.update(b"\0");
        if let Some(p) = &c.path {
            let (len, digest) = sha256_file_streaming(p)?;
            hasher.update(len.to_le_bytes());
            hasher.update(digest.as_bytes());
        }
        hasher.update(b"\n");
    }
    Ok(hex::encode(hasher.finalize()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_cache_key_includes_starvector_hash_for_hybrid_and_starvector_only() {
        let ws = crate::store::WorkspaceConfig {
            glyph_standard: GlyphStandard::Gb,
            include_cp936_euro: false,
            noto_pairing: StylePairing::Serif,
            common_rule_version: "v1".into(),
            algorithm_version: "v1".into(),
            max_astra_calls: 5,
            astra_model: "gpt-6.3-astra".into(),
        };
        let geo_a = sample_cache_key("in", VectorizerChoice::Geometric, Some("sv-1"), GlyphStandard::Gb, &ws);
        let geo_b = sample_cache_key("in", VectorizerChoice::Geometric, Some("sv-2"), GlyphStandard::Gb, &ws);
        assert_eq!(geo_a, geo_b);

        let hyb_a = sample_cache_key("in", VectorizerChoice::Hybrid, Some("sv-1"), GlyphStandard::Gb, &ws);
        let hyb_b = sample_cache_key("in", VectorizerChoice::Hybrid, Some("sv-2"), GlyphStandard::Gb, &ws);
        assert_ne!(hyb_a, hyb_b);

        let sv_a = sample_cache_key("in", VectorizerChoice::StarVector, Some("sv-1"), GlyphStandard::Gb, &ws);
        let sv_b = sample_cache_key("in", VectorizerChoice::StarVector, Some("sv-2"), GlyphStandard::Gb, &ws);
        assert_ne!(sv_a, sv_b);
    }
}

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

use llmfont_core::{CanonicalGlyph, GlyphProvenance, KangxiSvgIndex, TargetCharset};
use llmfont_gen::{
    assemble_content_references, load_kangxi_excluded_codepoints, load_noto_sc_faces,
    retrieve_style_references, CompressionConfig, ContentRefProviders, ContentReferenceSet,
    FlowVecFontSynthesizer, GenError, MissingGlyphSynthesizer, SamplingConfig,
    SelectedStyleReference, StyleReferenceCandidate, SynthesisOutcome, SynthesizerConditioning,
    NUM_REFERENCES,
};
use llmfont_img::{
    discover_calligraphy_dataset, load_manifest, preprocess_file, rank_samples_by_char,
    PreprocessConfig, QualityWeights, SampleCandidate,
};
use llmfont_kage::{
    extract_skeleton, ExpansionLimits, GlyphStandard, GlyphWikiIndex, KageStyle, StructuralSkeleton,
};
use llmfont_mlx::{clear_cache, memory_stats};
use llmfont_pathops::CleanupConfig;
use llmfont_qa::{
    audit_sample_glyph_warning_only, run_quality_gate, ExecutorFailure, MissingGlyphExecutor,
    QaError, QualityGateConfig, QualityGateRequest, RepairRequest, StyleStats,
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
    verify_and_load_noto_bundle, verify_offline_preflight_for_mode, FLOWVECFONT_ASSET_ID,
    GLYPHWIKI_ASSET_ID, NOTO_ASSET_ID, STARVECTOR_ASSET_ID,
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
    AssetRecord, AstraAuditRecord, AstraBudgetSnapshot, SampleOutcomeCommit, WorkspaceOverrides,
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
    base_cond: &'a SynthesizerConditioning<'a>,
    fallback_style_refs: &'a [SelectedStyleReference; NUM_REFERENCES],
    fallback_content_refs: &'a ContentReferenceSet,
    prior_refs: Option<([SelectedStyleReference; NUM_REFERENCES], ContentReferenceSet)>,
    prefetched_initial: Option<Result<SynthesisOutcome, GenError>>,
    used_stage3_fallback: bool,
    used_japan_fallback: bool,
    fatal_error: Option<CliError>,
}

impl MissingGlyphExecutor for SynthesizerExecutor<'_> {
    fn synthesize_initial(
        &mut self,
        codepoint: char,
        seed: u64,
    ) -> Result<CanonicalGlyph, ExecutorFailure> {
        let res = if let Some(prefetched) = self.prefetched_initial.take() {
            prefetched
        } else {
            let cond = SynthesizerConditioning {
                codepoint,
                seed,
                ..copy_cond(self.base_cond)
            };
            self.synth.synthesize(&cond)
        };
        match res {
            Ok(outcome) => {
                self.used_stage3_fallback |= outcome.used_stage3_fallback;
                self.used_japan_fallback |= outcome.used_japan_fallback;
                self.prior_refs = Some((outcome.style_refs, outcome.content_refs));
                Ok(outcome.glyph)
            }
            Err(err) => Err(self.classify_gen_error(err)),
        }
    }

    fn execute_repair(
        &mut self,
        request: &RepairRequest<'_>,
    ) -> Result<CanonicalGlyph, ExecutorFailure> {
        let (prior_styles, prior_content) = match &self.prior_refs {
            Some((s, c)) => (s, c),
            None => (self.fallback_style_refs, self.fallback_content_refs),
        };
        let cond = SynthesizerConditioning {
            codepoint: request.codepoint,
            skeleton: request.skeleton,
            ..copy_cond(self.base_cond)
        };
        match self
            .synth
            .execute_repair(&cond, &request.action, prior_styles, prior_content)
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

fn copy_cond<'a>(c: &'a SynthesizerConditioning<'a>) -> SynthesizerConditioning<'a> {
    SynthesizerConditioning {
        codepoint: c.codepoint,
        skeleton: c.skeleton,
        glyphwiki_index: c.glyphwiki_index,
        glyph_standard: c.glyph_standard,
        style_pool: c.style_pool,
        style_candidates: c.style_candidates,
        providers: c.providers,
        seed: c.seed,
        sampling: c.sampling,
        cleanup_config: c.cleanup_config,
        compression: c.compression,
    }
}

/// Production CLI entrypoint for `llmfont build`: holds `WorkspaceLock` across the entire
/// session, verifies offline assets before loading models, runs Stage 1 lazily with
/// `SampleGlyphExtractor`, releases Stage 1 before Stage 2 loads `FlowVecFontSynthesizer`,
/// and delivers the verified `.ttf` through `llmfont_ttf::deliver_ttf_to_file`.
pub fn run_build(args: &BuildArgs) -> CliResult<(DeliveryReport, ExitCode)> {
    #[cfg(feature = "fontdiffuser")]
    if args.generator == crate::cli::GeneratorChoice::FontDiffuser {
        eprintln!("{}", llmfont_gen::fontdiffuser::FONTDIFFUSER_LICENSE_NOTICE);
    }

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

    let fvf_rec = session.get_asset(FLOWVECFONT_ASSET_ID)?;
    let ext_vae = session.resolve_promoted_extended_vae_path(args.extended_vae.as_deref())?;
    let (model_name, model_hash) = resolve_production_model_identity(args, fvf_rec.as_ref(), ext_vae.as_deref())?;

    let _mem = memory_stats();
    let res = run_build_inner(
        &mut session,
        args,
        &mut extractor,
        &mut transport,
        model_name,
        &model_hash,
        || load_production_synthesizer(args, fvf_rec.as_ref(), ext_vae.as_deref()),
    );
    let _ = extractor.release();
    let _ = clear_cache();
    res
}

fn resolve_production_model_identity(
    args: &BuildArgs,
    fvf_rec: Option<&AssetRecord>,
    ext_vae: Option<&Path>,
) -> CliResult<(&'static str, String)> {
    #[cfg(feature = "fontdiffuser")]
    if args.generator == crate::cli::GeneratorChoice::FontDiffuser {
        let fd_dir = args
            .fontdiffuser_dir
            .as_deref()
            .ok_or_else(|| CliError::AssetVerification {
                asset: "model:fontdiffuser".into(),
                reason: "pass --fontdiffuser-dir with --generator fontdiffuser".into(),
            })?;
        return Ok((
            llmfont_gen::fontdiffuser::FONTDIFFUSER_MODEL_ID,
            compute_dir_file_hash(fd_dir)?,
        ));
    }

    let _ = args;
    let rec = fvf_rec.ok_or_else(|| CliError::AssetVerification {
        asset: FLOWVECFONT_ASSET_ID.into(),
        reason: "FlowVecFont-REF/XL not prepared; run `llmfont prepare`".into(),
    })?;
    let model_hash = if let Some(ext_path) = ext_vae {
        let (_, ext_sha) = sha256_file_streaming(ext_path)?;
        format!("{}:ext:{ext_sha}", rec.sha256)
    } else {
        rec.sha256.clone()
    };
    Ok((llmfont_gen::MODEL_ID_REF_XL, model_hash))
}

fn load_production_synthesizer(
    args: &BuildArgs,
    fvf_rec: Option<&AssetRecord>,
    ext_vae: Option<&Path>,
) -> CliResult<Box<dyn MissingGlyphSynthesizer>> {
    #[cfg(feature = "fontdiffuser")]
    if args.generator == crate::cli::GeneratorChoice::FontDiffuser {
        let fd_dir = args
            .fontdiffuser_dir
            .as_deref()
            .ok_or_else(|| CliError::AssetVerification {
                asset: "model:fontdiffuser".into(),
                reason: "pass --fontdiffuser-dir with --generator fontdiffuser".into(),
            })?;
        return Ok(Box::new(llmfont_gen::FontDiffuserSynthesizer::load(fd_dir)?));
    }

    let _ = args;
    let rec = fvf_rec.ok_or_else(|| CliError::AssetVerification {
        asset: FLOWVECFONT_ASSET_ID.into(),
        reason: "FlowVecFont-REF/XL not prepared; run `llmfont prepare`".into(),
    })?;
    Ok(Box::new(FlowVecFontSynthesizer::load(
        Path::new(&rec.path),
        ext_vae,
        CleanupConfig::default(),
    )?))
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
    let noto_faces = session
        .get_asset(NOTO_ASSET_ID)?
        .and_then(|r| PathBuf::from(r.path).parent().map(load_noto_sc_faces))
        .unwrap_or_default();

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
    let mut confirmed_sample_glyphs: BTreeMap<char, CanonicalGlyph> =
        session.load_all_accepted_sample_glyphs()?.into_iter().collect();
    let mut sample_count = 0usize;
    let mut fallback_to_missing_count = 0usize;
    let mut force_missing_chars = BTreeSet::new();

    let sv_asset_hash = session
        .get_asset(STARVECTOR_ASSET_ID)?
        .map(|a| a.sha256);

    // Stage 1: Sample Image ingestion via unified SampleGlyphExtractor (lazy StarVector-8B).
    let skip_sample_extract = matches!(args.from_stage, Some(BuildStage::Generate | BuildStage::Compile));
    let mut newly_accepted_prior_failures: BTreeMap<char, Vec<String>> = BTreeMap::new();
    if !skip_sample_extract {
        let (ranked_by_char, failed_sample_chars, selected_sample_set) =
            load_ranked_samples(args, &charset, &target_set, &confirmed_sample_glyphs)?;
        for (ch, reasons) in &failed_sample_chars {
            if !selected_sample_set.contains(ch) || ranked_by_char.contains_key(ch) {
                continue;
            }
            let reason = reasons.join("; ");
            let input_hash = hash_str_slice(reasons);
            session.record_failed_sample_fallback(
                *ch,
                &charset,
                &input_hash,
                "stage1",
                &reason,
            )?;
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
                    confirmed_sample_glyphs.insert(ch, g);
                    if target_set.contains(&ch) {
                        sample_count += 1;
                    }
                }
                SamplePrepAction::ReuseFallbackToMissing => {
                    if target_set.contains(&ch) {
                        fallback_to_missing_count += 1;
                        force_missing_chars.insert(ch);
                    }
                }
                SamplePrepAction::NeedsExtraction => {
                    confirmed_sample_glyphs.remove(&ch);
                    needs_extract.push((ch, sample_key, cands.clone()));
                }
            }
        }

        if args.vectorizer == VectorizerChoice::Geometric && needs_extract.len() > 1 {
            // Perf Stage 1: parallel geometric extraction + single SQLite batch transaction.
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
            let mut batch_items = Vec::with_capacity(extracted.len());
            for item in extracted {
                let commit = item?;
                if matches!(commit.outcome, SampleExtractionOutcome::Accepted(_)) {
                    newly_accepted_prior_failures.insert(commit.ch, commit.warnings.clone());
                }
                batch_items.push(commit);
            }
            for (ch, maybe_glyph) in session.commit_sample_outcomes_batch(&batch_items)? {
                if let Some(glyph) = maybe_glyph {
                    confirmed_sample_glyphs.insert(ch, glyph);
                    if target_set.contains(&ch) {
                        sample_count += 1;
                    }
                } else if target_set.contains(&ch) {
                    fallback_to_missing_count += 1;
                    force_missing_chars.insert(ch);
                }
            }
        } else {
            for (ch, sample_key, cands) in needs_extract {
                let outcome = extractor.extract(ch, &cands)?;
                let (winning_score, prior_msgs) = extract_score_and_prior_warnings(&outcome, &cands);
                if let Some(glyph) = session.commit_sample_outcome(
                    ch,
                    &sample_key,
                    &outcome,
                    winning_score,
                    &prior_msgs,
                )? {
                    newly_accepted_prior_failures.insert(ch, prior_msgs);
                    confirmed_sample_glyphs.insert(ch, glyph);
                    if target_set.contains(&ch) {
                        sample_count += 1;
                    }
                } else if target_set.contains(&ch) {
                    fallback_to_missing_count += 1;
                    force_missing_chars.insert(ch);
                }
            }
        }
    } else {
        for &ch in &target_chars {
            if confirmed_sample_glyphs.contains_key(&ch) {
                sample_count += 1;
            }
        }
    }

    // Release Path A (StarVector-8B) Metal buffers strictly before Stage 2 loads FlowVecFont.
    extractor.release()?;
    let _ = clear_cache();

    // Build StyleStats + StyleReferenceCandidates ONCE from ALL confirmed workspace Sample Glyphs
    // (eliminates duplicate extract_skeleton calls inside Stage 1 & Stage 2).
    let sample_artifact_hashes = session.load_sample_artifact_hashes()?;
    let mut style_skel_by_char: BTreeMap<char, StructuralSkeleton> = BTreeMap::new();
    let mut style_pairs = Vec::with_capacity(confirmed_sample_glyphs.len());
    let mut style_candidates = Vec::with_capacity(confirmed_sample_glyphs.len());
    let mut style_pool = Vec::with_capacity(confirmed_sample_glyphs.len());
    for (&ch, glyph) in &confirmed_sample_glyphs {
        let skel = extract_skeleton(&gw_index, ch, glyph_standard, limits).ok();
        if let Some(ref s) = skel {
            style_skel_by_char.insert(ch, s.clone());
            style_candidates.push(StyleReferenceCandidate {
                codepoint: ch,
                skeleton: s.clone(),
                glyph: glyph.clone(),
            });
        }
        style_pairs.push((glyph, skel));
        style_pool.push(glyph.clone());
    }
    let style_stat_refs: Vec<(&CanonicalGlyph, Option<&StructuralSkeleton>)> = style_pairs
        .iter()
        .map(|(g, s)| (*g, s.as_ref()))
        .collect();
    let style_stats = if style_stat_refs.is_empty() {
        StyleStats::default()
    } else {
        StyleStats::from_samples(&style_stat_refs)
    };

    // Bug #10: run Stage 1 sample warning audits AFTER real style_stats are computed.
    if !newly_accepted_prior_failures.is_empty() {
        let mut warning_updates = Vec::with_capacity(newly_accepted_prior_failures.len());
        for (ch, prior_msgs) in newly_accepted_prior_failures {
            let Some(glyph) = confirmed_sample_glyphs.get(&ch) else {
                continue;
            };
            let audit = audit_sample_glyph_warning_only(
                glyph,
                style_skel_by_char.get(&ch),
                &style_stats,
                &qa_cfg,
            )?;
            let mut warn_msgs: Vec<String> =
                audit.warnings.iter().map(|w| w.message.clone()).collect();
            warn_msgs.extend(prior_msgs);
            warning_updates.push((ch, warn_msgs));
        }
        session.persist_sample_warnings_batch(&warning_updates)?;
    }

    let sample_warnings: Vec<SampleWarningSummary> = session
        .load_all_sample_warnings()?
        .into_iter()
        .filter(|(ch, _)| target_set.contains(ch))
        .map(|(ch, warnings)| SampleWarningSummary {
            codepoint: format!("U+{:04X}", ch as u32),
            warnings,
        })
        .collect();

    for &ch in &target_chars {
        let skel = style_skel_by_char
            .get(&ch)
            .cloned()
            .or_else(|| extract_skeleton(&gw_index, ch, glyph_standard, limits).ok());
        if let Some(skel) = skel {
            if skel.variant.used_japan_fallback || !skel.subcomponent_japan_fallbacks.is_empty() {
                japan_fallbacks.insert(format!("U+{:04X}", ch as u32));
            }
        }
    }

    // Stage 2: Missing Glyph synthesis via unified 3-tier `llmfont_qa::run_quality_gate`
    // with precomputed style_candidates, VAE mu caching, and B=8 Tier-1 micro-batching.
    let skip_generate = matches!(args.from_stage, Some(BuildStage::Compile));
    if !skip_generate {
        let providers = ContentRefProviders {
            noto_serif_sc: noto_faces.first(),
            noto_sans_sc: noto_faces.get(1),
            kangxi: kangxi_index.as_ref(),
            kangxi_excluded: kangxi_excluded.as_ref(),
            kage_index: Some(&gw_index),
            kage_standard: glyph_standard,
            kage_style: KageStyle::Mincho,
            kage_limits: limits,
        };

        struct MissingWorkItem {
            ch: char,
            skel: Option<StructuralSkeleton>,
            style_refs: [SelectedStyleReference; NUM_REFERENCES],
            eff_key: String,
        }
        let compute_missing_key = |ch: char,
                                   skel: Option<&StructuralSkeleton>,
                                   cands: &[StyleReferenceCandidate]|
         -> CliResult<(
            [SelectedStyleReference; NUM_REFERENCES],
            Vec<char>,
            String,
        )> {
            if cands.len() < NUM_REFERENCES {
                return Err(CliError::Input(format!(
                    "need at least {NUM_REFERENCES} confirmed Sample Glyphs for style conditioning (found {})",
                    cands.len()
                )));
            }
            let style_refs = if let Some(target_skel) = skel {
                retrieve_style_references(target_skel, ch, cands)?
            } else {
                std::array::from_fn(|i| SelectedStyleReference {
                    codepoint: cands[i].codepoint,
                    glyph: cands[i].glyph.clone(),
                    score: 0.0,
                    rank: i,
                })
            };
            let ref_cps: Vec<char> = style_refs.iter().map(|r| r.codepoint).collect();
            let upstream_hashes: Vec<String> = ref_cps
                .iter()
                .map(|c| {
                    sample_artifact_hashes
                        .get(c)
                        .cloned()
                        .unwrap_or_else(|| format!("missing:U+{:04X}", *c as u32))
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
            Ok((style_refs, ref_cps, eff_key))
        };

        // Read-only cache pre-check so full cache hits never load the synthesizer.
        let mut target_skels: Vec<(char, Option<StructuralSkeleton>)> = Vec::new();
        let mut needs_synth = false;
        for &ch in &target_chars {
            if confirmed_sample_glyphs.contains_key(&ch) && !force_missing_chars.contains(&ch) {
                continue;
            }
            let skel = extract_skeleton(&gw_index, ch, glyph_standard, limits).ok();
            let (_, _, probe_key) = compute_missing_key(ch, skel.as_ref(), &style_candidates)?;
            if !session.has_valid_missing_cache(ch, &probe_key)? {
                needs_synth = true;
            }
            target_skels.push((ch, skel));
        }

        if needs_synth {
            // Standards #2: screen & cache style candidates BEFORE computing eff_key and
            // recording SQLite glyph_dependencies so keys, deps, and VAE refs stay 100% aligned.
            let mut synth = load_synthesizer()?;
            let usable_candidates =
                synth.precache_style_candidates(&style_candidates, &compression);
            if usable_candidates.len() < NUM_REFERENCES {
                return Err(CliError::Gen(GenError::InsufficientStyleReferences {
                    available: usable_candidates.len(),
                    required: NUM_REFERENCES,
                }));
            }

            let mut missing_work = Vec::new();
            for (ch, skel) in target_skels {
                let (style_refs, ref_cps, eff_key) =
                    compute_missing_key(ch, skel.as_ref(), &usable_candidates)?;
                if session.check_or_prepare_missing(ch, &charset, &eff_key, &ref_cps, model_name)? {
                    continue;
                }
                missing_work.push(MissingWorkItem {
                    ch,
                    skel,
                    style_refs,
                    eff_key,
                });
            }

            let base_sampling = SamplingConfig {
                seed: args.seed,
                ..SamplingConfig::default()
            };

            for chunk in missing_work.chunks(TIER1_MICRO_BATCH_SIZE) {
                let batch_conds: Vec<SynthesizerConditioning<'_>> = chunk
                    .iter()
                    .map(|item| SynthesizerConditioning {
                        codepoint: item.ch,
                        skeleton: item.skel.as_ref(),
                        glyphwiki_index: &gw_index,
                        glyph_standard,
                        style_pool: &style_pool,
                        style_candidates: &usable_candidates,
                        providers: &providers,
                        seed: args.seed,
                        sampling: base_sampling,
                        cleanup_config: &cleanup_cfg,
                        compression: &compression,
                    })
                    .collect();
                let batch_outs = synth.synthesize_batch(&batch_conds);

                for (item, initial_res) in chunk.iter().zip(batch_outs) {
                    let style_refs = item.style_refs.clone();
                    let content_refs = assemble_content_references(item.ch, &providers)?;
                    let raw_content_outlines: Vec<llmfont_core::RawOutline> =
                        content_refs.slots.iter().map(|s| s.outline.clone()).collect();
                    let style_glyphs: Vec<CanonicalGlyph> =
                        style_refs.iter().map(|r| r.glyph.clone()).collect();

                    let base_cond = SynthesizerConditioning {
                        codepoint: item.ch,
                        skeleton: item.skel.as_ref(),
                        glyphwiki_index: &gw_index,
                        glyph_standard,
                        style_pool: &style_pool,
                        style_candidates: &usable_candidates,
                        providers: &providers,
                        seed: args.seed,
                        sampling: base_sampling,
                        cleanup_config: &cleanup_cfg,
                        compression: &compression,
                    };
                    let mut exec = SynthesizerExecutor {
                        synth: synth.as_mut(),
                        base_cond: &base_cond,
                        fallback_style_refs: &style_refs,
                        fallback_content_refs: &content_refs,
                        prior_refs: None,
                        prefetched_initial: Some(initial_res),
                        used_stage3_fallback: false,
                        used_japan_fallback: false,
                        fatal_error: None,
                    };
                    let mut gate_req = QualityGateRequest::new(
                        item.ch,
                        args.seed,
                        item.skel.as_ref(),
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
                        japan_fallbacks.insert(format!("U+{:04X}", item.ch as u32));
                    }
                    if exec.used_stage3_fallback {
                        stage3_fallback_codepoints.insert(format!("U+{:04X}", item.ch as u32));
                    }
                    if outcome.common_rule_flagged {
                        common_rule_flagged.push(format!("U+{:04X}", item.ch as u32));
                    }
                    session.commit_missing_outcome(item.ch, &item.eff_key, &outcome)?;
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
    BTreeSet<char>,
);

fn load_ranked_samples(
    args: &BuildArgs,
    charset: &TargetCharset,
    target_set: &BTreeSet<char>,
    confirmed_sample_glyphs: &BTreeMap<char, CanonicalGlyph>,
) -> CliResult<RankedSamplesLoad> {
    let pre_cfg = PreprocessConfig::default();
    let weights = QualityWeights::default();
    let mut raw_entries: Vec<(String, char, PathBuf, bool)> =
        if let Some(manifest_path) = &args.samples_manifest {
            let ingested = load_manifest(manifest_path, charset)?;
            if !ingested.diagnostics.is_empty() {
                let summary = ingested
                    .diagnostics
                    .iter()
                    .map(|d| format!("#{} ({:?}): {}", d.index, d.kind, d.message))
                    .collect::<Vec<_>>()
                    .join("; ");
                return Err(CliError::Input(format!(
                    "sample manifest validation failed: {summary}"
                )));
            }
            ingested
                .entries
                .into_iter()
                .map(|e| (e.source_id, e.character, e.path, e.primary))
                .collect()
        } else if let Some(dir) = &args.samples_dir {
            let discovered: Vec<(String, char, PathBuf, bool)> =
                discover_calligraphy_dataset(dir, None)?
                    .into_iter()
                    .filter(|d| charset.is_han(d.character))
                    .map(|d| (d.source_id, d.character, d.path, false))
                    .collect();
            if discovered.is_empty() {
                return Err(CliError::Input(format!(
                    "--samples-dir `{}` contained 0 valid Han sample images",
                    dir.display()
                )));
            }
            discovered
        } else {
            Vec::new()
        };

    // Bug #10: when --chars selects a subset, preprocess ONLY target_set hits (plus deterministic
    // extra samples solely when workspace + target hits cannot populate a 4-ref style_pool).
    let mut selected_chars: BTreeSet<char> = target_set.clone();
    if args.chars.is_some() {
        let mut available_style_chars: BTreeSet<char> =
            confirmed_sample_glyphs.keys().copied().collect();
        for (_, ch, _, _) in &raw_entries {
            if target_set.contains(ch) {
                available_style_chars.insert(*ch);
            }
        }
        if available_style_chars.len() < MIN_STYLE_POOL_SUPPLEMENT_TARGET {
            let mut extras: Vec<(char, String)> = raw_entries
                .iter()
                .filter(|(_, ch, _, _)| !available_style_chars.contains(ch))
                .map(|(sid, ch, _, _)| (*ch, sid.clone()))
                .collect();
            extras.sort();
            for (ch, _) in extras {
                if available_style_chars.len() >= MIN_STYLE_POOL_SUPPLEMENT_TARGET {
                    break;
                }
                if available_style_chars.insert(ch) {
                    selected_chars.insert(ch);
                }
            }
        }
        raw_entries.retain(|(_, ch, _, _)| selected_chars.contains(ch));
    }

    let processed: Vec<Result<SampleCandidate, (char, String)>> = raw_entries
        .into_par_iter()
        .map(|(source_id, ch, path, pinned_primary)| match preprocess_file(&path, &pre_cfg) {
            Ok(normalized) => Ok(SampleCandidate {
                source_id,
                character: ch,
                path: Some(path),
                pinned_primary,
                normalized,
            }),
            Err(err) => Err((ch, format!("{source_id}: {err}"))),
        })
        .collect();

    let mut candidates = Vec::new();
    let mut failed: BTreeMap<char, Vec<String>> = BTreeMap::new();
    for item in processed {
        match item {
            Ok(c) => candidates.push(c),
            Err((ch, msg)) => failed.entry(ch).or_default().push(msg),
        }
    }
    Ok((rank_samples_by_char(candidates, &weights), failed, selected_chars))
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

#[cfg(feature = "fontdiffuser")]
fn compute_dir_file_hash(dir: &Path) -> CliResult<String> {
    let mut paths = Vec::new();
    for entry in fs::read_dir(dir)? {
        let p = entry?.path();
        if p.is_file() {
            paths.push(p);
        }
    }
    paths.sort();
    let mut hasher = Sha256::new();
    for p in paths {
        let (len, sha) = sha256_file_streaming(&p)?;
        hasher.update(p.file_name().unwrap_or_default().to_string_lossy().as_bytes());
        hasher.update(len.to_le_bytes());
        hasher.update(sha.as_bytes());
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

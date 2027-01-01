use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;
use std::time::Duration;

use llmfont_core::{CanonicalGlyph, GlyphProvenance, KangxiSvgIndex, TargetCharset};
use llmfont_gen::{
    assemble_content_references, load_kangxi_excluded_codepoints,
    load_production_vae_from_safetensors, reassemble_from_components,
    render_calibrated_brush_fallback, retrieve_style_references, CodecConfig, CompressionConfig,
    ContentRefSlot, ContentRefSource, ContentRefProviders, ContentReferenceSet, FlowConfig,
    FlowModel, FlowRepairEngine, FlowVecFontRefXl, FvfVaeConfig, GenError, GenerationRequest,
    RepairDirective, SamplingConfig, SelectedStyleReference, StyleReferenceCandidate,
    NUM_REFERENCES,
};
use llmfont_img::{
    discover_calligraphy_dataset, load_manifest, preprocess_file, rank_samples_by_char,
    PreprocessConfig, QualityWeights, SampleCandidate,
};
use llmfont_kage::{
    extract_skeleton, render_kage, ExpansionLimits, GlyphStandard, GlyphWikiIndex, KageStyle,
    StructuralSkeleton,
};
use llmfont_mlx::{clear_cache, memory_stats, SafetensorsAsset};
use llmfont_pathops::CleanupConfig;
use llmfont_qa::{
    audit_glyph, audit_sample_glyph_warning_only, compare_candidates, repair_hard_glyph,
    CandidateScore, ContactSheetOptions, GlyphAuditDisposition, GlyphRepairExecutor, QaError,
    QaResult, QualityGateConfig, RepairAction, RepairContext, RepairRequest, RepairStatus,
    StyleStats,
};
use llmfont_ttf::{
    compile_and_write_ttf, CompileOptions, FontMetadata, NotoFontSlot, StylePairing,
    TargetStyleMetrics,
};
use llmfont_vec::{
    extract_sample_glyph, extract_sample_glyph_hybrid, extract_sample_glyph_with_backend,
    GeometricVectorizer, HybridPolicyConfig, SampleExtractionOutcome, StarVectorGenConfig,
    StarVectorModel, StarVectorVectorizer, VectorizeConfig, VectorizeMode,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::assets::{
    verify_and_load_noto_bundle, verify_offline_preflight, FLOWVECFONT_ASSET_ID,
    GLYPHWIKI_ASSET_ID, NOTO_ASSET_ID, STARVECTOR_ASSET_ID,
};
use crate::astra::{validate_astra_model, CodexAstraAdapter, CodexAstraConfig};
use crate::cache::{atomic_write_bytes, sha256_file_streaming, CacheKeyInputs, ContentAddressedCache};
use crate::cli::{BuildArgs, BuildStage, VectorizerChoice};
use crate::commands::parse_char_list;
use crate::error::{CliError, CliResult, ExitCode};
use crate::store::{
    AssetRecord, AstraAuditRecord, AstraBudgetSnapshot, GlyphPath, GlyphStage, WorkspaceConfig,
    WorkspaceStore,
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
    pub astra_audits: Vec<AstraAuditRecord>,
}

/// Injectable generation/repair seam for `run_build_with_generator`.
pub trait MissingGlyphGenerator {
    fn model_id(&self) -> &str;

    fn model_content_hash(&self) -> &str {
        self.model_id()
    }

    fn generate_initial(
        &mut self,
        ch: char,
        style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        content_refs: &ContentReferenceSet,
        seed: u64,
    ) -> CliResult<CanonicalGlyph>;

    fn execute_repair(
        &mut self,
        req: &RepairRequest<'_>,
        skeleton: Option<&StructuralSkeleton>,
        style_samples: &[CanonicalGlyph],
        style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        content_refs: &ContentReferenceSet,
        seed: u64,
    ) -> CliResult<CanonicalGlyph>;
}

/// Production generator backed by `FlowVecFont-REF/XL` and Stage 3 `FlowRepairEngine`.
/// Builds per-component `ContentReferenceSet`s on `Reassemble` (never reusing parent refs, P-12).
pub struct FlowVecFontGenerator<'a> {
    model: &'a FlowVecFontRefXl,
    model_hash: String,
    sampling: SamplingConfig,
    cleanup_config: CleanupConfig,
    compression_config: CompressionConfig,
    gw_index: Option<&'a GlyphWikiIndex>,
    glyph_standard: GlyphStandard,
    kangxi: Option<&'a KangxiSvgIndex>,
    kangxi_excluded: Option<&'a BTreeSet<char>>,
    noto_serif_sc: Option<&'a llmfont_core::ReadOnlyFont>,
    noto_sans_sc: Option<&'a llmfont_core::ReadOnlyFont>,
}

impl<'a> FlowVecFontGenerator<'a> {
    pub fn new(
        model: &'a FlowVecFontRefXl,
        sampling: SamplingConfig,
        cleanup_config: CleanupConfig,
        compression_config: CompressionConfig,
    ) -> Self {
        Self {
            model,
            model_hash: llmfont_gen::MODEL_ID_REF_XL.into(),
            sampling,
            cleanup_config,
            compression_config,
            gw_index: None,
            glyph_standard: GlyphStandard::Gb,
            kangxi: None,
            kangxi_excluded: None,
            noto_serif_sc: None,
            noto_sans_sc: None,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn with_context(
        mut self,
        model_hash: String,
        gw_index: &'a GlyphWikiIndex,
        glyph_standard: GlyphStandard,
        kangxi: Option<&'a KangxiSvgIndex>,
        kangxi_excluded: Option<&'a BTreeSet<char>>,
        noto_serif_sc: Option<&'a llmfont_core::ReadOnlyFont>,
        noto_sans_sc: Option<&'a llmfont_core::ReadOnlyFont>,
    ) -> Self {
        self.model_hash = model_hash;
        self.gw_index = Some(gw_index);
        self.glyph_standard = glyph_standard;
        self.kangxi = kangxi;
        self.kangxi_excluded = kangxi_excluded;
        self.noto_serif_sc = noto_serif_sc;
        self.noto_sans_sc = noto_sans_sc;
        self
    }
}

impl MissingGlyphGenerator for FlowVecFontGenerator<'_> {
    fn model_id(&self) -> &str {
        llmfont_gen::MODEL_ID_REF_XL
    }

    fn model_content_hash(&self) -> &str {
        &self.model_hash
    }

    fn generate_initial(
        &mut self,
        ch: char,
        style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        content_refs: &ContentReferenceSet,
        seed: u64,
    ) -> CliResult<CanonicalGlyph> {
        let mut sampling = self.sampling;
        sampling.seed = seed;
        let out = self.model.generate(&GenerationRequest {
            codepoint: ch,
            style_refs,
            content_refs,
            sampling,
            repair_round: 0,
            compression: self.compression_config,
        })?;
        Ok(out.glyph)
    }

    fn execute_repair(
        &mut self,
        req: &RepairRequest<'_>,
        skeleton: Option<&StructuralSkeleton>,
        style_samples: &[CanonicalGlyph],
        style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        content_refs: &ContentReferenceSet,
        seed: u64,
    ) -> CliResult<CanonicalGlyph> {
        let skel = skeleton.ok_or_else(|| {
            CliError::Input(format!(
                "missing StructuralSkeleton for repair of U+{:04X}",
                req.codepoint as u32
            ))
        })?;
        let directive = match &req.action {
            RepairAction::Resample {
                round,
                seed_offset,
                guidance_scale_delta,
                reinforce_content_refs,
                alternate_style_ref,
            } => RepairDirective::Resample {
                round: *round,
                seed_offset: *seed_offset,
                guidance_scale_delta: *guidance_scale_delta,
                reinforce_content_refs: *reinforce_content_refs,
                alternate_style_ref: *alternate_style_ref,
            },
            RepairAction::Reassemble {
                round,
                component_ids,
            } => RepairDirective::Reassemble {
                round: *round,
                component_ids: component_ids.clone(),
            },
            RepairAction::BrushFallback { round } => RepairDirective::BrushFallback { round: *round },
        };
        let mut base_sampling = self.sampling;
        base_sampling.seed = seed;
        let engine = FlowRepairEngine {
            model: self.model,
            style_samples,
            cleanup_config: self.cleanup_config,
            compression_config: self.compression_config,
        };

        let gw_opt = self.gw_index;
        let std_val = self.glyph_standard;
        let providers = ContentRefProviders {
            noto_serif_sc: self.noto_serif_sc,
            noto_sans_sc: self.noto_sans_sc,
            kangxi: self.kangxi,
            kangxi_excluded: self.kangxi_excluded,
            kage_index: gw_opt,
            kage_standard: std_val,
            kage_style: KageStyle::Mincho,
            kage_limits: ExpansionLimits::default(),
        };

        // P-12: build genuine component-specific ContentReferenceSet for every subcomponent.
        let glyph = engine.execute_directive_with_component_refs(
            req.codepoint,
            &directive,
            skel,
            base_sampling,
            style_refs,
            content_refs,
            |node| {
                let comp_cp = parse_component_codepoint(&node.resolved_name).unwrap_or(req.codepoint);
                if parse_component_codepoint(&node.resolved_name).is_some() {
                    let set = assemble_content_references(comp_cp, &providers)?;
                    return Ok((comp_cp, set));
                }
                let gw = gw_opt.ok_or_else(|| {
                    GenError::InvalidOutline(format!(
                        "missing GlyphWiki index for non-Unicode component `{}`",
                        node.resolved_name
                    ))
                })?;
                let outline = render_kage(
                    gw,
                    &node.resolved_name,
                    Some(comp_cp),
                    std_val,
                    KageStyle::Mincho,
                    ExpansionLimits::default(),
                )?;
                let slots = ContentRefSource::SLOT_ORDER.map(|slot_source| ContentRefSlot {
                    slot_source,
                    actual_source: ContentRefSource::Kage,
                    substituted: slot_source != ContentRefSource::Kage,
                    outline: outline.clone(),
                });
                Ok((
                    comp_cp,
                    ContentReferenceSet {
                        codepoint: comp_cp,
                        slots,
                    },
                ))
            },
        )?;
        Ok(glyph)
    }
}

/// Strictly opt-in (`--features fontdiffuser`) generator adapter wired to `vectorize_fontdiffuser_raster96` (P-14).
#[cfg(feature = "fontdiffuser")]
pub struct FontDiffuserGenerator<'a> {
    model: &'a llmfont_gen::fontdiffuser::FontDiffuser,
    model_hash: String,
    cleanup_config: CleanupConfig,
}

#[cfg(feature = "fontdiffuser")]
impl<'a> FontDiffuserGenerator<'a> {
    pub fn new(
        model: &'a llmfont_gen::fontdiffuser::FontDiffuser,
        model_hash: String,
        cleanup_config: CleanupConfig,
    ) -> Self {
        Self {
            model,
            model_hash,
            cleanup_config,
        }
    }
}

#[cfg(feature = "fontdiffuser")]
impl MissingGlyphGenerator for FontDiffuserGenerator<'_> {
    fn model_id(&self) -> &str {
        llmfont_gen::fontdiffuser::FONTDIFFUSER_MODEL_ID
    }

    fn model_content_hash(&self) -> &str {
        &self.model_hash
    }

    fn generate_initial(
        &mut self,
        ch: char,
        style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        content_refs: &ContentReferenceSet,
        seed: u64,
    ) -> CliResult<CanonicalGlyph> {
        let content_bm = llmfont_core::rasterize_outline(
            &content_refs.slots[0].outline,
            &llmfont_core::RasterOptions::new(96, 96),
        )?;
        let style_bm = llmfont_core::rasterize_glyph(
            &style_refs[0].glyph,
            &llmfont_core::RasterOptions::new(96, 96),
        )?;
        let mut hook = |bm: &llmfont_core::GrayBitmap,
                        cp: char,
                        cfg: &llmfont_vec::GeometricConfig| {
            vectorize_fontdiffuser_raster96(bm, cp, cfg)
        };
        let cfg = llmfont_gen::fontdiffuser::FontDiffuserSamplingConfig {
            seed,
            ..llmfont_gen::fontdiffuser::FontDiffuserSamplingConfig::default()
        };
        Ok(self.model.generate_glyph(
            ch,
            &content_bm,
            &style_bm,
            &cfg,
            0,
            &llmfont_vec::GeometricConfig::default(),
            &self.cleanup_config,
            Some(&mut hook),
        )?)
    }

    fn execute_repair(
        &mut self,
        req: &RepairRequest<'_>,
        skeleton: Option<&StructuralSkeleton>,
        style_samples: &[CanonicalGlyph],
        style_refs: &[SelectedStyleReference; NUM_REFERENCES],
        content_refs: &ContentReferenceSet,
        seed: u64,
    ) -> CliResult<CanonicalGlyph> {
        match &req.action {
            RepairAction::Resample { seed_offset, .. } => {
                self.generate_initial(req.codepoint, style_refs, content_refs, seed.wrapping_add(*seed_offset))
            }
            RepairAction::Reassemble { .. } | RepairAction::BrushFallback { .. } => {
                let skel = skeleton.ok_or_else(|| {
                    CliError::Input(format!("missing skeleton for U+{:04X}", req.codepoint as u32))
                })?;
                Ok(render_calibrated_brush_fallback(
                    req.codepoint,
                    skel,
                    style_samples,
                    &self.cleanup_config,
                )?)
            }
        }
    }
}

struct RepairExecutorBridge<'a> {
    generator: &'a mut dyn MissingGlyphGenerator,
    skeleton: Option<&'a StructuralSkeleton>,
    style_samples: &'a [CanonicalGlyph],
    style_refs: &'a [SelectedStyleReference; NUM_REFERENCES],
    content_refs: &'a ContentReferenceSet,
    seed: u64,
}

impl GlyphRepairExecutor for RepairExecutorBridge<'_> {
    fn execute_repair(&mut self, request: &RepairRequest<'_>) -> QaResult<CanonicalGlyph> {
        self.generator
            .execute_repair(
                request,
                self.skeleton,
                self.style_samples,
                self.style_refs,
                self.content_refs,
                self.seed,
            )
            .map_err(|e| QaError::RepairRecoverable {
                codepoint: request.codepoint,
                reason: e.to_string(),
            })
    }
}

fn open_build_store(args: &BuildArgs) -> CliResult<(WorkspaceStore, WorkspaceConfig, GlyphStandard, bool)> {
    let model_id = validate_astra_model(&args.astra_model)?.to_string();
    let existing_ro = WorkspaceStore::open_readonly(&args.work_dir).ok();
    let existing_std = existing_ro
        .as_ref()
        .and_then(|s| s.get_config_value("glyph_standard").ok().flatten())
        .and_then(|v| v.parse::<GlyphStandard>().ok());
    let glyph_standard = args
        .glyph_standard
        .map(Into::into)
        .or(existing_std)
        .ok_or_else(|| {
            CliError::Input("--glyph-standard <gb|traditional> is required on initial build".into())
        })?;

    let existing_euro = existing_ro
        .as_ref()
        .and_then(|s| s.get_config_value("include_cp936_euro").ok().flatten())
        .is_some_and(|v| v == "1");
    let include_euro = args.include_cp936_euro || existing_euro;
    let existing_rule = existing_ro
        .as_ref()
        .and_then(|s| s.get_config_value("common_rule_version").ok().flatten());
    let existing_alg = existing_ro
        .as_ref()
        .and_then(|s| s.get_config_value("algorithm_version").ok().flatten());
    let existing_budget = existing_ro.as_ref().and_then(|s| s.astra_budget().ok());
    drop(existing_ro);

    let ws_cfg = WorkspaceConfig {
        glyph_standard,
        include_cp936_euro: include_euro,
        common_rule_version: args
            .common_rule_version
            .clone()
            .or(existing_rule)
            .unwrap_or_else(|| "v1".into()),
        algorithm_version: args
            .algorithm_version
            .clone()
            .or(existing_alg)
            .unwrap_or_else(|| "v1".into()),
        max_astra_calls: args
            .max_astra_calls
            .or_else(|| existing_budget.as_ref().map(|b| b.max_calls))
            .unwrap_or(20),
        astra_model: model_id,
    };

    let mut store = if args.max_astra_calls.is_some() {
        WorkspaceStore::open_writer(&args.work_dir, &ws_cfg)?
    } else {
        WorkspaceStore::open_writer_preserving_budget(&args.work_dir, &ws_cfg)?
    };
    let _ = store.recover_in_progress()?;
    let _ = store.recover_intermediate_checkpoints()?;
    let _ = store.invalidate_stale_config()?;
    Ok((store, ws_cfg, glyph_standard, include_euro))
}

/// Production CLI entrypoint for `llmfont build`: holds `WorkspaceLock` across the entire
/// write span (S-09), runs offline preflight BEFORE any model loading (P-34), skips unchanged
/// samples before loading `StarVector-8B` (Carbon-P4), and stages large models strictly one at a time.
pub fn run_build(args: &BuildArgs) -> CliResult<(DeliveryReport, ExitCode)> {
    #[cfg(feature = "fontdiffuser")]
    if args.generator == crate::cli::GeneratorChoice::FontDiffuser {
        eprintln!("{}", llmfont_gen::fontdiffuser::FONTDIFFUSER_LICENSE_NOTICE);
    }

    let (mut store, ws_cfg, glyph_standard, include_euro) = open_build_store(args)?;
    let charset = TargetCharset::with_cp936_euro(include_euro)?;
    let pairing: StylePairing = args.noto_pairing.map(Into::into).unwrap_or(StylePairing::Serif);

    // P-34: verify ALL offline assets BEFORE loading StarVector/FlowVecFont or preprocessing samples.
    if args.offline {
        verify_offline_preflight(&store, pairing, &charset)?;
    }

    let fvf_rec = store.get_asset(FLOWVECFONT_ASSET_ID)?;
    let sv_path = store.get_asset(STARVECTOR_ASSET_ID)?.map(|a| a.path);
    let gw_rec = store
        .get_asset(GLYPHWIKI_ASSET_ID)?
        .ok_or_else(|| CliError::AssetVerification {
            asset: GLYPHWIKI_ASSET_ID.into(),
            reason: "GlyphWiki index missing; run `llmfont prepare`".into(),
        })?;
    let gw_index = GlyphWikiIndex::load_from_path(Path::new(&gw_rec.path))?;

    let target_chars: Vec<char> = if let Some(raw) = &args.chars {
        parse_char_list(raw)?
    } else {
        charset.han_chars().to_vec()
    };
    let target_set: BTreeSet<char> = target_chars.iter().copied().collect();

    // Carbon-P4: inspect --from-stage, --chars, and cached input_hash/cache_key BEFORE loading StarVector-8B.
    let skip_sample_extract = matches!(args.from_stage, Some(BuildStage::Generate | BuildStage::Compile));
    let mut pre_extracted_samples: Option<BTreeMap<char, SampleExtractionOutcome>> = None;
    let mut preloaded_samples = None;

    if !skip_sample_extract && matches!(args.vectorizer, VectorizerChoice::StarVector | VectorizerChoice::Hybrid) {
        let loaded = load_ranked_samples(args, &charset)?;
        let mut stale_chars = BTreeMap::new();
        for (ch, cands) in &loaded.0 {
            if !target_set.contains(ch) {
                continue;
            }
            let input_hash = compute_sample_group_hash(cands)?;
            let sample_key = sample_cache_key(&input_hash, args.vectorizer, glyph_standard, &ws_cfg);
            let needs = match store.get_glyph(*ch)? {
                None => true,
                Some(cp) => {
                    cp.path != GlyphPath::Sample
                        || cp.stage == GlyphStage::Pending
                        || cp.cache_key.as_deref() != Some(sample_key.as_str())
                }
            };
            if needs {
                stale_chars.insert(*ch, cands.clone());
            }
        }

        if !stale_chars.is_empty() {
            let Some(sv_dir) = sv_path else {
                return Err(CliError::AssetVerification {
                    asset: STARVECTOR_ASSET_ID.into(),
                    reason: "StarVector-8B not prepared; run `llmfont prepare`".into(),
                });
            };
            let sv_model = StarVectorModel::load(Path::new(&sv_dir), None)?;
            let sv_backend = StarVectorVectorizer::new(sv_model, StarVectorGenConfig::default());
            let geo_backend = GeometricVectorizer::default();
            let vec_cfg = VectorizeConfig {
                mode: match args.vectorizer {
                    VectorizerChoice::Hybrid => VectorizeMode::Hybrid,
                    _ => VectorizeMode::StarVector,
                },
                ..VectorizeConfig::default()
            };
            let policy = HybridPolicyConfig::default();
            let mut extracted = BTreeMap::new();
            for (ch, cands) in stale_chars {
                let outcome = match args.vectorizer {
                    VectorizerChoice::Hybrid => {
                        extract_sample_glyph_hybrid(ch, &cands, &geo_backend, &sv_backend, &vec_cfg, &policy)?
                    }
                    _ => extract_sample_glyph_with_backend(ch, &cands, &sv_backend, &vec_cfg)?,
                };
                extracted.insert(ch, outcome);
            }
            sv_backend.release()?;
            let _ = clear_cache();
            pre_extracted_samples = Some(extracted);
        }
        preloaded_samples = Some(loaded);
    }

    let kangxi_index = args
        .kangxi_dir
        .as_deref()
        .and_then(|d| KangxiSvgIndex::from_dataset_root(d).ok());
    let kangxi_excluded = args
        .kangxi_dir
        .as_deref()
        .and_then(|d| load_kangxi_excluded_codepoints(d).ok());
    let noto_manifest_path = store
        .get_asset(NOTO_ASSET_ID)?
        .map(|r| std::path::PathBuf::from(r.path));
    let (noto_serif_face, noto_sans_face) = load_noto_sc_faces(noto_manifest_path.as_deref());

    let _mem = memory_stats();

    // P-14: dispatch to FontDiffuser when explicitly opted in via `--features fontdiffuser --generator fontdiffuser`.
    #[cfg(feature = "fontdiffuser")]
    if args.generator == crate::cli::GeneratorChoice::FontDiffuser {
        let fd_dir = args.fontdiffuser_dir.as_deref().ok_or_else(|| {
            CliError::AssetVerification {
                asset: "model:fontdiffuser".into(),
                reason: "pass --fontdiffuser-dir with --generator fontdiffuser".into(),
            }
        })?;
        let fd_hash = compute_dir_file_hash(fd_dir)?;
        let fd_model = llmfont_gen::fontdiffuser::FontDiffuser::from_checkpoint_dir(fd_dir)?;
        let mut generator = FontDiffuserGenerator::new(&fd_model, fd_hash, CleanupConfig::default());
        let res = run_build_with_store(
            &mut store,
            &ws_cfg,
            glyph_standard,
            include_euro,
            args,
            &mut generator,
            pre_extracted_samples,
            preloaded_samples,
            &gw_index,
            kangxi_index.as_ref(),
            kangxi_excluded.as_ref(),
            noto_serif_face.as_ref(),
            noto_sans_face.as_ref(),
        );
        drop(fd_model);
        let _ = clear_cache();
        return res;
    }

    let Some(fvf_rec) = fvf_rec else {
        return Err(CliError::AssetVerification {
            asset: FLOWVECFONT_ASSET_ID.into(),
            reason: "FlowVecFont-REF/XL not prepared; run `llmfont prepare`".into(),
        });
    };
    let asset = SafetensorsAsset::open(Path::new(&fvf_rec.path))?;
    let flow_cfg = FlowConfig::default_ref_xl();
    let vae_cfg = FvfVaeConfig::default_256();
    let (fvf_model, model_hash) = if let Some(ext_path) = &args.extended_vae {
        let ext_asset = SafetensorsAsset::open(ext_path)?;
        let ext_max_len = ext_asset
            .metadata()
            .get("max_len")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(256);
        let ext_vae = load_production_vae_from_safetensors(
            &ext_asset,
            vae_cfg.with_max_len(ext_max_len)?,
        )?;
        let flow = FlowModel::from_safetensors(&asset, flow_cfg)?;
        let ext_codec = CodecConfig {
            max_len: ext_max_len,
            ..CodecConfig::default()
        };
        let (_, ext_sha) = sha256_file_streaming(ext_path)?;
        (
            FlowVecFontRefXl::from_parts(ext_vae, flow, ext_codec, CleanupConfig::default()),
            format!("{}:ext:{ext_sha}", fvf_rec.sha256),
        )
    } else {
        (
            FlowVecFontRefXl::from_safetensors(
                &asset,
                vae_cfg,
                flow_cfg,
                CodecConfig::default(),
                CleanupConfig::default(),
            )?,
            fvf_rec.sha256.clone(),
        )
    };
    let mut generator = FlowVecFontGenerator::new(
        &fvf_model,
        SamplingConfig {
            seed: args.seed,
            ..SamplingConfig::default()
        },
        CleanupConfig::default(),
        CompressionConfig::default(),
    )
    .with_context(
        model_hash,
        &gw_index,
        glyph_standard,
        kangxi_index.as_ref(),
        kangxi_excluded.as_ref(),
        noto_serif_face.as_ref(),
        noto_sans_face.as_ref(),
    );

    let res = run_build_with_store(
        &mut store,
        &ws_cfg,
        glyph_standard,
        include_euro,
        args,
        &mut generator,
        pre_extracted_samples,
        preloaded_samples,
        &gw_index,
        kangxi_index.as_ref(),
        kangxi_excluded.as_ref(),
        noto_serif_face.as_ref(),
        noto_sans_face.as_ref(),
    );
    drop(fvf_model);
    let _ = clear_cache();
    res
}

/// Core testable seam for `llmfont build` using an injectable [`MissingGlyphGenerator`].
pub fn run_build_with_generator(
    args: &BuildArgs,
    generator: &mut dyn MissingGlyphGenerator,
) -> CliResult<(DeliveryReport, ExitCode)> {
    let (mut store, ws_cfg, glyph_standard, include_euro) = open_build_store(args)?;
    let gw_rec = store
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
    let noto_manifest_path = store
        .get_asset(NOTO_ASSET_ID)?
        .map(|r| std::path::PathBuf::from(r.path));
    let (noto_serif_face, noto_sans_face) = load_noto_sc_faces(noto_manifest_path.as_deref());

    run_build_with_store(
        &mut store,
        &ws_cfg,
        glyph_standard,
        include_euro,
        args,
        generator,
        None,
        None,
        &gw_index,
        kangxi_index.as_ref(),
        kangxi_excluded.as_ref(),
        noto_serif_face.as_ref(),
        noto_sans_face.as_ref(),
    )
}

#[allow(clippy::too_many_arguments)]
fn run_build_with_store(
    store: &mut WorkspaceStore,
    ws_cfg: &WorkspaceConfig,
    glyph_standard: GlyphStandard,
    include_euro: bool,
    args: &BuildArgs,
    generator: &mut dyn MissingGlyphGenerator,
    pre_extracted_samples: Option<BTreeMap<char, SampleExtractionOutcome>>,
    preloaded_samples: Option<RankedSamplesLoad>,
    gw_index: &GlyphWikiIndex,
    kangxi_index: Option<&KangxiSvgIndex>,
    kangxi_excluded: Option<&BTreeSet<char>>,
    noto_serif_face: Option<&llmfont_core::ReadOnlyFont>,
    noto_sans_face: Option<&llmfont_core::ReadOnlyFont>,
) -> CliResult<(DeliveryReport, ExitCode)> {
    let cache = ContentAddressedCache::new(args.work_dir.join("cache"));
    let _ = cache.recover_orphans()?;

    let charset = TargetCharset::with_cp936_euro(include_euro)?;
    let pairing: StylePairing = args.noto_pairing.map(Into::into).unwrap_or(StylePairing::Serif);
    let noto_bundle = verify_and_load_noto_bundle(store, pairing, &charset)?;

    let target_chars: Vec<char> = if let Some(raw) = &args.chars {
        parse_char_list(raw)?
    } else {
        charset.han_chars().to_vec()
    };
    let target_set: BTreeSet<char> = target_chars.iter().copied().collect();

    let style_stats_cfg = QualityGateConfig::default();
    let limits = ExpansionLimits::default();
    let cleanup_cfg = CleanupConfig::default();

    let mut sample_warnings: Vec<SampleWarningSummary> = Vec::new();
    let mut japan_fallbacks = BTreeSet::new();
    let mut common_rule_flagged = Vec::new();
    let mut confirmed_sample_glyphs: BTreeMap<char, CanonicalGlyph> = BTreeMap::new();
    let mut sample_count = 0usize;
    let mut fallback_to_missing_count = 0usize;
    let mut force_missing_chars = BTreeSet::new();

    // P-33: preload ALL confirmed Sample Glyphs from SQLite so `--chars` partial reruns
    // keep the full workspace Style Reference pool.
    for (ch, g) in store.load_all_accepted_sample_glyphs(&cache)? {
        confirmed_sample_glyphs.insert(ch, g);
    }

    // Stage 1: Sample Image ingestion, selective replacement invalidation (incl. Missing -> Sample, P-31).
    let skip_sample_extract = matches!(args.from_stage, Some(BuildStage::Generate | BuildStage::Compile));
    let (ranked_by_char, failed_sample_chars) = if skip_sample_extract {
        (BTreeMap::new(), BTreeMap::new())
    } else if let Some(pre) = preloaded_samples {
        pre
    } else {
        load_ranked_samples(args, &charset)?
    };

    if !skip_sample_extract {
        for (ch, reasons) in &failed_sample_chars {
            if !target_set.contains(ch) || ranked_by_char.contains_key(ch) {
                continue;
            }
            let reason = reasons.join("; ");
            let input_hash = hash_str_slice(reasons);
            let existing = store.get_glyph(*ch)?;
            let needs_record = match &existing {
                None => true,
                Some(cp) => {
                    cp.input_hash.as_deref() != Some(input_hash.as_str())
                        || cp.stage == GlyphStage::Pending
                }
            };
            if needs_record {
                if existing.is_none() {
                    store.init_glyph(*ch, GlyphPath::Sample, &charset, &input_hash, generator.model_id())?;
                } else {
                    let _ = store.invalidate_glyph_and_dependents_with_path(
                        *ch,
                        Some(GlyphPath::Sample),
                        "sample image replaced",
                    )?;
                    store.update_input_hash(*ch, &input_hash)?;
                }
                store.transition_glyph(*ch, GlyphStage::SampleExtracted, None, None, None, None)?;
                store.transition_glyph(*ch, GlyphStage::FallbackToMissing, None, None, None, Some(&reason))?;
            }
            fallback_to_missing_count += 1;
            force_missing_chars.insert(*ch);
        }

        for (&ch, cands) in &ranked_by_char {
            if !target_set.contains(&ch) {
                continue;
            }
            let input_hash = compute_sample_group_hash(cands)?;
            let sample_key = sample_cache_key(&input_hash, args.vectorizer, glyph_standard, ws_cfg);
            let existing = store.get_glyph(ch)?;
            let needs_extract = match &existing {
                None => true,
                Some(cp) => {
                    let input_changed = cp.input_hash.as_deref() != Some(input_hash.as_str());
                    let key_changed = cp.cache_key.as_deref() != Some(sample_key.as_str());
                    if input_changed || cp.path == GlyphPath::Missing {
                        // P-31: reset path to Sample when a previously Missing glyph receives a Sample Image.
                        let _ = store.invalidate_glyph_and_dependents_with_path(
                            ch,
                            Some(GlyphPath::Sample),
                            "sample image added/replaced",
                        )?;
                        confirmed_sample_glyphs.remove(&ch);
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
                        if let Some(g) = store.load_cached_glyph(&cache, ch)? {
                            confirmed_sample_glyphs.insert(ch, g);
                            sample_count += 1;
                            continue;
                        }
                    } else if matches!(cp.stage, GlyphStage::FallbackToMissing)
                        || (cp.path == GlyphPath::Missing && cp.error_message.is_some())
                    {
                        fallback_to_missing_count += 1;
                        force_missing_chars.insert(ch);
                        continue;
                    }
                }
            }

            if existing.is_none() {
                store.init_glyph(ch, GlyphPath::Sample, &charset, &input_hash, generator.model_id())?;
            } else {
                store.update_input_hash(ch, &input_hash)?;
            }

            let outcome = if let Some(pre) = pre_extracted_samples.as_ref().and_then(|m| m.get(&ch)) {
                pre.clone()
            } else {
                let vec_cfg = VectorizeConfig {
                    mode: VectorizeMode::Geometric,
                    ..VectorizeConfig::default()
                };
                extract_sample_glyph(ch, cands, &vec_cfg)?
            };

            store.transition_glyph(ch, GlyphStage::SampleExtracted, None, None, None, None)?;
            match outcome {
                SampleExtractionOutcome::Accepted(sample) => {
                    let skel = extract_skeleton(gw_index, ch, glyph_standard, limits).ok();
                    let audit = audit_sample_glyph_warning_only(
                        &sample.glyph,
                        skel.as_ref(),
                        &StyleStats::default(),
                        &style_stats_cfg,
                    )?;
                    let mut warn_msgs: Vec<String> =
                        audit.warnings.iter().map(|w| w.message.clone()).collect();
                    // P-03: record prior failed attempts before the winning ranked sample.
                    for pf in &sample.prior_failures {
                        warn_msgs.push(format!(
                            "prior sample `{}` (rank {}) failed at {:?}: {}",
                            pf.source_id, pf.rank, pf.stage, pf.reason
                        ));
                    }
                    // P-03: record the winning sample's score (NOT always cands.first()).
                    let winning_score = cands
                        .iter()
                        .find(|c| c.source_id == sample.source_id && c.rank == sample.rank as usize)
                        .map(|c| c.score.composite);
                    store.record_accepted_glyph(
                        &cache,
                        ch,
                        &sample.glyph,
                        &sample_key,
                        winning_score,
                    )?;
                    store.persist_sample_warnings(ch, &warn_msgs)?;
                    confirmed_sample_glyphs.insert(ch, sample.glyph);
                    sample_count += 1;
                }
                SampleExtractionOutcome::FallbackToMissing { failures, .. } => {
                    let reason = failures
                        .iter()
                        .map(|f| format!("{}: {}", f.source_id, f.reason))
                        .collect::<Vec<_>>()
                        .join("; ");
                    store.transition_glyph(
                        ch,
                        GlyphStage::FallbackToMissing,
                        Some(&sample_key),
                        None,
                        None,
                        Some(&reason),
                    )?;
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

    // P-39: reconstruct sample warnings from SQLite so resumed builds report identical warnings.
    for (ch, warnings) in store.load_all_sample_warnings()? {
        if target_set.contains(&ch) {
            sample_warnings.push(SampleWarningSummary {
                codepoint: format!("U+{:04X}", ch as u32),
                warnings,
            });
        }
    }

    // Build StyleStats + StyleReferenceCandidates from ALL confirmed workspace Sample Glyphs (P-33).
    let mut style_pairs = Vec::new();
    let mut style_candidates = Vec::new();
    let mut style_samples_vec = Vec::new();
    let mut sample_artifact_hashes: BTreeMap<char, String> = BTreeMap::new();
    for (&ch, glyph) in &confirmed_sample_glyphs {
        if let Ok(Some(cp)) = store.get_glyph(ch) {
            if let Some(ah) = cp.artifact_hash {
                sample_artifact_hashes.insert(ch, ah);
            }
        }
        let skel = extract_skeleton(gw_index, ch, glyph_standard, limits).ok();
        style_pairs.push((glyph, skel));
        style_samples_vec.push(glyph.clone());
        if let Ok(s) = extract_skeleton(gw_index, ch, glyph_standard, limits) {
            style_candidates.push(StyleReferenceCandidate {
                codepoint: ch,
                skeleton: s,
                glyph: glyph.clone(),
            });
        }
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

    // P-39: record BOTH whole-char and subcomponent `-j` fallbacks across all target chars.
    for &ch in &target_chars {
        if let Ok(skel) = extract_skeleton(gw_index, ch, glyph_standard, limits) {
            if skel.variant.used_japan_fallback || !skel.subcomponent_japan_fallbacks.is_empty() {
                japan_fallbacks.insert(format!("U+{:04X}", ch as u32));
            }
        }
    }

    // Stage 2: Missing Glyph generation + real local retries (P-25) + Stage 3 overflow routing (P-11)
    // + bounded 3-round Hard Glyph repair bridged to CodexAstraAdapter.
    let skip_generate = matches!(args.from_stage, Some(BuildStage::Compile));
    if !skip_generate {
        for &ch in &target_chars {
            if confirmed_sample_glyphs.contains_key(&ch) && !force_missing_chars.contains(&ch) {
                continue;
            }
            let skel = extract_skeleton(gw_index, ch, glyph_standard, limits).ok();
            let style_refs = if style_candidates.len() >= NUM_REFERENCES {
                if let Some(target_skel) = skel.as_ref() {
                    retrieve_style_references(target_skel, ch, &style_candidates)?
                } else {
                    std::array::from_fn(|i| SelectedStyleReference {
                        codepoint: style_candidates[i].codepoint,
                        glyph: style_candidates[i].glyph.clone(),
                        score: 0.0,
                        rank: i,
                    })
                }
            } else {
                return Err(CliError::Input(format!(
                    "need at least {NUM_REFERENCES} confirmed Sample Glyphs for style conditioning (found {})",
                    style_candidates.len()
                )));
            };
            let ref_cps: Vec<char> = style_refs.iter().map(|r| r.codepoint).collect();

            // P-32: compute effective cache key over REAL style artifact hashes, ordered refs,
            // real model content hash, seed, standard, rule version, and algorithm version.
            let upstream_hashes: Vec<String> = ref_cps
                .iter()
                .enumerate()
                .map(|(i, c)| {
                    let h = sample_artifact_hashes
                        .get(c)
                        .map(String::as_str)
                        .unwrap_or("missing");
                    format!("{i}:U+{:04X}:{h}", *c as u32)
                })
                .collect();
            let eff_key = CacheKeyInputs {
                input_hash: format!("missing:U+{:04X}:seed={}", ch as u32, args.seed),
                upstream_hashes,
                model_hashes: vec![generator.model_content_hash().to_string()],
                algorithm_version: ws_cfg.algorithm_version.clone(),
                glyph_standard,
                common_rule_version: ws_cfg.common_rule_version.clone(),
            }
            .compute_key();

            if let Some(cp) = store.get_glyph(ch)? {
                if matches!(cp.stage, GlyphStage::Accepted | GlyphStage::Unresolved)
                    && cp.cache_key.as_deref() == Some(eff_key.as_str())
                    && store.load_cached_glyph(&cache, ch)?.is_some()
                {
                    continue;
                }
                if matches!(cp.stage, GlyphStage::Accepted | GlyphStage::Unresolved)
                    && cp.cache_key.as_deref() != Some(eff_key.as_str())
                {
                    let _ = store.invalidate_glyph_and_dependents(ch, "cache key changed")?;
                }
            } else {
                store.init_glyph(ch, GlyphPath::Missing, &charset, "missing", generator.model_id())?;
            }
            store.set_dependencies(ch, &ref_cps)?;

            let providers = ContentRefProviders {
                noto_serif_sc: noto_serif_face,
                noto_sans_sc: noto_sans_face,
                kangxi: kangxi_index,
                kangxi_excluded,
                kage_index: Some(gw_index),
                kage_standard: glyph_standard,
                kage_style: KageStyle::Mincho,
                kage_limits: limits,
            };
            let content_refs = assemble_content_references(ch, &providers)?;

            // P-11: catch recoverable SequenceOverflow / GenerationFailed / PathOps errors per glyph
            // instead of aborting the entire 21,003-glyph build.
            let initial_res = generator.generate_initial(ch, &style_refs, &content_refs, args.seed);
            store.transition_glyph(ch, GlyphStage::GeneratedAudited, None, None, None, None)?;

            let initial_glyph = match initial_res {
                Ok(g) => g,
                Err(CliError::Gen(GenError::SequenceOverflow { .. })) => {
                    let fb = stage3_overflow_fallback(
                        ch,
                        skel.as_ref(),
                        &style_samples_vec,
                        &cleanup_cfg,
                    );
                    match fb {
                        Ok(g) => {
                            let fb_audit =
                                audit_glyph(&g, skel.as_ref(), &style_stats, &style_stats_cfg, 0);
                            if fb_audit.passed_local_gate {
                                store.record_accepted_glyph(&cache, ch, &g, &eff_key, None)?;
                            } else {
                                store.transition_glyph(ch, GlyphStage::Hard, None, None, None, None)?;
                                store.record_terminal_glyph(
                                    &cache,
                                    ch,
                                    &g,
                                    GlyphStage::Unresolved,
                                    &eff_key,
                                    None,
                                    Some("sequence overflow routed to Stage 3 fallback"),
                                )?;
                            }
                        }
                        Err(e) => {
                            store.transition_glyph(ch, GlyphStage::Hard, None, None, None, None)?;
                            store.transition_glyph(
                                ch,
                                GlyphStage::Failed,
                                None,
                                None,
                                None,
                                Some(&e.to_string()),
                            )?;
                        }
                    }
                    continue;
                }
                Err(err) if is_recoverable_gen_error(&err) => {
                    // Route recoverable generation/cleanup failures straight to Stage 3 / Hard fallback.
                    if let Some(s) = skel.as_ref() {
                        match render_calibrated_brush_fallback(ch, s, &style_samples_vec, &cleanup_cfg) {
                            Ok(g) => {
                                store.transition_glyph(ch, GlyphStage::Hard, None, None, None, None)?;
                                store.record_terminal_glyph(
                                    &cache,
                                    ch,
                                    &g,
                                    GlyphStage::Unresolved,
                                    &eff_key,
                                    None,
                                    Some(&err.to_string()),
                                )?;
                            }
                            Err(e2) => {
                                store.transition_glyph(ch, GlyphStage::Hard, None, None, None, None)?;
                                store.transition_glyph(
                                    ch,
                                    GlyphStage::Failed,
                                    None,
                                    None,
                                    None,
                                    Some(&format!("{err}; fallback failed: {e2}")),
                                )?;
                            }
                        }
                    } else {
                        store.transition_glyph(ch, GlyphStage::Hard, None, None, None, None)?;
                        store.transition_glyph(
                            ch,
                            GlyphStage::Failed,
                            None,
                            None,
                            None,
                            Some(&err.to_string()),
                        )?;
                    }
                    continue;
                }
                Err(fatal) => return Err(fatal),
            };

            let mut best_glyph = initial_glyph;
            let mut best_audit =
                audit_glyph(&best_glyph, skel.as_ref(), &style_stats, &style_stats_cfg, 0);
            let mut best_score = CandidateScore::from_audit(&best_audit);
            let mut local_retries_used = 0u32;

            // P-25: perform real local retries (ZERO Astra calls) BEFORE escalating to HardGlyph.
            while best_audit.disposition == GlyphAuditDisposition::LocalRetry
                && local_retries_used < style_stats_cfg.max_local_retries
            {
                local_retries_used += 1;
                let retry_seed = args.seed.wrapping_add(u64::from(local_retries_used) * 101);
                if let Ok(cand) =
                    generator.generate_initial(ch, &style_refs, &content_refs, retry_seed)
                {
                    let cand_audit = audit_glyph(
                        &cand,
                        skel.as_ref(),
                        &style_stats,
                        &style_stats_cfg,
                        local_retries_used,
                    );
                    let cand_score = CandidateScore::from_audit(&cand_audit);
                    if compare_candidates(&best_score, &cand_score) == std::cmp::Ordering::Less {
                        best_glyph = cand;
                        best_audit = cand_audit;
                        best_score = cand_score;
                    } else {
                        best_audit = audit_glyph(
                            &best_glyph,
                            skel.as_ref(),
                            &style_stats,
                            &style_stats_cfg,
                            local_retries_used,
                        );
                    }
                } else {
                    best_audit = audit_glyph(
                        &best_glyph,
                        skel.as_ref(),
                        &style_stats,
                        &style_stats_cfg,
                        local_retries_used,
                    );
                }
            }

            match best_audit.disposition {
                GlyphAuditDisposition::RoutineGlyph => {
                    store.record_accepted_glyph(&cache, ch, &best_glyph, &eff_key, None)?;
                }
                GlyphAuditDisposition::LocalRetry | GlyphAuditDisposition::HardGlyph => {
                    store.transition_glyph(ch, GlyphStage::Hard, None, None, None, None)?;
                    let content_glyphs: Vec<CanonicalGlyph> = content_refs
                        .slots
                        .iter()
                        .filter_map(|s| {
                            llmfont_pathops::cleanup_outline(
                                &s.outline,
                                GlyphProvenance::NotoFallback,
                                llmfont_pathops::MetricsPolicy::HanCentered1000,
                                &cleanup_cfg,
                            )
                            .ok()
                        })
                        .collect();
                    let style_glyphs: Vec<CanonicalGlyph> =
                        style_refs.iter().map(|r| r.glyph.clone()).collect();
                    let ctx = RepairContext {
                        skeleton: skel.as_ref(),
                        style_stats: &style_stats,
                        config: &style_stats_cfg,
                        content_refs: &content_glyphs,
                        style_refs: &style_glyphs,
                        contact_sheet_options: ContactSheetOptions::default(),
                        max_rounds: 3,
                        local_retries_used,
                    };
                    let codex_cfg = CodexAstraConfig {
                        codex_bin: args.codex_bin.clone(),
                        model_id: ws_cfg.astra_model.clone(),
                        offline: args.offline,
                        timeout: Duration::from_secs(120),
                    };
                    let mut bridge = RepairExecutorBridge {
                        generator,
                        skeleton: skel.as_ref(),
                        style_samples: &style_samples_vec,
                        style_refs: &style_refs,
                        content_refs: &content_refs,
                        seed: args.seed,
                    };
                    let mut adapter = CodexAstraAdapter::new(store, codex_cfg);
                    let outcome =
                        repair_hard_glyph(best_glyph, &ctx, Some(&mut adapter), &mut bridge)?;
                    drop(adapter);

                    if outcome.common_rule_flagged {
                        common_rule_flagged.push(format!("U+{:04X}", ch as u32));
                    }
                    for r in 1..=outcome.rounds_executed.min(3) {
                        store.transition_glyph(ch, GlyphStage::Repaired(r), None, None, None, None)?;
                    }
                    match (outcome.status, outcome.best_glyph) {
                        (RepairStatus::Accepted, Some(g)) => {
                            store.record_accepted_glyph(&cache, ch, &g, &eff_key, None)?;
                        }
                        (RepairStatus::Unresolved, Some(g)) => {
                            store.record_terminal_glyph(
                                &cache,
                                ch,
                                &g,
                                GlyphStage::Unresolved,
                                &eff_key,
                                None,
                                outcome
                                    .failure_reason
                                    .as_deref()
                                    .or(Some("retained best valid candidate after repair")),
                            )?;
                        }
                        (_, _) => {
                            store.transition_glyph(
                                ch,
                                GlyphStage::Failed,
                                None,
                                None,
                                None,
                                outcome
                                    .failure_reason
                                    .as_deref()
                                    .or(Some("repair produced no valid glyph")),
                            )?;
                        }
                    }
                }
            }
        }
    }

    // Stage 3: Compile final verified `.ttf` + write machine-readable reports.
    let (han_glyphs, unresolved_count) = store.load_compilable_glyphs(&cache)?;
    if !args.allow_subset && han_glyphs.len() < charset.han_chars().len() {
        return Err(CliError::Input(format!(
            "cannot deliver full font with only {}/{} Han glyphs (pass --allow-subset for staged builds)",
            han_glyphs.len(),
            charset.han_chars().len()
        )));
    }

    let style_metrics = if han_glyphs.iter().any(|g| !g.contours().is_empty()) {
        TargetStyleMetrics::from_han_glyphs(&han_glyphs)?
    } else {
        TargetStyleMetrics::default_1000_upm()
    };
    let (fallback_glyphs, fallback_sources) =
        noto_bundle.materialize_fallbacks(&charset, &style_metrics, &cleanup_cfg)?;
    let fallback_count = fallback_glyphs.len();
    let fallback_sources_count = fallback_sources.len();
    let han_count = han_glyphs.len();

    let mut provenance_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut confirmed_sample_cps: Vec<char> = Vec::new();
    let (mut generated_count, mut component_assembled_count, mut brush_fallback_count) = (0, 0, 0);
    for g in &han_glyphs {
        let label = match g.provenance() {
            GlyphProvenance::SampleGlyph { .. } => {
                confirmed_sample_cps.push(g.codepoint());
                "sample_glyph"
            }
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

    let mut all_glyphs = Vec::with_capacity(han_count + fallback_count);
    all_glyphs.extend(han_glyphs);
    all_glyphs.extend(fallback_glyphs);

    let compile_opts = CompileOptions {
        metadata: FontMetadata {
            family_en: args.family_en.clone(),
            family_zh: args.family_zh.clone(),
            style_en: args.style_en.clone(),
            style_zh: args.style_zh.clone(),
            version: args.version.clone(),
            version_number: args.version.parse::<f64>().unwrap_or(1.0),
            ..FontMetadata::default()
        },
        verify_readback: true,
        // P-23 & P-24: bind confirmed Sample Glyph set & per-glyph Noto Fallback sources!
        confirmed_sample_codepoints: Some(confirmed_sample_cps),
        fallback_sources,
        ..CompileOptions::default()
    };
    let compiled = compile_and_write_ttf(&args.output, &all_glyphs, &charset, &compile_opts)?;

    let snap = store.status_snapshot(&charset)?;
    let astra_audits = store.list_astra_audits()?;
    let delivery = DeliveryReport {
        output_ttf: args.output.to_string_lossy().into_owned(),
        glyph_standard,
        total_target_han: charset.han_chars().len(),
        total_target_fallback: charset.fallback_chars().len(),
        compiled_han: han_count,
        compiled_fallback: fallback_count,
        fallback_sources_count,
        sample_count,
        fallback_to_missing_count,
        generated_count,
        component_assembled_count,
        brush_fallback_count,
        unresolved_count,
        failed_count: snap.stage_counts.failed,
        japan_fallbacks: japan_fallbacks.into_iter().collect(),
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

fn sample_cache_key(
    input_hash: &str,
    vectorizer: VectorizerChoice,
    glyph_standard: GlyphStandard,
    ws_cfg: &WorkspaceConfig,
) -> String {
    let mode_s = match vectorizer {
        VectorizerChoice::Geometric => "geometric",
        VectorizerChoice::StarVector => "starvector",
        VectorizerChoice::Hybrid => "hybrid",
    };
    CacheKeyInputs {
        input_hash: input_hash.to_string(),
        upstream_hashes: vec![],
        model_hashes: vec![format!("vectorizer:{mode_s}")],
        algorithm_version: ws_cfg.algorithm_version.clone(),
        glyph_standard,
        common_rule_version: ws_cfg.common_rule_version.clone(),
    }
    .compute_key()
}

fn stage3_overflow_fallback(
    ch: char,
    skeleton: Option<&StructuralSkeleton>,
    style_samples: &[CanonicalGlyph],
    cleanup_cfg: &CleanupConfig,
) -> CliResult<CanonicalGlyph> {
    let skel = skeleton.ok_or_else(|| {
        CliError::Input(format!(
            "cannot run Stage 3 fallback without StructuralSkeleton for U+{:04X}",
            ch as u32
        ))
    })?;
    if skel.has_reliable_decomposition && !skel.component_tree.is_empty() {
        if let Ok(g) = reassemble_from_components(ch, skel, cleanup_cfg, |node| {
            let comp_cp = parse_component_codepoint(&node.resolved_name).unwrap_or(ch);
            render_calibrated_brush_fallback(comp_cp, skel, style_samples, cleanup_cfg)
        }) {
            return Ok(g);
        }
    }
    Ok(render_calibrated_brush_fallback(
        ch,
        skel,
        style_samples,
        cleanup_cfg,
    )?)
}

fn is_recoverable_gen_error(err: &CliError) -> bool {
    matches!(
        err,
        CliError::Gen(
            GenError::GenerationFailed(_)
                | GenError::PathOps(_)
                | GenError::InvalidOutline(_)
                | GenError::SequenceOverflow { .. }
        )
    )
}

type RankedSamplesLoad = (
    BTreeMap<char, Vec<llmfont_img::RankedSample>>,
    BTreeMap<char, Vec<String>>,
);

fn load_ranked_samples(args: &BuildArgs, charset: &TargetCharset) -> CliResult<RankedSamplesLoad> {
    let pre_cfg = PreprocessConfig::default();
    let weights = QualityWeights::default();
    let raw_entries: Vec<(String, char, std::path::PathBuf, bool)> =
        if let Some(manifest_path) = &args.samples_manifest {
            let ingested = load_manifest(manifest_path, charset)?;
            // P-02: never silently drop manifest validation diagnostics.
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
            discover_calligraphy_dataset(dir, None)?
                .into_iter()
                .filter(|d| charset.is_han(d.character))
                .map(|d| (d.source_id, d.character, d.path, false))
                .collect()
        } else {
            Vec::new()
        };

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
    Ok((rank_samples_by_char(candidates, &weights), failed))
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

fn load_noto_sc_faces(
    manifest_path: Option<&Path>,
) -> (Option<llmfont_core::ReadOnlyFont>, Option<llmfont_core::ReadOnlyFont>) {
    let Some(mp) = manifest_path else {
        return (None, None);
    };
    let Ok(raw) = fs::read_to_string(mp) else {
        return (None, None);
    };
    let Ok(pin) = serde_json::from_str::<crate::assets::NotoPinManifest>(&raw) else {
        return (None, None);
    };
    let Some(dir) = mp.parent() else {
        return (None, None);
    };
    let serif =
        llmfont_core::ReadOnlyFont::from_path(dir.join(pin.filename_for(NotoFontSlot::SerifSc))).ok();
    let sans =
        llmfont_core::ReadOnlyFont::from_path(dir.join(pin.filename_for(NotoFontSlot::SansSc))).ok();
    (serif, sans)
}

fn parse_component_codepoint(name: &str) -> Option<char> {
    let base = name.split('-').next()?;
    let hex = base.strip_prefix('u')?;
    let val = u32::from_str_radix(hex, 16).ok()?;
    char::from_u32(val)
}

/// Bridge `llmfont_vec::GeometricVectorizer` into `llmfont_gen::fontdiffuser::raster96_to_canonical_glyph`
/// (strictly absent on default builds).
#[cfg(feature = "fontdiffuser")]
pub fn vectorize_fontdiffuser_raster96(
    bitmap: &llmfont_core::GrayBitmap,
    codepoint: char,
    cfg: &llmfont_vec::GeometricConfig,
) -> llmfont_gen::GenResult<llmfont_core::RawOutline> {
    use llmfont_img::{NormalizedSampleImage, PreprocessDiagnostics};
    use llmfont_vec::VectorizerBackend;

    let sample = NormalizedSampleImage {
        width: bitmap.width,
        height: bitmap.height,
        mask: bitmap.clone(),
        gray: bitmap.clone(),
        diagnostics: PreprocessDiagnostics {
            source_width: bitmap.width,
            source_height: bitmap.height,
            crop_bbox: (0, 0, bitmap.width, bitmap.height),
            deskew_angle_deg: 0.0,
            threshold: 128,
            polarity_inverted: false,
            red_seal_pixels_removed: 0,
            gridline_pixels_removed: 0,
            neighbor_components_removed: 0,
            ambiguous_components_retained: 0,
            detached_components_preserved: 0,
            border_clipping_fraction: 0.0,
            ink_ratio: 0.25,
            source_sharpness: 1.0,
            source_contrast: 1.0,
            source_noise: 0.0,
            source_centering: 1.0,
            low_confidence: false,
            warnings: Vec::new(),
        },
    };
    let vec_backend = llmfont_vec::GeometricVectorizer::new(*cfg);
    vec_backend
        .vectorize_raw(&sample, codepoint)
        .map_err(|e| llmfont_gen::GenError::InvalidOutline(e.to_string()))
}

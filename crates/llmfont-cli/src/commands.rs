use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use llmfont_core::{KangxiSvgIndex, TargetCharset};
use llmfont_gen::{
    assemble_content_references, load_kangxi_excluded_codepoints, retrieve_style_references,
    CodecConfig, CompressionConfig, ContentRefProviders, FlowConfig, FlowVecFontRefXl,
    FvfVaeConfig, GenerationRequest, SamplingConfig, StyleReferenceCandidate, NUM_REFERENCES,
};
use llmfont_kage::{extract_skeleton, ExpansionLimits, GlyphStandard, GlyphWikiIndex, KageStyle};
use llmfont_mlx::SafetensorsAsset;
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};
use llmfont_qa::{
    render_contact_sheet, review_validation_sheet, AstraReviewOutcome, AstraSuggestedAction,
    ContactSheetEntry, ContactSheetOptions,
};
use llmfont_ttf::{
    compile_and_write_ttf, CompileOptions, FontMetadata, NotoFontSlot, StylePairing,
    TargetStyleMetrics,
};
use serde::{Deserialize, Serialize};

use crate::assets::{
    prepare_glyphwiki_index, prepare_model_assets, prepare_noto_bundle, verify_and_load_noto_bundle,
    verify_offline_preflight, GlyphWikiPrepareReport, ModelPaths, ModelPrepareReport,
    NotoPrepareReport, ReqwestFetcher, FLOWVECFONT_ASSET_ID, GLYPHWIKI_ASSET_ID, NOTO_ASSET_ID,
};
use crate::astra::{validate_astra_model, CodexAstraAdapter, CodexAstraConfig};
use crate::cache::{atomic_write_bytes, ContentAddressedCache};
use crate::cli::{Cli, Commands, CompileArgs, PrepareArgs, StatusArgs, ValidateArgs};
use crate::error::{CliError, CliResult, ExitCode};
use crate::store::{StatusSnapshot, WorkspaceConfig, WorkspaceStore};

const DEFAULT_GLYPHWIKI_DUMP: &str = "3rd/glyphwiki/dump_newest_only.txt";
const DEFAULT_GLYPHWIKI_ALL_VERSIONS: &str = "3rd/glyphwiki/dump_all_versions.txt";
const DEFAULT_FLOWVECFONT_CKPT: &str = "models/flowvecfont/flowvecfont-ref-xl/model.ckpt";
const DEFAULT_STARVECTOR_DIR: &str = "models/starvector/starvector-8b-im2svg";

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PrepareSummary {
    pub noto: NotoPrepareReport,
    pub glyphwiki: Option<GlyphWikiPrepareReport>,
    pub models: ModelPrepareReport,
    pub offline: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompileSummary {
    pub output_path: PathBuf,
    pub han_count: usize,
    pub fallback_count: usize,
    pub unresolved_count: usize,
    pub num_glyphs: u16,
    pub cmap_count: usize,
    pub loca_format: u8,
    pub max_cu2qu_error: f64,
}

/// Dispatch a parsed [`Cli`] command and return the process [`ExitCode`].
pub fn run_cli(cli: Cli) -> CliResult<ExitCode> {
    match cli.command {
        Commands::Prepare(args) => {
            let summary = run_prepare(&args)?;
            println!(
                "Prepared workspace {}: Noto={} symbols, GlyphWiki={} Han, StarVector={} shards",
                args.work_dir.display(),
                summary.noto.fallback_coverage_count,
                summary
                    .glyphwiki
                    .as_ref()
                    .map_or(0, |g| g.han_covered),
                summary.models.starvector_shard_count
            );
            Ok(ExitCode::Success)
        }
        Commands::Compile(args) => {
            let (summary, code) = run_compile(&args)?;
            println!(
                "Compiled {} ({} glyphs: {} Han + {} Fallback, {} unresolved, max_cu2qu={:.3})",
                summary.output_path.display(),
                summary.num_glyphs,
                summary.han_count,
                summary.fallback_count,
                summary.unresolved_count,
                summary.max_cu2qu_error
            );
            Ok(code)
        }
        Commands::Status(args) => {
            let output = run_status(&args)?;
            println!("{output}");
            Ok(ExitCode::Success)
        }
        Commands::Validate(args) => {
            let report = run_validate(&args)?;
            println!(
                "Validated {} pre-clearance glyphs (offline_bypass={}, verdict={}, common_rule_defects={})",
                report.codepoints.len(),
                report.offline_bypass.is_some(),
                report.verdict.as_deref().unwrap_or("bypass"),
                report.common_rule_counts.values().sum::<usize>()
            );
            Ok(ExitCode::Success)
        }
        Commands::Build(args) => {
            let (report, code) = crate::build::run_build(&args)?;
            println!(
                "Built {} ({}/{} Han + {} Fallback, samples={}, gen={}, brush={}, unresolved={}, astra={}/{})",
                report.output_ttf,
                report.compiled_han,
                report.total_target_han,
                report.compiled_fallback,
                report.sample_count,
                report.generated_count,
                report.brush_fallback_count,
                report.unresolved_count,
                report.astra_budget.reserved_calls,
                report.astra_budget.max_calls
            );
            Ok(code)
        }
        Commands::FinetuneVae(args) => {
            let report = crate::finetune::run_finetune_vae(&args)?;
            println!(
                "Finetuned FVF-VAE max_len={} steps={} loss={:.4} promoted={} dir={}",
                report.target_max_len,
                report.steps_executed,
                report.final_loss,
                report.promoted,
                report.checkpoint_dir
            );
            Ok(ExitCode::Success)
        }
        Commands::Benchmark(args) => {
            let report = crate::benchmark::run_benchmark(&args)?;
            println!(
                "Benchmark passed={} across {} styles (overflow raw<=256: {}, 257-512: {}, 513-1024: {}, >1024: {})",
                report.passed,
                report.styles.len(),
                report.overflow.raw_le_256,
                report.overflow.raw_257_to_512,
                report.overflow.raw_513_to_1024,
                report.overflow.raw_gt_1024
            );
            Ok(if report.passed {
                ExitCode::Success
            } else {
                ExitCode::RuntimeError
            })
        }
    }
}

pub fn run_prepare(args: &PrepareArgs) -> CliResult<PrepareSummary> {
    let existing_standard = WorkspaceStore::open_readonly(&args.work_dir)
        .ok()
        .and_then(|s| s.get_config_value("glyph_standard").ok().flatten())
        .and_then(|v| v.parse::<GlyphStandard>().ok());
    let glyph_standard = args
        .glyph_standard
        .map(Into::into)
        .or(existing_standard)
        .unwrap_or(GlyphStandard::Gb);

    let existing_budget = WorkspaceStore::open_readonly(&args.work_dir)
        .ok()
        .and_then(|s| s.astra_budget().ok());
    let ws_cfg = WorkspaceConfig {
        glyph_standard,
        include_cp936_euro: args.include_cp936_euro,
        common_rule_version: args.common_rule_version.clone(),
        algorithm_version: args.algorithm_version.clone(),
        // P-29: inherit existing cap when --max-astra-calls is omitted on re-run.
        max_astra_calls: args
            .max_astra_calls
            .or_else(|| existing_budget.as_ref().map(|b| b.max_calls))
            .unwrap_or(20),
        astra_model: args.astra_model.clone(),
    };

    let mut store = if args.max_astra_calls.is_some() {
        WorkspaceStore::open_writer(&args.work_dir, &ws_cfg)?
    } else {
        WorkspaceStore::open_writer_preserving_budget(&args.work_dir, &ws_cfg)?
    };
    let _ = store.invalidate_stale_config()?;
    let cache = ContentAddressedCache::new(args.work_dir.join("cache"));
    let _ = cache.recover_orphans()?;

    let pairing: StylePairing = args.noto_pairing.into();
    let charset = TargetCharset::with_cp936_euro(args.include_cp936_euro)?;
    let fetcher = ReqwestFetcher;

    let noto = prepare_noto_bundle(
        &mut store,
        args.assets_dir.as_deref(),
        args.noto_pins.as_deref(),
        args.offline,
        pairing,
        &charset,
        &fetcher,
    )?;

    let gw_dump = args.glyphwiki_dump.clone().or_else(|| {
        let p = PathBuf::from(DEFAULT_GLYPHWIKI_DUMP);
        p.is_file().then_some(p)
    });
    let gw_all = args.glyphwiki_all_versions.clone().or_else(|| {
        let p = PathBuf::from(DEFAULT_GLYPHWIKI_ALL_VERSIONS);
        p.is_file().then_some(p)
    });
    let glyphwiki = if let Some(dump_path) = gw_dump {
        Some(prepare_glyphwiki_index(
            &mut store,
            &dump_path,
            gw_all.as_deref(),
            &charset,
        )?)
    } else if args.offline {
        return Err(CliError::AssetVerification {
            asset: "glyphwiki:gbk-closure".into(),
            reason: "missing --glyphwiki-dump in --offline mode".into(),
        });
    } else {
        None
    };

    let explicit_models = args.flowvecfont_ckpt.is_some() || args.starvector_dir.is_some();
    let flowvecfont_ckpt = args.flowvecfont_ckpt.clone().or_else(|| {
        (!explicit_models && Path::new(DEFAULT_FLOWVECFONT_CKPT).is_file())
            .then(|| PathBuf::from(DEFAULT_FLOWVECFONT_CKPT))
    });
    let starvector_dir = args.starvector_dir.clone().or_else(|| {
        (!explicit_models && Path::new(DEFAULT_STARVECTOR_DIR).is_dir())
            .then(|| PathBuf::from(DEFAULT_STARVECTOR_DIR))
    });

    let model_paths = ModelPaths {
        flowvecfont_ckpt,
        starvector_dir,
        #[cfg(feature = "fontdiffuser")]
        fontdiffuser_dir: if args.use_fontdiffuser {
            args.fontdiffuser_dir.clone()
        } else {
            None
        },
    };
    let models = prepare_model_assets(&mut store, &model_paths)?;

    if args.offline {
        verify_offline_preflight(&store, pairing, &charset)?;
    }

    Ok(PrepareSummary {
        noto,
        glyphwiki,
        models,
        offline: args.offline,
    })
}

pub fn run_compile(args: &CompileArgs) -> CliResult<(CompileSummary, ExitCode)> {
    // Open read-only first to load stored workspace configuration without overwriting it.
    let existing = WorkspaceStore::open_readonly(&args.work_dir)?;
    let glyph_standard: GlyphStandard = existing
        .get_config_value("glyph_standard")?
        .ok_or_else(|| CliError::Input("missing glyph_standard in workspace config".into()))?
        .parse()?;
    let include_cp936_euro = existing.get_config_value("include_cp936_euro")?.as_deref() == Some("1");
    let common_rule_version = existing
        .get_config_value("common_rule_version")?
        .unwrap_or_else(|| "v1".into());
    let algorithm_version = existing
        .get_config_value("algorithm_version")?
        .unwrap_or_else(|| "v1".into());
    let budget = existing.astra_budget()?;
    drop(existing);

    let ws_cfg = WorkspaceConfig {
        glyph_standard,
        include_cp936_euro,
        common_rule_version,
        algorithm_version,
        max_astra_calls: budget.max_calls,
        astra_model: budget.model_id,
    };
    let store = WorkspaceStore::open_writer(&args.work_dir, &ws_cfg)?;
    let cache = ContentAddressedCache::new(args.work_dir.join("cache"));
    let _ = cache.recover_orphans()?;

    let charset = TargetCharset::with_cp936_euro(include_cp936_euro)?;
    let pairing: StylePairing = args.noto_pairing.map(Into::into).unwrap_or(StylePairing::Serif);

    // Offline verification: compile never uses network.
    let noto_bundle = verify_and_load_noto_bundle(&store, pairing, &charset)?;

    let (han_glyphs, unresolved_count) = store.load_compilable_glyphs(&cache)?;
    let han_count = han_glyphs.len();
    if !args.allow_subset && han_count < charset.han_chars().len() {
        return Err(CliError::Input(format!(
            "cannot compile full font with only {han_count}/{} Han glyphs ready (pass --allow-subset for partial inspection)",
            charset.han_chars().len()
        )));
    }

    let style = if han_glyphs.iter().any(|g| !g.contours().is_empty()) {
        TargetStyleMetrics::from_han_glyphs(&han_glyphs)?
    } else {
        TargetStyleMetrics::default_1000_upm()
    };
    let (fallback_glyphs, _) =
        noto_bundle.materialize_fallbacks(&charset, &style, &CleanupConfig::default())?;
    let fallback_count = fallback_glyphs.len();

    let mut all_glyphs = Vec::with_capacity(han_count + fallback_count);
    all_glyphs.extend(han_glyphs);
    all_glyphs.extend(fallback_glyphs);

    let version_number = args.version.parse::<f64>().unwrap_or(1.0);
    let options = CompileOptions {
        metadata: FontMetadata {
            family_en: args.family_en.clone(),
            family_zh: args.family_zh.clone(),
            style_en: args.style_en.clone(),
            style_zh: args.style_zh.clone(),
            version: args.version.clone(),
            version_number,
            ..FontMetadata::default()
        },
        verify_readback: true,
        ..CompileOptions::default()
    };

    let compiled = compile_and_write_ttf(&args.output, &all_glyphs, &charset, &options)?;
    let exit_code = if unresolved_count > 0 {
        ExitCode::Unresolved
    } else {
        ExitCode::Success
    };

    Ok((
        CompileSummary {
            output_path: args.output.clone(),
            han_count,
            fallback_count,
            unresolved_count,
            num_glyphs: compiled.num_glyphs,
            cmap_count: compiled.cmap_count,
            loca_format: compiled.loca_format,
            max_cu2qu_error: compiled.max_cu2qu_error,
        },
        exit_code,
    ))
}

pub fn run_status(args: &StatusArgs) -> CliResult<String> {
    let store = WorkspaceStore::open_readonly(&args.work_dir)?;
    let include_euro = store.get_config_value("include_cp936_euro")?.as_deref() == Some("1");
    let charset = TargetCharset::with_cp936_euro(include_euro)?;
    let snapshot = store.status_snapshot(&charset)?;
    if args.json {
        Ok(serde_json::to_string_pretty(&snapshot)?)
    } else {
        Ok(format_status_text(&snapshot))
    }
}

pub fn format_status_text(snap: &StatusSnapshot) -> String {
    let sc = &snap.stage_counts;
    let std_s = snap
        .glyph_standard
        .map_or("unset".into(), |s| s.to_string());
    let mut out = String::new();
    out.push_str(&format!(
        "LLMFont workspace status (standard={std_s}, rule={}, euro={})\n",
        snap.common_rule_version.as_deref().unwrap_or("unset"),
        if snap.include_cp936_euro { 964 } else { 963 }
    ));
    out.push_str(&format!(
        "Han Characters: {} total | Accepted: {} | Unresolved: {} | Failed: {} | Pending: {} | Untracked: {}\n",
        snap.total_han, sc.accepted, sc.unresolved, sc.failed, sc.pending, sc.untracked
    ));
    out.push_str(&format!(
        "Active stages: SampleExtracted={} FallbackToMissing={} GeneratedAudited={} Hard={} Repaired=({}/{}/{})\n",
        sc.sample_extracted,
        sc.fallback_to_missing,
        sc.generated_audited,
        sc.hard,
        sc.repaired_1,
        sc.repaired_2,
        sc.repaired_3
    ));
    out.push_str(&format!(
        "Astra budget: {}/{} remaining (reserved={}, model={})\n",
        snap.astra_budget.remaining_calls(),
        snap.astra_budget.max_calls,
        snap.astra_budget.reserved_calls,
        snap.astra_budget.model_id
    ));
    out.push_str(&format!("Assets prepared: {}\n", snap.assets.len()));
    for asset in &snap.assets {
        let short_sha = &asset.sha256[..asset.sha256.len().min(12)];
        out.push_str(&format!(
            "  - {} [{}] sha256={short_sha} license={}\n",
            asset.asset_id,
            asset.kind,
            asset.license.as_deref().unwrap_or("-")
        ));
    }
    if !snap.failed_codepoints.is_empty() {
        out.push_str(&format!("Failed codepoints: {}\n", snap.failed_codepoints.join(", ")));
    }
    if !snap.unresolved_codepoints.is_empty() {
        out.push_str(&format!(
            "Unresolved codepoints: {}\n",
            snap.unresolved_codepoints.join(", ")
        ));
    }
    out.trim_end().to_string()
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidationRunReport {
    pub codepoints: Vec<String>,
    pub model_id: String,
    pub verdict: Option<String>,
    pub offline_bypass: Option<String>,
    pub common_rule_counts: BTreeMap<String, usize>,
    pub common_rule_hints: Vec<String>,
}

/// Run `llmfont validate` using prepared GlyphWiki/cache assets to assemble bounded
/// pre-clearance Contact Sheets without committing batch Routine Glyph acceptance.
pub fn run_validate(args: &ValidateArgs) -> CliResult<ValidationRunReport> {
    let model_id = validate_astra_model(&args.astra_model)?.to_string();
    let sample_size = args.sample_size.clamp(1, 32);

    let existing = WorkspaceStore::open_readonly(&args.work_dir)?;
    let glyph_standard: GlyphStandard = existing
        .get_config_value("glyph_standard")?
        .ok_or_else(|| CliError::Input("missing glyph_standard in workspace config".into()))?
        .parse()?;
    let include_cp936_euro = existing.get_config_value("include_cp936_euro")?.as_deref() == Some("1");
    let common_rule_version = existing
        .get_config_value("common_rule_version")?
        .unwrap_or_else(|| "v1".into());
    let algorithm_version = existing
        .get_config_value("algorithm_version")?
        .unwrap_or_else(|| "v1".into());
    let budget = existing.astra_budget()?;
    drop(existing);

    let ws_cfg = WorkspaceConfig {
        glyph_standard,
        include_cp936_euro,
        common_rule_version,
        algorithm_version,
        max_astra_calls: args.max_astra_calls.unwrap_or(budget.max_calls),
        astra_model: model_id.clone(),
    };
    let mut store = WorkspaceStore::open_writer(&args.work_dir, &ws_cfg)?;
    let (cleared_routine, samples) = store.cleared_routine_and_sample_codepoints()?;
    let charset = TargetCharset::with_cp936_euro(include_cp936_euro)?;

    let target_chars = if let Some(raw) = &args.chars {
        let parsed = parse_char_list(raw)?;
        if parsed.len() > sample_size {
            return Err(CliError::Input(format!(
                "--chars count {} exceeds --sample-size {sample_size}",
                parsed.len()
            )));
        }
        parsed
    } else {
        select_default_validation_chars(&charset, &cleared_routine, &samples, sample_size)
    };

    // Fail fast before any synthesis or rendering if caller requested forbidden codepoints.
    for &ch in &target_chars {
        if cleared_routine.contains(&ch) {
            return Err(CliError::Qa(
                llmfont_qa::QaError::RoutineGlyphEscalationBlocked {
                    codepoint: ch,
                    reason: "already-cleared RoutineGlyph cannot bypass gate via validate".into(),
                },
            ));
        }
        if samples.contains(&ch) {
            return Err(CliError::Qa(llmfont_qa::QaError::SampleGlyphImmutable {
                codepoint: ch,
                reason: "confirmed SampleGlyph cannot be routed to Astra validation".into(),
            }));
        }
    }

    let gw_rec = store
        .get_asset(GLYPHWIKI_ASSET_ID)?
        .ok_or_else(|| CliError::AssetVerification {
            asset: GLYPHWIKI_ASSET_ID.into(),
            reason: "GlyphWiki index required for validate; run `llmfont prepare`".into(),
        })?;
    let index = GlyphWikiIndex::load_from_path(Path::new(&gw_rec.path))?;
    let cache = ContentAddressedCache::new(args.work_dir.join("cache"));
    let all_samples = store.load_all_accepted_sample_glyphs(&cache)?;
    let limits = ExpansionLimits::default();
    let style_candidates: Vec<StyleReferenceCandidate> = all_samples
        .iter()
        .filter_map(|(ch, g)| {
            extract_skeleton(&index, *ch, glyph_standard, limits)
                .ok()
                .map(|skeleton| StyleReferenceCandidate {
                    codepoint: *ch,
                    skeleton,
                    glyph: g.clone(),
                })
        })
        .collect();
    if style_candidates.len() < NUM_REFERENCES {
        return Err(CliError::Input(format!(
            "validate requires at least {NUM_REFERENCES} confirmed Sample Glyphs in workspace for real 4+4 conditioning (found {})",
            style_candidates.len()
        )));
    }

    let noto_manifest_path = store
        .get_asset(NOTO_ASSET_ID)?
        .map(|r| PathBuf::from(r.path));
    let (noto_serif_face, noto_sans_face) = load_noto_sc_for_validate(noto_manifest_path.as_deref());
    let kangxi_index = args
        .kangxi_dir
        .as_deref()
        .and_then(|d| KangxiSvgIndex::from_dataset_root(d).ok());
    let kangxi_excluded = args
        .kangxi_dir
        .as_deref()
        .and_then(|d| load_kangxi_excluded_codepoints(d).ok());
    let providers = ContentRefProviders {
        noto_serif_sc: noto_serif_face.as_ref(),
        noto_sans_sc: noto_sans_face.as_ref(),
        kangxi: kangxi_index.as_ref(),
        kangxi_excluded: kangxi_excluded.as_ref(),
        kage_index: Some(&index),
        kage_standard: glyph_standard,
        kage_style: KageStyle::Mincho,
        kage_limits: limits,
    };

    let cleanup_cfg = CleanupConfig::default();

    // P-26: generate real candidates via active generator using 4 Style + 4 Content Refs
    // (never substitute raw KAGE Mincho twice).
    #[cfg(feature = "fontdiffuser")]
    let fd_model = if args.generator == crate::cli::GeneratorChoice::FontDiffuser {
        eprintln!("{}", llmfont_gen::fontdiffuser::FONTDIFFUSER_LICENSE_NOTICE);
        let fd_dir = args.fontdiffuser_dir.as_deref().ok_or_else(|| {
            CliError::AssetVerification {
                asset: "model:fontdiffuser".into(),
                reason: "pass --fontdiffuser-dir with --generator fontdiffuser".into(),
            }
        })?;
        Some(llmfont_gen::fontdiffuser::FontDiffuser::from_checkpoint_dir(fd_dir)?)
    } else {
        None
    };

    #[cfg(feature = "fontdiffuser")]
    let use_fvf = fd_model.is_none();
    #[cfg(not(feature = "fontdiffuser"))]
    let use_fvf = true;

    let fvf_model = if use_fvf {
        let fvf_path = if let Some(p) = &args.flowvecfont_ckpt {
            p.clone()
        } else {
            let rec = store
                .get_asset(FLOWVECFONT_ASSET_ID)?
                .ok_or_else(|| CliError::AssetVerification {
                    asset: FLOWVECFONT_ASSET_ID.into(),
                    reason: "FlowVecFont-REF/XL weights required for validate; run `llmfont prepare` or pass --flowvecfont-ckpt".into(),
                })?;
            PathBuf::from(rec.path)
        };
        let asset = SafetensorsAsset::open(&fvf_path)?;
        Some(FlowVecFontRefXl::from_safetensors(
            &asset,
            FvfVaeConfig::default_256(),
            FlowConfig::default_ref_xl(),
            CodecConfig::default(),
            cleanup_cfg,
        )?)
    } else {
        None
    };

    let mut entries = Vec::with_capacity(target_chars.len());
    for ch in target_chars {
        let target_skel = extract_skeleton(&index, ch, glyph_standard, limits)?;
        let style_refs = retrieve_style_references(&target_skel, ch, &style_candidates)?;
        let content_refs = assemble_content_references(ch, &providers)?;

        let candidate = if let Some(model) = &fvf_model {
            model
                .generate(&GenerationRequest {
                    codepoint: ch,
                    style_refs: &style_refs,
                    content_refs: &content_refs,
                    sampling: SamplingConfig::default(),
                    repair_round: 0,
                    compression: CompressionConfig::default(),
                })?
                .glyph
        } else {
            #[cfg(feature = "fontdiffuser")]
            {
                let fd = fd_model.as_ref().expect("fontdiffuser loaded");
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
                    crate::build::vectorize_fontdiffuser_raster96(bm, cp, cfg)
                };
                fd.generate_glyph(
                    ch,
                    &content_bm,
                    &style_bm,
                    &llmfont_gen::fontdiffuser::FontDiffuserSamplingConfig::default(),
                    0,
                    &llmfont_vec::GeometricConfig::default(),
                    &cleanup_cfg,
                    Some(&mut hook),
                )?
            }
            #[cfg(not(feature = "fontdiffuser"))]
            {
                unreachable!("FlowVecFont always active in default builds")
            }
        };

        let content_glyphs: Vec<llmfont_core::CanonicalGlyph> = content_refs
            .slots
            .iter()
            .filter_map(|s| {
                cleanup_outline(
                    &s.outline,
                    llmfont_core::GlyphProvenance::NotoFallback,
                    MetricsPolicy::HanCentered1000,
                    &cleanup_cfg,
                )
                .ok()
            })
            .collect();
        let style_glyphs: Vec<llmfont_core::CanonicalGlyph> =
            style_refs.iter().map(|r| r.glyph.clone()).collect();
        entries.push(ContactSheetEntry {
            codepoint: ch,
            candidate,
            content_refs: content_glyphs,
            style_refs: style_glyphs,
            label: Some(format!("U+{:04X}", ch as u32)),
        });
    }

    let codex_cfg = CodexAstraConfig {
        codex_bin: args.codex_bin.clone(),
        model_id,
        offline: args.offline,
        timeout: Duration::from_secs(args.timeout_secs),
    };
    run_validate_with_candidates(&mut store, args, &entries, &codex_cfg)
}

/// Core testable seam for `llmfont validate`: enforces cleared-Routine/Sample gates,
/// renders Contact Sheet PNG, calls `review_validation_sheet`, and aggregates `common_rule` hints.
pub fn run_validate_with_candidates(
    store: &mut WorkspaceStore,
    args: &ValidateArgs,
    entries: &[ContactSheetEntry],
    codex_cfg: &CodexAstraConfig,
) -> CliResult<ValidationRunReport> {
    let model_id = validate_astra_model(&codex_cfg.model_id)?.to_string();
    let sample_size = args.sample_size.clamp(1, 32);
    if entries.is_empty() {
        return Err(CliError::Input(
            "validate requires at least one pre-clearance candidate".into(),
        ));
    }
    if entries.len() > sample_size {
        return Err(CliError::Input(format!(
            "validate candidate count {} exceeds --sample-size {sample_size}",
            entries.len()
        )));
    }

    let (cleared_routine, samples) = store.cleared_routine_and_sample_codepoints()?;
    let target_cps: Vec<char> = entries.iter().map(|e| e.codepoint).collect();

    let sheet = render_contact_sheet(
        entries,
        &ContactSheetOptions {
            max_entries: sample_size,
            ..ContactSheetOptions::default()
        },
    )?;
    if let Some(sheet_out) = &args.sheet_out {
        atomic_write_bytes(sheet_out, &sheet.png_bytes)?;
    }

    let mut adapter = CodexAstraAdapter::new(store, codex_cfg.clone());
    let outcome = review_validation_sheet(
        &mut adapter,
        &target_cps,
        &cleared_routine,
        &samples,
        sheet.png_bytes,
        Some("bounded pre-clearance Algorithmic Validation".into()),
    )?;

    let mut common_rule_counts = BTreeMap::new();
    let mut verdict = None;
    let mut offline_bypass = None;
    match outcome {
        AstraReviewOutcome::Report(rep) => {
            verdict = Some(
                match rep.verdict {
                    llmfont_qa::AstraVerdict::Pass => "pass",
                    llmfont_qa::AstraVerdict::Defect => "defect",
                }
                .to_string(),
            );
            for item in &rep.items {
                if item.suggested_action == AstraSuggestedAction::CommonRule {
                    *common_rule_counts
                        .entry(item.defect_type.clone())
                        .or_insert(0) += 1;
                }
            }
        }
        AstraReviewOutcome::OfflineBypass { reason } => {
            offline_bypass = Some(reason);
        }
    }

    let common_rule_hints: Vec<String> = common_rule_counts
        .iter()
        .map(|(defect, count)| {
            format!(
                "defect `{defect}` recurred {count}x: update versioned config (`--common-rule-version`) or cleanup/conditioning rule and re-run"
            )
        })
        .collect();

    let report = ValidationRunReport {
        codepoints: target_cps
            .iter()
            .map(|c| format!("U+{:04X}", *c as u32))
            .collect(),
        model_id,
        verdict,
        offline_bypass,
        common_rule_counts,
        common_rule_hints,
    };
    if let Some(report_out) = &args.report_out {
        let bytes = serde_json::to_vec_pretty(&report)?;
        atomic_write_bytes(report_out, &bytes)?;
    }
    Ok(report)
}

pub(crate) fn parse_char_list(raw: &str) -> CliResult<Vec<char>> {
    let mut out = Vec::new();
    for tok in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        let mut chars = tok.chars();
        if let (Some(only), None) = (chars.next(), chars.next()) {
            out.push(only);
            continue;
        }
        let hex_s = tok
            .strip_prefix("U+")
            .or_else(|| tok.strip_prefix("u+"))
            .or_else(|| tok.strip_prefix("0x"))
            .ok_or_else(|| CliError::Input(format!("invalid character token `{tok}`")))?;
        let val = u32::from_str_radix(hex_s, 16)
            .map_err(|e| CliError::Input(format!("invalid codepoint `{tok}`: {e}")))?;
        let ch = char::from_u32(val)
            .ok_or_else(|| CliError::Input(format!("invalid Unicode scalar U+{val:04X}")))?;
        out.push(ch);
    }
    if out.is_empty() {
        return Err(CliError::Input("--chars did not contain any valid characters".into()));
    }
    Ok(out)
}

fn select_default_validation_chars(
    charset: &TargetCharset,
    cleared_routine: &[char],
    samples: &[char],
    limit: usize,
) -> Vec<char> {
    let preferred = ['一', '十', '口', '日', '中', '木', '水', '永', '田', '明', '好', '国', '风', '龙', '福', '繁'];
    let mut out = Vec::new();
    for ch in preferred {
        if charset.is_han(ch) && !cleared_routine.contains(&ch) && !samples.contains(&ch) {
            out.push(ch);
            if out.len() >= limit {
                return out;
            }
        }
    }
    for &ch in charset.han_chars() {
        if !cleared_routine.contains(&ch) && !samples.contains(&ch) && !out.contains(&ch) {
            out.push(ch);
            if out.len() >= limit {
                break;
            }
        }
    }
    out
}

fn load_noto_sc_for_validate(
    manifest_path: Option<&Path>,
) -> (Option<llmfont_core::ReadOnlyFont>, Option<llmfont_core::ReadOnlyFont>) {
    let Some(mp) = manifest_path else {
        return (None, None);
    };
    let Ok(raw) = std::fs::read_to_string(mp) else {
        return (None, None);
    };
    let Ok(pin) = serde_json::from_str::<crate::assets::NotoPinManifest>(&raw) else {
        return (None, None);
    };
    let Some(dir) = mp.parent() else {
        return (None, None);
    };
    let serif = llmfont_core::ReadOnlyFont::from_path(dir.join(pin.filename_for(NotoFontSlot::SerifSc))).ok();
    let sans = llmfont_core::ReadOnlyFont::from_path(dir.join(pin.filename_for(NotoFontSlot::SansSc))).ok();
    (serif, sans)
}

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use llmfont_core::{CanonicalGlyph, GlyphProvenance, KangxiSvgIndex, TargetCharset};
use llmfont_gen::{
    load_kangxi_excluded_codepoints, load_noto_sc_faces, CompressionConfig, ContentRefProviders,
    FlowVecFontSynthesizer, MissingGlyphSynthesizer, SamplingConfig, StyleReferenceCandidate,
    SynthesizerConditioning, NUM_REFERENCES,
};
use llmfont_kage::{extract_skeleton, ExpansionLimits, GlyphStandard, GlyphWikiIndex, KageStyle};
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};
use llmfont_qa::{
    render_contact_sheet, review_validation_sheet, AstraGlyphDiagnosis, AstraReviewOutcome,
    AstraSuggestedAction, ContactSheetEntry, ContactSheetOptions, QaError,
};
use llmfont_ttf::{deliver_ttf_to_file, DeliveryOptions, FontMetadata, StylePairing};
use serde::{Deserialize, Serialize};

use crate::assets::{
    prepare_glyphwiki_index, prepare_model_assets, prepare_noto_bundle, verify_and_load_noto_bundle,
    GlyphWikiPrepareReport, ModelPaths, ModelPrepareReport, NotoPrepareReport, ReqwestFetcher,
    FLOWVECFONT_ASSET_ID, GLYPHWIKI_ASSET_ID, NOTO_ASSET_ID,
};
use crate::astra::{
    validate_astra_model, AstraFallbackKind, BudgetedAstraGate, CodexAstraConfig, CodexTransport,
    SubprocessCodexAdapter,
};
use crate::cache::atomic_write_bytes;
use crate::cli::{Cli, Commands, CompileArgs, PrepareArgs, StatusArgs, ValidateArgs};
use crate::error::{CliError, CliResult, ExitCode};
use crate::session::WorkspaceSession;
use crate::store::{StatusSnapshot, WorkspaceOverrides};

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
                summary.glyphwiki.as_ref().map_or(0, |g| g.han_covered),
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
    let mut session = WorkspaceSession::open_writer(
        &args.work_dir,
        WorkspaceOverrides {
            glyph_standard: args.glyph_standard.map(Into::into),
            // Omitting --include-cp936-euro inherits persisted `true` (defaults `false` on new workspaces).
            include_cp936_euro: args.include_cp936_euro.then_some(true),
            noto_pairing: Some(args.noto_pairing.into()),
            common_rule_version: Some(args.common_rule_version.clone()),
            algorithm_version: Some(args.algorithm_version.clone()),
            max_astra_calls: args.max_astra_calls,
            astra_model: Some(args.astra_model.clone()),
            require_glyph_standard: false,
        },
    )?;

    let pairing = session.config().noto_pairing;
    let charset = session.charset()?;
    let fetcher = ReqwestFetcher;

    let noto = prepare_noto_bundle(
        &mut session,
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
            &mut session,
            &dump_path,
            gw_all.as_deref(),
            &charset,
        )?)
    } else if args.offline {
        return Err(CliError::AssetVerification {
            asset: GLYPHWIKI_ASSET_ID.into(),
            reason: "missing --glyphwiki-dump in --offline mode".into(),
        });
    } else {
        None
    };

    // Bug #11: resolve FlowVecFont and StarVector defaults independently.
    let flowvecfont_ckpt = args.flowvecfont_ckpt.clone().or_else(|| {
        Path::new(DEFAULT_FLOWVECFONT_CKPT)
            .is_file()
            .then(|| PathBuf::from(DEFAULT_FLOWVECFONT_CKPT))
    });
    let starvector_dir = args.starvector_dir.clone().or_else(|| {
        Path::new(DEFAULT_STARVECTOR_DIR)
            .is_dir()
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
    let models = prepare_model_assets(&mut session, &model_paths)?;

    // Perf #1: prepare_* already verified every staged asset; skip redundant second preflight.
    Ok(PrepareSummary {
        noto,
        glyphwiki,
        models,
        offline: args.offline,
    })
}

pub fn run_compile(args: &CompileArgs) -> CliResult<(CompileSummary, ExitCode)> {
    let session = WorkspaceSession::open_writer(
        &args.work_dir,
        WorkspaceOverrides {
            noto_pairing: args.noto_pairing.map(Into::into),
            require_glyph_standard: true,
            ..WorkspaceOverrides::default()
        },
    )?;

    let charset = session.charset()?;
    let pairing: StylePairing = session.config().noto_pairing;

    // Offline verification: compile never uses network.
    let noto_bundle = verify_and_load_noto_bundle(&session, pairing, &charset)?;

    let (han_glyphs, unresolved_count) = session.load_compilable_glyphs()?;
    let han_count = han_glyphs.len();
    let confirmed_samples = session.confirmed_sample_codepoints()?;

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
        cleanup_config: CleanupConfig::default(),
        verify_readback: true,
        ..DeliveryOptions::default()
    };

    let compiled = deliver_ttf_to_file(
        &args.output,
        &han_glyphs,
        &confirmed_samples,
        &noto_bundle,
        &charset,
        &delivery_opts,
    )?;
    let exit_code = if unresolved_count > 0 {
        ExitCode::Unresolved
    } else {
        ExitCode::Success
    };

    Ok((
        CompileSummary {
            output_path: args.output.clone(),
            han_count,
            fallback_count: compiled.fallback_sources.len(),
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
    let session = WorkspaceSession::open_readonly(&args.work_dir)?;
    let charset = session.charset()?;
    let snapshot = session.status_snapshot(&charset)?;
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
        out.push_str(&format!(
            "Failed codepoints: {}\n",
            snap.failed_codepoints.join(", ")
        ));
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
    #[serde(default)]
    pub items: Vec<AstraGlyphDiagnosis>,
    pub common_rule_counts: BTreeMap<String, usize>,
    pub common_rule_hints: Vec<String>,
}

/// Run `llmfont validate` using prepared GlyphWiki/cache assets and unified `MissingGlyphSynthesizer`
/// to assemble bounded pre-clearance Contact Sheets without committing Routine Glyph acceptance.
pub fn run_validate(args: &ValidateArgs) -> CliResult<ValidationRunReport> {
    let model_id = validate_astra_model(&args.astra_model)?.to_string();
    let sample_size = args.sample_size.clamp(1, 32);

    let mut session = WorkspaceSession::open_writer(
        &args.work_dir,
        WorkspaceOverrides {
            max_astra_calls: args.max_astra_calls,
            astra_model: Some(model_id.clone()),
            require_glyph_standard: true,
            ..WorkspaceOverrides::default()
        },
    )?;
    let glyph_standard: GlyphStandard = session.config().glyph_standard;
    let charset = session.charset()?;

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
        let cleared = session.cleared_routine_codepoints()?;
        let samples = session.confirmed_sample_codepoints()?;
        select_default_validation_chars(&charset, &cleared, &samples, sample_size)
    };

    let gw_rec = session
        .get_asset(GLYPHWIKI_ASSET_ID)?
        .ok_or_else(|| CliError::AssetVerification {
            asset: GLYPHWIKI_ASSET_ID.into(),
            reason: "GlyphWiki index required for validate; run `llmfont prepare`".into(),
        })?;
    let index = GlyphWikiIndex::load_from_path(Path::new(&gw_rec.path))?;
    let style_pool: Vec<CanonicalGlyph> = session
        .load_all_accepted_sample_glyphs()?
        .into_iter()
        .map(|(_, g)| g)
        .collect();
    if style_pool.len() < NUM_REFERENCES {
        return Err(CliError::Input(format!(
            "validate requires at least {NUM_REFERENCES} confirmed Sample Glyphs in workspace for real 4+4 conditioning (found {})",
            style_pool.len()
        )));
    }

    let noto_faces = session
        .get_asset(NOTO_ASSET_ID)?
        .and_then(|r| PathBuf::from(r.path).parent().map(load_noto_sc_faces))
        .unwrap_or_default();
    let kangxi_index = args
        .kangxi_dir
        .as_deref()
        .and_then(|d| KangxiSvgIndex::from_dataset_root(d).ok());
    let kangxi_excluded = args
        .kangxi_dir
        .as_deref()
        .and_then(|d| load_kangxi_excluded_codepoints(d).ok());
    let limits = ExpansionLimits::default();
    let providers = ContentRefProviders {
        noto_serif_sc: noto_faces.first(),
        noto_sans_sc: noto_faces.get(1),
        kangxi: kangxi_index.as_ref(),
        kangxi_excluded: kangxi_excluded.as_ref(),
        kage_index: Some(&index),
        kage_standard: glyph_standard,
        kage_style: KageStyle::Mincho,
        kage_limits: limits,
    };

    let cleanup_cfg = CleanupConfig::default();
    let compression = CompressionConfig::default();
    let mut synthesizer = load_validate_synthesizer(&session, args, cleanup_cfg)?;
    let style_candidates: Vec<StyleReferenceCandidate> = style_pool
        .iter()
        .filter_map(|g| {
            let ch = g.codepoint();
            extract_skeleton(&index, ch, glyph_standard, limits)
                .ok()
                .map(|skeleton| StyleReferenceCandidate {
                    codepoint: ch,
                    glyph: g.clone(),
                    skeleton,
                })
        })
        .collect();
    let usable_candidates = synthesizer.precache_style_candidates(&style_candidates, &compression);
    if usable_candidates.len() < NUM_REFERENCES {
        return Err(CliError::Gen(llmfont_gen::GenError::InsufficientStyleReferences {
            available: usable_candidates.len(),
            required: NUM_REFERENCES,
        }));
    }

    let mut entries = Vec::with_capacity(target_chars.len());
    for ch in target_chars {
        let target_skel = extract_skeleton(&index, ch, glyph_standard, limits).ok();
        let outcome = synthesizer.synthesize(&SynthesizerConditioning {
            codepoint: ch,
            skeleton: target_skel.as_ref(),
            glyphwiki_index: &index,
            glyph_standard,
            style_pool: &style_pool,
            style_candidates: &usable_candidates,
            providers: &providers,
            seed: 42,
            sampling: SamplingConfig::default(),
            cleanup_config: &cleanup_cfg,
            compression: &compression,
        })?;
        let content_glyphs: Vec<CanonicalGlyph> = outcome
            .content_refs
            .slots
            .iter()
            .filter_map(|s| {
                cleanup_outline(
                    &s.outline,
                    GlyphProvenance::NotoFallback,
                    MetricsPolicy::HanCentered1000,
                    &cleanup_cfg,
                )
                .ok()
            })
            .collect();
        let style_glyphs: Vec<CanonicalGlyph> =
            outcome.style_refs.iter().map(|r| r.glyph.clone()).collect();
        entries.push(ContactSheetEntry {
            codepoint: ch,
            candidate: outcome.glyph,
            content_refs: content_glyphs,
            style_refs: style_glyphs,
            label: Some(format!("U+{:04X}", ch as u32)),
        });
    }

    let mut transport = SubprocessCodexAdapter::new(CodexAstraConfig {
        codex_bin: args.codex_bin.clone(),
        model_id: model_id.clone(),
        offline: args.offline,
        timeout: Duration::from_secs(args.timeout_secs),
    });
    run_validate_with_candidates(
        &mut session,
        args,
        &entries,
        &mut transport,
        &model_id,
        args.offline,
    )
}

fn load_validate_synthesizer(
    session: &WorkspaceSession,
    args: &ValidateArgs,
    cleanup_cfg: CleanupConfig,
) -> CliResult<Box<dyn MissingGlyphSynthesizer>> {
    #[cfg(feature = "fontdiffuser")]
    if args.generator == crate::cli::GeneratorChoice::FontDiffuser {
        eprintln!("{}", llmfont_gen::fontdiffuser::FONTDIFFUSER_LICENSE_NOTICE);
        let fd_dir = args
            .fontdiffuser_dir
            .as_deref()
            .ok_or_else(|| CliError::AssetVerification {
                asset: "model:fontdiffuser".into(),
                reason: "pass --fontdiffuser-dir with --generator fontdiffuser".into(),
            })?;
        return Ok(Box::new(llmfont_gen::FontDiffuserSynthesizer::load(fd_dir)?));
    }

    let fvf_path = if let Some(p) = &args.flowvecfont_ckpt {
        p.clone()
    } else {
        let rec = session
            .get_asset(FLOWVECFONT_ASSET_ID)?
            .ok_or_else(|| CliError::AssetVerification {
                asset: FLOWVECFONT_ASSET_ID.into(),
                reason: "FlowVecFont-REF/XL weights required for validate; run `llmfont prepare` or pass --flowvecfont-ckpt".into(),
            })?;
        PathBuf::from(rec.path)
    };
    let ext_vae = session.resolve_promoted_extended_vae_path(args.extended_vae.as_deref())?;
    Ok(Box::new(FlowVecFontSynthesizer::load(
        &fvf_path,
        ext_vae.as_deref(),
        cleanup_cfg,
    )?))
}

/// Core testable seam for `llmfont validate`: renders Contact Sheet PNG, routes through
/// `BudgetedAstraGate` (which enforces cleared-Routine/Sample exclusions authoritatively from
/// `WorkspaceSession`), and aggregates `common_rule` hints.
pub fn run_validate_with_candidates(
    session: &mut WorkspaceSession,
    args: &ValidateArgs,
    entries: &[ContactSheetEntry],
    transport: &mut dyn CodexTransport,
    model_id: &str,
    offline: bool,
) -> CliResult<ValidationRunReport> {
    let model_id = validate_astra_model(model_id)?.to_string();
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

    let (outcome, fallback_kind) = {
        let mut gate = BudgetedAstraGate::new(session, transport, &model_id, offline)?;
        let out = review_validation_sheet(
            &mut gate,
            &target_cps,
            &[],
            &[],
            sheet.png_bytes,
            Some("bounded pre-clearance Algorithmic Validation".into()),
        )?;
        (out, gate.take_last_fallback())
    };

    if !offline {
        if let Some(AstraFallbackKind::TransportFallback { status, reason }) = fallback_kind {
            return Err(CliError::Qa(QaError::AstraInvocation(format!(
                "online validate failed ({status:?}): {reason}"
            ))));
        }
    }

    let mut common_rule_counts = BTreeMap::new();
    let mut verdict = None;
    let mut offline_bypass = None;
    let mut items = Vec::new();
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
            items = rep.items;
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
        items,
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
        return Err(CliError::Input(
            "--chars did not contain any valid characters".into(),
        ));
    }
    Ok(out)
}

fn select_default_validation_chars(
    charset: &TargetCharset,
    cleared_routine: &std::collections::BTreeSet<char>,
    samples: &std::collections::BTreeSet<char>,
    limit: usize,
) -> Vec<char> {
    let preferred = [
        '一', '十', '口', '日', '中', '木', '水', '永', '田', '明', '好', '国', '风', '龙', '福',
        '繁',
    ];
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

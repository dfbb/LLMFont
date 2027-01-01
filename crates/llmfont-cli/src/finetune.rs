use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

use llmfont_core::{CanonicalGlyph, KangxiSvgIndex};
use llmfont_gen::{
    build_kangxi_training_split, load_kangxi_excluded_codepoints,
    load_vae_training_checkpoint_for_resume, partition_promotion_gate_glyphs, promote_extended_vae,
    run_promotion_gate_live, save_vae_training_checkpoint_with_cursor, train_vae_step,
    CodecConfig, FlowConfig, FlowModel, FvfVae, FvfVaeConfig, PromotionGateReport,
    PromotionGateThresholds, SamplingConfig, VaeTrainConfig, CHECKPOINT_POINTER_FILE,
    PROMOTION_CANDIDATE,
};
use llmfont_mlx::{AdamW, CheckpointArchive, MemoryPressureController, SafetensorsAsset, TensorSource};
use llmfont_pathops::CleanupConfig;
use serde::{Deserialize, Serialize};

use crate::assets::{EXTENDED_VAE_ASSET_PREFIX, FLOWVECFONT_ASSET_ID};
use crate::benchmark::{assert_no_leakage, StyleSplit};
use crate::cache::sha256_file_streaming;
use crate::cli::FinetuneVaeArgs;
use crate::commands::parse_char_list;
use crate::error::{CliError, CliResult};
use crate::session::WorkspaceSession;
use crate::store::{AssetRecord, WorkspaceOverrides};

/// Default mixed short (`<=256` tokens) + long (`>256` tokens) Kangxi character set
/// ensuring `--run-gate`/`--promote` have both required buckets out of the box.
const DEFAULT_FINETUNE_CANDIDATES_512: &[char] = &[
    '一', '十', '口', '日', '中', '木', '水', '永', '田', '明',
    '僞', '儘', '勨', '噲', '壃', '壢', '壺', '壼',
];
const DEFAULT_FINETUNE_CANDIDATES_1024: &[char] = &[
    '一', '十', '口', '日', '中', '木', '水', '永', '田', '明',
    '墟', '淮', '溭', '竉', '箾', '豶',
];

fn open_checkpoint_source(path: &Path) -> CliResult<Box<dyn TensorSource>> {
    if matches!(path.extension().and_then(|e| e.to_str()), Some("ckpt" | "pth")) {
        Ok(Box::new(CheckpointArchive::open(path)?))
    } else {
        Ok(Box::new(SafetensorsAsset::open(path)?))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinetuneVaeReport {
    pub target_max_len: usize,
    pub steps_executed: usize,
    pub dataset_cursor: usize,
    pub final_loss: f32,
    pub checkpoint_dir: String,
    pub trained_codepoints: Vec<String>,
    pub gate_report: Option<PromotionGateReport>,
    pub promoted: bool,
}

/// Run or resume Stage 2 `FVF-VAE` `512`/`1024` fine-tuning under an exclusive workspace lock,
/// enforcing real held-out leakage isolation, dataset cursor resumption, and the 3-part
/// frozen-Flow promotion gate before marking extended weights eligible for production `build`.
pub fn run_finetune_vae(args: &FinetuneVaeArgs) -> CliResult<FinetuneVaeReport> {
    let train_cfg = match args.target_max_len {
        512 => VaeTrainConfig {
            learning_rate: args.learning_rate,
            batch_size: args.batch_size,
            seed: args.seed,
            ..VaeTrainConfig::default_512(&args.dataset_version)
        },
        1024 => VaeTrainConfig {
            learning_rate: args.learning_rate,
            batch_size: args.batch_size,
            seed: args.seed,
            ..VaeTrainConfig::default_1024(&args.dataset_version)
        },
        other => {
            return Err(CliError::Input(format!(
                "--target-max-len must be 512 or 1024, got {other}"
            )));
        }
    };
    train_cfg.validate()?;

    let kangxi_dir = args.kangxi_dir.as_deref().ok_or_else(|| {
        CliError::Input("--kangxi-dir <path> is required for finetune-vae".into())
    })?;

    // Hold exclusive workspace lock and run startup recovery/cleanup across training & promotion.
    let mut session =
        WorkspaceSession::open_writer(&args.work_dir, WorkspaceOverrides::default())?;

    // Bug #7A: auto-discover FLOWVECFONT_ASSET_ID from --work-dir when --checkpoint is omitted.
    let ckpt_asset_path = match &args.checkpoint {
        Some(p) => p.clone(),
        None => {
            let rec = session
                .get_asset(FLOWVECFONT_ASSET_ID)?
                .ok_or_else(|| CliError::AssetVerification {
                    asset: FLOWVECFONT_ASSET_ID.into(),
                    reason: "pass --checkpoint <model.safetensors|model.ckpt> or run `llmfont prepare` in --work-dir".into(),
                })?;
            std::path::PathBuf::from(rec.path)
        }
    };

    let out_dir = args
        .output_dir
        .clone()
        .unwrap_or_else(|| args.work_dir.join(format!("vae-ext-{}", args.target_max_len)));

    let base_cfg = FvfVaeConfig::default_256();
    let ext_cfg = base_cfg.with_max_len(args.target_max_len)?;
    let adamw_cfg = train_cfg.adamw_config();

    let pointer_path = out_dir.join(CHECKPOINT_POINTER_FILE);
    let (mut vae, mut optimizer, start_rng_step, mut dataset_cursor) =
        if args.resume && pointer_path.is_file() {
            let (v, o, state) = load_vae_training_checkpoint_for_resume(
                &out_dir,
                ext_cfg,
                adamw_cfg,
                args.seed,
                &args.dataset_version,
            )?;
            (v, o, state.rng_step, state.dataset_cursor)
        } else {
            let mut source = open_checkpoint_source(&ckpt_asset_path)?;
            // Keep the newly extended VAE returned by `extend_max_len`.
            let v = FvfVae::from_source(source.as_mut(), base_cfg)?
                .extend_max_len(args.target_max_len)?;
            let o = AdamW::new(adamw_cfg)?;
            (v, o, 0u64, 0usize)
        };

    let kangxi = KangxiSvgIndex::from_dataset_root(kangxi_dir)?;
    let excluded = load_kangxi_excluded_codepoints(kangxi_dir)?;
    let mut held_out: BTreeSet<char> = args
        .held_out
        .as_deref()
        .map(parse_char_list)
        .transpose()?
        .unwrap_or_default()
        .into_iter()
        .collect();

    // P-36: load shared benchmark splits to exclude ALL held-out eval chars (and alias targets).
    if let Some(splits_path) = &args.splits_file {
        let raw = fs::read_to_string(splits_path)?;
        let splits: Vec<StyleSplit> = serde_json::from_str(&raw)?;
        for s in splits {
            for ch in s.eval_chars {
                held_out.insert(ch);
                held_out.insert(kangxi.resolve_codepoint(ch));
            }
        }
    }

    let codec_cfg = CodecConfig {
        max_len: args.target_max_len,
        ..CodecConfig::default()
    };
    let candidate_cps: Vec<char> = match args.chars.as_deref() {
        Some(raw) => parse_char_list(raw)?,
        None => {
            if args.target_max_len == 1024 {
                DEFAULT_FINETUNE_CANDIDATES_1024.to_vec()
            } else {
                DEFAULT_FINETUNE_CANDIDATES_512.to_vec()
            }
        }
    };
    let samples = build_kangxi_training_split(
        &kangxi,
        &candidate_cps,
        &excluded,
        &held_out,
        &codec_cfg,
        &CleanupConfig::default(),
    )?;
    if samples.is_empty() {
        return Err(CliError::Input(
            "no valid kangxi-1716 training samples remained after alias/exclusion filtering".into(),
        ));
    }

    let actual_train_cps: Vec<char> = samples.iter().map(|s| s.codepoint).collect();
    let held_out_vec: Vec<char> = held_out.iter().copied().collect();
    assert_no_leakage(&[], &held_out_vec, &actual_train_cps, &[], false)?;

    let mut backoff = MemoryPressureController::new(train_cfg.backoff_config())?;
    let mut final_loss = 0.0f32;
    let mut rng_step = start_rng_step;
    for _step in 0..args.steps {
        let bs = backoff.current_batch_size().min(samples.len());
        let mut b_types = Vec::with_capacity(bs * args.target_max_len);
        let mut b_coords = Vec::with_capacity(bs * args.target_max_len * 6);
        for i in 0..bs {
            let s = &samples[(dataset_cursor + i) % samples.len()];
            b_types.extend_from_slice(&s.types);
            b_coords.extend_from_slice(&s.coords);
        }
        let metrics = train_vae_step(
            &mut vae,
            &mut optimizer,
            &b_types,
            &b_coords,
            None,
            &train_cfg,
            rng_step,
            &mut backoff,
        )?;
        final_loss = metrics.total_loss;
        rng_step += 1;
        dataset_cursor = (dataset_cursor + bs) % samples.len();
    }

    save_vae_training_checkpoint_with_cursor(
        &out_dir,
        &vae,
        &optimizer,
        args.seed,
        rng_step,
        &args.dataset_version,
        dataset_cursor,
        PROMOTION_CANDIDATE,
    )?;

    let mut gate_report = None;
    let mut promoted = false;
    if args.run_gate || args.promote {
        let mut source = open_checkpoint_source(&ckpt_asset_path)?;
        let base_vae = FvfVae::from_source(source.as_mut(), base_cfg)?;
        let flow = FlowModel::from_source(source.as_mut(), FlowConfig::default_ref_xl())?;

        // P-08: partition real candidate glyphs by actual encoded token length (<=256 short vs >256 long).
        let mut all_gate_glyphs: Vec<CanonicalGlyph> = Vec::new();
        for ch in &candidate_cps {
            if let Ok(raw) = kangxi.load_svg(*ch) {
                if let Ok(g) = llmfont_pathops::cleanup_outline(
                    &raw,
                    llmfont_core::GlyphProvenance::SampleGlyph {
                        source_id: format!("gate-{:04X}", *ch as u32),
                        rank: 0,
                    },
                    llmfont_pathops::MetricsPolicy::HanCentered1000,
                    &CleanupConfig::default(),
                ) {
                    all_gate_glyphs.push(g);
                }
            }
        }
        let partitioned = partition_promotion_gate_glyphs(
            &all_gate_glyphs,
            base_cfg.max_len,
            args.target_max_len,
        )?;
        let short_owned: Vec<CanonicalGlyph> = partitioned.short.into_iter().cloned().collect();
        let long_owned: Vec<CanonicalGlyph> = partitioned.long.into_iter().cloned().collect();
        if short_owned.len() < 4 || long_owned.is_empty() {
            return Err(CliError::Input(format!(
                "promotion gate requires >=4 short (<=256) and >=1 long (257..={}) glyphs (got {} short, {} long)",
                args.target_max_len,
                short_owned.len(),
                long_owned.len()
            )));
        }
        let style_refs: [llmfont_gen::SelectedStyleReference; 4] = std::array::from_fn(|i| {
            llmfont_gen::SelectedStyleReference {
                codepoint: short_owned[i].codepoint(),
                glyph: short_owned[i].clone(),
                score: 1.0,
                rank: i,
            }
        });
        let content_refs = llmfont_gen::assemble_content_references(
            short_owned[0].codepoint(),
            &llmfont_gen::ContentRefProviders {
                noto_serif_sc: None,
                noto_sans_sc: None,
                kangxi: Some(&kangxi),
                kangxi_excluded: Some(&excluded),
                kage_index: None,
                kage_standard: llmfont_kage::GlyphStandard::Gb,
                kage_style: llmfont_kage::KageStyle::Mincho,
                kage_limits: llmfont_kage::ExpansionLimits::default(),
            },
        )?;
        let rep = run_promotion_gate_live(
            &base_vae,
            &vae,
            &flow,
            &short_owned,
            &long_owned,
            &style_refs,
            &content_refs,
            &SamplingConfig {
                seed: args.seed,
                ..SamplingConfig::default()
            },
            &PromotionGateThresholds::default(),
        )?;
        if args.promote {
            let paths = promote_extended_vae(&out_dir, ext_cfg, adamw_cfg, &rep)?;
            let (_, sha256) = sha256_file_streaming(&paths.weights_path)?;
            session.record_asset(&AssetRecord {
                asset_id: format!("{EXTENDED_VAE_ASSET_PREFIX}{}", args.target_max_len),
                kind: "model_fvf_vae_ext_promoted".into(),
                path: paths.weights_path.to_string_lossy().into_owned(),
                sha256,
                version: Some(format!("max_len={}", args.target_max_len)),
                license: Some("MIT/Apache-2.0".into()),
                metadata_json: Some(serde_json::json!({
                    "max_len": args.target_max_len,
                    "dataset_version": args.dataset_version,
                    "promotion_status": "promoted",
                }).to_string()),
            })?;
            promoted = true;
        }
        gate_report = Some(rep);
    }

    Ok(FinetuneVaeReport {
        target_max_len: args.target_max_len,
        steps_executed: args.steps,
        dataset_cursor,
        final_loss,
        checkpoint_dir: out_dir.to_string_lossy().into_owned(),
        trained_codepoints: actual_train_cps
            .into_iter()
            .map(|c| format!("U+{:04X}", c as u32))
            .collect(),
        gate_report,
        promoted,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_finetune_candidates_cover_short_and_long_kangxi_buckets_and_parse_uplus() {
        assert_eq!(
            parse_char_list("U+4E00, u+6c38, 日").unwrap(),
            vec!['一', '永', '日']
        );

        let kangxi_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/kangxi-1716");
        if !kangxi_root.is_dir() {
            return;
        }
        let kangxi = KangxiSvgIndex::from_dataset_root(&kangxi_root).unwrap();
        for (max_len, cands) in [
            (512usize, DEFAULT_FINETUNE_CANDIDATES_512),
            (1024usize, DEFAULT_FINETUNE_CANDIDATES_1024),
        ] {
            let mut glyphs = Vec::new();
            for &ch in cands {
                if let Ok(raw) = kangxi.load_svg(ch) {
                    if let Ok(g) = llmfont_pathops::cleanup_outline(
                        &raw,
                        llmfont_core::GlyphProvenance::SampleGlyph {
                            source_id: format!("ft-{:04X}", ch as u32),
                            rank: 0,
                        },
                        llmfont_pathops::MetricsPolicy::HanCentered1000,
                        &CleanupConfig::default(),
                    ) {
                        glyphs.push(g);
                    }
                }
            }
            let part = partition_promotion_gate_glyphs(&glyphs, 256, max_len).unwrap();
            assert!(
                part.short.len() >= 4 && !part.long.is_empty(),
                "max_len={max_len}: expected >=4 short and >=1 long, got {} short, {} long, {} overflow",
                part.short.len(),
                part.long.len(),
                part.overflowing.len()
            );
        }
    }
}

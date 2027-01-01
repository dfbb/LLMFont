#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use std::collections::BTreeSet;
use std::path::Path;

use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, FillRule, GlyphProvenance, KangxiSvgIndex, Point,
    RawOutline, HAN_ADVANCE_WIDTH,
};
use llmfont_gen::{
    build_kangxi_training_split, encode_outline, load_kangxi_excluded_codepoints,
    load_production_vae_from_safetensors, load_vae_training_checkpoint, promote_extended_vae,
    run_promotion_gate_live, save_vae_training_checkpoint, train_vae_step, CodecConfig,
    ContentRefSlot, ContentRefSource, ContentReferenceSet, FlowConfig, FlowModel, FvfVae,
    FvfVaeConfig, GenError, PromotionGateThresholds, SamplingConfig, SelectedStyleReference,
    VaeTrainConfig, PROMOTION_CANDIDATE,
};
use llmfont_mlx::{AdamW, Array, CheckpointArchive, MemoryPressureController, SafetensorsAsset};
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};

const REF_XL_CKPT: &str =
    "/Users/dfbb/Sites/apps/LLMFont/models/flowvecfont/flowvecfont-ref-xl/model.ckpt";
const KANGXI_ROOT: &str = "/Users/dfbb/Sites/apps/LLMFont/tests/kangxi-1716";

fn rect_glyph(ch: char, x0: f64, y0: f64, x1: f64, y1: f64) -> CanonicalGlyph {
    let raw = RawOutline::new(
        Some(ch),
        vec![CubicContour::new(vec![
            CubicSegment::from_line(Point::new(x0, y0), Point::new(x0, y1)),
            CubicSegment::from_line(Point::new(x0, y1), Point::new(x1, y1)),
            CubicSegment::from_line(Point::new(x1, y1), Point::new(x1, y0)),
            CubicSegment::from_line(Point::new(x1, y0), Point::new(x0, y0)),
        ])],
        FillRule::NonZero,
        Some(HAN_ADVANCE_WIDTH),
    );
    cleanup_outline(
        &raw,
        GlyphProvenance::SampleGlyph {
            source_id: format!("s-{:04X}", ch as u32),
            rank: 0,
        },
        MetricsPolicy::HanCentered1000,
        &CleanupConfig::default(),
    )
    .unwrap()
}

#[test]
fn vae_512_finetune_step_and_checkpoint_resume_are_equivalent() {
    let mut archive = CheckpointArchive::open(Path::new(REF_XL_CKPT)).unwrap();
    let vae_256_cfg = FvfVaeConfig::from_hyper_parameters(archive.hyper_parameters()).unwrap();
    let base_vae = FvfVae::from_checkpoint(&mut archive, vae_256_cfg).unwrap();

    let kangxi = KangxiSvgIndex::from_dataset_root(Path::new(KANGXI_ROOT)).unwrap();
    let excl = load_kangxi_excluded_codepoints(Path::new(KANGXI_ROOT)).unwrap();
    let held_out = BTreeSet::new();
    let codec_512 = CodecConfig {
        max_len: 512,
        ..CodecConfig::default()
    };
    let samples = build_kangxi_training_split(
        &kangxi,
        &['一', '十'],
        &excl,
        &held_out,
        &codec_512,
        &CleanupConfig::default(),
    )
    .unwrap();
    assert_eq!(samples.len(), 2);

    let mut batch_types = Vec::new();
    let mut batch_coords = Vec::new();
    for s in &samples {
        batch_types.extend_from_slice(&s.types);
        batch_coords.extend_from_slice(&s.coords);
    }

    // Teacher mu from frozen 256 encoder to preserve FlowModel latent compatibility.
    let codec_256 = CodecConfig::default();
    let mut t256 = Vec::new();
    let mut c256 = Vec::new();
    for ch in ['一', '十'] {
        let g = cleanup_outline(
            &kangxi.load_svg(ch).unwrap(),
            GlyphProvenance::SampleGlyph {
                source_id: format!("k-{:04X}", ch as u32),
                rank: 0,
            },
            MetricsPolicy::HanCentered1000,
            &CleanupConfig::default(),
        )
        .unwrap();
        let (ts, cs) = encode_outline(&g.to_raw_outline(), &codec_256)
            .unwrap()
            .padded("teacher")
            .unwrap();
        t256.extend_from_slice(&ts);
        c256.extend_from_slice(&cs);
    }
    let (teacher_mu, _) = base_vae
        .encode(
            &Array::from_i32(&t256, &[2, 256]).unwrap(),
            &Array::from_f32(&c256, &[2, 256, 6]).unwrap(),
        )
        .unwrap();

    let train_cfg = VaeTrainConfig {
        batch_size: 2,
        min_batch_size: 1,
        ..VaeTrainConfig::default_512("kangxi-smoke-v1")
    };

    // Continuous 2-step run
    let mut vae_cont = base_vae.extend_max_len(512).unwrap();
    let mut opt_cont = AdamW::new(train_cfg.adamw_config()).unwrap();
    let mut backoff_cont = MemoryPressureController::new(train_cfg.backoff_config()).unwrap();
    let m1 = train_vae_step(
        &mut vae_cont,
        &mut opt_cont,
        &batch_types,
        &batch_coords,
        Some(&teacher_mu),
        &train_cfg,
        0,
        &mut backoff_cont,
    )
    .unwrap();
    let m2_cont = train_vae_step(
        &mut vae_cont,
        &mut opt_cont,
        &batch_types,
        &batch_coords,
        Some(&teacher_mu),
        &train_cfg,
        1,
        &mut backoff_cont,
    )
    .unwrap();
    println!("continuous: step1={:.6} step2={:.6}", m1.total_loss, m2_cont.total_loss);
    assert!(m1.total_loss.is_finite() && m2_cont.total_loss.is_finite());

    // Interrupted + resumed 2-step run
    let ckpt_dir = std::env::temp_dir().join(format!("llmfont_vae_resume_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&ckpt_dir);
    let mut vae_res = base_vae.extend_max_len(512).unwrap();
    let mut opt_res = AdamW::new(train_cfg.adamw_config()).unwrap();
    let mut backoff_res = MemoryPressureController::new(train_cfg.backoff_config()).unwrap();
    let _ = train_vae_step(
        &mut vae_res,
        &mut opt_res,
        &batch_types,
        &batch_coords,
        Some(&teacher_mu),
        &train_cfg,
        0,
        &mut backoff_res,
    )
    .unwrap();
    let paths = save_vae_training_checkpoint(
        &ckpt_dir,
        &vae_res,
        &opt_res,
        train_cfg.seed,
        1,
        &train_cfg.dataset_version,
        PROMOTION_CANDIDATE,
    )
    .unwrap();

    // Production loader MUST reject un-promoted extended candidate.
    let cand_asset = SafetensorsAsset::open(&paths.weights_path).unwrap();
    assert!(matches!(
        load_production_vae_from_safetensors(&cand_asset, *vae_res.config()),
        Err(GenError::WeightMismatch(_))
    ));
    // Runtime loader MUST reject mismatched max_len=1024.
    let cfg_1024 = vae_res.config().with_max_len(1024).unwrap();
    assert!(matches!(
        load_vae_training_checkpoint(&ckpt_dir, cfg_1024, train_cfg.adamw_config()),
        Err(GenError::WeightMismatch(_))
    ));

    let (mut vae_reloaded, mut opt_reloaded, state) =
        load_vae_training_checkpoint(&ckpt_dir, *vae_res.config(), train_cfg.adamw_config())
            .unwrap();
    assert_eq!(state.global_step, 1);
    let m2_res = train_vae_step(
        &mut vae_reloaded,
        &mut opt_reloaded,
        &batch_types,
        &batch_coords,
        Some(&teacher_mu),
        &train_cfg,
        state.rng_step,
        &mut backoff_res,
    )
    .unwrap();
    println!(
        "resume check: step2_cont={:.6} step2_res={:.6} diff={:.2e}",
        m2_cont.total_loss,
        m2_res.total_loss,
        (m2_cont.total_loss - m2_res.total_loss).abs()
    );
    assert!((m2_cont.total_loss - m2_res.total_loss).abs() < 1e-4);
    let _ = std::fs::remove_dir_all(&ckpt_dir);
}

#[test]
fn vae_512_frozen_flow_promotion_gate_runs_live_on_m5_max() {
    let mut archive = CheckpointArchive::open(Path::new(REF_XL_CKPT)).unwrap();
    let vae_256_cfg = FvfVaeConfig::from_hyper_parameters(archive.hyper_parameters()).unwrap();
    let flow_cfg = FlowConfig::from_hyper_parameters(archive.hyper_parameters()).unwrap();
    let base_vae = FvfVae::from_checkpoint(&mut archive, vae_256_cfg).unwrap();
    let flow = FlowModel::from_checkpoint(&mut archive, flow_cfg).unwrap();
    let cand_vae = base_vae.extend_max_len(512).unwrap();

    let kangxi = KangxiSvgIndex::from_dataset_root(Path::new(KANGXI_ROOT)).unwrap();
    let clean_kangxi = |ch: char| {
        cleanup_outline(
            &kangxi.load_svg(ch).unwrap(),
            GlyphProvenance::SampleGlyph {
                source_id: format!("k-{:04X}", ch as u32),
                rank: 0,
            },
            MetricsPolicy::HanCentered1000,
            &CleanupConfig::default(),
        )
        .unwrap()
    };
    let short = vec![clean_kangxi('一'), clean_kangxi('十'), clean_kangxi('口')];
    let long = vec![clean_kangxi('日'), clean_kangxi('月')];
    let style_chars = ['一', '十', '口', '日'];
    let style_refs: [SelectedStyleReference; 4] = std::array::from_fn(|i| SelectedStyleReference {
        codepoint: style_chars[i],
        glyph: rect_glyph(style_chars[i], 200.0, 100.0, 800.0, 700.0),
        score: 1.0 - 0.1 * i as f64,
        rank: i,
    });
    let target_outline = rect_glyph('口', 180.0, 120.0, 820.0, 720.0).to_raw_outline();
    let content_refs = ContentReferenceSet {
        codepoint: '口',
        slots: std::array::from_fn(|i| ContentRefSlot {
            slot_source: ContentRefSource::SLOT_ORDER[i],
            actual_source: ContentRefSource::SLOT_ORDER[i],
            substituted: false,
            outline: target_outline.clone(),
        }),
    };

    let report = run_promotion_gate_live(
        &base_vae,
        &cand_vae,
        &flow,
        &short,
        &long,
        &style_refs,
        &content_refs,
        &SamplingConfig {
            num_inference_steps: 16,
            guidance_scale: 3.0,
            seed: 42,
        },
        &PromotionGateThresholds::default(),
    )
    .unwrap();
    println!("live 512 promotion gate report = {report:#?}");

    // Ensure promote_extended_vae enforces gate outcome strictly.
    if !report.passed {
        let ckpt_dir = std::env::temp_dir().join(format!("llmfont_vae_nopromote_{}", std::process::id()));
        assert!(matches!(
            promote_extended_vae(
                &ckpt_dir,
                *cand_vae.config(),
                llmfont_mlx::AdamWConfig::default(),
                &report
            ),
            Err(GenError::WeightMismatch(_))
        ));
    }
}

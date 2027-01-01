use std::path::Path;

use llmfont_core::{
    CubicContour, CubicSegment, FillRule, GlyphProvenance, Point, RawOutline, HAN_ADVANCE_WIDTH,
};
use llmfont_gen::{
    finalize_generated_outline, sincos_1d_pos_embed, timestep_sinusoidal_embedding,
    validate_ref_xl_checkpoint, verify_pad_zero_invariant, FlowConfig,
    FlowMatchEulerDiscreteScheduler, FvfVaeConfig, GenError,
};
use llmfont_mlx::CheckpointArchive;
use llmfont_pathops::CleanupConfig;

const REF_XL_CKPT: &str =
    "/Users/dfbb/Sites/apps/LLMFont/models/flowvecfont/flowvecfont-ref-xl/model.ckpt";
const STR_XL_CKPT: &str =
    "/Users/dfbb/Sites/apps/LLMFont/models/flowvecfont/flowvecfont-str-xl/model.ckpt";

#[test]
fn scheduler_and_timestep_embeddings_match_diffusers_formulas() {
    let mut sched = FlowMatchEulerDiscreteScheduler::new(1000, 1.0).unwrap();
    sched.set_timesteps(32).unwrap();
    assert_eq!(sched.timesteps().len(), 32);
    assert_eq!(sched.sigmas().len(), 33);
    assert!((sched.sigmas()[0] - 1.0).abs() < 1e-6);
    assert!((sched.sigmas()[31] - 0.001).abs() < 1e-6);
    assert_eq!(sched.sigmas()[32], 0.0);
    assert!((sched.timesteps()[0] - 1000.0).abs() < 1e-4);
    assert!((sched.timesteps()[31] - 1.0).abs() < 1e-4);

    // Shifted schedule: s' = shift * s / (1 + (shift - 1) * s)
    let mut shifted = FlowMatchEulerDiscreteScheduler::new(1000, 3.0).unwrap();
    shifted.set_timesteps(3).unwrap();
    // Linear s = 0.5005 -> shifted = 1.5015 / (1 + 2 * 0.5005) = 0.7503748
    let mid_expected = 3.0 * 0.5005 / (1.0 + 2.0 * 0.5005);
    assert!((shifted.sigmas()[1] - mid_expected).abs() < 1e-5);

    // Euler step dt = sigma_next - sigma (host-side reference helper)
    assert!((sched.step_dt(0).unwrap() - (sched.sigmas()[1] - 1.0)).abs() < 1e-7);
    assert!((sched.step_dt(31).unwrap() - (0.0 - 0.001)).abs() < 1e-7);

    // Timestep embedding with flip_sin_to_cos=true, downscale_freq_shift=0, max_period=10000
    let emb = timestep_sinusoidal_embedding(&[0.0, 1.0], 4, true, 0.0, 10_000.0).unwrap();
    assert_eq!(emb.len(), 8);
    // t = 0 => [cos(0), cos(0), sin(0), sin(0)] = [1, 1, 0, 0]
    assert!((emb[0] - 1.0).abs() < 1e-6);
    assert!((emb[1] - 1.0).abs() < 1e-6);
    assert!(emb[2].abs() < 1e-6);
    assert!(emb[3].abs() < 1e-6);
    // t = 1, half_dim = 2: freqs = [1, exp(-ln(10000)/2) = 0.01]
    assert!((emb[4] - 1.0f32.cos()).abs() < 1e-6);
    assert!((emb[5] - 0.01f32.cos()).abs() < 1e-6);
    assert!((emb[6] - 1.0f32.sin()).abs() < 1e-6);
    assert!((emb[7] - 0.01f32.sin()).abs() < 1e-6);
}

#[test]
fn real_ref_xl_weights_and_position_embedding_match_contract_and_str_xl_is_rejected() {
    let mut ref_archive = CheckpointArchive::open(Path::new(REF_XL_CKPT)).unwrap();
    let vae_cfg = FvfVaeConfig::from_hyper_parameters(ref_archive.hyper_parameters()).unwrap();
    let flow_cfg = FlowConfig::from_hyper_parameters(ref_archive.hyper_parameters()).unwrap();
    assert_eq!(vae_cfg, FvfVaeConfig::default_256());
    assert_eq!(flow_cfg, FlowConfig::default_ref_xl());

    // All 566/566 tensors validated, including zero-norm PAD row 0.
    let report = validate_ref_xl_checkpoint(&mut ref_archive, &vae_cfg, &flow_cfg).unwrap();
    assert_eq!(report.total_tensors, 566);
    assert_eq!(report.vae_tensors, 160);
    assert_eq!(report.flow_tensors, 406);
    assert!(report.pad_row_norm == 0.0);

    // Mismatched max_len (e.g., 512 without Stage 2 fine-tuned weights) must be rejected.
    let bad_vae = vae_cfg.with_max_len(512).unwrap();
    assert!(matches!(
        validate_ref_xl_checkpoint(&mut ref_archive, &bad_vae, &flow_cfg),
        Err(GenError::WeightMismatch(_))
    ));

    // Exact numerical parity against model.position_embedding [1, 32, 1152] inside real model.ckpt!
    let ckpt_pos = ref_archive
        .read_tensor_f32("model.position_embedding")
        .unwrap();
    let rust_pos = sincos_1d_pos_embed(flow_cfg.d_model, flow_cfg.num_latent_tokens).unwrap();
    assert_eq!(ckpt_pos.len(), rust_pos.len());
    let max_diff = ckpt_pos
        .iter()
        .zip(&rust_pos)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(max_diff < 1e-5, "position_embedding max_diff={max_diff}");

    // PAD invariant rejects non-zero row 0.
    assert!(verify_pad_zero_invariant(&[0.0, 1e-3, 0.0, 0.0, 1.0, 1.0], 2, 3).is_err());

    // FlowVecFont-STR/XL must be rejected explicitly (Out of Scope).
    let mut str_archive = CheckpointArchive::open(Path::new(STR_XL_CKPT)).unwrap();
    assert!(matches!(
        validate_ref_xl_checkpoint(&mut str_archive, &vae_cfg, &flow_cfg),
        Err(GenError::UnsupportedModel(_))
    ));
}

#[test]
fn finalize_generated_outline_cleans_and_records_generated_provenance() {
    let raw = RawOutline::new(
        Some('口'),
        vec![CubicContour::new(vec![
            CubicSegment::from_line(Point::new(100.0, 0.0), Point::new(100.0, 600.0)),
            CubicSegment::from_line(Point::new(100.0, 600.0), Point::new(500.0, 600.0)),
            CubicSegment::from_line(Point::new(500.0, 600.0), Point::new(500.0, 0.0)),
            CubicSegment::from_line(Point::new(500.0, 0.0), Point::new(100.0, 0.0)),
        ])],
        FillRule::NonZero,
        Some(HAN_ADVANCE_WIDTH),
    );
    let refs = vec![
        "seed:42".to_string(),
        "style:U+56DE".to_string(),
        "content:kage".to_string(),
    ];
    let (glyph, _report) =
        finalize_generated_outline(&raw, '口', "flowvecfont-ref-xl", refs.clone(), 0, &CleanupConfig::default())
            .unwrap();
    assert_eq!(glyph.codepoint(), '口');
    assert_eq!(glyph.advance_width(), HAN_ADVANCE_WIDTH);
    // HanCentered1000 centers X bbox [100, 500] -> [300, 700] around 500.
    let bb = glyph.bbox().unwrap();
    assert!(((bb.min_x + bb.max_x) * 0.5 - 500.0).abs() < 1e-3);
    assert_eq!(
        glyph.provenance(),
        &GlyphProvenance::Generated {
            model: "flowvecfont-ref-xl".to_string(),
            refs,
            repair_round: 0,
        }
    );
}

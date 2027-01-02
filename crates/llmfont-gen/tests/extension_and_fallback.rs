use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use llmfont_core::{
    rasterize_glyph, CanonicalGlyph, CubicContour, CubicSegment, FillRule, GlyphProvenance,
    KangxiSvgIndex, Point, RasterOptions, RawOutline, HAN_ADVANCE_WIDTH,
};
use llmfont_gen::{
    apply_resampling_directive, build_kangxi_training_split, evaluate_promotion_gate,
    load_kangxi_excluded_codepoints, load_production_vae,
    reassemble_from_components, render_calibrated_brush_fallback, CodecConfig, ContentRefSlot,
    ContentRefSource, ContentReferenceSet, FrozenFlowCompatMetrics, FvfVaeConfig, GenError,
    LongSeqMetrics, PromotionGateThresholds, SamplingConfig, SelectedStyleReference,
    ShortSeqMetrics, PROMOTION_CANDIDATE, PROMOTION_STATUS_KEY,
};
use llmfont_mlx::{write_safetensors_atomic, DType, SafetensorsAsset, SafetensorsTensorWrite};
use llmfont_kage::{
    extract_skeleton, ExpansionLimits, GlyphStandard, GlyphWikiIndex, IndexDiagnostics,
};
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};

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
    .expect("valid sample glyph")
}

fn synthetic_index() -> GlyphWikiIndex {
    let mut map = BTreeMap::new();
    map.insert("u6728".to_string(), "1:0:0:20:70:180:70$1:0:0:100:20:100:180".to_string());
    map.insert("u624d".to_string(), "1:0:0:30:60:170:60$1:0:0:110:20:110:180".to_string());
    map.insert(
        "u6750".to_string(),
        "99:0:0:10:10:95:190:u6728:0:0:0$99:0:0:105:10:190:190:u624d:0:0:0".to_string(),
    );
    // Pure direct-stroke glyph without 99:... decomposition
    map.insert("u6c38-g".to_string(), "1:0:0:40:40:160:40$1:0:0:100:20:100:180".to_string());
    GlyphWikiIndex::from_entries(map, IndexDiagnostics::default())
}

#[test]
fn promotion_gate_enforces_all_three_checks_and_rejects_any_regression() {
    let thresholds = PromotionGateThresholds::default();
    let short_ok = ShortSeqMetrics {
        sample_count: 16,
        baseline_mean_iou: 0.96,
        candidate_mean_iou: 0.95,
    };
    let long_ok = LongSeqMetrics {
        sample_count: 16,
        baseline_mean_iou: 0.45,
        candidate_mean_iou: 0.90,
        mean_coord_error: 0.015,
        topology_integrity_rate: 0.97,
        peak_memory_bytes: 8 * 1024 * 1024 * 1024,
    };
    let flow_ok = FrozenFlowCompatMetrics {
        sample_count: 8,
        baseline_valid_rate: 0.95,
        candidate_valid_rate: 0.95,
        baseline_mean_iou: 0.88,
        candidate_mean_iou: 0.87,
    };

    let pass = evaluate_promotion_gate(512, short_ok, long_ok, flow_ok, &thresholds);
    assert!(pass.passed, "expected pass, got failures={:?}", pass.failures);

    // Fail (1): short-seq regression
    let short_bad = ShortSeqMetrics {
        candidate_mean_iou: 0.90,
        ..short_ok
    };
    let r1 = evaluate_promotion_gate(512, short_bad, long_ok, flow_ok, &thresholds);
    assert!(!r1.passed && !r1.failures.is_empty());

    // Fail (2a): long-seq low IoU & (2b): peak memory exceeded
    let long_bad = LongSeqMetrics {
        candidate_mean_iou: 0.70,
        peak_memory_bytes: 64 * 1024 * 1024 * 1024,
        ..long_ok
    };
    let r2 = evaluate_promotion_gate(512, short_ok, long_bad, flow_ok, &thresholds);
    assert!(!r2.passed && r2.failures.len() >= 2);

    // Fail (3): frozen Flow Transformer compatibility drop
    let flow_bad = FrozenFlowCompatMetrics {
        candidate_valid_rate: 0.70,
        candidate_mean_iou: 0.75,
        ..flow_ok
    };
    let r3 = evaluate_promotion_gate(512, short_ok, long_ok, flow_bad, &thresholds);
    assert!(!r3.passed && !r3.failures.is_empty());
}

#[test]
fn kangxi_training_split_honors_aliases_and_excludes_held_out_and_headings() {
    let kangxi = KangxiSvgIndex::from_dataset_root(Path::new(KANGXI_ROOT)).unwrap();
    let excl = load_kangxi_excluded_codepoints(Path::new(KANGXI_ROOT)).unwrap();
    let mut held_out = BTreeSet::new();
    held_out.insert('\u{248E5}'); // alias target of U+7384 must exclude U+7384 too!

    let codec = CodecConfig {
        max_len: 512,
        ..CodecConfig::default()
    };
    let samples = build_kangxi_training_split(
        &kangxi,
        &['一', '十', '\u{7384}'],
        &excl,
        &held_out,
        &codec,
        &CleanupConfig::default(),
    )
    .unwrap();
    let got: Vec<char> = samples.iter().map(|s| s.codepoint).collect();
    assert_eq!(got, vec!['一', '十']);
    for s in &samples {
        assert_eq!(s.types.len(), 512);
        assert_eq!(s.coords.len(), 512 * 6);
    }
}

#[test]
fn stage3_component_reassembly_places_boxes_and_rejects_unreliable_skeletons() {
    let idx = synthetic_index();
    let skel = extract_skeleton(&idx, '材', GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    assert!(skel.has_reliable_decomposition);

    let assembled = reassemble_from_components('材', &skel, &CleanupConfig::default(), |_node| {
        Ok(rect_glyph('口', 100.0, 0.0, 900.0, 760.0))
    })
    .unwrap();
    assembled.validate().unwrap();
    assert_eq!(assembled.codepoint(), '材');
    assert_eq!(assembled.contour_count(), 2, "left + right placed components stay distinct");
    assert!(matches!(
        assembled.provenance(),
        GlyphProvenance::ComponentAssembled { parts } if parts.len() == 2
    ));

    // Pure-stroke glyph without reliable decomposition must fail loudly so caller uses BrushFallback.
    let direct = extract_skeleton(&idx, '永', GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    assert!(!direct.has_reliable_decomposition);
    assert!(matches!(
        reassemble_from_components('永', &direct, &CleanupConfig::default(), |_| {
            Ok(rect_glyph('口', 100.0, 0.0, 900.0, 760.0))
        }),
        Err(GenError::InvalidOutline(_))
    ));
}

#[test]
fn stage3_brush_fallback_is_valid_and_calibrates_stroke_weight_to_samples() {
    let idx = synthetic_index();
    let skel = extract_skeleton(&idx, '永', GlyphStandard::Gb, ExpansionLimits::default()).unwrap();
    let thin_samples = [rect_glyph('一', 480.0, 80.0, 520.0, 720.0)];
    let thick_samples = [rect_glyph('一', 300.0, 80.0, 700.0, 720.0)];

    let thin = render_calibrated_brush_fallback('永', &skel, &thin_samples, &CleanupConfig::default()).unwrap();
    let thick = render_calibrated_brush_fallback('永', &skel, &thick_samples, &CleanupConfig::default()).unwrap();
    thin.validate().unwrap();
    thick.validate().unwrap();
    assert_eq!(thin.provenance(), &GlyphProvenance::BrushFallback);
    assert_eq!(thick.provenance(), &GlyphProvenance::BrushFallback);

    let opts = RasterOptions::new(128, 128);
    let thin_ink = rasterize_glyph(&thin, &opts).unwrap().ink_count(128);
    let thick_ink = rasterize_glyph(&thick, &opts).unwrap().ink_count(128);
    assert!(thick_ink > thin_ink, "thick_ink={thick_ink} must exceed thin_ink={thin_ink}");
}

#[test]
fn resampling_directive_rotates_styles_and_reinforces_kage_kangxi_content_slots() {
    let base_sampling = SamplingConfig {
        num_inference_steps: 32,
        guidance_scale: 3.0,
        seed: 100,
    };
    let style_chars = ['甲', '乙', '丙', '丁'];
    let styles: [SelectedStyleReference; 4] = std::array::from_fn(|i| SelectedStyleReference {
        codepoint: style_chars[i],
        glyph: rect_glyph(style_chars[i], 200.0, 100.0, 800.0, 700.0),
        score: 1.0 - 0.1 * i as f64,
        rank: i,
        artifact_hash: None,
    });
    let base_outline = rect_glyph('口', 200.0, 100.0, 800.0, 700.0).to_raw_outline();
    let content = ContentReferenceSet {
        codepoint: '口',
        slots: std::array::from_fn(|i| ContentRefSlot {
            slot_source: ContentRefSource::SLOT_ORDER[i],
            actual_source: ContentRefSource::SLOT_ORDER[i],
            substituted: false,
            outline: base_outline.clone(),
        }),
    };

    let (next_s, next_styles, next_content) =
        apply_resampling_directive(base_sampling, &styles, &content, 7, 0.5, true, true);
    assert_eq!(next_s.seed, 107);
    assert!((next_s.guidance_scale - 3.5).abs() < 1e-6);
    assert_eq!(next_styles[0].codepoint, '乙');
    assert_eq!(next_styles[3].codepoint, '甲');
    assert_eq!(next_content.slots[0].actual_source, ContentRefSource::Kage);
    assert!(next_content.slots[0].substituted);
    assert_eq!(next_content.slots[1].actual_source, ContentRefSource::Kangxi1716);
    assert!(next_content.slots[1].substituted);
}

#[test]
fn production_vae_loader_rejects_max_len_mismatch_and_unpromoted_extended_weights() {
    let tmp = std::env::temp_dir().join(format!(
        "llmfont_gen_vae_gate_{}.safetensors",
        std::process::id()
    ));
    let mut meta = BTreeMap::new();
    meta.insert("max_len".to_string(), "256".to_string());
    let dummy = [0.0f32; 4];
    let dummy_bytes: Vec<u8> = dummy.iter().flat_map(|v| v.to_le_bytes()).collect();
    write_safetensors_atomic(
        &tmp,
        &[SafetensorsTensorWrite {
            name: "dummy",
            dtype: DType::Float32,
            shape: &[4],
            bytes: &dummy_bytes,
        }],
        &meta,
    )
    .unwrap();
    let mut asset_256 = SafetensorsAsset::open(&tmp).unwrap();
    let cfg_512 = FvfVaeConfig::default_256().with_max_len(512).unwrap();
    // Rejects naive 256 -> 512 mask_tokens inflation.
    assert!(matches!(
        load_production_vae(&mut asset_256, cfg_512),
        Err(GenError::WeightMismatch(_))
    ));

    // Rejects un-promoted candidate 512 weights.
    meta.insert("max_len".to_string(), "512".to_string());
    meta.insert(PROMOTION_STATUS_KEY.to_string(), PROMOTION_CANDIDATE.to_string());
    write_safetensors_atomic(
        &tmp,
        &[SafetensorsTensorWrite {
            name: "dummy",
            dtype: DType::Float32,
            shape: &[4],
            bytes: &dummy_bytes,
        }],
        &meta,
    )
    .unwrap();
    let mut asset_cand = SafetensorsAsset::open(&tmp).unwrap();
    assert!(matches!(
        load_production_vae(&mut asset_cand, cfg_512),
        Err(GenError::WeightMismatch(_))
    ));
    let _ = std::fs::remove_file(&tmp);
}

#[test]
fn promotion_gate_rejects_high_coord_error_and_missing_peak_memory() {
    let thresholds = PromotionGateThresholds::default();
    let short_ok = ShortSeqMetrics {
        sample_count: 8,
        baseline_mean_iou: 0.96,
        candidate_mean_iou: 0.95,
    };
    let long_ok = LongSeqMetrics {
        sample_count: 8,
        baseline_mean_iou: 0.45,
        candidate_mean_iou: 0.90,
        mean_coord_error: 0.015,
        topology_integrity_rate: 0.97,
        peak_memory_bytes: 8 * 1024 * 1024 * 1024,
    };
    let flow_ok = FrozenFlowCompatMetrics {
        sample_count: 4,
        baseline_valid_rate: 0.95,
        candidate_valid_rate: 0.95,
        baseline_mean_iou: 0.88,
        candidate_mean_iou: 0.87,
    };

    let bad_coord = LongSeqMetrics {
        mean_coord_error: 0.25,
        ..long_ok
    };
    let r1 = evaluate_promotion_gate(512, short_ok, bad_coord, flow_ok, &thresholds);
    assert!(!r1.passed, "high coord error must fail promotion gate");

    let missing_mem = LongSeqMetrics {
        peak_memory_bytes: 0,
        ..long_ok
    };
    let r2 = evaluate_promotion_gate(512, short_ok, missing_mem, flow_ok, &thresholds);
    assert!(!r2.passed, "missing peak memory (0 bytes) must fail promotion gate");
}

#[test]
fn vae_training_checkpoint_loader_rejects_untied_or_mismatched_generations() {
    use llmfont_gen::load_vae_training_checkpoint;
    use llmfont_mlx::AdamWConfig;

    let dir = std::env::temp_dir().join(format!("llmfont_gen_s06_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Legacy untied vae.safetensors + trainer_state.json without current_checkpoint.json pointer
    // must be rejected to prevent cross-generation mixing.
    let mut meta = BTreeMap::new();
    meta.insert("max_len".to_string(), "512".to_string());
    meta.insert(PROMOTION_STATUS_KEY.to_string(), PROMOTION_CANDIDATE.to_string());
    let dummy = [0.0f32; 4];
    let dummy_bytes: Vec<u8> = dummy.iter().flat_map(|v| v.to_le_bytes()).collect();
    write_safetensors_atomic(
        dir.join("vae.safetensors"),
        &[SafetensorsTensorWrite {
            name: "dummy",
            dtype: DType::Float32,
            shape: &[4],
            bytes: &dummy_bytes,
        }],
        &meta,
    )
    .unwrap();
    std::fs::write(
        dir.join("trainer_state.json"),
        serde_json::json!({
            "global_step": 1,
            "rng_seed": 42,
            "rng_step": 1,
            "dataset_version": "v1",
            "target_max_len": 512,
            "promotion_status": "candidate",
            "adamw": { "step": 1, "params": [] }
        })
        .to_string(),
    )
    .unwrap();

    let cfg_512 = FvfVaeConfig::default_256().with_max_len(512).unwrap();
    let res = load_vae_training_checkpoint(&dir, cfg_512, AdamWConfig::default());
    assert!(
        matches!(res, Err(GenError::WeightMismatch(_))),
        "expected WeightMismatch on untied checkpoint"
    );

    // Even when current_checkpoint.json exists, mismatched generation ID / SHA / step / seed / dataset_version
    // MUST be rejected before loading weights.
    use llmfont_gen::{load_vae_training_checkpoint_for_resume, CHECKPOINT_POINTER_FILE};
    use sha2::{Digest, Sha256};

    let gen_dir = dir.join("checkpoints/gen-000001-abc");
    std::fs::create_dir_all(&gen_dir).unwrap();
    let gen_weights = gen_dir.join("vae.safetensors");
    let mut gen_meta = BTreeMap::new();
    gen_meta.insert("checkpoint_id".to_string(), "gen-000001-abc".to_string());
    gen_meta.insert("max_len".to_string(), "512".to_string());
    gen_meta.insert("dataset_version".to_string(), "v1".to_string());
    gen_meta.insert("dataset_cursor".to_string(), "3".to_string());
    gen_meta.insert("global_step".to_string(), "1".to_string());
    gen_meta.insert("rng_seed".to_string(), "42".to_string());
    gen_meta.insert("rng_step".to_string(), "1".to_string());
    gen_meta.insert(PROMOTION_STATUS_KEY.to_string(), PROMOTION_CANDIDATE.to_string());
    write_safetensors_atomic(
        &gen_weights,
        &[SafetensorsTensorWrite {
            name: "dummy",
            dtype: DType::Float32,
            shape: &[4],
            bytes: &dummy_bytes,
        }],
        &gen_meta,
    )
    .unwrap();
    let actual_sha = hex::encode(Sha256::digest(std::fs::read(&gen_weights).unwrap()));
    std::fs::write(
        dir.join(CHECKPOINT_POINTER_FILE),
        serde_json::json!({
            "checkpoint_id": "gen-000001-abc",
            "generation": 1,
            "weights_rel": "checkpoints/gen-000001-abc/vae.safetensors",
            "state_rel": "checkpoints/gen-000001-abc/trainer_state.json",
            "weights_sha256": actual_sha,
            "global_step": 1,
            "dataset_cursor": 3,
            "dataset_version": "v1",
            "promotion_status": "candidate"
        })
        .to_string(),
    )
    .unwrap();
    // Mismatched checkpoint_id in trainer_state.json (simulating cross-generation mix).
    std::fs::write(
        gen_dir.join("trainer_state.json"),
        serde_json::json!({
            "checkpoint_id": "gen-000002-xyz",
            "weights_sha256": actual_sha,
            "global_step": 1,
            "rng_seed": 42,
            "rng_step": 1,
            "dataset_cursor": 3,
            "dataset_version": "v1",
            "target_max_len": 512,
            "promotion_status": "candidate",
            "adamw": { "step": 1, "params": [] }
        })
        .to_string(),
    )
    .unwrap();
    let err = load_vae_training_checkpoint(&dir, cfg_512, AdamWConfig::default())
        .err()
        .expect("checkpoint_id mismatch must fail");
    assert!(matches!(err, GenError::WeightMismatch(ref m) if m.contains("checkpoint_id")), "got {err:?}");

    // Fix checkpoint_id but mismatch adamw.step.
    std::fs::write(
        gen_dir.join("trainer_state.json"),
        serde_json::json!({
            "checkpoint_id": "gen-000001-abc",
            "weights_sha256": actual_sha,
            "global_step": 1,
            "rng_seed": 42,
            "rng_step": 1,
            "dataset_cursor": 3,
            "dataset_version": "v1",
            "target_max_len": 512,
            "promotion_status": "candidate",
            "adamw": { "step": 99, "params": [] }
        })
        .to_string(),
    )
    .unwrap();
    let err = load_vae_training_checkpoint(&dir, cfg_512, AdamWConfig::default())
        .err()
        .expect("adamw.step mismatch must fail");
    assert!(matches!(err, GenError::WeightMismatch(ref m) if m.contains("step")), "got {err:?}");

    // Fix adamw.step, then verify weights SHA-256 mismatch is caught before resume.
    std::fs::write(
        gen_dir.join("trainer_state.json"),
        serde_json::json!({
            "checkpoint_id": "gen-000001-abc",
            "weights_sha256": actual_sha,
            "global_step": 1,
            "rng_seed": 42,
            "rng_step": 1,
            "dataset_cursor": 3,
            "dataset_version": "v1",
            "target_max_len": 512,
            "promotion_status": "candidate",
            "adamw": { "step": 1, "params": [] }
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(dir.join(CHECKPOINT_POINTER_FILE), serde_json::json!({
        "checkpoint_id": "gen-000001-abc",
        "generation": 1,
        "weights_rel": "checkpoints/gen-000001-abc/vae.safetensors",
        "state_rel": "checkpoints/gen-000001-abc/trainer_state.json",
        "weights_sha256": "deadbeef",
        "global_step": 1,
        "dataset_cursor": 3,
        "dataset_version": "v1",
        "promotion_status": "candidate"
    }).to_string()).unwrap();
    let err = load_vae_training_checkpoint_for_resume(&dir, cfg_512, AdamWConfig::default(), 42, "v1")
        .err()
        .expect("SHA-256 mismatch must fail");
    assert!(matches!(err, GenError::WeightMismatch(ref m) if m.contains("SHA-256")), "got {err:?}");

    // Restore valid SHA-256 and confirm P-10 resume checks reject wrong seed/dataset_version.
    std::fs::write(dir.join(CHECKPOINT_POINTER_FILE), serde_json::json!({
        "checkpoint_id": "gen-000001-abc",
        "generation": 1,
        "weights_rel": "checkpoints/gen-000001-abc/vae.safetensors",
        "state_rel": "checkpoints/gen-000001-abc/trainer_state.json",
        "weights_sha256": actual_sha,
        "global_step": 1,
        "dataset_cursor": 3,
        "dataset_version": "v1",
        "promotion_status": "candidate"
    }).to_string()).unwrap();
    let err = load_vae_training_checkpoint_for_resume(&dir, cfg_512, AdamWConfig::default(), 99, "v1")
        .err()
        .expect("rng_seed mismatch must fail");
    assert!(matches!(err, GenError::WeightMismatch(ref m) if m.contains("rng_seed")), "got {err:?}");
    let err = load_vae_training_checkpoint_for_resume(&dir, cfg_512, AdamWConfig::default(), 42, "v2")
        .err()
        .expect("dataset_version mismatch must fail");
    assert!(matches!(err, GenError::WeightMismatch(ref m) if m.contains("dataset_version")), "got {err:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn promotion_gate_partitions_actual_encoded_lengths_and_verifies_topology() {
    use llmfont_gen::{outlines_preserve_topology, partition_promotion_gate_glyphs};

    let make_poly_glyph = |ch: char, n_segs: usize| -> CanonicalGlyph {
        let mut segs = Vec::with_capacity(n_segs);
        for i in 0..n_segs {
            let a0 = -(i as f64 / n_segs as f64) * std::f64::consts::TAU;
            let a1 = -((i + 1) as f64 / n_segs as f64) * std::f64::consts::TAU;
            let dt = a1 - a0;
            let k = (4.0 / 3.0) * (dt / 4.0).tan();
            let p0 = Point::new(500.0 + 300.0 * a0.cos(), 380.0 + 300.0 * a0.sin());
            let p3 = Point::new(500.0 + 300.0 * a1.cos(), 380.0 + 300.0 * a1.sin());
            let p1 = Point::new(p0.x - k * 300.0 * a0.sin(), p0.y + k * 300.0 * a0.cos());
            let p2 = Point::new(p3.x + k * 300.0 * a1.sin(), p3.y - k * 300.0 * a1.cos());
            segs.push(CubicSegment::new(p0, p1, p2, p3));
        }
        let raw = RawOutline::new(
            Some(ch),
            vec![CubicContour::new(segs)],
            FillRule::NonZero,
            Some(HAN_ADVANCE_WIDTH),
        );
        cleanup_outline(
            &raw,
            GlyphProvenance::SampleGlyph {
                source_id: format!("p-{:04X}", ch as u32),
                rank: 0,
            },
            MetricsPolicy::HanCentered1000,
            &CleanupConfig {
                enable_refit: false,
                ..CleanupConfig::default()
            },
        )
        .unwrap()
    };

    let short_g = rect_glyph('口', 150.0, 80.0, 850.0, 680.0);
    let long_g = make_poly_glyph('回', 300);
    let overflow_g = make_poly_glyph('齉', 560);
    let glyphs = [short_g, long_g, overflow_g];

    let part = partition_promotion_gate_glyphs(&glyphs, 256, 512).unwrap();
    assert_eq!(part.short.len(), 1);
    assert_eq!(part.short[0].codepoint(), '口');
    assert_eq!(part.long.len(), 1);
    assert_eq!(part.long[0].codepoint(), '回');
    assert_eq!(part.overflowing.len(), 1);
    assert_eq!(part.overflowing[0].codepoint(), '齉');

    // Topology integrity check rejects lost hole, merged strokes, escaped hole, and self-intersection.
    let rect = |x0: f64, y0: f64, x1: f64, y1: f64, cw: bool| {
        let pts = if cw {
            [
                Point::new(x0, y0),
                Point::new(x0, y1),
                Point::new(x1, y1),
                Point::new(x1, y0),
            ]
        } else {
            [
                Point::new(x0, y0),
                Point::new(x1, y0),
                Point::new(x1, y1),
                Point::new(x0, y1),
            ]
        };
        CubicContour::new(vec![
            CubicSegment::from_line(pts[0], pts[1]),
            CubicSegment::from_line(pts[1], pts[2]),
            CubicSegment::from_line(pts[2], pts[3]),
            CubicSegment::from_line(pts[3], pts[0]),
        ])
    };
    let outer = rect(100.0, 0.0, 700.0, 700.0, true);
    let hole = rect(250.0, 150.0, 550.0, 550.0, false);
    let src = RawOutline::new(Some('回'), vec![outer.clone(), hole.clone()], FillRule::NonZero, Some(1000.0));
    let same_reordered = RawOutline::new(Some('回'), vec![hole.clone(), outer.clone()], FillRule::NonZero, Some(1000.0));
    assert!(outlines_preserve_topology(&src, &same_reordered));

    // Dropped hole.
    let no_hole = RawOutline::new(Some('回'), vec![outer.clone()], FillRule::NonZero, Some(1000.0));
    assert!(!outlines_preserve_topology(&src, &no_hole));

    // Escaped hole (two separate outer contours instead of outer + inner counter).
    let escaped = RawOutline::new(
        Some('回'),
        vec![outer.clone(), rect(750.0, 150.0, 950.0, 550.0, true)],
        FillRule::NonZero,
        Some(1000.0),
    );
    assert!(!outlines_preserve_topology(&src, &escaped));

    // Self-intersecting bowtie contour.
    let bowtie = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(100.0, 0.0), Point::new(700.0, 700.0)),
        CubicSegment::from_line(Point::new(700.0, 700.0), Point::new(700.0, 0.0)),
        CubicSegment::from_line(Point::new(700.0, 0.0), Point::new(100.0, 700.0)),
        CubicSegment::from_line(Point::new(100.0, 700.0), Point::new(100.0, 0.0)),
    ]);
    let intersecting = RawOutline::new(Some('回'), vec![bowtie, hole], FillRule::NonZero, Some(1000.0));
    assert!(!outlines_preserve_topology(&src, &intersecting));
}

#[test]
fn adamw_state_safetensors_roundtrips_bitwise_and_shrinks_over_6x_vs_pretty_json() {
    use llmfont_gen::{read_adamw_state_safetensors, write_adamw_state_safetensors};
    use llmfont_mlx::{AdamWParamSnapshot, AdamWStateSnapshot};

    let dir = std::env::temp_dir().join(format!("llmfont_adamw_st_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Realistic FP32 AdamW moments wrapped in VaeTrainerState (matching real trainer_state.json nesting).
    let n = 16_384usize;
    let m: Vec<f32> = (0..n).map(|i| -(((i as f32) + 1.0) * 0.123_456_79).abs().sin() * 1.234_567_9e-11 - 1.111_111_1e-12).collect();
    let v: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.019_283_74).cos().abs() * 3.456_789e-15 + 1.234_567_8e-16).collect();
    let snap = AdamWStateSnapshot {
        step: 7,
        params: vec![AdamWParamSnapshot {
            shape: vec![128, 128],
            m,
            v,
        }],
    };
    let legacy_state = llmfont_gen::VaeTrainerState {
        checkpoint_id: "gen-000001-test".into(),
        weights_sha256: "0".repeat(64),
        global_step: 7,
        rng_seed: 42,
        rng_step: 7,
        dataset_cursor: 0,
        dataset_version: "kangxi-1716-v1".into(),
        target_max_len: 512,
        promotion_status: PROMOTION_CANDIDATE.into(),
        adamw_rel: None,
        adamw_sha256: None,
        adamw_step: 7,
        adamw: Some(snap.clone()),
    };

    let st_path = dir.join("adamw_state.safetensors");
    let sha = write_adamw_state_safetensors(&st_path, "gen-000001-test", &snap).unwrap();
    let json_bytes = serde_json::to_vec_pretty(&legacy_state).unwrap();
    let st_size = std::fs::metadata(&st_path).unwrap().len();
    assert!(
        (json_bytes.len() as f64) / (st_size as f64) > 6.0,
        "expected >6x shrinkage: pretty_json={} bytes vs safetensors={} bytes",
        json_bytes.len(),
        st_size
    );

    let reloaded = read_adamw_state_safetensors(&st_path, "gen-000001-test", 7, &sha).unwrap();
    assert_eq!(reloaded.step, 7);
    assert_eq!(reloaded.params.len(), 1);
    assert_eq!(reloaded.params[0].shape, vec![128, 128]);
    for (a, b) in snap.params[0].m.iter().zip(&reloaded.params[0].m) {
        assert_eq!(a.to_bits(), b.to_bits(), "moment m must roundtrip bitwise identically");
    }
    for (a, b) in snap.params[0].v.iter().zip(&reloaded.params[0].v) {
        assert_eq!(a.to_bits(), b.to_bits(), "moment v must roundtrip bitwise identically");
    }

    // Tampered SHA or mismatched checkpoint_id or step must fail closed.
    assert!(matches!(
        read_adamw_state_safetensors(&st_path, "gen-000001-test", 7, "deadbeef"),
        Err(GenError::WeightMismatch(_))
    ));
    assert!(matches!(
        read_adamw_state_safetensors(&st_path, "gen-000002-other", 7, &sha),
        Err(GenError::WeightMismatch(_))
    ));
    assert!(matches!(
        read_adamw_state_safetensors(&st_path, "gen-000001-test", 8, &sha),
        Err(GenError::WeightMismatch(_))
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

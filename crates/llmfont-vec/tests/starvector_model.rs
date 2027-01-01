use llmfont_core::{GlyphProvenance, GrayBitmap};
use llmfont_img::{NormalizedSampleImage, PreprocessDiagnostics};
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};
use llmfont_vec::{
    apply_repetition_penalty, has_degenerate_ngram_loop, parse_starvector_svg,
    preprocess_sample_for_siglip, StarVectorGenConfig, VecError,
};

fn make_sample(w: u32, h: u32, draw: impl Fn(u32, u32) -> u8) -> NormalizedSampleImage {
    let mut mask = GrayBitmap::new(w, h).unwrap();
    let mut gray = GrayBitmap::new(w, h).unwrap();
    let mut ink = 0usize;
    for y in 0..h {
        for x in 0..w {
            let v = draw(x, y);
            gray.set(x, y, v);
            if v >= 128 {
                mask.set(x, y, 255);
                ink += 1;
            }
        }
    }
    NormalizedSampleImage {
        width: w,
        height: h,
        mask,
        gray,
        diagnostics: PreprocessDiagnostics {
            source_width: w,
            source_height: h,
            crop_bbox: (0, 0, w, h),
            deskew_angle_deg: 0.0,
            threshold: 128,
            polarity_inverted: false,
            red_seal_pixels_removed: 0,
            gridline_pixels_removed: 0,
            neighbor_components_removed: 0,
            ambiguous_components_retained: 0,
            detached_components_preserved: 0,
            border_clipping_fraction: 0.0,
            ink_ratio: ink as f64 / (w * h) as f64,
            source_sharpness: 1.0,
            source_contrast: 1.0,
            source_noise: 0.0,
            source_centering: 1.0,
            low_confidence: false,
            warnings: Vec::new(),
        },
    }
}

#[test]
fn preprocess_for_siglip_resizes_bicubic_with_white_bg_plus_one_and_ink_minus_one() {
    let sample = make_sample(64, 64, |x, y| {
        if (20..44).contains(&x) && (20..44).contains(&y) {
            255
        } else {
            0
        }
    });
    let out = preprocess_sample_for_siglip(&sample, 384).expect("siglip preprocess");
    assert_eq!(out.len(), 384 * 384 * 3);
    // Corner (0, 0) is empty white background -> +1.0 across RGB.
    assert!((out[0] - 1.0).abs() < 1e-4 && (out[1] - 1.0).abs() < 1e-4 && (out[2] - 1.0).abs() < 1e-4);
    // Center (192, 192) is solid black ink -> -1.0 across RGB.
    let c = (192 * 384 + 192) * 3;
    assert!((out[c] + 1.0).abs() < 1e-4 && (out[c + 1] + 1.0).abs() < 1e-4 && (out[c + 2] + 1.0).abs() < 1e-4);
}

#[test]
fn parse_starvector_svg_accepts_closed_subset_and_rejects_malformed_or_truncated() {
    let valid = "<svg-start><svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\"><path d=\"M 10 10 L 90 10 L 90 90 L 10 90 Z\"/></svg><svg-end><|endoftext|>";
    let outline = parse_starvector_svg(valid, '口').expect("valid closed SVG");
    assert_eq!(outline.codepoint, Some('口'));
    assert_eq!(outline.contours.len(), 1);

    let rejected = [
        // Truncated (missing </svg>).
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\"><path d=\"M 10 10 L 90 10 Z\"/>",
        // Missing <svg opening tag.
        "<path d=\"M 10 10 L 90 10 L 90 90 Z\"/></svg>",
        // Unclosed path.
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\"><path d=\"M 10 10 L 90 10 L 90 90\"/></svg>",
        // External resource reference.
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\"><image href=\"https://evil.example/x.png\"/></svg>",
        // DTD declaration.
        "<!DOCTYPE svg SYSTEM \"x\"><svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\"><path d=\"M 0 0 L 1 0 L 1 1 Z\"/></svg>",
    ];
    for bad in rejected {
        let err = parse_starvector_svg(bad, '口').unwrap_err();
        assert!(
            matches!(err, VecError::VectorizationFailed { .. }),
            "expected VectorizationFailed for {bad:?}, got {err:?}"
        );
    }
}

#[test]
fn starvector_gen_config_defaults_to_4096_and_generative_svg_cleans_to_canonical_glyph() {
    assert_eq!(StarVectorGenConfig::default().max_new_tokens, 4096);
    assert!((StarVectorGenConfig::default().repetition_penalty - 1.10).abs() < 1e-6);

    // Trailing output after the first </svg> is sliced cleanly instead of rejected.
    let with_trailing = "<svg-start><svg width=\"100\" height=\"100\"><path d=\"M 10 10 L 90 10 L 90 90 L 10 90 Z\"/></svg> trailing garbage </svg>";
    let sliced = parse_starvector_svg(with_trailing, '口').expect("slice at first </svg>");
    assert_eq!(sliced.contours.len(), 1);

    // HF repetition penalty divides positive logits, multiplies negative logits, and skips exempt ids.
    let mut logits = vec![2.2f32, -2.0, 5.0, 3.0];
    apply_repetition_penalty(&mut logits, &[0, 1, 2], 1.10, &[2]);
    assert!((logits[0] - 2.0).abs() < 1e-5);
    assert!((logits[1] - (-2.2)).abs() < 1e-5);
    assert!((logits[2] - 5.0).abs() < 1e-5, "exempt stop token must not be penalized");
    assert!((logits[3] - 3.0).abs() < 1e-5);

    // Degenerate n-gram loop guard catches repeated coordinate loops without tripping on short valid output.
    assert!(!has_degenerate_ngram_loop(&[1, 2, 3, 4, 1, 2, 3, 4]));
    let loop_1 = vec![7u32; 24];
    assert!(has_degenerate_ngram_loop(&loop_1));
    let loop_4: Vec<u32> = [10u32, 20, 30, 40].repeat(4);
    assert!(has_degenerate_ngram_loop(&loop_4));

    // No viewBox (width/height only), overlapping <path> strokes forming '十', plus <circle>.
    let raw = "<svg-start><svg xmlns=\"http://www.w3.org/2000/svg\" width=\"256\" height=\"256\">\
        <path fill=\"#000000\" d=\"M 40 110 L 216 110 L 216 146 L 40 146 Z\"/>\
        <path fill=\"#000000\" d=\"M 110 40 L 146 40 L 146 216 L 110 216 Z\"/>\
        <circle cx=\"190\" cy=\"190\" r=\"16\"/>\
        </svg><svg-end><|endoftext|>";
    let outline = parse_starvector_svg(raw, '十').expect("generative StarVector SVG should parse");
    assert_eq!(outline.codepoint, Some('十'));
    assert_eq!(outline.contours.len(), 3);

    let glyph = cleanup_outline(
        &outline,
        GlyphProvenance::SampleGlyph {
            source_id: "sv/test".into(),
            rank: 0,
        },
        MetricsPolicy::HanCentered1000,
        &CleanupConfig::default(),
    )
    .expect("cleanup_outline should union overlapping StarVector paths into a CanonicalGlyph");
    assert!(glyph.bbox().is_some_and(|b| b.is_finite()));
    assert!(!glyph.contours().is_empty());
    assert_eq!(
        llmfont_pathops::find_self_intersections(glyph.contours()).len(),
        0
    );

    // Opposite-winding crossing paths must union solidly (no transparent hole at intersection).
    let cross_raw = "<svg width=\"100\" height=\"100\">\
        <path fill=\"black\" d=\"M 10 40 L 90 40 L 90 60 L 10 60 Z\"/>\
        <path fill=\"black\" d=\"M 40 10 L 40 90 L 60 90 L 60 10 Z\"/>\
        </svg>";
    let cross_outline = parse_starvector_svg(cross_raw, '十').expect("parse opposite-winding cross");
    let cross_glyph = cleanup_outline(
        &cross_outline,
        GlyphProvenance::SampleGlyph {
            source_id: "sv/cross".into(),
            rank: 0,
        },
        MetricsPolicy::HanCentered1000,
        &CleanupConfig::default(),
    )
    .expect("cleanup opposite-winding cross");
    assert_eq!(cross_glyph.contours().len(), 1, "cross must union into one outer contour without hole");
    let raster = llmfont_core::rasterize_glyph(
        &cross_glyph,
        &llmfont_core::RasterOptions::new(64, 64),
    )
    .expect("rasterize cross");
    assert!(raster.get(32, 32) >= 200, "crossing center must stay solid ink, got {}", raster.get(32, 32));
}

#[test]
fn load_from_source_accepts_in_memory_tensor_source_and_validates_contract_without_disk() {
    use std::collections::BTreeMap;

    use llmfont_mlx::InMemoryTensorSource;
    use llmfont_vec::{
        validate_starvector_contract, StarVectorModel, StarVectorModelConfig, StarVectorTokenizer,
        EMBED_TOKENS_KEY,
    };

    let cfg = StarVectorModelConfig {
        hidden_size: 4,
        image_encoder_type: "siglip_384".into(),
        image_size: 8,
        max_length_train: 16,
        num_attention_heads: 2,
        num_hidden_layers: 1,
        num_kv_heads: 1,
        vocab_size: 4,
        adapter_norm: "layer_norm".into(),
        torch_dtype: "float32".into(),
        vision_hidden_size: 4,
        vision_intermediate_size: 8,
        vision_num_heads: 2,
        vision_num_layers: 1,
        vision_patch_size: 4,
        vision_layer_norm_eps: 1e-6,
        lm_intermediate_size: 8,
        lm_layer_norm_eps: 1e-5,
        rope_theta: 1_000_000.0,
        sliding_window: 16,
    };

    let mut vocab = BTreeMap::new();
    vocab.insert("<|endoftext|>".into(), 0);
    vocab.insert("a".into(), 1);
    vocab.insert("b".into(), 2);
    vocab.insert("c".into(), 3);
    let mut added = BTreeMap::new();
    added.insert("[PAD]".into(), 4);
    added.insert("<svg-start>".into(), 5);
    added.insert("<image-start>".into(), 6);
    added.insert("<caption-start>".into(), 7);
    added.insert("<svg-end>".into(), 8);
    let tok = StarVectorTokenizer::from_parts(vocab, vec![], added, BTreeMap::new(), 4)
        .expect("synthetic tokenizer");

    // Empty source must fail contract validation with ModelLoad before touching MLX.
    let mut empty = InMemoryTensorSource::new();
    assert!(matches!(
        validate_starvector_contract(&cfg, &tok, &empty),
        Err(VecError::ModelLoad(_))
    ));
    assert!(matches!(
        StarVectorModel::load_from_source(cfg.clone(), tok.clone(), &mut empty, None),
        Err(VecError::ModelLoad(_))
    ));

    // Populate complete minimal synthetic weights matching the contract shapes.
    let mut src = InMemoryTensorSource::new();
    let mut insert_zeros = |name: &str, shape: Vec<usize>| {
        let numel: usize = shape.iter().product();
        src.insert_f32(name, shape, &vec![0.0f32; numel]).unwrap();
    };
    let vh = cfg.vision_hidden_size;
    let vi = cfg.vision_intermediate_size;
    let np = cfg.num_patches();
    let ps = cfg.vision_patch_size;
    let h = cfg.hidden_size;
    let li = cfg.lm_intermediate_size;
    let kv_dim = (h / cfg.num_attention_heads) * cfg.num_kv_heads;
    let vocab_rows = cfg.vocab_size + 5;

    insert_zeros(
        "model.image_encoder.visual_encoder.embeddings.patch_embedding.weight",
        vec![vh, 3, ps, ps],
    );
    insert_zeros(
        "model.image_encoder.visual_encoder.embeddings.patch_embedding.bias",
        vec![vh],
    );
    insert_zeros(
        "model.image_encoder.visual_encoder.embeddings.position_embedding.weight",
        vec![np, vh],
    );
    insert_zeros("model.image_encoder.visual_encoder.post_layernorm.weight", vec![vh]);
    insert_zeros("model.image_encoder.visual_encoder.post_layernorm.bias", vec![vh]);
    let vp = "model.image_encoder.visual_encoder.encoder.layers.0";
    for (suffix, shape) in [
        ("layer_norm1.weight", vec![vh]),
        ("layer_norm1.bias", vec![vh]),
        ("self_attn.q_proj.weight", vec![vh, vh]),
        ("self_attn.q_proj.bias", vec![vh]),
        ("self_attn.k_proj.weight", vec![vh, vh]),
        ("self_attn.k_proj.bias", vec![vh]),
        ("self_attn.v_proj.weight", vec![vh, vh]),
        ("self_attn.v_proj.bias", vec![vh]),
        ("self_attn.out_proj.weight", vec![vh, vh]),
        ("self_attn.out_proj.bias", vec![vh]),
        ("layer_norm2.weight", vec![vh]),
        ("layer_norm2.bias", vec![vh]),
        ("mlp.fc1.weight", vec![vi, vh]),
        ("mlp.fc1.bias", vec![vi]),
        ("mlp.fc2.weight", vec![vh, vi]),
        ("mlp.fc2.bias", vec![vh]),
    ] {
        insert_zeros(&format!("{vp}.{suffix}"), shape);
    }

    insert_zeros("model.image_projection.c_fc.weight", vec![vh * 2, vh]);
    insert_zeros("model.image_projection.c_fc.bias", vec![vh * 2]);
    insert_zeros("model.image_projection.c_proj.weight", vec![h, vh * 2]);
    insert_zeros("model.image_projection.c_proj.bias", vec![h]);
    insert_zeros("model.image_projection.norm.weight", vec![np, h]);
    insert_zeros("model.image_projection.norm.bias", vec![np, h]);

    insert_zeros(EMBED_TOKENS_KEY, vec![vocab_rows, h]);
    let lp = "model.svg_transformer.transformer.model.layers.0";
    for (suffix, shape) in [
        ("input_layernorm.weight", vec![h]),
        ("input_layernorm.bias", vec![h]),
        ("self_attn.q_proj.weight", vec![h, h]),
        ("self_attn.q_proj.bias", vec![h]),
        ("self_attn.k_proj.weight", vec![kv_dim, h]),
        ("self_attn.k_proj.bias", vec![kv_dim]),
        ("self_attn.v_proj.weight", vec![kv_dim, h]),
        ("self_attn.v_proj.bias", vec![kv_dim]),
        ("self_attn.o_proj.weight", vec![h, h]),
        ("self_attn.o_proj.bias", vec![h]),
        ("post_attention_layernorm.weight", vec![h]),
        ("post_attention_layernorm.bias", vec![h]),
        ("mlp.c_fc.weight", vec![li, h]),
        ("mlp.c_fc.bias", vec![li]),
        ("mlp.c_proj.weight", vec![h, li]),
        ("mlp.c_proj.bias", vec![h]),
    ] {
        insert_zeros(&format!("{lp}.{suffix}"), shape);
    }
    insert_zeros("model.svg_transformer.transformer.model.norm.weight", vec![h]);
    insert_zeros("model.svg_transformer.transformer.model.norm.bias", vec![h]);

    validate_starvector_contract(&cfg, &tok, &src).expect("in-memory contract validation");
    let res = StarVectorModel::load_from_source(cfg, tok, &mut src, None);
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let model = res.expect("load_from_source must succeed on Apple Silicon MLX");
        assert_eq!(model.config().num_patches(), 4);
        assert_eq!(model.weights().patch_emb_weight.shape(), vec![vh, ps, ps, 3]);
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        assert!(
            matches!(res, Err(VecError::Mlx(llmfont_mlx::MlxError::UnsupportedPlatform(_)))),
            "expected UnsupportedPlatform after contract validation on non-macOS, got {}",
            res.err().map(|e| e.to_string()).unwrap_or_else(|| "Ok".into())
        );
    }
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod mlx_live {
    use super::*;
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::time::Instant;

    use llmfont_mlx::{clear_cache, memory_stats, Array, DType};
    use llmfont_vec::{
        LmLayerWeights, StarVectorGenConfig, StarVectorModel, StarVectorModelConfig,
        StarVectorTokenizer, StarVectorWeights, VisionLayerWeights,
    };

    fn repo_root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap()
            .to_path_buf()
    }

    fn det_vec(len: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = ((s >> 40) as f32) / ((1u64 << 24) as f32) * 2.0 - 1.0;
                v * scale
            })
            .collect()
    }

    fn layer_norm_cpu(x: &[f32], cols: usize, w: &[f32], b: &[f32], eps: f32) -> Vec<f32> {
        let rows = x.len() / cols;
        let mut out = vec![0.0f32; x.len()];
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let mean = row.iter().sum::<f32>() / cols as f32;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / cols as f32;
            let inv = 1.0 / (var + eps).sqrt();
            for c in 0..cols {
                out[r * cols + c] = (row[c] - mean) * inv * w[c] + b[c];
            }
        }
        out
    }

    fn linear_cpu(x: &[f32], rows: usize, in_c: usize, w: &[f32], out_c: usize, b: &[f32]) -> Vec<f32> {
        let mut out = vec![0.0f32; rows * out_c];
        for r in 0..rows {
            for o in 0..out_c {
                let mut acc = b[o];
                for k in 0..in_c {
                    acc += x[r * in_c + k] * w[o * in_c + k];
                }
                out[r * out_c + o] = acc;
            }
        }
        out
    }

    fn gelu_tanh_cpu(x: &[f32]) -> Vec<f32> {
        let k = (2.0f32 / std::f32::consts::PI).sqrt();
        x.iter()
            .map(|&v| 0.5 * v * (1.0 + (k * (v + 0.044715 * v * v * v)).tanh()))
            .collect()
    }

    fn silu_cpu(x: &[f32]) -> Vec<f32> {
        x.iter().map(|&v| v / (1.0 + (-v).exp())).collect()
    }

    fn apply_rope_cpu(x: &mut [f32], seq: usize, n_heads: usize, hd: usize, base: f32, offset: usize) {
        let half = hd / 2;
        for s in 0..seq {
            let pos = (offset + s) as f32;
            for h in 0..n_heads {
                let row = (s * n_heads + h) * hd;
                for d in 0..half {
                    let freq = base.powf(-((2 * d) as f32) / hd as f32);
                    let ang = pos * freq;
                    let (sin_a, cos_a) = ang.sin_cos();
                    let x0 = x[row + d];
                    let x1 = x[row + half + d];
                    x[row + d] = x0 * cos_a - x1 * sin_a;
                    x[row + half + d] = x0 * sin_a + x1 * cos_a;
                }
            }
        }
    }

    fn softmax_cpu(row: &mut [f32]) {
        let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut s = 0.0f32;
        for v in row.iter_mut() {
            *v = (*v - m).exp();
            s += *v;
        }
        for v in row.iter_mut() {
            *v /= s;
        }
    }

    fn gqa_attn_cpu(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        seq_q: usize,
        seq_k: usize,
        n_q: usize,
        n_kv: usize,
        hd: usize,
        causal: bool,
    ) -> Vec<f32> {
        let scale = (hd as f32).powf(-0.5);
        let group = n_q / n_kv;
        let mut out = vec![0.0f32; seq_q * n_q * hd];
        for h in 0..n_q {
            let kvh = h / group;
            for qi in 0..seq_q {
                let mut scores = vec![f32::NEG_INFINITY; seq_k];
                for ki in 0..seq_k {
                    if causal && ki > qi {
                        continue;
                    }
                    let mut dot = 0.0f32;
                    for d in 0..hd {
                        dot += q[(qi * n_q + h) * hd + d] * k[(ki * n_kv + kvh) * hd + d];
                    }
                    scores[ki] = dot * scale;
                }
                softmax_cpu(&mut scores);
                for d in 0..hd {
                    let mut acc = 0.0f32;
                    for ki in 0..seq_k {
                        acc += scores[ki] * v[(ki * n_kv + kvh) * hd + d];
                    }
                    out[(qi * n_q + h) * hd + d] = acc;
                }
            }
        }
        out
    }

    fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn tiny_starvector_mlx_forward_matches_f32_reference_and_kv_cache() {
        let cfg = StarVectorModelConfig {
            hidden_size: 16,
            image_encoder_type: "siglip_384".into(),
            image_size: 8,
            max_length_train: 32,
            num_attention_heads: 4,
            num_hidden_layers: 1,
            num_kv_heads: 2,
            vocab_size: 4,
            adapter_norm: "layer_norm".into(),
            torch_dtype: "float32".into(),
            vision_hidden_size: 8,
            vision_intermediate_size: 16,
            vision_num_heads: 2,
            vision_num_layers: 1,
            vision_patch_size: 4,
            vision_layer_norm_eps: 1e-6,
            lm_intermediate_size: 32,
            lm_layer_norm_eps: 1e-5,
            rope_theta: 1_000_000.0,
            sliding_window: 32,
        };
        let np = cfg.num_patches(); // 4
        let vh = cfg.vision_hidden_size; // 8
        let vi = cfg.vision_intermediate_size; // 16
        let ps = cfg.vision_patch_size; // 4
        let h = cfg.hidden_size; // 16
        let li = cfg.lm_intermediate_size; // 32
        let kv = (h / cfg.num_attention_heads) * cfg.num_kv_heads; // 8
        let vocab_rows = cfg.vocab_size + 5; // 9

        let mut vocab = BTreeMap::new();
        for (i, tok) in ["<|endoftext|>", "a", "b", "c"].into_iter().enumerate() {
            vocab.insert(tok.into(), i as u32);
        }
        let mut added = BTreeMap::new();
        for (i, tok) in ["[PAD]", "<svg-start>", "<image-start>", "<caption-start>", "<svg-end>"]
            .into_iter()
            .enumerate()
        {
            added.insert(tok.into(), (4 + i) as u32);
        }
        let tok = StarVectorTokenizer::from_parts(vocab, vec![], added, BTreeMap::new(), 4).unwrap();

        let pix = det_vec(8 * 8 * 3, 1, 0.5);
        // Vision raw weights (OIHW for patch conv).
        let pw_oihw = det_vec(vh * 3 * ps * ps, 2, 0.2);
        let mut pw_ohwi = vec![0.0f32; pw_oihw.len()];
        for oc in 0..vh {
            for ic in 0..3 {
                for ky in 0..ps {
                    for kx in 0..ps {
                        let src = ((oc * 3 + ic) * ps + ky) * ps + kx;
                        let dst = ((oc * ps + ky) * ps + kx) * 3 + ic;
                        pw_ohwi[dst] = pw_oihw[src];
                    }
                }
            }
        }
        let pb = det_vec(vh, 3, 0.1);
        let pos = det_vec(np * vh, 4, 0.1);
        let v_ln1_w = vec![1.0f32; vh];
        let v_ln1_b = det_vec(vh, 5, 0.05);
        let v_qw = det_vec(vh * vh, 6, 0.2);
        let v_qb = det_vec(vh, 7, 0.05);
        let v_kw = det_vec(vh * vh, 8, 0.2);
        let v_kb = det_vec(vh, 9, 0.05);
        let v_vw = det_vec(vh * vh, 10, 0.2);
        let v_vb = det_vec(vh, 11, 0.05);
        let v_ow = det_vec(vh * vh, 12, 0.2);
        let v_ob = det_vec(vh, 13, 0.05);
        let v_ln2_w = vec![1.0f32; vh];
        let v_ln2_b = det_vec(vh, 14, 0.05);
        let v_fc1_w = det_vec(vi * vh, 15, 0.2);
        let v_fc1_b = det_vec(vi, 16, 0.05);
        let v_fc2_w = det_vec(vh * vi, 17, 0.2);
        let v_fc2_b = det_vec(vh, 18, 0.05);
        let v_post_w = vec![1.0f32; vh];
        let v_post_b = det_vec(vh, 19, 0.05);

        let ad_fc_w = det_vec(vh * 2 * vh, 20, 0.2);
        let ad_fc_b = det_vec(vh * 2, 21, 0.05);
        let ad_pr_w = det_vec(h * vh * 2, 22, 0.2);
        let ad_pr_b = det_vec(h, 23, 0.05);
        let ad_nw = det_vec(np * h, 24, 0.2);
        let ad_nb = det_vec(np * h, 25, 0.05);

        let emb = det_vec(vocab_rows * h, 26, 0.2);
        let l_ln1_w = vec![1.0f32; h];
        let l_ln1_b = det_vec(h, 27, 0.05);
        let l_qw = det_vec(h * h, 28, 0.2);
        let l_qb = det_vec(h, 29, 0.05);
        let l_kw = det_vec(kv * h, 30, 0.2);
        let l_kb = det_vec(kv, 31, 0.05);
        let l_vw = det_vec(kv * h, 32, 0.2);
        let l_vb = det_vec(kv, 33, 0.05);
        let l_ow = det_vec(h * h, 34, 0.2);
        let l_ob = det_vec(h, 35, 0.05);
        let l_ln2_w = vec![1.0f32; h];
        let l_ln2_b = det_vec(h, 36, 0.05);
        let l_fc_w = det_vec(li * h, 37, 0.2);
        let l_fc_b = det_vec(li, 38, 0.05);
        let l_pr_w = det_vec(h * li, 39, 0.2);
        let l_pr_b = det_vec(h, 40, 0.05);
        let l_norm_w = vec![1.0f32; h];
        let l_norm_b = det_vec(h, 41, 0.05);

        // CPU reference: vision -> adapter -> prefill(4 patches + token 1) -> compare decode(token 2).
        let mut v_x = vec![0.0f32; np * vh];
        let grid = 8 / ps;
        for gy in 0..grid {
            for gx in 0..grid {
                let pi = gy * grid + gx;
                for oc in 0..vh {
                    let mut acc = pb[oc];
                    for ky in 0..ps {
                        for kx in 0..ps {
                            for ic in 0..3 {
                                let px = pix[((gy * ps + ky) * 8 + (gx * ps + kx)) * 3 + ic];
                                let wt = pw_ohwi[((oc * ps + ky) * ps + kx) * 3 + ic];
                                acc += px * wt;
                            }
                        }
                    }
                    v_x[pi * vh + oc] = acc + pos[pi * vh + oc];
                }
            }
        }
        let vh1 = layer_norm_cpu(&v_x, vh, &v_ln1_w, &v_ln1_b, 1e-6);
        let vq = linear_cpu(&vh1, np, vh, &v_qw, vh, &v_qb);
        let vk = linear_cpu(&vh1, np, vh, &v_kw, vh, &v_kb);
        let vv = linear_cpu(&vh1, np, vh, &v_vw, vh, &v_vb);
        let va = gqa_attn_cpu(&vq, &vk, &vv, np, np, 2, 2, vh / 2, false);
        let vo = linear_cpu(&va, np, vh, &v_ow, vh, &v_ob);
        for i in 0..v_x.len() { v_x[i] += vo[i]; }
        let vh2 = layer_norm_cpu(&v_x, vh, &v_ln2_w, &v_ln2_b, 1e-6);
        let vm = linear_cpu(
            &gelu_tanh_cpu(&linear_cpu(&vh2, np, vh, &v_fc1_w, vi, &v_fc1_b)),
            np, vi, &v_fc2_w, vh, &v_fc2_b,
        );
        for i in 0..v_x.len() { v_x[i] += vm[i]; }
        let v_ref = layer_norm_cpu(&v_x, vh, &v_post_w, &v_post_b, 1e-6);

        let a_pre = linear_cpu(
            &silu_cpu(&linear_cpu(&v_ref, np, vh, &ad_fc_w, vh * 2, &ad_fc_b)),
            np, vh * 2, &ad_pr_w, h, &ad_pr_b,
        );
        let a_ref = layer_norm_cpu(&a_pre, np * h, &ad_nw, &ad_nb, 1e-5);

        let mut lm_in = a_ref.clone();
        lm_in.extend_from_slice(&emb[h..2 * h]); // token 1
        lm_in.extend_from_slice(&emb[2 * h..3 * h]); // token 2 (for full-sequence KV parity check)
        let seq = np + 2;
        let lh1 = layer_norm_cpu(&lm_in, h, &l_ln1_w, &l_ln1_b, 1e-5);
        let mut lq = linear_cpu(&lh1, seq, h, &l_qw, h, &l_qb);
        let mut lk = linear_cpu(&lh1, seq, h, &l_kw, kv, &l_kb);
        let lv = linear_cpu(&lh1, seq, h, &l_vw, kv, &l_vb);
        apply_rope_cpu(&mut lq, seq, 4, h / 4, 1_000_000.0, 0);
        apply_rope_cpu(&mut lk, seq, 2, h / 4, 1_000_000.0, 0);
        let la = gqa_attn_cpu(&lq, &lk, &lv, seq, seq, 4, 2, h / 4, true);
        let lo = linear_cpu(&la, seq, h, &l_ow, h, &l_ob);
        let mut l_x = lm_in;
        for i in 0..l_x.len() { l_x[i] += lo[i]; }
        let lh2 = layer_norm_cpu(&l_x, h, &l_ln2_w, &l_ln2_b, 1e-5);
        let lm_mlp = linear_cpu(
            &gelu_tanh_cpu(&linear_cpu(&lh2, seq, h, &l_fc_w, li, &l_fc_b)),
            seq, li, &l_pr_w, h, &l_pr_b,
        );
        for i in 0..l_x.len() { l_x[i] += lm_mlp[i]; }
        let l_normed = layer_norm_cpu(&l_x, h, &l_norm_w, &l_norm_b, 1e-5);
        let logits_ref = linear_cpu(&l_normed, seq, h, &emb, vocab_rows, &vec![0.0; vocab_rows]);

        let weights = StarVectorWeights {
            patch_emb_weight: Array::from_f32(&pw_ohwi, &[vh, ps, ps, 3]).unwrap(),
            patch_emb_bias: Array::from_f32(&pb, &[vh]).unwrap(),
            pos_emb: Array::from_f32(&pos, &[np, vh]).unwrap(),
            vision_layers: vec![VisionLayerWeights {
                ln1_w: Array::from_f32(&v_ln1_w, &[vh]).unwrap(),
                ln1_b: Array::from_f32(&v_ln1_b, &[vh]).unwrap(),
                q_w: Array::from_f32(&v_qw, &[vh, vh]).unwrap(),
                q_b: Array::from_f32(&v_qb, &[vh]).unwrap(),
                k_w: Array::from_f32(&v_kw, &[vh, vh]).unwrap(),
                k_b: Array::from_f32(&v_kb, &[vh]).unwrap(),
                v_w: Array::from_f32(&v_vw, &[vh, vh]).unwrap(),
                v_b: Array::from_f32(&v_vb, &[vh]).unwrap(),
                out_w: Array::from_f32(&v_ow, &[vh, vh]).unwrap(),
                out_b: Array::from_f32(&v_ob, &[vh]).unwrap(),
                ln2_w: Array::from_f32(&v_ln2_w, &[vh]).unwrap(),
                ln2_b: Array::from_f32(&v_ln2_b, &[vh]).unwrap(),
                fc1_w: Array::from_f32(&v_fc1_w, &[vi, vh]).unwrap(),
                fc1_b: Array::from_f32(&v_fc1_b, &[vi]).unwrap(),
                fc2_w: Array::from_f32(&v_fc2_w, &[vh, vi]).unwrap(),
                fc2_b: Array::from_f32(&v_fc2_b, &[vh]).unwrap(),
            }],
            vision_post_ln_w: Array::from_f32(&v_post_w, &[vh]).unwrap(),
            vision_post_ln_b: Array::from_f32(&v_post_b, &[vh]).unwrap(),
            adapter_fc_w: Array::from_f32(&ad_fc_w, &[vh * 2, vh]).unwrap(),
            adapter_fc_b: Array::from_f32(&ad_fc_b, &[vh * 2]).unwrap(),
            adapter_proj_w: Array::from_f32(&ad_pr_w, &[h, vh * 2]).unwrap(),
            adapter_proj_b: Array::from_f32(&ad_pr_b, &[h]).unwrap(),
            adapter_norm_w: Array::from_f32(&ad_nw, &[np, h]).unwrap(),
            adapter_norm_b: Array::from_f32(&ad_nb, &[np, h]).unwrap(),
            embed_tokens: Array::from_f32(&emb, &[vocab_rows, h]).unwrap(),
            lm_layers: vec![LmLayerWeights {
                input_ln_w: Array::from_f32(&l_ln1_w, &[h]).unwrap(),
                input_ln_b: Array::from_f32(&l_ln1_b, &[h]).unwrap(),
                q_w: Array::from_f32(&l_qw, &[h, h]).unwrap(),
                q_b: Array::from_f32(&l_qb, &[h]).unwrap(),
                k_w: Array::from_f32(&l_kw, &[kv, h]).unwrap(),
                k_b: Array::from_f32(&l_kb, &[kv]).unwrap(),
                v_w: Array::from_f32(&l_vw, &[kv, h]).unwrap(),
                v_b: Array::from_f32(&l_vb, &[kv]).unwrap(),
                o_w: Array::from_f32(&l_ow, &[h, h]).unwrap(),
                o_b: Array::from_f32(&l_ob, &[h]).unwrap(),
                post_ln_w: Array::from_f32(&l_ln2_w, &[h]).unwrap(),
                post_ln_b: Array::from_f32(&l_ln2_b, &[h]).unwrap(),
                c_fc_w: Array::from_f32(&l_fc_w, &[li, h]).unwrap(),
                c_fc_b: Array::from_f32(&l_fc_b, &[li]).unwrap(),
                c_proj_w: Array::from_f32(&l_pr_w, &[h, li]).unwrap(),
                c_proj_b: Array::from_f32(&l_pr_b, &[h]).unwrap(),
            }],
            lm_norm_w: Array::from_f32(&l_norm_w, &[h]).unwrap(),
            lm_norm_b: Array::from_f32(&l_norm_b, &[h]).unwrap(),
        };
        let model = StarVectorModel::from_parts(cfg, tok, weights).unwrap();

        let pix_arr = Array::from_f32(&pix, &[1, 8, 8, 3]).unwrap();
        // Apple M5 Max MLX 0.33.0 executes F32 GEMM via NAX TF32-range precision:
        // measured conv=5.96e-8, ln1=3.87e-7, sdpa_fast==sdpa_man==2.61e-4,
        // vo=9.88e-5 -> ln2=6.16e-4 (6.231x, matching TF32 simulation 6.232x).
        const TOL: f32 = 1e-3;
        let v_mlx = model.encode_image(&pix_arr).unwrap();
        let v_err = max_abs_diff(&v_mlx.to_vec_f32().unwrap(), &v_ref);
        assert!(v_err < TOL, "vision max_abs_diff={v_err}");

        let a_mlx = model.project_image(&v_mlx).unwrap();
        let a_err = max_abs_diff(&a_mlx.to_vec_f32().unwrap(), &a_ref);
        assert!(a_err < TOL, "adapter max_abs_diff={a_err}");

        let t1 = model.weights().embed_tokens.embedding(&Array::from_i32(&[1], &[1, 1]).unwrap()).unwrap();
        let prefill_in = Array::concatenate(&[a_mlx, t1], 1).unwrap();
        let (prefill_logits, mut kv_cache) = model.prefill_lm(&prefill_in).unwrap();
        let prefill_err = max_abs_diff(
            &prefill_logits.to_vec_f32().unwrap(),
            &logits_ref[..(np + 1) * vocab_rows],
        );
        assert!(prefill_err < TOL, "prefill max_abs_diff={prefill_err}");

        let step_logits = model
            .decode_step_lm(&Array::from_i32(&[2], &[1, 1]).unwrap(), &mut kv_cache, np + 1)
            .unwrap();
        let step_err = max_abs_diff(
            &step_logits.to_vec_f32().unwrap(),
            &logits_ref[(np + 1) * vocab_rows..],
        );
        assert!(step_err < TOL, "kv-cached decode max_abs_diff={step_err}");
    }

    #[test]
    fn real_starvector_8b_loads_4_shards_and_runs_single_step_on_m5_max() {
        let model_dir = repo_root().join("models/starvector/starvector-8b-im2svg");
        let t0 = Instant::now();
        let model = StarVectorModel::load(&model_dir, Some(DType::BFloat16))
            .expect("load real 4-shard StarVector-8B");
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let sample = make_sample(64, 64, |x, y| {
            if (16..48).contains(&x) && (26..38).contains(&y) { 255 } else { 0 }
        });
        let pix = preprocess_sample_for_siglip(&sample, model.config().image_size).unwrap();
        let pix_arr = Array::from_f32(&pix, &[1, 384, 384, 3]).unwrap().astype(DType::BFloat16).unwrap();

        let t1 = Instant::now();
        let v_out = model.encode_image(&pix_arr).unwrap();
        assert_eq!(v_out.shape(), vec![1, 576, 1024]);
        let a_out = model.project_image(&v_out).unwrap();
        assert_eq!(a_out.shape(), vec![1, 576, 4608]);
        let prompt_ids = model.tokenizer().encode(&StarVectorGenConfig::default().prompt).unwrap();
        let prompt_arr = Array::from_i32(
            &prompt_ids.iter().map(|&i| i as i32).collect::<Vec<_>>(),
            &[1, prompt_ids.len()],
        )
        .unwrap();
        let p_emb = model.weights().embed_tokens.embedding(&prompt_arr).unwrap();
        let inputs = Array::concatenate(&[a_out, p_emb], 1).unwrap();
        let (logits, mut kv_cache) = model.prefill_lm(&inputs).unwrap();
        assert_eq!(logits.shape(), vec![1, 576 + prompt_ids.len(), 49157]);
        let last = logits
            .slice(
                &[0, (576 + prompt_ids.len() - 1) as i32, 0],
                &[1, (576 + prompt_ids.len()) as i32, 49157],
                None,
            )
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert!(last.iter().all(|v| v.is_finite()), "prefill logits contain NaN/Inf");
        let next_tok = last
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as i32)
            .unwrap();
        let step_logits = model
            .decode_step_lm(
                &Array::from_i32(&[next_tok], &[1, 1]).unwrap(),
                &mut kv_cache,
                576 + prompt_ids.len(),
            )
            .unwrap()
            .astype(DType::Float32)
            .unwrap()
            .to_vec_f32()
            .unwrap();
        assert_eq!(step_logits.len(), 49157);
        assert!(step_logits.iter().all(|v| v.is_finite()), "decode logits contain NaN/Inf");
        let fwd_ms = t1.elapsed().as_secs_f64() * 1000.0;
        let mem = memory_stats().unwrap();
        eprintln!(
            "StarVector-8B live M5 Max: load={load_ms:.1}ms, fwd={fwd_ms:.1}ms, active={}MB, peak={}MB",
            mem.active_bytes / (1024 * 1024),
            mem.peak_bytes / (1024 * 1024),
        );
        model.release().unwrap();
        clear_cache().unwrap();
    }
}

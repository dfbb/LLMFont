use std::path::Path;

use llmfont_core::RawOutline;
use llmfont_img::NormalizedSampleImage;
use llmfont_mlx::{
    eval_all, release_stage_and_clear, Array, DType, Device, SafetensorsAsset, TensorSource,
};
use serde::{Deserialize, Serialize};

use crate::error::{VecError, VecResult};
use crate::pipeline::{VectorizeMode, VectorizerBackend};
use crate::starvector_tokenizer::{
    validate_starvector_contract, StarVectorModelConfig, StarVectorTokenizer, EMBED_TOKENS_KEY,
};

const ADAPTER_NORM_EPS: f32 = 1e-5;
const SVG_END_TAG: &[u8] = b"</svg>";
const REPETITION_WINDOW: usize = 64;

fn default_repetition_penalty() -> f32 {
    1.10
}

const SPECIAL_MARKERS: [&str; 6] = [
    "[PAD]",
    "<svg-start>",
    "<image-start>",
    "<caption-start>",
    "<svg-end>",
    "<|endoftext|>",
];

/// Generation parameters for StarVector-8B `im2svg` decoding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StarVectorGenConfig {
    pub prompt: String,
    pub max_new_tokens: usize,
    pub temperature: f32,
    /// HuggingFace-style repetition penalty (`>= 1.0`) applied over the recent generated window.
    #[serde(default = "default_repetition_penalty")]
    pub repetition_penalty: f32,
}

impl Default for StarVectorGenConfig {
    fn default() -> Self {
        Self {
            prompt: "<svg".into(),
            max_new_tokens: 4096,
            temperature: 0.0,
            repetition_penalty: default_repetition_penalty(),
        }
    }
}

/// Pure-Rust SigLIP-384 image preprocessing (`preprocessor_config.json`: bicubic, mean/std = 0.5).
/// Maps white paper background to `+1.0` and dark ink to `-1.0` in NHWC `[1, size, size, 3]`.
pub fn preprocess_sample_for_siglip(
    sample: &NormalizedSampleImage,
    image_size: usize,
) -> VecResult<Vec<f32>> {
    if sample.width == 0 || sample.height == 0 || image_size == 0 {
        return Err(VecError::InvalidConfig(
            "sample and SigLIP image_size must be > 0".into(),
        ));
    }
    let w = sample.width as usize;
    let h = sample.height as usize;
    if sample.mask.pixels.len() != w * h {
        return Err(VecError::InvalidConfig(
            "sample mask buffer length mismatch".into(),
        ));
    }
    let use_gray = sample.gray.width == sample.width
        && sample.gray.height == sample.height
        && sample.gray.pixels.len() == w * h
        && sample
            .mask
            .pixels
            .iter()
            .zip(sample.gray.pixels.iter())
            .any(|(&m, &g)| m >= 128 && g >= 128);

    // Convert mask/gray ink strength (0=bg, 255=ink) to white-background intensity [0.0, 1.0].
    let mut src = vec![1.0f32; w * h];
    for i in 0..w * h {
        let ink = if use_gray {
            sample.gray.pixels[i] as f32 / 255.0
        } else if sample.mask.pixels[i] >= 128 {
            1.0
        } else {
            0.0
        };
        src[i] = 1.0 - ink;
    }

    let mut out = vec![0.0f32; image_size * image_size * 3];
    let sx = w as f32 / image_size as f32;
    let sy = h as f32 / image_size as f32;
    for dy in 0..image_size {
        let fy = (dy as f32 + 0.5) * sy - 0.5;
        let iy = fy.floor() as isize;
        let ty = fy - iy as f32;
        let wy = catmull_rom_weights(ty);
        for dx in 0..image_size {
            let fx = (dx as f32 + 0.5) * sx - 0.5;
            let ix = fx.floor() as isize;
            let tx = fx - ix as f32;
            let wx = catmull_rom_weights(tx);

            let mut acc = 0.0f32;
            for ky in -1isize..=2 {
                let syi = (iy + ky).clamp(0, h as isize - 1) as usize;
                let w_y = wy[(ky + 1) as usize];
                for kx in -1isize..=2 {
                    let sxi = (ix + kx).clamp(0, w as isize - 1) as usize;
                    acc += src[syi * w + sxi] * w_y * wx[(kx + 1) as usize];
                }
            }
            let norm = (acc.clamp(0.0, 1.0) - 0.5) / 0.5;
            let base = (dy * image_size + dx) * 3;
            out[base] = norm;
            out[base + 1] = norm;
            out[base + 2] = norm;
        }
    }
    Ok(out)
}

fn catmull_rom_weights(t: f32) -> [f32; 4] {
    let a = -0.5f32;
    let cubic = |x: f32| -> f32 {
        let ax = x.abs();
        if ax <= 1.0 {
            (a + 2.0) * ax * ax * ax - (a + 3.0) * ax * ax + 1.0
        } else if ax < 2.0 {
            a * ax * ax * ax - 5.0 * a * ax * ax + 8.0 * a * ax - 4.0 * a
        } else {
            0.0
        }
    };
    [cubic(t + 1.0), cubic(t), cubic(t - 1.0), cubic(t - 2.0)]
}

/// Extract and validate StarVector SVG output through `llmfont_core::parse_generative_svg`.
///
/// Strips only known leading/trailing StarVector control tokens (`<svg-start>`, `<svg-end>`,
/// `<|endoftext|>`, `[PAD]`, etc.); infers `viewBox` from `width`/`height` when absent, allows
/// overlapping independent `<path>` bboxes (resolved downstream via `boolean_union`), converts
/// basic shape primitives to closed contours, and still rejects missing `<svg` / `</svg>`
/// truncation, DTDs, external references, unclosed paths, and unsupported elements.
pub fn parse_starvector_svg(raw_output: &str, codepoint: char) -> VecResult<RawOutline> {
    let mut s = raw_output.trim();
    loop {
        let before = s;
        for marker in SPECIAL_MARKERS {
            if let Some(rest) = s.strip_prefix(marker) {
                s = rest.trim_start();
            }
            if let Some(rest) = s.strip_suffix(marker) {
                s = rest.trim_end();
            }
        }
        if s == before {
            break;
        }
    }

    if !s.starts_with("<svg") {
        return Err(VecError::VectorizationFailed {
            source_id: String::new(),
            rank: 0,
            reason: "StarVector output does not start with <svg".into(),
        });
    }
    let Some(end_idx) = s.find("</svg>") else {
        return Err(VecError::VectorizationFailed {
            source_id: String::new(),
            rank: 0,
            reason: "StarVector output is truncated or missing closing </svg>".into(),
        });
    };
    let s = &s[..end_idx + "</svg>".len()];

    llmfont_core::parse_generative_svg(s, Some(codepoint)).map_err(|e| {
        VecError::VectorizationFailed {
            source_id: String::new(),
            rank: 0,
            reason: format!("generative SVG parser rejected StarVector output: {e}"),
        }
    })
}

/// In-memory weight container used by `StarVectorModel::from_parts` (and parity tests).
pub struct StarVectorWeights {
    pub patch_emb_weight: Array,
    pub patch_emb_bias: Array,
    pub pos_emb: Array,
    pub vision_layers: Vec<VisionLayerWeights>,
    pub vision_post_ln_w: Array,
    pub vision_post_ln_b: Array,
    pub adapter_fc_w: Array,
    pub adapter_fc_b: Array,
    pub adapter_proj_w: Array,
    pub adapter_proj_b: Array,
    pub adapter_norm_w: Array,
    pub adapter_norm_b: Array,
    pub embed_tokens: Array,
    pub lm_layers: Vec<LmLayerWeights>,
    pub lm_norm_w: Array,
    pub lm_norm_b: Array,
}

impl StarVectorWeights {
    fn into_arrays(self) -> Vec<Array> {
        let mut out = vec![
            self.patch_emb_weight,
            self.patch_emb_bias,
            self.pos_emb,
            self.vision_post_ln_w,
            self.vision_post_ln_b,
            self.adapter_fc_w,
            self.adapter_fc_b,
            self.adapter_proj_w,
            self.adapter_proj_b,
            self.adapter_norm_w,
            self.adapter_norm_b,
            self.embed_tokens,
            self.lm_norm_w,
            self.lm_norm_b,
        ];
        for l in self.vision_layers {
            out.extend([
                l.ln1_w, l.ln1_b, l.q_w, l.q_b, l.k_w, l.k_b, l.v_w, l.v_b, l.out_w, l.out_b,
                l.ln2_w, l.ln2_b, l.fc1_w, l.fc1_b, l.fc2_w, l.fc2_b,
            ]);
        }
        for l in self.lm_layers {
            out.extend([
                l.input_ln_w, l.input_ln_b, l.q_w, l.q_b, l.k_w, l.k_b, l.v_w, l.v_b, l.o_w, l.o_b,
                l.post_ln_w, l.post_ln_b, l.c_fc_w, l.c_fc_b, l.c_proj_w, l.c_proj_b,
            ]);
        }
        out
    }
}

pub struct VisionLayerWeights {
    pub ln1_w: Array,
    pub ln1_b: Array,
    pub q_w: Array,
    pub q_b: Array,
    pub k_w: Array,
    pub k_b: Array,
    pub v_w: Array,
    pub v_b: Array,
    pub out_w: Array,
    pub out_b: Array,
    pub ln2_w: Array,
    pub ln2_b: Array,
    pub fc1_w: Array,
    pub fc1_b: Array,
    pub fc2_w: Array,
    pub fc2_b: Array,
}

pub struct LmLayerWeights {
    pub input_ln_w: Array,
    pub input_ln_b: Array,
    pub q_w: Array,
    pub q_b: Array,
    pub k_w: Array,
    pub k_b: Array,
    pub v_w: Array,
    pub v_b: Array,
    pub o_w: Array,
    pub o_b: Array,
    pub post_ln_w: Array,
    pub post_ln_b: Array,
    pub c_fc_w: Array,
    pub c_fc_b: Array,
    pub c_proj_w: Array,
    pub c_proj_b: Array,
}

fn default_load_device() -> VecResult<Device> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        Ok(Device::default_device()?)
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        Ok(Device)
    }
}

fn load_tensor(
    source: &mut dyn TensorSource,
    key: &str,
    device: &Device,
    dtype_override: Option<DType>,
) -> VecResult<Array> {
    let arr = source.load_tensor(key, device)?;
    match dtype_override {
        Some(dt) if arr.dtype() != dt => Ok(arr.astype(dt)?),
        _ => Ok(arr),
    }
}

/// Standalone Rust+MLX `StarVector-8B` (`SigLIP-384` + Adapter + `StarCoder2-7B`) model.
pub struct StarVectorModel {
    config: StarVectorModelConfig,
    tokenizer: StarVectorTokenizer,
    weights: StarVectorWeights,
}

impl StarVectorModel {
    /// Load and cross-check all 4 BF16 safetensors shards, config, and tokenizer.
    pub fn load(model_dir: impl AsRef<Path>, dtype_override: Option<DType>) -> VecResult<Self> {
        let dir = model_dir.as_ref();
        let config = StarVectorModelConfig::from_model_dir(dir)?;
        let tokenizer = StarVectorTokenizer::from_model_dir(dir)?;
        let mut asset = SafetensorsAsset::open(dir)?;
        Self::load_from_source(config, tokenizer, &mut asset, dtype_override)
    }

    /// Load and cross-check StarVector weights from any [`TensorSource`] (sharded safetensors
    /// on disk or an in-memory test fixture).
    pub fn load_from_source(
        config: StarVectorModelConfig,
        tokenizer: StarVectorTokenizer,
        source: &mut dyn TensorSource,
        dtype_override: Option<DType>,
    ) -> VecResult<Self> {
        validate_starvector_contract(&config, &tokenizer, source)?;
        let device = default_load_device()?;

        let patch_oihw = load_tensor(
            source,
            "model.image_encoder.visual_encoder.embeddings.patch_embedding.weight",
            &device,
            dtype_override,
        )?;
        // MLX conv2d expects OHWI layout while PyTorch stores OIHW.
        let patch_emb_weight = patch_oihw.transpose_axes(&[0, 2, 3, 1])?.contiguous()?;
        let patch_emb_bias = load_tensor(
            source,
            "model.image_encoder.visual_encoder.embeddings.patch_embedding.bias",
            &device,
            dtype_override,
        )?;
        let pos_emb = load_tensor(
            source,
            "model.image_encoder.visual_encoder.embeddings.position_embedding.weight",
            &device,
            dtype_override,
        )?;

        let mut vision_layers = Vec::with_capacity(config.vision_num_layers);
        for l in 0..config.vision_num_layers {
            let p = format!("model.image_encoder.visual_encoder.encoder.layers.{l}");
            vision_layers.push(VisionLayerWeights {
                ln1_w: load_tensor(source, &format!("{p}.layer_norm1.weight"), &device, dtype_override)?,
                ln1_b: load_tensor(source, &format!("{p}.layer_norm1.bias"), &device, dtype_override)?,
                q_w: load_tensor(source, &format!("{p}.self_attn.q_proj.weight"), &device, dtype_override)?,
                q_b: load_tensor(source, &format!("{p}.self_attn.q_proj.bias"), &device, dtype_override)?,
                k_w: load_tensor(source, &format!("{p}.self_attn.k_proj.weight"), &device, dtype_override)?,
                k_b: load_tensor(source, &format!("{p}.self_attn.k_proj.bias"), &device, dtype_override)?,
                v_w: load_tensor(source, &format!("{p}.self_attn.v_proj.weight"), &device, dtype_override)?,
                v_b: load_tensor(source, &format!("{p}.self_attn.v_proj.bias"), &device, dtype_override)?,
                out_w: load_tensor(source, &format!("{p}.self_attn.out_proj.weight"), &device, dtype_override)?,
                out_b: load_tensor(source, &format!("{p}.self_attn.out_proj.bias"), &device, dtype_override)?,
                ln2_w: load_tensor(source, &format!("{p}.layer_norm2.weight"), &device, dtype_override)?,
                ln2_b: load_tensor(source, &format!("{p}.layer_norm2.bias"), &device, dtype_override)?,
                fc1_w: load_tensor(source, &format!("{p}.mlp.fc1.weight"), &device, dtype_override)?,
                fc1_b: load_tensor(source, &format!("{p}.mlp.fc1.bias"), &device, dtype_override)?,
                fc2_w: load_tensor(source, &format!("{p}.mlp.fc2.weight"), &device, dtype_override)?,
                fc2_b: load_tensor(source, &format!("{p}.mlp.fc2.bias"), &device, dtype_override)?,
            });
        }
        let vision_post_ln_w = load_tensor(
            source,
            "model.image_encoder.visual_encoder.post_layernorm.weight",
            &device,
            dtype_override,
        )?;
        let vision_post_ln_b = load_tensor(
            source,
            "model.image_encoder.visual_encoder.post_layernorm.bias",
            &device,
            dtype_override,
        )?;

        let adapter_fc_w = load_tensor(source, "model.image_projection.c_fc.weight", &device, dtype_override)?;
        let adapter_fc_b = load_tensor(source, "model.image_projection.c_fc.bias", &device, dtype_override)?;
        let adapter_proj_w = load_tensor(source, "model.image_projection.c_proj.weight", &device, dtype_override)?;
        let adapter_proj_b = load_tensor(source, "model.image_projection.c_proj.bias", &device, dtype_override)?;
        let adapter_norm_w = load_tensor(source, "model.image_projection.norm.weight", &device, dtype_override)?;
        let adapter_norm_b = load_tensor(source, "model.image_projection.norm.bias", &device, dtype_override)?;

        let embed_tokens = load_tensor(source, EMBED_TOKENS_KEY, &device, dtype_override)?;
        let mut lm_layers = Vec::with_capacity(config.num_hidden_layers);
        for l in 0..config.num_hidden_layers {
            let p = format!("model.svg_transformer.transformer.model.layers.{l}");
            lm_layers.push(LmLayerWeights {
                input_ln_w: load_tensor(source, &format!("{p}.input_layernorm.weight"), &device, dtype_override)?,
                input_ln_b: load_tensor(source, &format!("{p}.input_layernorm.bias"), &device, dtype_override)?,
                q_w: load_tensor(source, &format!("{p}.self_attn.q_proj.weight"), &device, dtype_override)?,
                q_b: load_tensor(source, &format!("{p}.self_attn.q_proj.bias"), &device, dtype_override)?,
                k_w: load_tensor(source, &format!("{p}.self_attn.k_proj.weight"), &device, dtype_override)?,
                k_b: load_tensor(source, &format!("{p}.self_attn.k_proj.bias"), &device, dtype_override)?,
                v_w: load_tensor(source, &format!("{p}.self_attn.v_proj.weight"), &device, dtype_override)?,
                v_b: load_tensor(source, &format!("{p}.self_attn.v_proj.bias"), &device, dtype_override)?,
                o_w: load_tensor(source, &format!("{p}.self_attn.o_proj.weight"), &device, dtype_override)?,
                o_b: load_tensor(source, &format!("{p}.self_attn.o_proj.bias"), &device, dtype_override)?,
                post_ln_w: load_tensor(
                    source,
                    &format!("{p}.post_attention_layernorm.weight"),
                    &device,
                    dtype_override,
                )?,
                post_ln_b: load_tensor(
                    source,
                    &format!("{p}.post_attention_layernorm.bias"),
                    &device,
                    dtype_override,
                )?,
                c_fc_w: load_tensor(source, &format!("{p}.mlp.c_fc.weight"), &device, dtype_override)?,
                c_fc_b: load_tensor(source, &format!("{p}.mlp.c_fc.bias"), &device, dtype_override)?,
                c_proj_w: load_tensor(source, &format!("{p}.mlp.c_proj.weight"), &device, dtype_override)?,
                c_proj_b: load_tensor(source, &format!("{p}.mlp.c_proj.bias"), &device, dtype_override)?,
            });
        }
        let lm_norm_w = load_tensor(
            source,
            "model.svg_transformer.transformer.model.norm.weight",
            &device,
            dtype_override,
        )?;
        let lm_norm_b = load_tensor(
            source,
            "model.svg_transformer.transformer.model.norm.bias",
            &device,
            dtype_override,
        )?;

        let weights = StarVectorWeights {
            patch_emb_weight,
            patch_emb_bias,
            pos_emb,
            vision_layers,
            vision_post_ln_w,
            vision_post_ln_b,
            adapter_fc_w,
            adapter_fc_b,
            adapter_proj_w,
            adapter_proj_b,
            adapter_norm_w,
            adapter_norm_b,
            embed_tokens,
            lm_layers,
            lm_norm_w,
            lm_norm_b,
        };
        Ok(Self {
            config,
            tokenizer,
            weights,
        })
    }

    pub fn from_parts(
        config: StarVectorModelConfig,
        tokenizer: StarVectorTokenizer,
        weights: StarVectorWeights,
    ) -> VecResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            tokenizer,
            weights,
        })
    }

    pub fn config(&self) -> &StarVectorModelConfig {
        &self.config
    }

    pub fn tokenizer(&self) -> &StarVectorTokenizer {
        &self.tokenizer
    }

    pub fn weights(&self) -> &StarVectorWeights {
        &self.weights
    }

    /// SigLIP-384 vision encoder returning `last_hidden_state` `[B, num_patches, vision_hidden]`.
    pub fn encode_image(&self, pixel_values_nhwc: &Array) -> VecResult<Array> {
        let shape = pixel_values_nhwc.shape();
        if shape.len() != 4 || shape[3] != 3 {
            return Err(VecError::ModelLoad(format!(
                "expected NHWC RGB input [B, H, W, 3], got {shape:?}"
            )));
        }
        let b = shape[0];
        let ps = self.config.vision_patch_size as i32;
        let vh = self.config.vision_hidden_size;
        let np = self.config.num_patches();
        let nh = self.config.vision_num_heads;
        let hd = vh / nh;
        let scale = (hd as f32).powf(-0.5);
        let eps = self.config.vision_layer_norm_eps;

        let mut x = pixel_values_nhwc
            .conv2d(&self.weights.patch_emb_weight, (ps, ps), (0, 0), (1, 1), 1)?
            .add(&self.weights.patch_emb_bias.reshape(&[1, 1, 1, vh])?)?
            .reshape(&[b, np, vh])?
            .add(&self.weights.pos_emb.reshape(&[1, np, vh])?)?;

        for l in &self.weights.vision_layers {
            let h = x.layer_norm(Some(&l.ln1_w), Some(&l.ln1_b), eps)?;
            let q = h
                .linear(&l.q_w, Some(&l.q_b))?
                .reshape(&[b, np, nh, hd])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let k = h
                .linear(&l.k_w, Some(&l.k_b))?
                .reshape(&[b, np, nh, hd])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let v = h
                .linear(&l.v_w, Some(&l.v_b))?
                .reshape(&[b, np, nh, hd])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let attn = Array::scaled_dot_product_attention(&q, &k, &v, scale, -1, "", None, None, false)?
                .transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[b, np, vh])?
                .linear(&l.out_w, Some(&l.out_b))?;
            x = x.add(&attn)?;

            let h2 = x.layer_norm(Some(&l.ln2_w), Some(&l.ln2_b), eps)?;
            let mlp = h2
                .linear(&l.fc1_w, Some(&l.fc1_b))?
                .gelu_tanh()?
                .linear(&l.fc2_w, Some(&l.fc2_b))?;
            x = x.add(&mlp)?;
        }

        let out = x.layer_norm(
            Some(&self.weights.vision_post_ln_w),
            Some(&self.weights.vision_post_ln_b),
            eps,
        )?;
        Ok(out)
    }

    /// Adapter projector (`c_fc -> Swish/SiLU -> c_proj -> LayerNorm([num_patches, hidden_size])`).
    pub fn project_image(&self, vision_hidden: &Array) -> VecResult<Array> {
        let x = vision_hidden
            .linear(&self.weights.adapter_fc_w, Some(&self.weights.adapter_fc_b))?
            .silu()?
            .linear(&self.weights.adapter_proj_w, Some(&self.weights.adapter_proj_b))?;
        let in_dtype = x.dtype();
        let np = self.config.num_patches();
        let h = self.config.hidden_size;

        // PyTorch Adapter uses nn.LayerNorm([query_length, output_size]), normalizing axes [1, 2].
        let xf = x.astype(DType::Float32)?;
        let mean = xf.mean_axes(&[1, 2], true)?;
        let diff = xf.sub(&mean)?;
        let var = diff.square()?.mean_axes(&[1, 2], true)?;
        let eps = Array::scalar_f32(ADAPTER_NORM_EPS)?;
        let inv_std = var.add(&eps)?.rsqrt()?;
        let nw = self
            .weights
            .adapter_norm_w
            .astype(DType::Float32)?
            .reshape(&[1, np, h])?;
        let nb = self
            .weights
            .adapter_norm_b
            .astype(DType::Float32)?
            .reshape(&[1, np, h])?;
        let out = diff.mul(&inv_std)?.mul(&nw)?.add(&nb)?.astype(in_dtype)?;
        Ok(out)
    }

    fn forward_lm_hidden(
        &self,
        embeds: &Array,
        mut kv_cache: KvCacheRef<'_>,
        offset: usize,
    ) -> VecResult<Array> {
        let shape = embeds.shape();
        let b = shape[0];
        let s = shape[1];
        let h_dim = self.config.hidden_size;
        let n_q = self.config.num_attention_heads;
        let n_kv = self.config.num_kv_heads;
        let hd = h_dim / n_q;
        let scale = (hd as f32).powf(-0.5);
        let eps = self.config.lm_layer_norm_eps;
        let mask_mode = if s > 1 { "causal" } else { "" };

        if let KvCacheRef::Update(ref slice) = kv_cache {
            if slice.len() != self.weights.lm_layers.len() {
                return Err(VecError::ModelLoad(format!(
                    "KV cache length {} does not match LM layer count {}",
                    slice.len(),
                    self.weights.lm_layers.len()
                )));
            }
        }

        let mut x = embeds.clone();
        for (i, l) in self.weights.lm_layers.iter().enumerate() {
            let h = x.layer_norm(Some(&l.input_ln_w), Some(&l.input_ln_b), eps)?;
            let q = h
                .linear(&l.q_w, Some(&l.q_b))?
                .reshape(&[b, s, n_q, hd])?
                .transpose_axes(&[0, 2, 1, 3])?
                .rope(hd as i32, false, Some(self.config.rope_theta), 1.0, offset as i32)?;
            let k = h
                .linear(&l.k_w, Some(&l.k_b))?
                .reshape(&[b, s, n_kv, hd])?
                .transpose_axes(&[0, 2, 1, 3])?
                .rope(hd as i32, false, Some(self.config.rope_theta), 1.0, offset as i32)?;
            let v = h
                .linear(&l.v_w, Some(&l.v_b))?
                .reshape(&[b, s, n_kv, hd])?
                .transpose_axes(&[0, 2, 1, 3])?;

            let (k_full, v_full) = match &mut kv_cache {
                KvCacheRef::Init(vec) => {
                    vec.push((k.clone(), v.clone()));
                    (k, v)
                }
                KvCacheRef::Update(slice) => {
                    let kf = Array::concatenate(&[slice[i].0.clone(), k], 2)?;
                    let vf = Array::concatenate(&[slice[i].1.clone(), v], 2)?;
                    slice[i] = (kf.clone(), vf.clone());
                    (kf, vf)
                }
            };

            let total_len = k_full.shape()[2];
            let win = if self.config.sliding_window > 0 && total_len > self.config.sliding_window {
                self.config.sliding_window as i32
            } else {
                -1
            };
            let attn = Array::scaled_dot_product_attention(
                &q,
                &k_full,
                &v_full,
                scale,
                win,
                mask_mode,
                None,
                None,
                false,
            )?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, s, h_dim])?
            .linear(&l.o_w, Some(&l.o_b))?;
            x = x.add(&attn)?;

            let h2 = x.layer_norm(Some(&l.post_ln_w), Some(&l.post_ln_b), eps)?;
            let mlp = h2
                .linear(&l.c_fc_w, Some(&l.c_fc_b))?
                .gelu_tanh()?
                .linear(&l.c_proj_w, Some(&l.c_proj_b))?;
            x = x.add(&mlp)?;
        }

        Ok(x.layer_norm(Some(&self.weights.lm_norm_w), Some(&self.weights.lm_norm_b), eps)?)
    }

    /// Run StarCoder2 prefill over `inputs_embeds` `[B, S, H]`, returning full `[B, S, V]` logits
    /// and populated per-layer KV cache.
    pub fn prefill_lm(&self, inputs_embeds: &Array) -> VecResult<(Array, Vec<(Array, Array)>)> {
        let mut kv_cache = Vec::with_capacity(self.config.num_hidden_layers);
        let hidden = self.forward_lm_hidden(inputs_embeds, KvCacheRef::Init(&mut kv_cache), 0)?;
        let logits = hidden.linear(&self.weights.embed_tokens, None)?;
        Ok((logits, kv_cache))
    }

    /// Run one cached StarCoder2 decode step for `token_ids` `[B, S_new]` at position `offset`,
    /// updating `kv_cache` in place with zero Vec cloning.
    pub fn decode_step_lm(
        &self,
        token_ids: &Array,
        kv_cache: &mut [(Array, Array)],
        offset: usize,
    ) -> VecResult<Array> {
        let embeds = self.weights.embed_tokens.embedding(token_ids)?;
        let hidden = self.forward_lm_hidden(&embeds, KvCacheRef::Update(kv_cache), offset)?;
        Ok(hidden.linear(&self.weights.embed_tokens, None)?)
    }

    /// End-to-end greedy autoregressive `im2svg` generation returning raw decoded markup.
    pub fn generate_svg(
        &self,
        sample: &NormalizedSampleImage,
        gen_cfg: &StarVectorGenConfig,
    ) -> VecResult<String> {
        if gen_cfg.max_new_tokens == 0 {
            return Err(VecError::InvalidConfig(
                "max_new_tokens must be > 0".into(),
            ));
        }
        if !gen_cfg.repetition_penalty.is_finite() || gen_cfg.repetition_penalty < 1.0 {
            return Err(VecError::InvalidConfig(format!(
                "repetition_penalty must be finite and >= 1.0, got {}",
                gen_cfg.repetition_penalty
            )));
        }
        let pix = preprocess_sample_for_siglip(sample, self.config.image_size)?;
        let model_dtype = self.weights.embed_tokens.dtype();
        let sz = self.config.image_size;
        let pix_arr = Array::from_f32(&pix, &[1, sz, sz, 3])?.astype(model_dtype)?;

        let vision_hidden = self.encode_image(&pix_arr)?;
        let cond_embeds = self.project_image(&vision_hidden)?;
        let prompt_ids = self.tokenizer.encode(&gen_cfg.prompt)?;
        if prompt_ids.is_empty() {
            return Err(VecError::InvalidConfig(
                "StarVector prompt must encode to at least one token".into(),
            ));
        }
        let prompt_i32: Vec<i32> = prompt_ids.iter().map(|&id| id as i32).collect();
        let prompt_arr = Array::from_i32(&prompt_i32, &[1, prompt_i32.len()])?;
        let prompt_embeds = self.weights.embed_tokens.embedding(&prompt_arr)?;
        let inputs = Array::concatenate(&[cond_embeds, prompt_embeds], 1)?;

        let mut kv_cache = Vec::with_capacity(self.config.num_hidden_layers);
        let prefill_hidden = self.forward_lm_hidden(&inputs, KvCacheRef::Init(&mut kv_cache), 0)?;
        let seq_len = inputs.shape()[1];
        let h_dim = self.config.hidden_size;
        let last_hidden = prefill_hidden.slice(
            &[0, (seq_len - 1) as i32, 0],
            &[1, seq_len as i32, h_dim as i32],
            None,
        )?;
        let mut last_logits = last_hidden.linear(&self.weights.embed_tokens, None)?;
        eval_kv_and_logits(&last_logits, &kv_cache)?;

        let vocab_rows = self.tokenizer.vocab_size();
        let sp = self.tokenizer.special_tokens();
        let eos_id = self.tokenizer.vocab().get("<|endoftext|>").copied();
        let mut exempt_ids = vec![sp.svg_end, sp.pad];
        if let Some(eos) = eos_id {
            exempt_ids.push(eos);
        }
        let mut decoded_bytes = Vec::new();
        for &id in &prompt_ids {
            self.tokenizer
                .push_decoded_token_bytes(id, true, &mut decoded_bytes)?;
        }
        let mut generated_only: Vec<u32> = Vec::new();

        for offset in (seq_len..).take(gen_cfg.max_new_tokens) {
            let recent_start = generated_only.len().saturating_sub(REPETITION_WINDOW);
            let next_id = sample_next_token(
                &last_logits,
                vocab_rows,
                &generated_only[recent_start..],
                gen_cfg.repetition_penalty,
                &exempt_ids,
            )?;
            if next_id == sp.svg_end || Some(next_id) == eos_id || next_id == sp.pad {
                break;
            }
            generated_only.push(next_id);
            let prev_len = decoded_bytes.len();
            self.tokenizer
                .push_decoded_token_bytes(next_id, true, &mut decoded_bytes)?;
            if decoded_bytes.len() > prev_len {
                let scan_start = prev_len.saturating_sub(SVG_END_TAG.len() - 1);
                if let Some(rel) = find_subslice(&decoded_bytes[scan_start..], SVG_END_TAG) {
                    decoded_bytes.truncate(scan_start + rel + SVG_END_TAG.len());
                    return Ok(String::from_utf8_lossy(&decoded_bytes).into_owned());
                }
            }
            if has_degenerate_ngram_loop(&generated_only) {
                return Err(VecError::VectorizationFailed {
                    source_id: String::new(),
                    rank: 0,
                    reason: format!(
                        "StarVector entered a degenerate repetition loop after {} tokens",
                        generated_only.len()
                    ),
                });
            }
            let step_tok = Array::from_i32(&[next_id as i32], &[1, 1])?;
            last_logits = self.decode_step_lm(&step_tok, &mut kv_cache, offset)?;
            eval_kv_and_logits(&last_logits, &kv_cache)?;
        }

        Ok(String::from_utf8_lossy(&decoded_bytes).into_owned())
    }

    /// Explicitly drop model weights and flush the Metal buffer cache between stages.
    pub fn release(self) -> VecResult<()> {
        release_stage_and_clear(self.weights.into_arrays())?;
        Ok(())
    }
}

enum KvCacheRef<'a> {
    Init(&'a mut Vec<(Array, Array)>),
    Update(&'a mut [(Array, Array)]),
}

/// Apply HuggingFace-style set-based repetition penalty to logits over `recent_tokens`,
/// skipping any token IDs in `exempt_ids` (e.g. `<svg-end>`, EOS, `[PAD]`).
pub fn apply_repetition_penalty(
    logits: &mut [f32],
    recent_tokens: &[u32],
    penalty: f32,
    exempt_ids: &[u32],
) {
    if penalty <= 1.0 || recent_tokens.is_empty() {
        return;
    }
    for (i, &tok) in recent_tokens.iter().enumerate() {
        if recent_tokens[..i].contains(&tok) || exempt_ids.contains(&tok) {
            continue;
        }
        let idx = tok as usize;
        if let Some(score) = logits.get_mut(idx) {
            if *score > 0.0 {
                *score /= penalty;
            } else {
                *score *= penalty;
            }
        }
    }
}

/// Detect degenerate consecutive repetition loops in newly generated token IDs:
/// - 1-gram repeated >= 24 consecutive times
/// - 2..=3-gram repeated >= 12 consecutive times
/// - 4..=64-gram repeated >= 4 consecutive times
pub fn has_degenerate_ngram_loop(generated: &[u32]) -> bool {
    let len = generated.len();
    for n in 1..=64usize {
        let min_repeats = if n == 1 {
            24
        } else if n <= 3 {
            12
        } else {
            4
        };
        let Some(total) = n.checked_mul(min_repeats) else {
            continue;
        };
        if total > len {
            continue;
        }
        let tail = &generated[len - total..];
        let pat = &tail[total - n..];
        if tail.chunks_exact(n).all(|chunk| chunk == pat) {
            return true;
        }
    }
    false
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn eval_kv_and_logits(logits: &Array, kv_cache: &[(Array, Array)]) -> VecResult<()> {
    let mut all = Vec::with_capacity(1 + kv_cache.len() * 2);
    all.push(logits.clone());
    for (k, v) in kv_cache {
        all.push(k.clone());
        all.push(v.clone());
    }
    eval_all(&all)?;
    Ok(())
}

fn sample_next_token(
    logits_1x1xv: &Array,
    vocab_rows: usize,
    recent_tokens: &[u32],
    repetition_penalty: f32,
    exempt_ids: &[u32],
) -> VecResult<u32> {
    if repetition_penalty <= 1.0 || recent_tokens.is_empty() {
        let id = logits_1x1xv
            .reshape(&[vocab_rows])?
            .argmax(false)?
            .item_i32()?;
        return u32::try_from(id)
            .map_err(|_| VecError::ModelLoad(format!("negative argmax token id {id}")));
    }
    let mut logits = logits_1x1xv
        .reshape(&[vocab_rows])?
        .astype(DType::Float32)?
        .to_vec_f32()?;
    apply_repetition_penalty(&mut logits, recent_tokens, repetition_penalty, exempt_ids);
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (idx, &val) in logits.iter().enumerate() {
        if val > best_val {
            best_val = val;
            best_idx = idx;
        }
    }
    Ok(best_idx as u32)
}

/// Path A `StarVector-8B` vectorizer backend implementing `VectorizerBackend`.
pub struct StarVectorVectorizer {
    model: StarVectorModel,
    gen_config: StarVectorGenConfig,
}

impl StarVectorVectorizer {
    pub fn new(model: StarVectorModel, gen_config: StarVectorGenConfig) -> Self {
        Self { model, gen_config }
    }

    pub fn model(&self) -> &StarVectorModel {
        &self.model
    }

    pub fn release(self) -> VecResult<()> {
        self.model.release()
    }
}

impl VectorizerBackend for StarVectorVectorizer {
    fn mode(&self) -> VectorizeMode {
        VectorizeMode::StarVector
    }

    fn vectorize_raw(
        &self,
        sample: &NormalizedSampleImage,
        codepoint: char,
    ) -> VecResult<RawOutline> {
        let svg = self.model.generate_svg(sample, &self.gen_config)?;
        parse_starvector_svg(&svg, codepoint)
    }
}

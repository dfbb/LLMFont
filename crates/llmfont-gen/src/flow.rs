//! Pure-Rust MLX `FlowVecFont-REF/XL` 28-layer DiT Transformer and
//! `FlowMatchEulerDiscreteScheduler` matching `flowvecfont/flow/ref/{model,lit_module}.py`.

use std::collections::BTreeMap;

use llmfont_mlx::{eval_all, Array, DType, TensorSource};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::error::{GenError, GenResult};
use crate::weights::{load_array_from_source, validate_specs, TensorSpec};

/// Configuration for `FlowVecFont-REF/XL` DiT Transformer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FlowConfig {
    pub latent_dim: usize,
    pub num_latent_tokens: usize,
    pub num_references: usize,
    pub d_model: usize,
    pub nhead: usize,
    pub dim_feedforward: usize,
    pub num_layers: usize,
    pub norm_eps: f32,
    pub num_train_timesteps: usize,
    pub shift: f32,
}

impl Default for FlowConfig {
    fn default() -> Self {
        Self::default_ref_xl()
    }
}

impl FlowConfig {
    /// Default `FlowVecFont-REF/XL` configuration (28 layers, width 1152, 16 heads, FFN 4608).
    pub fn default_ref_xl() -> Self {
        Self {
            latent_dim: 16,
            num_latent_tokens: 32,
            num_references: 4,
            d_model: 1152,
            nhead: 16,
            dim_feedforward: 4608,
            num_layers: 28,
            norm_eps: 1e-6,
            num_train_timesteps: 1000,
            shift: 1.0,
        }
    }

    pub fn validate(&self) -> GenResult<()> {
        if self.d_model == 0 || self.nhead == 0 || !self.d_model.is_multiple_of(self.nhead) {
            return Err(GenError::InvalidConfig(format!(
                "flow d_model ({}) must be non-zero and divisible by nhead ({})",
                self.d_model, self.nhead
            )));
        }
        if self.num_layers == 0
            || self.num_references == 0
            || self.num_latent_tokens == 0
            || self.latent_dim == 0
            || self.num_train_timesteps == 0
        {
            return Err(GenError::InvalidConfig(
                "flow dimensions and num_train_timesteps must be > 0".into(),
            ));
        }
        if !self.shift.is_finite() || self.shift <= 0.0 {
            return Err(GenError::InvalidConfig(format!(
                "flow shift must be finite and > 0, got {}",
                self.shift
            )));
        }
        Ok(())
    }

    /// Parse `FlowConfig` from PyTorch Lightning `hyper_parameters`.
    pub fn from_hyper_parameters(hp: &BTreeMap<String, Value>) -> GenResult<Self> {
        let get_usize = |map: &BTreeMap<String, Value>, k: &str| -> GenResult<usize> {
            map.get(k)
                .and_then(Value::as_u64)
                .map(|n| n as usize)
                .ok_or_else(|| {
                    GenError::WeightMismatch(format!("hyper_parameters missing integer field {k:?}"))
                })
        };
        let vae_obj = hp
            .get("vae_checkpoint")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                GenError::WeightMismatch("hyper_parameters missing vae_checkpoint object".into())
            })?;
        let get_vae = |k: &str| -> GenResult<usize> {
            vae_obj
                .get(k)
                .and_then(Value::as_u64)
                .map(|n| n as usize)
                .ok_or_else(|| {
                    GenError::WeightMismatch(format!("vae_checkpoint missing integer field {k:?}"))
                })
        };
        let cfg = Self {
            latent_dim: get_vae("latent_dim")?,
            num_latent_tokens: get_vae("num_latent_tokens")?,
            num_references: get_usize(hp, "num_references")?,
            d_model: get_usize(hp, "d_model")?,
            nhead: get_usize(hp, "nhead")?,
            dim_feedforward: get_usize(hp, "dim_feedforward")?,
            num_layers: get_usize(hp, "num_layers")?,
            norm_eps: 1e-6,
            num_train_timesteps: get_usize(hp, "num_train_timesteps")?,
            shift: 1.0,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.nhead
    }
}

/// Inference sampling knobs (also supports Ticket 14 controlled resampling).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SamplingConfig {
    pub num_inference_steps: usize,
    pub guidance_scale: f32,
    pub seed: u64,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            num_inference_steps: 32,
            guidance_scale: 3.0,
            seed: 42,
        }
    }
}

/// `diffusers` `FlowMatchEulerDiscreteScheduler` equivalent (`num_train_timesteps=1000`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlowMatchEulerDiscreteScheduler {
    num_train_timesteps: usize,
    shift: f32,
    sigma_max: f32,
    sigma_min: f32,
    timesteps: Vec<f32>,
    sigmas: Vec<f32>,
}

impl FlowMatchEulerDiscreteScheduler {
    pub fn new(num_train_timesteps: usize, shift: f32) -> GenResult<Self> {
        if num_train_timesteps == 0 {
            return Err(GenError::InvalidConfig(
                "num_train_timesteps must be > 0".into(),
            ));
        }
        if !shift.is_finite() || shift <= 0.0 {
            return Err(GenError::InvalidConfig(format!(
                "scheduler shift must be finite and > 0, got {shift}"
            )));
        }
        let n = num_train_timesteps as f32;
        let sigma_max = 1.0f32;
        let sigma_min = 1.0f32 / n;
        Ok(Self {
            num_train_timesteps,
            shift,
            sigma_max,
            sigma_min,
            timesteps: Vec::new(),
            sigmas: Vec::new(),
        })
    }

    pub fn set_timesteps(&mut self, num_inference_steps: usize) -> GenResult<()> {
        if num_inference_steps == 0 {
            return Err(GenError::InvalidConfig(
                "num_inference_steps must be > 0".into(),
            ));
        }
        let t_start = self.sigma_max * self.num_train_timesteps as f32;
        let t_end = self.sigma_min * self.num_train_timesteps as f32;
        let mut sigmas = Vec::with_capacity(num_inference_steps + 1);
        let mut timesteps = Vec::with_capacity(num_inference_steps);
        for i in 0..num_inference_steps {
            let frac = if num_inference_steps == 1 {
                0.0
            } else {
                i as f32 / (num_inference_steps - 1) as f32
            };
            let t_lin = t_start + frac * (t_end - t_start);
            let s_lin = t_lin / self.num_train_timesteps as f32;
            let s = if (self.shift - 1.0).abs() <= f32::EPSILON {
                s_lin
            } else {
                self.shift * s_lin / (1.0 + (self.shift - 1.0) * s_lin)
            };
            sigmas.push(s);
            timesteps.push(s * self.num_train_timesteps as f32);
        }
        sigmas.push(0.0);
        self.sigmas = sigmas;
        self.timesteps = timesteps;
        Ok(())
    }

    pub fn timesteps(&self) -> &[f32] {
        &self.timesteps
    }

    pub fn sigmas(&self) -> &[f32] {
        &self.sigmas
    }

    pub fn step_dt(&self, step_index: usize) -> GenResult<f32> {
        if step_index >= self.timesteps.len() || step_index + 1 >= self.sigmas.len() {
            return Err(GenError::InvalidConfig(format!(
                "scheduler step_index {step_index} out of bounds for {} steps",
                self.timesteps.len()
            )));
        }
        Ok(self.sigmas[step_index + 1] - self.sigmas[step_index])
    }

    /// Perform one Euler step: `sample + (sigma_next - sigma) * model_output`.
    pub fn step(&self, model_output: &Array, step_index: usize, sample: &Array) -> GenResult<Array> {
        let dt = Array::scalar_f32(self.step_dt(step_index)?)?;
        Ok(sample.add(&model_output.mul(&dt)?)?)
    }
}

/// `diffusers.models.embeddings.get_timestep_embedding` matching `Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0)`.
pub fn timestep_sinusoidal_embedding(
    timesteps: &[f32],
    num_channels: usize,
    flip_sin_to_cos: bool,
    downscale_freq_shift: f32,
    max_period: f32,
) -> GenResult<Vec<f32>> {
    if !num_channels.is_multiple_of(2) || num_channels == 0 {
        return Err(GenError::InvalidConfig(format!(
            "num_channels must be positive and even, got {num_channels}"
        )));
    }
    let half_dim = num_channels / 2;
    let denom = half_dim as f32 - downscale_freq_shift;
    let log_max = max_period.ln();
    let freqs: Vec<f32> = (0..half_dim)
        .map(|i| (-log_max * (i as f32) / denom).exp())
        .collect();

    let mut out = Vec::with_capacity(timesteps.len() * num_channels);
    for &t in timesteps {
        let mut sins = Vec::with_capacity(half_dim);
        let mut coss = Vec::with_capacity(half_dim);
        for &f in &freqs {
            let (s, c) = (t * f).sin_cos();
            sins.push(s);
            coss.push(c);
        }
        if flip_sin_to_cos {
            out.extend_from_slice(&coss);
            out.extend_from_slice(&sins);
        } else {
            out.extend_from_slice(&sins);
            out.extend_from_slice(&coss);
        }
    }
    Ok(out)
}

/// `diffusers.models.embeddings.get_1d_sincos_pos_embed_from_grid(embed_dim, arange(num_tokens))`.
pub fn sincos_1d_pos_embed(embed_dim: usize, num_tokens: usize) -> GenResult<Vec<f32>> {
    if !embed_dim.is_multiple_of(2) || embed_dim == 0 {
        return Err(GenError::InvalidConfig(format!(
            "embed_dim must be positive and even, got {embed_dim}"
        )));
    }
    let half = embed_dim / 2;
    let omega: Vec<f64> = (0..half)
        .map(|i| 1.0 / 10_000.0f64.powf(i as f64 / half as f64))
        .collect();
    let mut out = Vec::with_capacity(num_tokens * embed_dim);
    for pos in 0..num_tokens {
        let p = pos as f64;
        for &w in &omega {
            out.push((p * w).sin() as f32);
        }
        for &w in &omega {
            out.push((p * w).cos() as f32);
        }
    }
    Ok(out)
}

pub(crate) fn expected_flow_specs(cfg: &FlowConfig) -> Vec<TensorSpec> {
    let d = cfg.d_model;
    let ffn = cfg.dim_feedforward;
    let c = cfg.latent_dim;
    let t = cfg.num_latent_tokens;
    let r = cfg.num_references;

    let mut specs = vec![
        TensorSpec::f32("model.time_embedding.linear_1.weight", vec![d, 256]),
        TensorSpec::f32("model.time_embedding.linear_1.bias", vec![d]),
        TensorSpec::f32("model.time_embedding.linear_2.weight", vec![d, d]),
        TensorSpec::f32("model.time_embedding.linear_2.bias", vec![d]),
        TensorSpec::f32("model.latent_embedding.weight", vec![d, c]),
        TensorSpec::f32("model.latent_embedding.bias", vec![d]),
        TensorSpec::f32("model.role_embedding", vec![3, d]),
        TensorSpec::f32("model.reference_embedding", vec![2, r, d]),
        TensorSpec::f32("model.null_reference", vec![2, 1, d]),
        TensorSpec::f32("model.position_embedding", vec![1, t, d]),
        TensorSpec::f32("model.norm_out.linear.weight", vec![2 * d, d]),
        TensorSpec::f32("model.norm_out.linear.bias", vec![2 * d]),
        TensorSpec::f32("model.projection.weight", vec![c, d]),
        TensorSpec::f32("model.projection.bias", vec![c]),
    ];

    for i in 0..cfg.num_layers {
        let p = format!("model.blocks.{i}");
        specs.push(TensorSpec::f32(format!("{p}.norm1.linear.weight"), vec![6 * d, d]));
        specs.push(TensorSpec::f32(format!("{p}.norm1.linear.bias"), vec![6 * d]));
        specs.push(TensorSpec::f32(format!("{p}.attn1.to_q.weight"), vec![d, d]));
        specs.push(TensorSpec::f32(format!("{p}.attn1.to_q.bias"), vec![d]));
        specs.push(TensorSpec::f32(format!("{p}.attn1.to_k.weight"), vec![d, d]));
        specs.push(TensorSpec::f32(format!("{p}.attn1.to_k.bias"), vec![d]));
        specs.push(TensorSpec::f32(format!("{p}.attn1.to_v.weight"), vec![d, d]));
        specs.push(TensorSpec::f32(format!("{p}.attn1.to_v.bias"), vec![d]));
        specs.push(TensorSpec::f32(format!("{p}.attn1.to_out.0.weight"), vec![d, d]));
        specs.push(TensorSpec::f32(format!("{p}.attn1.to_out.0.bias"), vec![d]));
        specs.push(TensorSpec::f32(format!("{p}.ff.net.0.proj.weight"), vec![ffn, d]));
        specs.push(TensorSpec::f32(format!("{p}.ff.net.0.proj.bias"), vec![ffn]));
        specs.push(TensorSpec::f32(format!("{p}.ff.net.2.weight"), vec![d, ffn]));
        specs.push(TensorSpec::f32(format!("{p}.ff.net.2.bias"), vec![d]));
    }
    specs
}

struct FlowBlock {
    norm1_w: Array,
    norm1_b: Array,
    to_q_w: Array,
    to_q_b: Array,
    to_k_w: Array,
    to_k_b: Array,
    to_v_w: Array,
    to_v_b: Array,
    to_out_w: Array,
    to_out_b: Array,
    ff0_w: Array,
    ff0_b: Array,
    ff2_w: Array,
    ff2_b: Array,
}

/// Pure-Rust MLX `FlowVecFont-REF/XL` latent flow-matching DiT Transformer.
pub struct FlowModel {
    cfg: FlowConfig,
    time_l1_w: Array,
    time_l1_b: Array,
    time_l2_w: Array,
    time_l2_b: Array,
    latent_emb_w: Array,
    latent_emb_b: Array,
    role_embedding: Array,
    reference_embedding: Array,
    null_reference: Array,
    position_embedding: Array,
    blocks: Vec<FlowBlock>,
    norm_out_w: Array,
    norm_out_b: Array,
    proj_w: Array,
    proj_b: Array,
}

/// Deterministic SplitMix64 per-codepoint seed derivation ensuring `B=1` and any `B=N`
/// micro-batch slot draw identical initial Gaussian noise for `(seed, codepoint)`.
pub fn mix64_seed(seed: u64, codepoint: char) -> u64 {
    let mut z = seed
        .wrapping_add((codepoint as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_add(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl FlowModel {
    /// Load `FlowModel` weights from any `llmfont_mlx::TensorSource` (`.ckpt`, `.safetensors`, or in-memory).
    pub fn from_source(source: &mut dyn TensorSource, cfg: FlowConfig) -> GenResult<Self> {
        cfg.validate()?;
        let specs = expected_flow_specs(&cfg);
        validate_specs(source, &specs, None)?;

        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let p = format!("model.blocks.{i}");
            blocks.push(FlowBlock {
                norm1_w: load_array_from_source(source, &format!("{p}.norm1.linear.weight"))?,
                norm1_b: load_array_from_source(source, &format!("{p}.norm1.linear.bias"))?,
                to_q_w: load_array_from_source(source, &format!("{p}.attn1.to_q.weight"))?,
                to_q_b: load_array_from_source(source, &format!("{p}.attn1.to_q.bias"))?,
                to_k_w: load_array_from_source(source, &format!("{p}.attn1.to_k.weight"))?,
                to_k_b: load_array_from_source(source, &format!("{p}.attn1.to_k.bias"))?,
                to_v_w: load_array_from_source(source, &format!("{p}.attn1.to_v.weight"))?,
                to_v_b: load_array_from_source(source, &format!("{p}.attn1.to_v.bias"))?,
                to_out_w: load_array_from_source(source, &format!("{p}.attn1.to_out.0.weight"))?,
                to_out_b: load_array_from_source(source, &format!("{p}.attn1.to_out.0.bias"))?,
                ff0_w: load_array_from_source(source, &format!("{p}.ff.net.0.proj.weight"))?,
                ff0_b: load_array_from_source(source, &format!("{p}.ff.net.0.proj.bias"))?,
                ff2_w: load_array_from_source(source, &format!("{p}.ff.net.2.weight"))?,
                ff2_b: load_array_from_source(source, &format!("{p}.ff.net.2.bias"))?,
            });
        }

        Ok(Self {
            time_l1_w: load_array_from_source(source, "model.time_embedding.linear_1.weight")?,
            time_l1_b: load_array_from_source(source, "model.time_embedding.linear_1.bias")?,
            time_l2_w: load_array_from_source(source, "model.time_embedding.linear_2.weight")?,
            time_l2_b: load_array_from_source(source, "model.time_embedding.linear_2.bias")?,
            latent_emb_w: load_array_from_source(source, "model.latent_embedding.weight")?,
            latent_emb_b: load_array_from_source(source, "model.latent_embedding.bias")?,
            role_embedding: load_array_from_source(source, "model.role_embedding")?,
            reference_embedding: load_array_from_source(source, "model.reference_embedding")?,
            null_reference: load_array_from_source(source, "model.null_reference")?,
            position_embedding: load_array_from_source(source, "model.position_embedding")?,
            blocks,
            norm_out_w: load_array_from_source(source, "model.norm_out.linear.weight")?,
            norm_out_b: load_array_from_source(source, "model.norm_out.linear.bias")?,
            proj_w: load_array_from_source(source, "model.projection.weight")?,
            proj_b: load_array_from_source(source, "model.projection.bias")?,
            cfg,
        })
    }

    pub fn config(&self) -> &FlowConfig {
        &self.cfg
    }

    /// Forward velocity prediction `v(sample, t, style_refs, char_refs)`.
    ///
    /// - `sample`: `[B, T, C]`
    /// - `timesteps`: length `B` (or length `1`, broadcast across `B`)
    /// - `style_refs`, `char_refs`: `[B, R, T, C]`
    /// - `drop_condition`: optional `[B]` bool mask replacing references with `null_reference`.
    pub fn forward(
        &self,
        sample: &Array,
        timesteps: &[f32],
        style_refs: &Array,
        char_refs: &Array,
        drop_condition: Option<&Array>,
    ) -> GenResult<Array> {
        let s_shape = sample.shape();
        if s_shape.len() != 3
            || s_shape[1] != self.cfg.num_latent_tokens
            || s_shape[2] != self.cfg.latent_dim
        {
            return Err(GenError::InvalidConfig(format!(
                "flow sample expects [B, {}, {}], got {s_shape:?}",
                self.cfg.num_latent_tokens, self.cfg.latent_dim
            )));
        }
        let b = s_shape[0];
        let t_tok = self.cfg.num_latent_tokens;
        let r = self.cfg.num_references;
        let d = self.cfg.d_model;
        let nhead = self.cfg.nhead;
        let hd = self.cfg.head_dim();
        let scale = (hd as f32).powf(-0.5);

        let ts: Vec<f32> = if timesteps.len() == 1 && b > 1 {
            vec![timesteps[0]; b]
        } else if timesteps.len() == b {
            timesteps.to_vec()
        } else {
            return Err(GenError::InvalidConfig(format!(
                "timesteps len {} does not match batch size {b}",
                timesteps.len()
            )));
        };
        let t_sin = timestep_sinusoidal_embedding(&ts, 256, true, 0.0, 10_000.0)?;
        let time_in = Array::from_f32(&t_sin, &[b, 256])?;
        let cond = time_in
            .linear(&self.time_l1_w, Some(&self.time_l1_b))?
            .silu()?
            .linear(&self.time_l2_w, Some(&self.time_l2_b))?;
        let cond_silu = cond.silu()?;

        let refs = Array::stack(&[style_refs.clone(), char_refs.clone()], 1)?; // [B, 2, R, T, C]
        let mut refs = refs.linear(&self.latent_emb_w, Some(&self.latent_emb_b))?; // [B, 2, R, T, D]
        if let Some(drop_mask) = drop_condition {
            let mask_5d = drop_mask.reshape(&[b, 1, 1, 1, 1])?;
            let null_5d = self.null_reference.reshape(&[1, 2, 1, 1, d])?;
            refs = Array::where_cond(&mask_5d, &null_5d, &refs)?;
        }
        let pos_5d = self.position_embedding.reshape(&[1, 1, 1, t_tok, d])?;
        let role_refs = self
            .role_embedding
            .slice(&[1, 0], &[3, d as i32], None)?
            .reshape(&[1, 2, 1, 1, d])?;
        let ref_emb = self.reference_embedding.reshape(&[1, 2, r, 1, d])?;
        refs = refs.add(&pos_5d)?.add(&role_refs)?.add(&ref_emb)?;

        let role_target = self
            .role_embedding
            .slice(&[0, 0], &[1, d as i32], None)?
            .reshape(&[1, 1, d])?;
        let tokens = sample
            .linear(&self.latent_emb_w, Some(&self.latent_emb_b))?
            .add(&self.position_embedding)?
            .add(&role_target)?;

        let mut x = Array::concatenate(&[tokens, refs.reshape(&[b, 2 * r * t_tok, d])?], 1)?;
        let seq_len = t_tok + 2 * r * t_tok;
        let one = Array::scalar_f32(1.0)?;

        for block in &self.blocks {
            let mod_params = cond_silu
                .linear(&block.norm1_w, Some(&block.norm1_b))?
                .split(6, -1)?;
            let shift_msa = mod_params[0].expand_dims(1)?;
            let scale_msa = mod_params[1].expand_dims(1)?;
            let gate_msa = mod_params[2].expand_dims(1)?;
            let shift_mlp = mod_params[3].expand_dims(1)?;
            let scale_mlp = mod_params[4].expand_dims(1)?;
            let gate_mlp = mod_params[5].expand_dims(1)?;

            let norm_msa = x
                .layer_norm(None, None, self.cfg.norm_eps)?
                .mul(&one.add(&scale_msa)?)?
                .add(&shift_msa)?;
            let q = norm_msa
                .linear(&block.to_q_w, Some(&block.to_q_b))?
                .reshape(&[b, seq_len, nhead, hd])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let k = norm_msa
                .linear(&block.to_k_w, Some(&block.to_k_b))?
                .reshape(&[b, seq_len, nhead, hd])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let v = norm_msa
                .linear(&block.to_v_w, Some(&block.to_v_b))?
                .reshape(&[b, seq_len, nhead, hd])?
                .transpose_axes(&[0, 2, 1, 3])?;
            let attn = Array::scaled_dot_product_attention(
                &q, &k, &v, scale, -1, "", None, None, false,
            )?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, seq_len, d])?
            .linear(&block.to_out_w, Some(&block.to_out_b))?;
            x = x.add(&gate_msa.mul(&attn)?)?;

            let norm_mlp = x
                .layer_norm(None, None, self.cfg.norm_eps)?
                .mul(&one.add(&scale_mlp)?)?
                .add(&shift_mlp)?;
            let ff = norm_mlp
                .linear(&block.ff0_w, Some(&block.ff0_b))?
                .gelu_tanh()?
                .linear(&block.ff2_w, Some(&block.ff2_b))?;
            x = x.add(&gate_mlp.mul(&ff)?)?;
        }

        let target_out = x.slice(&[0, 0, 0], &[b as i32, t_tok as i32, d as i32], None)?;
        let out_mod = cond_silu
            .linear(&self.norm_out_w, Some(&self.norm_out_b))?
            .split(2, -1)?;
        let scale_out = out_mod[0].expand_dims(1)?;
        let shift_out = out_mod[1].expand_dims(1)?;
        let norm_out = target_out
            .layer_norm(None, None, self.cfg.norm_eps)?
            .mul(&one.add(&scale_out)?)?
            .add(&shift_out)?;
        Ok(norm_out.linear(&self.proj_w, Some(&self.proj_b))?)
    }

    /// Run Euler flow-matching sampling with optional Classifier-Free Guidance (CFG).
    pub fn sample_latents(
        &self,
        style_refs: &Array,
        char_refs: &Array,
        sampling: &SamplingConfig,
    ) -> GenResult<Array> {
        let key = Array::random_key(sampling.seed)?;
        let b = style_refs.shape().first().copied().unwrap_or(0);
        let init_noise = Array::random_normal(
            &[b, self.cfg.num_latent_tokens, self.cfg.latent_dim],
            DType::Float32,
            0.0,
            1.0,
            Some(&key),
        )?;
        self.sample_latents_from_noise(style_refs, char_refs, sampling, init_noise)
    }

    /// Run Euler flow-matching sampling with independent per-item seeds so every batch slot
    /// produces the exact same initial noise `z_0` as a standalone `B=1` call.
    pub fn sample_latents_with_seeds(
        &self,
        style_refs: &Array,
        char_refs: &Array,
        sampling: &SamplingConfig,
        seeds: &[u64],
    ) -> GenResult<Array> {
        let b = style_refs.shape().first().copied().unwrap_or(0);
        if seeds.len() != b {
            return Err(GenError::InvalidConfig(format!(
                "seeds len {} does not match batch size {b}",
                seeds.len()
            )));
        }
        let init_noise = if b == 1 {
            let key = Array::random_key(seeds[0])?;
            Array::random_normal(
                &[1, self.cfg.num_latent_tokens, self.cfg.latent_dim],
                DType::Float32,
                0.0,
                1.0,
                Some(&key),
            )?
        } else {
            let mut slices = Vec::with_capacity(b);
            for &s in seeds {
                let key = Array::random_key(s)?;
                slices.push(Array::random_normal(
                    &[1, self.cfg.num_latent_tokens, self.cfg.latent_dim],
                    DType::Float32,
                    0.0,
                    1.0,
                    Some(&key),
                )?);
            }
            Array::concatenate(&slices, 0)?
        };
        self.sample_latents_from_noise(style_refs, char_refs, sampling, init_noise)
    }

    fn sample_latents_from_noise(
        &self,
        style_refs: &Array,
        char_refs: &Array,
        sampling: &SamplingConfig,
        mut sample: Array,
    ) -> GenResult<Array> {
        let shape = style_refs.shape();
        if shape.len() != 4
            || shape[1] != self.cfg.num_references
            || shape[2] != self.cfg.num_latent_tokens
            || shape[3] != self.cfg.latent_dim
        {
            return Err(GenError::InvalidConfig(format!(
                "style_refs expects [B, {}, {}, {}], got {shape:?}",
                self.cfg.num_references, self.cfg.num_latent_tokens, self.cfg.latent_dim
            )));
        }
        let b = shape[0];

        let mut scheduler =
            FlowMatchEulerDiscreteScheduler::new(self.cfg.num_train_timesteps, self.cfg.shift)?;
        scheduler.set_timesteps(sampling.num_inference_steps)?;

        let use_cfg = (sampling.guidance_scale - 1.0).abs() > f32::EPSILON;
        let (cfg_style, cfg_char, drop_cond) = if use_cfg {
            let s = Array::concatenate(&[style_refs.clone(), style_refs.clone()], 0)?;
            let c = Array::concatenate(&[char_refs.clone(), char_refs.clone()], 0)?;
            let mut flags = vec![true; b];
            flags.extend(std::iter::repeat_n(false, b));
            let d = Array::from_bool(&flags, &[2 * b])?;
            (s, c, Some(d))
        } else {
            (style_refs.clone(), char_refs.clone(), None)
        };
        let cfg_scale = Array::scalar_f32(sampling.guidance_scale)?;

        for (step_idx, &timestep) in scheduler.timesteps().iter().enumerate() {
            let model_in = if use_cfg {
                Array::concatenate(&[sample.clone(), sample.clone()], 0)?
            } else {
                sample.clone()
            };
            let velocity = self.forward(
                &model_in,
                &[timestep],
                &cfg_style,
                &cfg_char,
                drop_cond.as_ref(),
            )?;
            let guided = if use_cfg {
                let parts = velocity.split(2, 0)?;
                let uncond = &parts[0];
                let cond = &parts[1];
                uncond.add(&cfg_scale.mul(&cond.sub(uncond)?)?)?
            } else {
                velocity
            };
            sample = scheduler.step(&guided, step_idx, &sample)?;
            eval_all(&[sample.clone()])?;
        }
        Ok(sample)
    }
}

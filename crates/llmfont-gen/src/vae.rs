//! Pure-Rust MLX `FVF-VAE` (14M ModernBERT RoPE encoder/decoder) matching `flowvecfont/vae/model.py`.
//!
//! Configurable `max_len` (default 256) and named parameter export keep the API cleanly extensible
//! for Ticket 13 Stage 2 MLX `512`/`1024` fine-tuning.

use std::collections::BTreeMap;

use llmfont_mlx::{Array, DType, TensorSource};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::codec::ElementType;
use crate::error::{GenError, GenResult};
use crate::weights::{
    load_array_from_source, validate_specs, verify_pad_zero_invariant, TensorSpec,
};

/// Configuration for `FVF-VAE`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FvfVaeConfig {
    pub d_model: usize,
    pub nhead: usize,
    pub dim_feedforward: usize,
    pub num_layers: usize,
    pub max_len: usize,
    pub num_latent_tokens: usize,
    pub latent_dim: usize,
    pub rope_theta: f32,
    pub norm_eps: f32,
}

impl Default for FvfVaeConfig {
    fn default() -> Self {
        Self::default_256()
    }
}

impl FvfVaeConfig {
    /// Baseline `FVF-VAE` architecture shipped in `FlowVecFont-REF/XL`.
    pub fn default_256() -> Self {
        Self {
            d_model: 192,
            nhead: 3,
            dim_feedforward: 768,
            num_layers: 12,
            max_len: 256,
            num_latent_tokens: 32,
            latent_dim: 16,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
        }
    }

    /// Return a copy targeting an extended `max_len` (for Ticket 13 Stage 2 fine-tuned weights).
    pub fn with_max_len(mut self, max_len: usize) -> GenResult<Self> {
        if max_len == 0 {
            return Err(GenError::InvalidConfig("vae max_len must be > 0".into()));
        }
        self.max_len = max_len;
        Ok(self)
    }

    pub fn validate(&self) -> GenResult<()> {
        if self.d_model == 0 || self.nhead == 0 || !self.d_model.is_multiple_of(self.nhead) {
            return Err(GenError::InvalidConfig(format!(
                "vae d_model ({}) must be non-zero and divisible by nhead ({})",
                self.d_model, self.nhead
            )));
        }
        if self.num_layers == 0 || self.max_len == 0 || self.num_latent_tokens == 0 || self.latent_dim == 0 {
            return Err(GenError::InvalidConfig(
                "vae layers, max_len, num_latent_tokens, and latent_dim must be > 0".into(),
            ));
        }
        if !self.rope_theta.is_finite() || self.rope_theta <= 0.0 {
            return Err(GenError::InvalidConfig(format!(
                "vae rope_theta must be positive and finite, got {}",
                self.rope_theta
            )));
        }
        Ok(())
    }

    /// Parse `FvfVaeConfig` from PyTorch Lightning `hyper_parameters`.
    pub fn from_hyper_parameters(hp: &BTreeMap<String, Value>) -> GenResult<Self> {
        let sub = hp
            .get("vae_checkpoint")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                GenError::WeightMismatch("hyper_parameters missing vae_checkpoint object".into())
            })?;
        let get_usize = |k: &str| -> GenResult<usize> {
            sub.get(k)
                .and_then(Value::as_u64)
                .map(|n| n as usize)
                .ok_or_else(|| {
                    GenError::WeightMismatch(format!("vae_checkpoint missing integer field {k:?}"))
                })
        };
        let cfg = Self {
            d_model: get_usize("d_model")?,
            nhead: get_usize("nhead")?,
            dim_feedforward: get_usize("dim_feedforward")?,
            num_layers: get_usize("num_layers")?,
            max_len: get_usize("max_len")?,
            num_latent_tokens: get_usize("num_latent_tokens")?,
            latent_dim: get_usize("latent_dim")?,
            rope_theta: 10_000.0,
            norm_eps: 1e-5,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn head_dim(&self) -> usize {
        self.d_model / self.nhead
    }
}

pub(crate) fn expected_vae_specs(cfg: &FvfVaeConfig) -> Vec<TensorSpec> {
    let mut specs = Vec::new();
    let d = cfg.d_model;
    let ffn = cfg.dim_feedforward;
    let l = cfg.num_latent_tokens;
    let c = cfg.latent_dim;
    let nt = ElementType::COUNT;

    // Encoder
    specs.push(TensorSpec::f32("vae.encoder.latent_token", vec![1, l, d]));
    specs.push(TensorSpec::f32("vae.encoder.embed.type_embedding.weight", vec![nt, d]));
    specs.push(TensorSpec::f32("vae.encoder.embed.coord_projection.weight", vec![d, 6]));
    specs.push(TensorSpec::f32("vae.encoder.to_moments.weight", vec![2 * c, d]));
    specs.push(TensorSpec::f32("vae.encoder.to_moments.bias", vec![2 * c]));
    push_modernbert_specs(&mut specs, "vae.encoder.transformer", d, ffn, cfg.num_layers);

    // Decoder
    specs.push(TensorSpec::f32("vae.decoder.from_latent.weight", vec![d, c]));
    specs.push(TensorSpec::f32("vae.decoder.from_latent.bias", vec![d]));
    specs.push(TensorSpec::f32("vae.decoder.mask_token", vec![1, 1, d]));
    specs.push(TensorSpec::f32("vae.decoder.unembed.type_head.weight", vec![nt, d]));
    specs.push(TensorSpec::f32("vae.decoder.unembed.type_head.bias", vec![nt]));
    specs.push(TensorSpec::f32("vae.decoder.unembed.coord_head.weight", vec![6, d]));
    specs.push(TensorSpec::f32("vae.decoder.unembed.coord_head.bias", vec![6]));
    push_modernbert_specs(&mut specs, "vae.decoder.transformer", d, ffn, cfg.num_layers);

    specs
}

fn push_modernbert_specs(
    specs: &mut Vec<TensorSpec>,
    prefix: &str,
    d: usize,
    ffn: usize,
    num_layers: usize,
) {
    specs.push(TensorSpec::f32(
        format!("{prefix}.embeddings.tok_embeddings.weight"),
        vec![1, d],
    ));
    specs.push(TensorSpec::f32(
        format!("{prefix}.embeddings.norm.weight"),
        vec![d],
    ));
    for i in 0..num_layers {
        if i > 0 {
            specs.push(TensorSpec::f32(
                format!("{prefix}.layers.{i}.attn_norm.weight"),
                vec![d],
            ));
        }
        specs.push(TensorSpec::f32(
            format!("{prefix}.layers.{i}.attn.Wqkv.weight"),
            vec![3 * d, d],
        ));
        specs.push(TensorSpec::f32(
            format!("{prefix}.layers.{i}.attn.Wo.weight"),
            vec![d, d],
        ));
        specs.push(TensorSpec::f32(
            format!("{prefix}.layers.{i}.mlp_norm.weight"),
            vec![d],
        ));
        specs.push(TensorSpec::f32(
            format!("{prefix}.layers.{i}.mlp.Wi.weight"),
            vec![2 * ffn, d],
        ));
        specs.push(TensorSpec::f32(
            format!("{prefix}.layers.{i}.mlp.Wo.weight"),
            vec![d, ffn],
        ));
    }
    specs.push(TensorSpec::f32(format!("{prefix}.final_norm.weight"), vec![d]));
}

struct ModernBertLayer {
    attn_norm: Option<Array>,
    wqkv: Array,
    wo_attn: Array,
    mlp_norm: Array,
    wi: Array,
    wo_mlp: Array,
}

struct ModernBert {
    emb_norm: Array,
    layers: Vec<ModernBertLayer>,
    final_norm: Array,
}

impl ModernBert {
    fn load(source: &mut dyn TensorSource, prefix: &str, num_layers: usize) -> GenResult<Self> {
        let emb_norm = load_array_from_source(source, &format!("{prefix}.embeddings.norm.weight"))?;
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let attn_norm = if i > 0 {
                Some(load_array_from_source(
                    source,
                    &format!("{prefix}.layers.{i}.attn_norm.weight"),
                )?)
            } else {
                None
            };
            layers.push(ModernBertLayer {
                attn_norm,
                wqkv: load_array_from_source(
                    source,
                    &format!("{prefix}.layers.{i}.attn.Wqkv.weight"),
                )?,
                wo_attn: load_array_from_source(
                    source,
                    &format!("{prefix}.layers.{i}.attn.Wo.weight"),
                )?,
                mlp_norm: load_array_from_source(
                    source,
                    &format!("{prefix}.layers.{i}.mlp_norm.weight"),
                )?,
                wi: load_array_from_source(source, &format!("{prefix}.layers.{i}.mlp.Wi.weight"))?,
                wo_mlp: load_array_from_source(
                    source,
                    &format!("{prefix}.layers.{i}.mlp.Wo.weight"),
                )?,
            });
        }
        let final_norm = load_array_from_source(source, &format!("{prefix}.final_norm.weight"))?;
        Ok(Self {
            emb_norm,
            layers,
            final_norm,
        })
    }

    fn forward(
        &self,
        inputs_embeds: &Array,
        attn_mask: Option<&Array>,
        cfg: &FvfVaeConfig,
    ) -> GenResult<Array> {
        let shape = inputs_embeds.shape();
        let (b, s, d) = (shape[0], shape[1], shape[2]);
        let h_heads = cfg.nhead;
        let hd = cfg.head_dim();
        let scale = (hd as f32).powf(-0.5);

        let mut h = inputs_embeds.layer_norm(Some(&self.emb_norm), None, cfg.norm_eps)?;
        for layer in &self.layers {
            let attn_in = match &layer.attn_norm {
                Some(w) => h.layer_norm(Some(w), None, cfg.norm_eps)?,
                None => h.clone(),
            };
            let qkv = attn_in
                .linear(&layer.wqkv, None)?
                .reshape(&[b, s, 3, h_heads, hd])?
                .transpose_axes(&[0, 2, 3, 1, 4])?; // [B, 3, H, S, Hd]
            let qkv_parts = qkv.split(3, 1)?;
            let q = qkv_parts[0]
                .squeeze_axis(1)?
                .rope(hd as i32, false, Some(cfg.rope_theta), 1.0, 0)?;
            let k = qkv_parts[1]
                .squeeze_axis(1)?
                .rope(hd as i32, false, Some(cfg.rope_theta), 1.0, 0)?;
            let v = qkv_parts[2].squeeze_axis(1)?;

            let attn = Array::scaled_dot_product_attention(
                &q, &k, &v, scale, -1, "", attn_mask, None, false,
            )?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, s, d])?;
            h = h.add(&attn.linear(&layer.wo_attn, None)?)?;

            let mlp_in = h.layer_norm(Some(&layer.mlp_norm), None, cfg.norm_eps)?;
            let wi_parts = mlp_in.linear(&layer.wi, None)?.split(2, -1)?;
            let gated = wi_parts[0].gelu()?.mul(&wi_parts[1])?;
            h = h.add(&gated.linear(&layer.wo_mlp, None)?)?;
        }
        Ok(h.layer_norm(Some(&self.final_norm), None, cfg.norm_eps)?)
    }

    fn push_named(&self, prefix: &str, out: &mut Vec<(String, Array)>) {
        out.push((format!("{prefix}.embeddings.norm.weight"), self.emb_norm.clone()));
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(w) = &layer.attn_norm {
                out.push((format!("{prefix}.layers.{i}.attn_norm.weight"), w.clone()));
            }
            out.push((format!("{prefix}.layers.{i}.attn.Wqkv.weight"), layer.wqkv.clone()));
            out.push((format!("{prefix}.layers.{i}.attn.Wo.weight"), layer.wo_attn.clone()));
            out.push((format!("{prefix}.layers.{i}.mlp_norm.weight"), layer.mlp_norm.clone()));
            out.push((format!("{prefix}.layers.{i}.mlp.Wi.weight"), layer.wi.clone()));
            out.push((format!("{prefix}.layers.{i}.mlp.Wo.weight"), layer.wo_mlp.clone()));
        }
        out.push((format!("{prefix}.final_norm.weight"), self.final_norm.clone()));
    }
}

/// Pure-Rust MLX `FVF-VAE` (encoder + decoder).
pub struct FvfVae {
    cfg: FvfVaeConfig,
    // Encoder
    latent_token: Array,
    type_embedding: Array,
    coord_projection: Array,
    enc_transformer: ModernBert,
    to_moments_w: Array,
    to_moments_b: Array,
    // Decoder
    from_latent_w: Array,
    from_latent_b: Array,
    mask_token: Array,
    dec_transformer: ModernBert,
    type_head_w: Array,
    type_head_b: Array,
    coord_head_w: Array,
    coord_head_b: Array,
}

impl FvfVae {
    /// Load `FVF-VAE` weights from any `llmfont_mlx::TensorSource` (`.ckpt`, `.safetensors`, or in-memory).
    /// Strictly validates shapes, dtypes, `max_len` metadata, and `ElementType::Pad == 0`.
    pub fn from_source(source: &mut dyn TensorSource, cfg: FvfVaeConfig) -> GenResult<Self> {
        cfg.validate()?;
        let specs = expected_vae_specs(&cfg);
        validate_specs(source, &specs, Some(cfg.max_len))?;

        let type_emb_cpu = source.read_tensor_f32("vae.encoder.embed.type_embedding.weight")?;
        verify_pad_zero_invariant(&type_emb_cpu, ElementType::COUNT, cfg.d_model)?;

        Ok(Self {
            latent_token: load_array_from_source(source, "vae.encoder.latent_token")?,
            type_embedding: load_array_from_source(
                source,
                "vae.encoder.embed.type_embedding.weight",
            )?,
            coord_projection: load_array_from_source(
                source,
                "vae.encoder.embed.coord_projection.weight",
            )?,
            enc_transformer: ModernBert::load(source, "vae.encoder.transformer", cfg.num_layers)?,
            to_moments_w: load_array_from_source(source, "vae.encoder.to_moments.weight")?,
            to_moments_b: load_array_from_source(source, "vae.encoder.to_moments.bias")?,
            from_latent_w: load_array_from_source(source, "vae.decoder.from_latent.weight")?,
            from_latent_b: load_array_from_source(source, "vae.decoder.from_latent.bias")?,
            mask_token: load_array_from_source(source, "vae.decoder.mask_token")?,
            dec_transformer: ModernBert::load(source, "vae.decoder.transformer", cfg.num_layers)?,
            type_head_w: load_array_from_source(source, "vae.decoder.unembed.type_head.weight")?,
            type_head_b: load_array_from_source(source, "vae.decoder.unembed.type_head.bias")?,
            coord_head_w: load_array_from_source(source, "vae.decoder.unembed.coord_head.weight")?,
            coord_head_b: load_array_from_source(source, "vae.decoder.unembed.coord_head.bias")?,
            cfg,
        })
    }

    pub fn config(&self) -> &FvfVaeConfig {
        &self.cfg
    }

    /// Return a copy targeting a new `max_len` (preserving trained weights and the
    /// frozen `num_latent_tokens=32, latent_dim=16` interface with `FlowModel`).
    /// Note: extended weights MUST pass Stage 2 fine-tuning and the 3-part promotion gate
    /// before entering production generation.
    pub fn extend_max_len(&self, new_max_len: usize) -> GenResult<Self> {
        let cfg = self.cfg.with_max_len(new_max_len)?;
        cfg.validate()?;
        let named = self.parameters_named();
        Self::from_named_arrays(cfg, &named)
    }

    /// Construct `FvfVae` from named MLX parameter arrays (all 158 trainable tensors).
    pub fn from_named_arrays(cfg: FvfVaeConfig, named: &[(String, Array)]) -> GenResult<Self> {
        cfg.validate()?;
        let map: BTreeMap<&str, &Array> = named.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let get = |name: &str| -> GenResult<Array> {
            map.get(name)
                .map(|a| (*a).clone())
                .ok_or_else(|| GenError::WeightMismatch(format!("missing parameter {name:?}")))
        };
        let load_bert = |prefix: &str| -> GenResult<ModernBert> {
            let emb_norm = get(&format!("{prefix}.embeddings.norm.weight"))?;
            let mut layers = Vec::with_capacity(cfg.num_layers);
            for i in 0..cfg.num_layers {
                let attn_norm = if i > 0 {
                    Some(get(&format!("{prefix}.layers.{i}.attn_norm.weight"))?)
                } else {
                    None
                };
                layers.push(ModernBertLayer {
                    attn_norm,
                    wqkv: get(&format!("{prefix}.layers.{i}.attn.Wqkv.weight"))?,
                    wo_attn: get(&format!("{prefix}.layers.{i}.attn.Wo.weight"))?,
                    mlp_norm: get(&format!("{prefix}.layers.{i}.mlp_norm.weight"))?,
                    wi: get(&format!("{prefix}.layers.{i}.mlp.Wi.weight"))?,
                    wo_mlp: get(&format!("{prefix}.layers.{i}.mlp.Wo.weight"))?,
                });
            }
            let final_norm = get(&format!("{prefix}.final_norm.weight"))?;
            Ok(ModernBert {
                emb_norm,
                layers,
                final_norm,
            })
        };
        Ok(Self {
            latent_token: get("vae.encoder.latent_token")?,
            type_embedding: get("vae.encoder.embed.type_embedding.weight")?,
            coord_projection: get("vae.encoder.embed.coord_projection.weight")?,
            enc_transformer: load_bert("vae.encoder.transformer")?,
            to_moments_w: get("vae.encoder.to_moments.weight")?,
            to_moments_b: get("vae.encoder.to_moments.bias")?,
            from_latent_w: get("vae.decoder.from_latent.weight")?,
            from_latent_b: get("vae.decoder.from_latent.bias")?,
            mask_token: get("vae.decoder.mask_token")?,
            dec_transformer: load_bert("vae.decoder.transformer")?,
            type_head_w: get("vae.decoder.unembed.type_head.weight")?,
            type_head_b: get("vae.decoder.unembed.type_head.bias")?,
            coord_head_w: get("vae.decoder.unembed.coord_head.weight")?,
            coord_head_b: get("vae.decoder.unembed.coord_head.bias")?,
            cfg,
        })
    }

    /// Replace all trainable parameter arrays in place from an ordered slice matching `parameters_named()`.
    pub fn replace_parameters(&mut self, names: &[String], values: Vec<Array>) -> GenResult<()> {
        if names.len() != values.len() {
            return Err(GenError::InvalidConfig(format!(
                "parameter names ({}) and values ({}) length mismatch",
                names.len(),
                values.len()
            )));
        }
        let named: Vec<(String, Array)> = names.iter().cloned().zip(values).collect();
        *self = Self::from_named_arrays(self.cfg, &named)?;
        Ok(())
    }

    /// Encode padded outline batches `(types [B, L] i32, coords [B, L, 6] f32)` into `(mu, logvar)`.
    pub fn encode(&self, types: &Array, coords: &Array) -> GenResult<(Array, Array)> {
        let t_shape = types.shape();
        if t_shape.len() != 2 {
            return Err(GenError::InvalidConfig(format!(
                "vae encode expects types shape [B, L], got {t_shape:?}"
            )));
        }
        let (b, l) = (t_shape[0], t_shape[1]);
        if l > self.cfg.max_len {
            return Err(GenError::SequenceOverflow {
                role: "vae_encode",
                raw_len: l,
                max_len: self.cfg.max_len,
            });
        }
        let t_count = self.cfg.num_latent_tokens;
        let lat_tokens = self
            .latent_token
            .broadcast_to(&[b, t_count, self.cfg.d_model])?;
        let outline_emb = self
            .type_embedding
            .embedding(types)?
            .add(&coords.linear(&self.coord_projection, None)?)?;
        let source = Array::concatenate(&[lat_tokens, outline_emb], 1)?;

        let zero_i32 = Array::zeros(&[1], DType::Int32)?;
        let token_attend = types.not_equal(&zero_i32)?; // [B, L] bool
        let latent_attend = Array::ones(&[b, t_count], DType::Bool)?;
        let keep = Array::concatenate(&[latent_attend, token_attend], 1)?
            .reshape(&[b, 1, 1, t_count + l])?;
        let zeros_f = Array::zeros(&[b, 1, 1, t_count + l], DType::Float32)?;
        let neg_inf = Array::full_f32(&[b, 1, 1, t_count + l], -1e9, DType::Float32)?;
        let attn_mask = Array::where_cond(&keep, &zeros_f, &neg_inf)?;

        let encoded = self.enc_transformer.forward(&source, Some(&attn_mask), &self.cfg)?;
        let lat_out = encoded.slice(
            &[0, 0, 0],
            &[b as i32, t_count as i32, self.cfg.d_model as i32],
            None,
        )?;
        let moments = lat_out.linear(&self.to_moments_w, Some(&self.to_moments_b))?;
        let parts = moments.split(2, -1)?;
        let mu = parts[0].clone();
        let min_lv = Array::scalar_f32(-30.0)?;
        let max_lv = Array::scalar_f32(20.0)?;
        let logvar = parts[1].clip(Some(&min_lv), Some(&max_lv))?;
        Ok((mu, logvar))
    }

    /// Decode latents `[B, num_latent_tokens, latent_dim]` into `(type_logits [B, max_len, 7], coord_pred [B, max_len, 6])`.
    pub fn decode(&self, latent: &Array) -> GenResult<(Array, Array)> {
        let shape = latent.shape();
        if shape.len() != 3 || shape[1] != self.cfg.num_latent_tokens || shape[2] != self.cfg.latent_dim {
            return Err(GenError::InvalidConfig(format!(
                "vae decode expects latent [B, {}, {}], got {shape:?}",
                self.cfg.num_latent_tokens, self.cfg.latent_dim
            )));
        }
        let b = shape[0];
        let t_count = self.cfg.num_latent_tokens;
        let lat_emb = latent.linear(&self.from_latent_w, Some(&self.from_latent_b))?;
        let mask_tokens = self
            .mask_token
            .broadcast_to(&[b, self.cfg.max_len, self.cfg.d_model])?;
        let target = Array::concatenate(&[lat_emb, mask_tokens], 1)?;

        let decoded = self.dec_transformer.forward(&target, None, &self.cfg)?;
        let seq_out = decoded.slice(
            &[0, t_count as i32, 0],
            &[
                b as i32,
                (t_count + self.cfg.max_len) as i32,
                self.cfg.d_model as i32,
            ],
            None,
        )?;
        let type_logits = seq_out.linear(&self.type_head_w, Some(&self.type_head_b))?;
        let coord_pred = seq_out.linear(&self.coord_head_w, Some(&self.coord_head_b))?;
        Ok((type_logits, coord_pred))
    }

    /// Full VAE forward pass (`sample_posterior` when `training == true`, else `mu`).
    pub fn forward(
        &self,
        types: &Array,
        coords: &Array,
        training: bool,
        rng_key: Option<&Array>,
    ) -> GenResult<(Array, Array, Array, Array)> {
        let (mu, logvar) = self.encode(types, coords)?;
        let latent = if training {
            self.sample_posterior(&mu, &logvar, rng_key)?
        } else {
            mu.clone()
        };
        let (type_logits, coord_pred) = self.decode(&latent)?;
        Ok((type_logits, coord_pred, mu, logvar))
    }

    pub fn sample_posterior(
        &self,
        mu: &Array,
        logvar: &Array,
        rng_key: Option<&Array>,
    ) -> GenResult<Array> {
        let eps = Array::random_normal(&mu.shape(), mu.dtype(), 0.0, 1.0, rng_key)?;
        let half = Array::scalar_f32(0.5)?;
        let std = logvar.mul(&half)?.exp()?;
        Ok(mu.add(&eps.mul(&std)?)?)
    }

    /// Export named trainable parameters for Ticket 13 Stage 2 MLX autograd / `AdamW` fine-tuning.
    pub fn parameters_named(&self) -> Vec<(String, Array)> {
        let mut out = vec![
            ("vae.encoder.latent_token".to_string(), self.latent_token.clone()),
            (
                "vae.encoder.embed.type_embedding.weight".to_string(),
                self.type_embedding.clone(),
            ),
            (
                "vae.encoder.embed.coord_projection.weight".to_string(),
                self.coord_projection.clone(),
            ),
        ];
        self.enc_transformer.push_named("vae.encoder.transformer", &mut out);
        out.push(("vae.encoder.to_moments.weight".to_string(), self.to_moments_w.clone()));
        out.push(("vae.encoder.to_moments.bias".to_string(), self.to_moments_b.clone()));
        out.push(("vae.decoder.from_latent.weight".to_string(), self.from_latent_w.clone()));
        out.push(("vae.decoder.from_latent.bias".to_string(), self.from_latent_b.clone()));
        out.push(("vae.decoder.mask_token".to_string(), self.mask_token.clone()));
        self.dec_transformer.push_named("vae.decoder.transformer", &mut out);
        out.push(("vae.decoder.unembed.type_head.weight".to_string(), self.type_head_w.clone()));
        out.push(("vae.decoder.unembed.type_head.bias".to_string(), self.type_head_b.clone()));
        out.push(("vae.decoder.unembed.coord_head.weight".to_string(), self.coord_head_w.clone()));
        out.push(("vae.decoder.unembed.coord_head.bias".to_string(), self.coord_head_b.clone()));
        out
    }

    /// Return all 160 safetensors-compatible tensors (158 trainable + 2 unused zero `tok_embeddings.weight`
    /// rows) so written checkpoints pass `expected_vae_specs` validation verbatim.
    pub fn export_all_tensors(&self) -> GenResult<Vec<(String, Array)>> {
        let mut out = self.parameters_named();
        let zero_tok = Array::zeros(&[1, self.cfg.d_model], DType::Float32)?;
        out.push((
            "vae.encoder.transformer.embeddings.tok_embeddings.weight".to_string(),
            zero_tok.clone(),
        ));
        out.push((
            "vae.decoder.transformer.embeddings.tok_embeddings.weight".to_string(),
            zero_tok,
        ));
        Ok(out)
    }
}

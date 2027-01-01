//! Strictly opt-in (`--features fontdiffuser`) pure-Rust MLX `FontDiffuser` research generator.
//!
//! # License Notice
//! `FontDiffuser` weights are released strictly for **non-commercial research** use.
//! Default `llmfont-gen` builds completely exclude this module and its `llmfont-vec` dependency.

use std::collections::{BTreeMap, HashMap};
use std::path::Path;

use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, FillRule, GlyphProvenance, GrayBitmap, Point,
    RawOutline, CANONICAL_ASCENDER, CANONICAL_UPEM, HAN_ADVANCE_WIDTH,
};
use llmfont_mlx::{eval_all, Array, CheckpointArchive, DType, SafetensorsAsset};
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};
use llmfont_vec::GeometricConfig;
use serde::{Deserialize, Serialize};

use crate::error::{GenError, GenResult};
use crate::flow::timestep_sinusoidal_embedding;

/// Mandatory model ID stamped into `GlyphProvenance::Generated`.
pub const FONTDIFFUSER_MODEL_ID: &str = "fontdiffuser";

/// Non-commercial research license marker attached to every `FontDiffuser` output provenance.
pub const FONTDIFFUSER_LICENSE_NOTICE: &str =
    "license:non-commercial-research-only (FontDiffuser, Yang et al. AAAI 2024)";

/// Expected input/output square raster resolution for `FontDiffuser`.
pub const FONTDIFFUSER_IMAGE_SIZE: usize = 96;

/// Caller-supplied vectorization hook bridging `llmfont_vec::GeometricVectorizer` (from Tier-4
/// `llmfont-cli`, which directly depends on both `llmfont-img` and `llmfont-vec`).
pub type FontDiffuserVectorizeHook<'a> =
    &'a mut dyn FnMut(&GrayBitmap, char, &GeometricConfig) -> GenResult<RawOutline>;

/// Validation summary across `{content_encoder, style_encoder, unet}.pth`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FontDiffuserWeightReport {
    pub content_encoder_tensors: usize,
    pub style_encoder_tensors: usize,
    pub unet_tensors: usize,
}

impl FontDiffuserWeightReport {
    pub fn total_tensors(&self) -> usize {
        self.content_encoder_tensors + self.style_encoder_tensors + self.unet_tensors
    }
}

/// Sampling parameters for `FontDiffuser` DPM-Solver++ (order 2, multistep).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FontDiffuserSamplingConfig {
    pub num_inference_steps: usize,
    pub guidance_scale: f32,
    pub order: usize,
    pub seed: u64,
}

impl Default for FontDiffuserSamplingConfig {
    fn default() -> Self {
        Self {
            num_inference_steps: 20,
            guidance_scale: 7.5,
            order: 2,
            seed: 42,
        }
    }
}

/// Transpose a contiguous 4D tensor from PyTorch NCHW `[out, in, kh, kw]` to MLX NHWC `[out, kh, kw, in]`.
pub fn nchw_to_nhwc_f32(src: &[f32], out_c: usize, in_c: usize, kh: usize, kw: usize) -> Vec<f32> {
    let mut dst = vec![0.0f32; out_c * kh * kw * in_c];
    for o in 0..out_c {
        for c in 0..in_c {
            for y in 0..kh {
                for x in 0..kw {
                    let s_idx = ((o * in_c + c) * kh + y) * kw + x;
                    let d_idx = ((o * kh + y) * kw + x) * in_c + c;
                    dst[d_idx] = src[s_idx];
                }
            }
        }
    }
    dst
}

/// DPM-Solver++ discrete-time VP schedule matching `DDPMScheduler(beta_schedule="scaled_linear", 1e-4..0.02)`.
#[derive(Debug, Clone)]
pub struct DpmSolverMultistepScheduler {
    num_train_timesteps: usize,
    t_grid: Vec<f64>,
    log_alpha: Vec<f64>,
}

impl DpmSolverMultistepScheduler {
    pub fn new_ddpm_scaled_linear(num_train_timesteps: usize) -> Self {
        let b0 = 1e-4f32.sqrt();
        let b1 = 0.02f32.sqrt();
        let mut log_alpha = Vec::with_capacity(num_train_timesteps);
        let mut t_grid = Vec::with_capacity(num_train_timesteps);
        let mut acc = 0.0f64;
        for i in 0..num_train_timesteps {
            let frac = if num_train_timesteps <= 1 {
                0.0
            } else {
                i as f32 / (num_train_timesteps - 1) as f32
            };
            let s = b0 + frac * (b1 - b0);
            let beta = f64::from(s * s);
            acc += (1.0 - beta).ln();
            log_alpha.push(0.5 * acc);
            t_grid.push((i + 1) as f64 / num_train_timesteps as f64);
        }
        Self {
            num_train_timesteps,
            t_grid,
            log_alpha,
        }
    }

    pub fn num_train_timesteps(&self) -> usize {
        self.num_train_timesteps
    }

    fn log_alpha_t(&self, t: f64) -> f64 {
        let n = self.t_grid.len();
        if n == 0 {
            return 0.0;
        }
        if t <= self.t_grid[0] {
            return self.log_alpha[0];
        }
        if t >= self.t_grid[n - 1] {
            return self.log_alpha[n - 1];
        }
        let idx = self.t_grid.partition_point(|&g| g < t);
        let (x0, x1) = (self.t_grid[idx - 1], self.t_grid[idx]);
        let (y0, y1) = (self.log_alpha[idx - 1], self.log_alpha[idx]);
        let w = (t - x0) / (x1 - x0);
        y0 + w * (y1 - y0)
    }

    /// Return `(alpha, sigma, lambda)` at continuous time `t in [1/T, 1]`.
    pub fn coeffs(&self, t: f64) -> (f64, f64, f64) {
        let la = self.log_alpha_t(t);
        let alpha = la.exp();
        let sigma = (1.0 - (2.0 * la).exp()).max(0.0).sqrt();
        let lambda = la - sigma.max(1e-30).ln();
        (alpha, sigma, lambda)
    }

    /// Uniform descending time grid from `1.0` down to `1/T` with `steps + 1` points.
    pub fn timesteps_uniform(&self, steps: usize) -> Vec<f64> {
        let t_end = 1.0 / self.num_train_timesteps as f64;
        (0..=steps)
            .map(|i| 1.0 + (i as f64 / steps as f64) * (t_end - 1.0))
            .collect()
    }
}

/// Validate all 3 `FontDiffuser` `.pth` archives (`content_encoder`, `style_encoder`, `unet`)
/// without loading tensors onto Metal/GPU.
pub fn validate_fontdiffuser_checkpoints(
    ckpt_dir: impl AsRef<Path>,
) -> GenResult<FontDiffuserWeightReport> {
    let dir = ckpt_dir.as_ref();
    let count_part = |file: &str, expected: usize| -> GenResult<usize> {
        let path = dir.join(file);
        let arch = CheckpointArchive::open(&path)?;
        let n = arch.tensor_names().len();
        if n != expected {
            return Err(GenError::WeightMismatch(format!(
                "{file}: expected {expected} tensors, got {n}"
            )));
        }
        Ok(n)
    };
    Ok(FontDiffuserWeightReport {
        content_encoder_tensors: count_part("content_encoder.pth", 36)?,
        style_encoder_tensors: count_part("style_encoder.pth", 62)?,
        unet_tensors: count_part("unet.pth", 782)?,
    })
}

fn load_tensor_nhwc_from_ckpt(arch: &mut CheckpointArchive, name: &str) -> GenResult<Array> {
    let meta = arch
        .tensor_meta(name)
        .ok_or_else(|| GenError::WeightMismatch(format!("missing tensor {name:?}")))?
        .clone();
    if meta.dtype != DType::Float32 {
        return Err(GenError::WeightMismatch(format!(
            "tensor {name:?} expected f32, got {}",
            meta.dtype.name()
        )));
    }
    if meta.shape.len() == 4 {
        let raw = arch.read_tensor_f32(name)?;
        let (o, c, kh, kw) = (meta.shape[0], meta.shape[1], meta.shape[2], meta.shape[3]);
        let nhwc = nchw_to_nhwc_f32(&raw, o, c, kh, kw);
        Ok(Array::from_f32(&nhwc, &[o, kh, kw, c])?)
    } else {
        Ok(arch.load_array(name)?)
    }
}

fn load_tensor_nhwc_from_st(asset: &SafetensorsAsset, name: &str, already_nhwc: bool) -> GenResult<Array> {
    let meta = asset
        .tensor_meta(name)
        .ok_or_else(|| GenError::WeightMismatch(format!("missing tensor {name:?}")))?;
    if meta.dtype != DType::Float32 {
        return Err(GenError::WeightMismatch(format!(
            "tensor {name:?} expected f32, got {}",
            meta.dtype.name()
        )));
    }
    if meta.shape.len() == 4 && !already_nhwc {
        let bytes = asset.read_tensor_bytes(name)?;
        let raw: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        let (o, c, kh, kw) = (meta.shape[0], meta.shape[1], meta.shape[2], meta.shape[3]);
        let nhwc = nchw_to_nhwc_f32(&raw, o, c, kh, kw);
        Ok(Array::from_f32(&nhwc, &[o, kh, kw, c])?)
    } else {
        Ok(asset.load_array(name)?)
    }
}

struct Weights {
    map: BTreeMap<String, Array>,
}

impl Weights {
    fn get(&self, key: &str) -> GenResult<Array> {
        self.map
            .get(key)
            .cloned()
            .ok_or_else(|| GenError::WeightMismatch(format!("missing FontDiffuser weight {key:?}")))
    }

    fn conv(&self, prefix: &str, pad: i32, stride: i32) -> GenResult<Conv2d> {
        Ok(Conv2d {
            w: self.get(&format!("{prefix}.weight"))?,
            b: self.get(&format!("{prefix}.bias"))?,
            pad,
            stride,
        })
    }

    fn sn_conv(&self, prefix: &str, pad: i32) -> GenResult<SnConv2d> {
        Ok(SnConv2d {
            w: self.get(&format!("{prefix}.weight"))?,
            b: self.get(&format!("{prefix}.bias"))?,
            u0: self.get(&format!("{prefix}.u0"))?,
            pad,
        })
    }

    fn lin(&self, prefix: &str, bias: bool) -> GenResult<Linear> {
        Ok(Linear {
            w: self.get(&format!("{prefix}.weight"))?,
            b: if bias {
                Some(self.get(&format!("{prefix}.bias"))?)
            } else {
                None
            },
        })
    }

    fn gn(&self, prefix: &str, groups: usize, eps: f32) -> GenResult<GroupNorm> {
        Ok(GroupNorm {
            w: self.get(&format!("{prefix}.weight"))?,
            b: self.get(&format!("{prefix}.bias"))?,
            groups,
            eps,
        })
    }

    fn ln(&self, prefix: &str, eps: f32) -> GenResult<LayerNorm> {
        Ok(LayerNorm {
            w: self.get(&format!("{prefix}.weight"))?,
            b: self.get(&format!("{prefix}.bias"))?,
            eps,
        })
    }
}

struct Conv2d {
    w: Array,
    b: Array,
    pad: i32,
    stride: i32,
}
impl Conv2d {
    fn fwd(&self, x: &Array) -> GenResult<Array> {
        Ok(x.conv2d(
            &self.w,
            (self.stride, self.stride),
            (self.pad, self.pad),
            (1, 1),
            1,
        )?
        .add(&self.b)?)
    }
}

struct SnConv2d {
    w: Array,
    b: Array,
    u0: Array,
    pad: i32,
}
impl SnConv2d {
    fn fwd(&self, x: &Array) -> GenResult<Array> {
        let cout = self.w.shape()[0];
        let total = self.w.size();
        let w_flat = self.w.reshape(&[cout, total / cout])?;
        let eps = Array::scalar_f32(1e-12)?;
        let norm_row = |t: &Array| -> GenResult<Array> {
            let n = t.square()?.sum_axis(1, true)?.sqrt()?.maximum(&eps)?;
            Ok(t.div(&n)?)
        };
        let v = norm_row(&self.u0.matmul(&w_flat)?)?.stop_gradient()?;
        let wt = w_flat.swapaxes(-1, -2)?;
        let vw = v.matmul(&wt)?;
        let u = norm_row(&vw)?.stop_gradient()?;
        let sigma = vw.matmul(&u.swapaxes(-1, -2)?)?.reshape(&[])?;
        let w_eff = self.w.div(&sigma)?;
        Ok(x.conv2d(&w_eff, (1, 1), (self.pad, self.pad), (1, 1), 1)?
            .add(&self.b)?)
    }
}

struct Linear {
    w: Array,
    b: Option<Array>,
}
impl Linear {
    fn fwd(&self, x: &Array) -> GenResult<Array> {
        Ok(x.linear(&self.w, self.b.as_ref())?)
    }
}

struct GroupNorm {
    w: Array,
    b: Array,
    groups: usize,
    eps: f32,
}
impl GroupNorm {
    fn fwd(&self, x: &Array) -> GenResult<Array> {
        Ok(x.group_norm(self.groups, Some(&self.w), Some(&self.b), self.eps)?)
    }
}

struct LayerNorm {
    w: Array,
    b: Array,
    eps: f32,
}
impl LayerNorm {
    fn fwd(&self, x: &Array) -> GenResult<Array> {
        Ok(x.layer_norm(Some(&self.w), Some(&self.b), self.eps)?)
    }
}

fn instance_norm(x: &Array, eps: f32) -> GenResult<Array> {
    let mean = x.mean_axes(&[1, 2], true)?;
    let diff = x.sub(&mean)?;
    let var = diff.square()?.mean_axes(&[1, 2], true)?;
    Ok(diff.mul(&var.add(&Array::scalar_f32(eps)?)?.rsqrt()?)?)
}

fn upsample_nearest_2x(x: &Array) -> GenResult<Array> {
    let s = x.shape();
    let (b, h, w, c) = (s[0], s[1], s[2], s[3]);
    Ok(x.reshape(&[b, h, 1, w, 1, c])?
        .broadcast_to(&[b, h, 2, w, 2, c])?
        .reshape(&[b, h * 2, w * 2, c])?)
}

fn floor_i32(x: &Array) -> GenResult<Array> {
    let trunc = x.astype(DType::Int32)?;
    let adj = trunc.astype(DType::Float32)?.greater(x)?.astype(DType::Int32)?;
    Ok(trunc.sub(&adj)?)
}

/// Pure-MLX deformable convolution v1 matching `fdmlx/deform.py` (`k=3, pad=1, stride=1`).
fn deform_conv2d(x: &Array, offset: &Array, weight: &Array, bias: &Array) -> GenResult<Array> {
    let xs = x.shape();
    let (b, h, w, c) = (xs[0], xs[1], xs[2], xs[3]);
    let ws = weight.shape();
    let (co, kh, kw) = (ws[0], ws[1], ws[2]);
    let k = kh * kw;
    let os = offset.shape();
    let (ho, wo) = (os[1], os[2]);

    let tap_y: Vec<f32> = (0..k).map(|i| (i / kw) as f32).collect();
    let tap_x: Vec<f32> = (0..k).map(|i| (i % kw) as f32).collect();
    let mut base_y_vec = vec![0.0f32; ho * wo * k];
    let mut base_x_vec = vec![0.0f32; ho * wo * k];
    for iy in 0..ho {
        for ix in 0..wo {
            for t in 0..k {
                let idx = (iy * wo + ix) * k + t;
                base_y_vec[idx] = iy as f32 - 1.0 + tap_y[t];
                base_x_vec[idx] = ix as f32 - 1.0 + tap_x[t];
            }
        }
    }
    let base_y = Array::from_f32(&base_y_vec, &[1, ho, wo, k])?;
    let base_x = Array::from_f32(&base_x_vec, &[1, ho, wo, k])?;
    let off = offset.reshape(&[b, ho, wo, k, 2])?;
    let off_parts = off.split(2, -1)?;
    let py = base_y.add(&off_parts[0].squeeze_axis(-1)?)?;
    let px = base_x.add(&off_parts[1].squeeze_axis(-1)?)?;

    let y0 = floor_i32(&py)?;
    let x0 = floor_i32(&px)?;
    let fy = py.sub(&y0.astype(DType::Float32)?)?;
    let fx = px.sub(&x0.astype(DType::Float32)?)?;
    let one = Array::scalar_f32(1.0)?;
    let o_fy = one.sub(&fy)?;
    let o_fx = one.sub(&fx)?;

    let zero_i = Array::zeros(&[1], DType::Int32)?;
    let h_lim = Array::from_i32(&[(h - 1) as i32], &[1])?;
    let w_lim = Array::from_i32(&[(w - 1) as i32], &[1])?;
    let h_i = Array::from_i32(&[h as i32], &[1])?;
    let w_i = Array::from_i32(&[w as i32], &[1])?;
    let flat = x.reshape(&[b, h * w, c])?;
    let zero_f = Array::scalar_f32(0.0)?;
    let n_pts = ho * wo * k;

    let corners = [
        (0i32, 0i32, o_fy.mul(&o_fx)?),
        (0i32, 1i32, o_fy.mul(&fx)?),
        (1i32, 0i32, fy.mul(&o_fx)?),
        (1i32, 1i32, fy.mul(&fx)?),
    ];

    let mut cols: Option<Array> = None;
    for (dy, dx, cw) in corners {
        let yy = y0.add(&Array::from_i32(&[dy], &[1])?)?;
        let xx = x0.add(&Array::from_i32(&[dx], &[1])?)?;
        let inside = yy
            .greater_equal(&zero_i)?
            .logical_and(&yy.less(&h_i)?)?
            .logical_and(&xx.greater_equal(&zero_i)?)?
            .logical_and(&xx.less(&w_i)?)?;
        let idx = yy
            .clip(Some(&zero_i), Some(&h_lim))?
            .mul(&w_i)?
            .add(&xx.clip(Some(&zero_i), Some(&w_lim))?)?
            .reshape(&[b, n_pts, 1])?
            .broadcast_to(&[b, n_pts, c])?;
        let gathered = flat.take_along_axis(&idx, 1)?;
        let weight_b = Array::where_cond(&inside, &cw, &zero_f)?.reshape(&[b, n_pts, 1])?;
        let term = gathered.mul(&weight_b)?;
        cols = Some(match cols {
            Some(acc) => acc.add(&term)?,
            None => term,
        });
    }
    let cols_2d = cols.expect("4 corners").reshape(&[b, ho * wo, k * c])?;
    let w_mat = weight.reshape(&[co, k * c])?.swapaxes(-1, -2)?;
    Ok(cols_2d.matmul(&w_mat)?.add(bias)?.reshape(&[b, ho, wo, co])?)
}

struct DBlock {
    preactivation: bool,
    conv1: SnConv2d,
    conv2: SnConv2d,
    conv_sc: SnConv2d,
}
impl DBlock {
    fn load(w: &Weights, p: &str, preactivation: bool) -> GenResult<Self> {
        Ok(Self {
            preactivation,
            conv1: w.sn_conv(&format!("{p}.conv1"), 1)?,
            conv2: w.sn_conv(&format!("{p}.conv2"), 1)?,
            conv_sc: w.sn_conv(&format!("{p}.conv_sc"), 0)?,
        })
    }
    fn fwd(&self, x: &Array) -> GenResult<Array> {
        let h_in = if self.preactivation { x.relu()? } else { x.clone() };
        let h = self.conv2.fwd(&self.conv1.fwd(&h_in)?.relu()?)?.avg_pool2d((2, 2), (2, 2), (0, 0))?;
        let sc = if self.preactivation {
            self.conv_sc.fwd(x)?.avg_pool2d((2, 2), (2, 2), (0, 0))?
        } else {
            self.conv_sc.fwd(&x.avg_pool2d((2, 2), (2, 2), (0, 0))?)?
        };
        Ok(h.add(&sc)?)
    }
}

struct CrossAttn {
    heads: usize,
    scale: f32,
    to_q: Linear,
    to_k: Linear,
    to_v: Linear,
    to_out: Linear,
}
impl CrossAttn {
    fn load(w: &Weights, p: &str, heads: usize, dim_head: usize) -> GenResult<Self> {
        Ok(Self {
            heads,
            scale: (dim_head as f32).powf(-0.5),
            to_q: w.lin(&format!("{p}.to_q"), false)?,
            to_k: w.lin(&format!("{p}.to_k"), false)?,
            to_v: w.lin(&format!("{p}.to_v"), false)?,
            to_out: w.lin(&format!("{p}.to_out.0"), true)?,
        })
    }
    fn fwd(&self, x: &Array, context: Option<&Array>) -> GenResult<Array> {
        let ctx = context.unwrap_or(x);
        let q = self.to_q.fwd(x)?;
        let k = self.to_k.fwd(ctx)?;
        let v = self.to_v.fwd(ctx)?;
        let qs = q.shape();
        let (b, l, d) = (qs[0], qs[1], qs[2]);
        let lk = k.shape()[1];
        let hd = d / self.heads;
        let q = q.reshape(&[b, l, self.heads, hd])?.transpose_axes(&[0, 2, 1, 3])?;
        let k = k.reshape(&[b, lk, self.heads, hd])?.transpose_axes(&[0, 2, 1, 3])?;
        let v = v.reshape(&[b, lk, self.heads, hd])?.transpose_axes(&[0, 2, 1, 3])?;
        let out = Array::scaled_dot_product_attention(&q, &k, &v, self.scale, -1, "", None, None, false)?
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, l, d])?;
        self.to_out.fwd(&out)
    }
}

struct FeedForward {
    proj: Linear,
    out: Linear,
}
impl FeedForward {
    fn load(w: &Weights, p: &str) -> GenResult<Self> {
        Ok(Self {
            proj: w.lin(&format!("{p}.net.0.proj"), true)?,
            out: w.lin(&format!("{p}.net.2"), true)?,
        })
    }
    fn fwd(&self, x: &Array) -> GenResult<Array> {
        let parts = self.proj.fwd(x)?.split(2, -1)?;
        self.out.fwd(&parts[0].mul(&parts[1].gelu()?)?)
    }
}

struct SpatialTransformer {
    norm: GroupNorm,
    proj_in: Conv2d,
    norm1: LayerNorm,
    norm2: LayerNorm,
    norm3: LayerNorm,
    attn1: CrossAttn,
    attn2: CrossAttn,
    ff: FeedForward,
    proj_out: Conv2d,
}
impl SpatialTransformer {
    fn load(w: &Weights, p: &str, ch: usize) -> GenResult<Self> {
        let bp = format!("{p}.transformer_blocks.0");
        Ok(Self {
            norm: w.gn(&format!("{p}.norm"), 32, 1e-6)?,
            proj_in: w.conv(&format!("{p}.proj_in"), 0, 1)?,
            norm1: w.ln(&format!("{bp}.norm1"), 1e-5)?,
            norm2: w.ln(&format!("{bp}.norm2"), 1e-5)?,
            norm3: w.ln(&format!("{bp}.norm3"), 1e-5)?,
            attn1: CrossAttn::load(w, &format!("{bp}.attn1"), 1, ch)?,
            attn2: CrossAttn::load(w, &format!("{bp}.attn2"), 1, ch)?,
            ff: FeedForward::load(w, &format!("{bp}.ff"))?,
            proj_out: w.conv(&format!("{p}.proj_out"), 0, 1)?,
        })
    }
    fn fwd(&self, x: &Array, context: &Array) -> GenResult<Array> {
        let s = x.shape();
        let (b, h, w, c) = (s[0], s[1], s[2], s[3]);
        let mut t = self.proj_in.fwd(&self.norm.fwd(x)?)?.reshape(&[b, h * w, c])?;
        t = t.add(&self.attn1.fwd(&self.norm1.fwd(&t)?, None)?)?;
        t = t.add(&self.attn2.fwd(&self.norm2.fwd(&t)?, Some(context))?)?;
        t = t.add(&self.ff.fwd(&self.norm3.fwd(&t)?)?)?;
        Ok(self.proj_out.fwd(&t.reshape(&[b, h, w, c])?)?.add(x)?)
    }
}

struct ChannelAttnBlock {
    norm1: GroupNorm,
    conv1: Conv2d,
    se_fc0: Linear,
    se_fc2: Linear,
    norm3: GroupNorm,
    down_channel: Conv2d,
}
impl ChannelAttnBlock {
    fn load(w: &Weights, p: &str) -> GenResult<Self> {
        Ok(Self {
            norm1: w.gn(&format!("{p}.norm1"), 32, 1e-6)?,
            conv1: w.conv(&format!("{p}.conv1"), 0, 1)?,
            se_fc0: w.lin(&format!("{p}.se_channel_attn.fc.0"), false)?,
            se_fc2: w.lin(&format!("{p}.se_channel_attn.fc.2"), false)?,
            norm3: w.gn(&format!("{p}.norm3"), 32, 1e-6)?,
            down_channel: w.conv(&format!("{p}.down_channel"), 0, 1)?,
        })
    }
    fn fwd(&self, x: &Array, content: &Array) -> GenResult<Array> {
        let cat = Array::concatenate(&[x.clone(), content.clone()], -1)?;
        let h = self.conv1.fwd(&self.norm1.fwd(&cat)?.silu()?)?;
        let y = self.se_fc2.fwd(&self.se_fc0.fwd(&h.mean_axes(&[1, 2], false)?)?.silu()?)?.sigmoid()?;
        let c = h.shape()[3];
        let b = h.shape()[0];
        let se = h.mul(&y.reshape(&[b, 1, 1, c])?)?.add(&cat)?;
        self.down_channel.fwd(&self.norm3.fwd(&se)?.silu()?)
    }
}

struct OffsetRefStrucInter {
    style_proj_in: Conv2d,
    gnorm_s: GroupNorm,
    ln_s: LayerNorm,
    content_proj_in: Conv2d,
    gnorm_c: GroupNorm,
    ln_c: LayerNorm,
    cross_attn: CrossAttn,
    ff: FeedForward,
    ln_ff: LayerNorm,
    gnorm_out: GroupNorm,
    proj_out: Conv2d,
}
impl OffsetRefStrucInter {
    fn load(w: &Weights, p: &str, res_ch: usize) -> GenResult<Self> {
        Ok(Self {
            style_proj_in: w.conv(&format!("{p}.style_proj_in"), 0, 1)?,
            gnorm_s: w.gn(&format!("{p}.gnorm_s"), 32, 1e-6)?,
            ln_s: w.ln(&format!("{p}.ln_s"), 1e-5)?,
            content_proj_in: w.conv(&format!("{p}.content_proj_in"), 0, 1)?,
            gnorm_c: w.gn(&format!("{p}.gnorm_c"), 32, 1e-6)?,
            ln_c: w.ln(&format!("{p}.ln_c"), 1e-5)?,
            cross_attn: CrossAttn::load(w, &format!("{p}.cross_attention"), 1, res_ch)?,
            ff: FeedForward::load(w, &format!("{p}.ff"))?,
            ln_ff: w.ln(&format!("{p}.ln_ff"), 1e-5)?,
            gnorm_out: w.gn(&format!("{p}.gnorm_out"), 32, 1e-6)?,
            proj_out: w.conv(&format!("{p}.proj_out"), 0, 1)?,
        })
    }
    fn fwd(&self, res: &Array, style: &Array) -> GenResult<Array> {
        let rs = res.shape();
        let (b, h, w, cr) = (rs[0], rs[1], rs[2], rs[3]);
        let cs = style.shape()[3];
        let s = self.ln_s.fwd(&self.style_proj_in.fwd(&self.gnorm_s.fwd(style)?)?.reshape(&[b, h * w, cs])?)?;
        let c = self.ln_c.fwd(&self.content_proj_in.fwd(&self.gnorm_c.fwd(res)?)?.reshape(&[b, h * w, cr])?)?;
        let attn = self.cross_attn.fwd(&s, Some(&c))?;
        let out = self.ff.fwd(&self.ln_ff.fwd(&attn)?)?.add(&attn)?;
        self.proj_out.fwd(&self.gnorm_out.fwd(&out.reshape(&[b, h, w, cs])?)?)
    }
}

struct ResnetBlock2D {
    norm1: GroupNorm,
    conv1: Conv2d,
    temb_proj: Linear,
    norm2: GroupNorm,
    conv2: Conv2d,
    shortcut: Option<Conv2d>,
}
impl ResnetBlock2D {
    fn load(w: &Weights, p: &str, has_shortcut: bool) -> GenResult<Self> {
        Ok(Self {
            norm1: w.gn(&format!("{p}.norm1"), 32, 1e-5)?,
            conv1: w.conv(&format!("{p}.conv1"), 1, 1)?,
            temb_proj: w.lin(&format!("{p}.time_emb_proj"), true)?,
            norm2: w.gn(&format!("{p}.norm2"), 32, 1e-5)?,
            conv2: w.conv(&format!("{p}.conv2"), 1, 1)?,
            shortcut: if has_shortcut {
                Some(w.conv(&format!("{p}.conv_shortcut"), 0, 1)?)
            } else {
                None
            },
        })
    }
    fn fwd(&self, x: &Array, temb: &Array) -> GenResult<Array> {
        let mut h = self.conv1.fwd(&self.norm1.fwd(x)?.silu()?)?;
        let b = temb.shape()[0];
        let c = h.shape()[3];
        let tb = self.temb_proj.fwd(&temb.silu()?)?.reshape(&[b, 1, 1, c])?;
        h = h.add(&tb)?;
        h = self.conv2.fwd(&self.norm2.fwd(&h)?.silu()?)?;
        let res = match &self.shortcut {
            Some(sc) => sc.fwd(x)?,
            None => x.clone(),
        };
        Ok(res.add(&h)?)
    }
}

struct DeformConv {
    w: Array,
    b: Array,
}

struct McaDownBlock {
    cas: Vec<ChannelAttnBlock>,
    resnets: Vec<ResnetBlock2D>,
    sas: Vec<SpatialTransformer>,
    down: Conv2d,
}

struct StyleRsiUpBlock {
    offsets: Vec<OffsetRefStrucInter>,
    dcns: Vec<DeformConv>,
    resnets: Vec<ResnetBlock2D>,
    attns: Vec<SpatialTransformer>,
    up: Conv2d,
    index: usize,
}

struct PlainDownBlock {
    resnets: Vec<ResnetBlock2D>,
    down: Option<Conv2d>,
}

struct PlainUpBlock {
    resnets: Vec<ResnetBlock2D>,
    up: Option<Conv2d>,
}

struct FontDiffuserCond {
    style_tokens: Array,
    content: [Array; 4], // index 1..=3 used
    style_structure: Vec<Array>,
}

/// Pure-Rust MLX `FontDiffuser` (non-commercial research only).
pub struct FontDiffuser {
    content_blocks: [DBlock; 3],
    style_blocks: [DBlock; 5],
    style_last: Conv2d,
    // UNet
    conv_in: Conv2d,
    time_l1: Linear,
    time_l2: Linear,
    down0: PlainDownBlock,
    down1: McaDownBlock,
    down2: McaDownBlock,
    down3: PlainDownBlock,
    mid_r0: ResnetBlock2D,
    mid_ca: ChannelAttnBlock,
    mid_r1: ResnetBlock2D,
    mid_sa: SpatialTransformer,
    up0: PlainUpBlock,
    up1: StyleRsiUpBlock,
    up2: StyleRsiUpBlock,
    up3: PlainUpBlock,
    conv_norm_out: GroupNorm,
    conv_out: Conv2d,
    scheduler: DpmSolverMultistepScheduler,
}

impl FontDiffuser {
    /// Load official PyTorch `.pth` checkpoints (`content_encoder.pth`, `style_encoder.pth`, `unet.pth`)
    /// via `llmfont_mlx::CheckpointArchive`, converting 4D conv weights NCHW -> NHWC.
    pub fn from_checkpoint_dir(ckpt_dir: impl AsRef<Path>) -> GenResult<Self> {
        let dir = ckpt_dir.as_ref();
        let mut map = BTreeMap::new();
        for (part, file) in [
            ("content_encoder", "content_encoder.pth"),
            ("style_encoder", "style_encoder.pth"),
            ("unet", "unet.pth"),
        ] {
            let mut arch = CheckpointArchive::open(dir.join(file))?;
            let names: Vec<String> = arch.tensor_names().into_iter().map(ToOwned::to_owned).collect();
            for name in names {
                let arr = load_tensor_nhwc_from_ckpt(&mut arch, &name)?;
                map.insert(format!("{part}.{name}"), arr);
            }
        }
        Self::from_weights(Weights { map })
    }

    /// Load a cached combined `.safetensors` file (transposing NCHW conv weights unless
    /// metadata `layout == "nhwc"`).
    pub fn from_safetensors(asset: &SafetensorsAsset) -> GenResult<Self> {
        let already_nhwc = asset.metadata().get("layout").map(String::as_str) == Some("nhwc");
        let mut map = BTreeMap::new();
        for name in asset.tensor_names() {
            let arr = load_tensor_nhwc_from_st(asset, name, already_nhwc)?;
            map.insert(name.to_string(), arr);
        }
        Self::from_weights(Weights { map })
    }

    fn from_weights(w: Weights) -> GenResult<Self> {
        let load_mca = |idx: usize, cout: usize| -> GenResult<McaDownBlock> {
            let p = format!("unet.down_blocks.{idx}");
            let mut cas = Vec::new();
            let mut resnets = Vec::new();
            let mut sas = Vec::new();
            for i in 0..2 {
                cas.push(ChannelAttnBlock::load(&w, &format!("{p}.content_attentions.{i}"))?);
                resnets.push(ResnetBlock2D::load(&w, &format!("{p}.resnets.{i}"), i == 0)?);
                sas.push(SpatialTransformer::load(&w, &format!("{p}.style_attentions.{i}"), cout)?);
            }
            Ok(McaDownBlock {
                cas,
                resnets,
                sas,
                down: w.conv(&format!("{p}.downsamplers.0.conv"), 1, 2)?,
            })
        };

        let load_rsi = |idx: usize, cout: usize, skip_chs: [usize; 3]| -> GenResult<StyleRsiUpBlock> {
            let p = format!("unet.up_blocks.{idx}");
            let mut offsets = Vec::new();
            let mut dcns = Vec::new();
            let mut resnets = Vec::new();
            let mut attns = Vec::new();
            for (i, &sc) in skip_chs.iter().enumerate() {
                offsets.push(OffsetRefStrucInter::load(&w, &format!("{p}.sc_interpreter_offsets.{i}"), sc)?);
                dcns.push(DeformConv {
                    w: w.get(&format!("{p}.dcn_deforms.{i}.weight"))?,
                    b: w.get(&format!("{p}.dcn_deforms.{i}.bias"))?,
                });
                resnets.push(ResnetBlock2D::load(&w, &format!("{p}.resnets.{i}"), true)?);
                attns.push(SpatialTransformer::load(&w, &format!("{p}.attentions.{i}"), cout)?);
            }
            Ok(StyleRsiUpBlock {
                offsets,
                dcns,
                resnets,
                attns,
                up: w.conv(&format!("{p}.upsamplers.0.conv"), 1, 1)?,
                index: idx,
            })
        };

        Ok(Self {
            content_blocks: [
                DBlock::load(&w, "content_encoder.blocks.0.0", false)?,
                DBlock::load(&w, "content_encoder.blocks.1.0", true)?,
                DBlock::load(&w, "content_encoder.blocks.2.0", true)?,
            ],
            style_blocks: [
                DBlock::load(&w, "style_encoder.blocks.0.0", false)?,
                DBlock::load(&w, "style_encoder.blocks.1.0", true)?,
                DBlock::load(&w, "style_encoder.blocks.2.0", true)?,
                DBlock::load(&w, "style_encoder.blocks.3.0", true)?,
                DBlock::load(&w, "style_encoder.blocks.4.0", true)?,
            ],
            style_last: w.conv("style_encoder.blocks.5.2", 0, 1)?,
            conv_in: w.conv("unet.conv_in", 1, 1)?,
            time_l1: w.lin("unet.time_embedding.linear_1", true)?,
            time_l2: w.lin("unet.time_embedding.linear_2", true)?,
            down0: PlainDownBlock {
                resnets: vec![
                    ResnetBlock2D::load(&w, "unet.down_blocks.0.resnets.0", false)?,
                    ResnetBlock2D::load(&w, "unet.down_blocks.0.resnets.1", false)?,
                ],
                down: Some(w.conv("unet.down_blocks.0.downsamplers.0.conv", 1, 2)?),
            },
            down1: load_mca(1, 128)?,
            down2: load_mca(2, 256)?,
            down3: PlainDownBlock {
                resnets: vec![
                    ResnetBlock2D::load(&w, "unet.down_blocks.3.resnets.0", true)?,
                    ResnetBlock2D::load(&w, "unet.down_blocks.3.resnets.1", false)?,
                ],
                down: None,
            },
            mid_r0: ResnetBlock2D::load(&w, "unet.mid_block.resnets.0", false)?,
            mid_ca: ChannelAttnBlock::load(&w, "unet.mid_block.content_attentions.0")?,
            mid_r1: ResnetBlock2D::load(&w, "unet.mid_block.resnets.1", false)?,
            mid_sa: SpatialTransformer::load(&w, "unet.mid_block.style_attentions.0", 512)?,
            up0: PlainUpBlock {
                resnets: vec![
                    ResnetBlock2D::load(&w, "unet.up_blocks.0.resnets.0", true)?,
                    ResnetBlock2D::load(&w, "unet.up_blocks.0.resnets.1", true)?,
                    ResnetBlock2D::load(&w, "unet.up_blocks.0.resnets.2", true)?,
                ],
                up: Some(w.conv("unet.up_blocks.0.upsamplers.0.conv", 1, 1)?),
            },
            up1: load_rsi(1, 256, [256, 256, 128])?,
            up2: load_rsi(2, 128, [128, 128, 64])?,
            up3: PlainUpBlock {
                resnets: vec![
                    ResnetBlock2D::load(&w, "unet.up_blocks.3.resnets.0", true)?,
                    ResnetBlock2D::load(&w, "unet.up_blocks.3.resnets.1", true)?,
                    ResnetBlock2D::load(&w, "unet.up_blocks.3.resnets.2", true)?,
                ],
                up: None,
            },
            conv_norm_out: w.gn("unet.conv_norm_out", 32, 1e-5)?,
            conv_out: w.conv("unet.conv_out", 1, 1)?,
            scheduler: DpmSolverMultistepScheduler::new_ddpm_scaled_linear(1000),
        })
    }

    fn encode_content(&self, x: &Array) -> GenResult<Vec<Array>> {
        let mut feats = vec![x.clone()];
        let mut h = x.clone();
        for blk in &self.content_blocks {
            h = blk.fwd(&h)?;
            feats.push(h.clone());
        }
        feats.push(h);
        Ok(feats)
    }

    fn encode_style(&self, x: &Array) -> GenResult<Array> {
        let mut h = x.clone();
        for blk in &self.style_blocks {
            h = blk.fwd(&h)?;
        }
        // Released FontDiffuser weights apply the last (InstanceNorm, ReLU, 1x1 Conv) twice.
        let last = |t: &Array| -> GenResult<Array> { self.style_last.fwd(&instance_norm(t, 1e-5)?.relu()?) };
        let h = last(&h)?;
        let h = last(&h)?;
        let b = h.shape()[0];
        let c = h.shape()[3];
        Ok(h.reshape(&[b, h.shape()[1] * h.shape()[2], c])?)
    }

    fn encode(&self, content: &Array, style: &Array) -> GenResult<FontDiffuserCond> {
        let style_tokens = self.encode_style(style)?;
        let c_feats = self.encode_content(content)?;
        let sc_feats = self.encode_content(style)?;
        Ok(FontDiffuserCond {
            style_tokens,
            content: [
                c_feats[0].clone(),
                c_feats[1].clone(),
                c_feats[2].clone(),
                c_feats[3].clone(),
            ],
            style_structure: sc_feats,
        })
    }

    fn unet_forward(&self, x: &Array, t_vals: &[f32], cond: &FontDiffuserCond) -> GenResult<Array> {
        let t_sin = timestep_sinusoidal_embedding(t_vals, 64, true, 0.0, 10_000.0)?;
        let temb = self
            .time_l2
            .fwd(&self.time_l1.fwd(&Array::from_f32(&t_sin, &[t_vals.len(), 64])?)?.silu()?)?;

        let mut h = self.conv_in.fwd(x)?;
        let mut skips = vec![h.clone()];

        for r in &self.down0.resnets {
            h = r.fwd(&h, &temb)?;
            skips.push(h.clone());
        }
        if let Some(d) = &self.down0.down {
            h = d.fwd(&h)?;
            skips.push(h.clone());
        }

        for blk in [&self.down1, &self.down2] {
            let c_idx = if std::ptr::eq(blk, &self.down1) { 1 } else { 2 };
            for i in 0..2 {
                h = blk.cas[i].fwd(&h, &cond.content[c_idx])?;
                h = blk.resnets[i].fwd(&h, &temb)?;
                h = blk.sas[i].fwd(&h, &cond.style_tokens)?;
                skips.push(h.clone());
            }
            h = blk.down.fwd(&h)?;
            skips.push(h.clone());
        }

        for r in &self.down3.resnets {
            h = r.fwd(&h, &temb)?;
            skips.push(h.clone());
        }

        h = self.mid_r0.fwd(&h, &temb)?;
        h = self.mid_ca.fwd(&h, &cond.content[3])?;
        h = self.mid_r1.fwd(&h, &temb)?;
        h = self.mid_sa.fwd(&h, &cond.style_tokens)?;

        let pop3 = |sk: &mut Vec<Array>| -> [Array; 3] {
            let s0 = sk.pop().expect("skip 0");
            let s1 = sk.pop().expect("skip 1");
            let s2 = sk.pop().expect("skip 2");
            [s0, s1, s2]
        };

        let s = pop3(&mut skips);
        for (i, r) in self.up0.resnets.iter().enumerate() {
            h = r.fwd(&Array::concatenate(&[h, s[i].clone()], -1)?, &temb)?;
        }
        if let Some(u) = &self.up0.up {
            h = u.fwd(&upsample_nearest_2x(&h)?)?;
        }

        for blk in [&self.up1, &self.up2] {
            let s = pop3(&mut skips);
            let ref_idx = cond.style_structure.len() - blk.index - 2;
            let ref_feat = &cond.style_structure[ref_idx];
            for i in 0..3 {
                let offset = blk.offsets[i].fwd(&s[i], ref_feat)?;
                let deformed = deform_conv2d(&s[i], &offset, &blk.dcns[i].w, &blk.dcns[i].b)?;
                h = Array::concatenate(&[h, deformed], -1)?;
                h = blk.resnets[i].fwd(&h, &temb)?;
                h = blk.attns[i].fwd(&h, &cond.style_tokens)?;
            }
            h = blk.up.fwd(&upsample_nearest_2x(&h)?)?;
        }

        let s = pop3(&mut skips);
        for (i, r) in self.up3.resnets.iter().enumerate() {
            h = r.fwd(&Array::concatenate(&[h, s[i].clone()], -1)?, &temb)?;
        }
        self.conv_out.fwd(&self.conv_norm_out.fwd(&h)?.silu()?)
    }

    /// Generate a `96×96` grayscale bitmap (0 = black ink, 255 = white background) using
    /// DPM-Solver++ multistep sampling with classifier-free guidance.
    pub fn sample_96x96(
        &self,
        content_gray: &GrayBitmap,
        style_gray: &GrayBitmap,
        sampling: &FontDiffuserSamplingConfig,
    ) -> GenResult<GrayBitmap> {
        let content = bitmap_to_rgb_nhwc(content_gray)?;
        let style = bitmap_to_rgb_nhwc(style_gray)?;
        let white = Array::ones(&content.shape(), DType::Float32)?;
        let cond = self.encode(
            &Array::concatenate(&[white.clone(), content], 0)?,
            &Array::concatenate(&[white, style], 0)?,
        )?;
        eval_all(&[
            cond.style_tokens.clone(),
            cond.content[1].clone(),
            cond.content[2].clone(),
            cond.content[3].clone(),
            cond.style_structure[1].clone(),
            cond.style_structure[2].clone(),
        ])?;

        let key = Array::random_key(sampling.seed)?;
        let mut x = Array::random_normal(
            &[1, FONTDIFFUSER_IMAGE_SIZE, FONTDIFFUSER_IMAGE_SIZE, 3],
            DType::Float32,
            0.0,
            1.0,
            Some(&key),
        )?;

        let steps = sampling.num_inference_steps.max(1);
        let order = sampling.order.clamp(1, 2);
        let gs = Array::scalar_f32(sampling.guidance_scale)?;
        let t_total = self.scheduler.num_train_timesteps() as f64;
        let ts = self.scheduler.timesteps_uniform(steps);

        let x0_pred = |cur: &Array, t: f64| -> GenResult<Array> {
            let (alpha, sigma, _) = self.scheduler.coeffs(t);
            let t_label = ((t - 1.0 / t_total) * 1000.0) as f32;
            let eps_pair = self.unet_forward(
                &Array::concatenate(&[cur.clone(), cur.clone()], 0)?,
                &[t_label, t_label],
                &cond,
            )?;
            let parts = eps_pair.split(2, 0)?;
            let eps = parts[0].add(&gs.mul(&parts[1].sub(&parts[0])?)?)?;
            Ok(cur
                .sub(&eps.mul(&Array::scalar_f32(sigma as f32)?)?)?
                .div(&Array::scalar_f32(alpha as f32)?)?)
        };

        let mut prev_m = vec![x0_pred(&x, ts[0])?];
        let mut prev_t = vec![ts[0]];
        for (step, &t) in ts.iter().enumerate().take(steps + 1).skip(1) {
            let (alpha_t, sigma_t, lam_t) = self.scheduler.coeffs(t);
            let (_, sigma_p, lam_p) = self.scheduler.coeffs(*prev_t.last().expect("prev_t"));
            let h = lam_t - lam_p;
            let phi = (-h).exp_m1();
            let mut use_order = order.min(step);
            if steps < 10 {
                use_order = use_order.min(steps + 1 - step);
            }
            let c1 = Array::scalar_f32((sigma_t / sigma_p) as f32)?;
            let c2 = Array::scalar_f32((alpha_t * phi) as f32)?;
            let m_last = prev_m.last().expect("prev_m");
            x = if use_order == 1 {
                c1.mul(&x)?.sub(&c2.mul(m_last)?)?
            } else {
                let (_, _, lam_pp) = self.scheduler.coeffs(prev_t[prev_t.len() - 2]);
                let r0 = (lam_p - lam_pp) / h;
                let d1 = m_last
                    .sub(&prev_m[prev_m.len() - 2])?
                    .mul(&Array::scalar_f32((1.0 / r0) as f32)?)?;
                c1.mul(&x)?
                    .sub(&c2.mul(m_last)?)?
                    .sub(&Array::scalar_f32(0.5)?.mul(&c2)?.mul(&d1)?)?
            };
            if step < steps {
                prev_m.push(x0_pred(&x, t)?);
                prev_t.push(t);
                if prev_m.len() > order {
                    prev_m.remove(0);
                    prev_t.remove(0);
                }
            }
            eval_all(std::slice::from_ref(&x))?;
        }

        let zero = Array::scalar_f32(0.0)?;
        let one = Array::scalar_f32(1.0)?;
        let half = Array::scalar_f32(0.5)?;
        let img = x.mul(&half)?.add(&half)?.clip(Some(&zero), Some(&one))?;
        let vals = img.to_vec_f32()?;
        let mut gray = Vec::with_capacity(FONTDIFFUSER_IMAGE_SIZE * FONTDIFFUSER_IMAGE_SIZE);
        for rgb in vals.as_chunks::<3>().0 {
            let mean = (rgb[0] + rgb[1] + rgb[2]) / 3.0;
            gray.push((mean * 255.0).round().clamp(0.0, 255.0) as u8);
        }
        Ok(GrayBitmap {
            width: FONTDIFFUSER_IMAGE_SIZE as u32,
            height: FONTDIFFUSER_IMAGE_SIZE as u32,
            pixels: gray,
        })
    }

    /// End-to-end `FontDiffuser` generation returning a validated `CanonicalGlyph` with
    /// non-commercial license metadata stamped into `GlyphProvenance::Generated`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_glyph(
        &self,
        codepoint: char,
        content_gray: &GrayBitmap,
        style_gray: &GrayBitmap,
        sampling: &FontDiffuserSamplingConfig,
        repair_round: u8,
        geometric_cfg: &GeometricConfig,
        cleanup_cfg: &CleanupConfig,
        vectorize_hook: Option<FontDiffuserVectorizeHook<'_>>,
    ) -> GenResult<CanonicalGlyph> {
        let raster = self.sample_96x96(content_gray, style_gray, sampling)?;
        let refs = vec![
            format!("seed:{}", sampling.seed),
            format!("steps:{}", sampling.num_inference_steps),
            format!("cfg:{:.3}", sampling.guidance_scale),
            FONTDIFFUSER_LICENSE_NOTICE.to_string(),
        ];
        raster96_to_canonical_glyph(
            &raster,
            codepoint,
            refs,
            repair_round,
            geometric_cfg,
            cleanup_cfg,
            vectorize_hook,
        )
    }
}

fn bitmap_to_rgb_nhwc(bm: &GrayBitmap) -> GenResult<Array> {
    if bm.width != FONTDIFFUSER_IMAGE_SIZE as u32 || bm.height != FONTDIFFUSER_IMAGE_SIZE as u32 {
        return Err(GenError::InvalidConfig(format!(
            "FontDiffuser expects {}x{} bitmap, got {}x{}",
            FONTDIFFUSER_IMAGE_SIZE, FONTDIFFUSER_IMAGE_SIZE, bm.width, bm.height
        )));
    }
    let mut rgb = Vec::with_capacity(FONTDIFFUSER_IMAGE_SIZE * FONTDIFFUSER_IMAGE_SIZE * 3);
    for &p in &bm.pixels {
        let v = (f32::from(p) / 255.0) * 2.0 - 1.0;
        rgb.extend_from_slice(&[v, v, v]);
    }
    Ok(Array::from_f32(
        &rgb,
        &[1, FONTDIFFUSER_IMAGE_SIZE, FONTDIFFUSER_IMAGE_SIZE, 3],
    )?)
}

/// Route a `96×96` grayscale raster (0 = ink, 255 = white background) into a validated
/// `CanonicalGlyph` with `GlyphProvenance::Generated { model: "fontdiffuser", ... }` and
/// non-commercial license metadata.
pub fn raster96_to_canonical_glyph(
    raster: &GrayBitmap,
    codepoint: char,
    mut refs: Vec<String>,
    repair_round: u8,
    geometric_cfg: &GeometricConfig,
    cleanup_cfg: &CleanupConfig,
    vectorize_hook: Option<FontDiffuserVectorizeHook<'_>>,
) -> GenResult<CanonicalGlyph> {
    geometric_cfg.validate().map_err(|e| GenError::InvalidConfig(e.to_string()))?;
    let raw = match vectorize_hook {
        Some(hook) => hook(raster, codepoint, geometric_cfg)?,
        None => trace_binary_grid(raster, codepoint, 128)?,
    };
    if !refs.iter().any(|r| r.contains("non-commercial")) {
        refs.push(FONTDIFFUSER_LICENSE_NOTICE.to_string());
    }
    let glyph = cleanup_outline(
        &raw,
        GlyphProvenance::Generated {
            model: FONTDIFFUSER_MODEL_ID.to_string(),
            refs,
            repair_round,
        },
        MetricsPolicy::HanCentered1000,
        cleanup_cfg,
    )?;
    Ok(glyph)
}

/// Exact directed boundary-edge contour tracer over a dark-on-white grayscale bitmap.
/// Produces closed CW-outer / CCW-inner contours with zero crossings prior to `llmfont-pathops`.
fn trace_binary_grid(bm: &GrayBitmap, codepoint: char, threshold: u8) -> GenResult<RawOutline> {
    let w = bm.width as usize;
    let h = bm.height as usize;
    let is_ink = |x: isize, y: isize| -> bool {
        if x < 0 || y < 0 || x >= w as isize || y >= h as isize {
            false
        } else {
            bm.pixels[y as usize * w + x as usize] < threshold
        }
    };

    let mut outgoing: HashMap<(isize, isize), Vec<(isize, isize)>> = HashMap::new();
    for y in 0..h as isize {
        for x in 0..w as isize {
            if !is_ink(x, y) {
                continue;
            }
            if !is_ink(x, y - 1) {
                outgoing.entry((x, y)).or_default().push((x + 1, y));
            }
            if !is_ink(x + 1, y) {
                outgoing.entry((x + 1, y)).or_default().push((x + 1, y + 1));
            }
            if !is_ink(x, y + 1) {
                outgoing.entry((x + 1, y + 1)).or_default().push((x, y + 1));
            }
            if !is_ink(x - 1, y) {
                outgoing.entry((x, y + 1)).or_default().push((x, y));
            }
        }
    }

    let mut contours = Vec::new();
    let sx = CANONICAL_UPEM / w as f64;
    let sy = CANONICAL_UPEM / h as f64;
    let to_pt = |p: (isize, isize)| Point::new(p.0 as f64 * sx, CANONICAL_ASCENDER - p.1 as f64 * sy);

    while let Some((&start, _)) = outgoing.iter().find(|(_, v)| !v.is_empty()) {
        let mut loop_pts = vec![start];
        let mut prev = start;
        let mut curr = {
            let list = outgoing.get_mut(&start).expect("start");
            let next = list.pop().expect("edge");
            if list.is_empty() {
                outgoing.remove(&start);
            }
            next
        };
        while curr != start {
            loop_pts.push(curr);
            let dir = (curr.0 - prev.0, curr.1 - prev.1);
            let list = outgoing.get_mut(&curr).ok_or_else(|| {
                GenError::InvalidOutline("open boundary loop in FontDiffuser raster".into())
            })?;
            // Prefer right turn at saddle vertices (keeps loops simple).
            let pick = if list.len() > 1 {
                let right = (-dir.1, dir.0);
                list.iter()
                    .position(|&n| (n.0 - curr.0, n.1 - curr.1) == right)
                    .unwrap_or(list.len() - 1)
            } else {
                0
            };
            let next = list.swap_remove(pick);
            if list.is_empty() {
                outgoing.remove(&curr);
            }
            prev = curr;
            curr = next;
        }

        // Collapse collinear runs.
        let mut simplified = Vec::new();
        let n = loop_pts.len();
        for i in 0..n {
            let a = loop_pts[(i + n - 1) % n];
            let b = loop_pts[i];
            let c = loop_pts[(i + 1) % n];
            if (b.0 - a.0) * (c.1 - b.1) != (b.1 - a.1) * (c.0 - b.0) {
                simplified.push(to_pt(b));
            }
        }
        if simplified.len() >= 3 {
            let m = simplified.len();
            let segs = (0..m)
                .map(|i| CubicSegment::from_line(simplified[i], simplified[(i + 1) % m]))
                .collect();
            contours.push(CubicContour::new(segs));
        }
    }

    if contours.is_empty() {
        return Err(GenError::InvalidOutline(
            "FontDiffuser raster contained no foreground ink contours".into(),
        ));
    }
    Ok(RawOutline::new(
        Some(codepoint),
        contours,
        FillRule::NonZero,
        Some(HAN_ADVANCE_WIDTH),
    ))
}

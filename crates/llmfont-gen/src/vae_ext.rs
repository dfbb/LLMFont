//! Stage 2: Rust+MLX `FVF-VAE` `512`/`1024` extension, resumable fine-tuning (autograd + AdamW),
//! and mandatory 3-part frozen `FlowVecFont-REF/XL` promotion gate.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use llmfont_core::{rasterize_outline, CanonicalGlyph, KangxiSvgIndex, RasterOptions};
use llmfont_mlx::{
    eval_all, memory_stats, value_and_grad, write_safetensors_atomic, AdamW, AdamWConfig,
    AdamWParamSnapshot, AdamWStateSnapshot, Array, DType, MemoryBackoffConfig,
    MemoryPressureController, SafetensorsAsset, SafetensorsTensorWrite, TensorSource,
};
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::codec::{decode_fvf_tokens, encode_outline, CodecConfig, ElementType};
use crate::compress::outlines_preserve_topology;
use crate::error::{GenError, GenResult};
use crate::flow::{FlowModel, SamplingConfig};
use crate::pipeline::{finalize_generated_outline, MODEL_ID_REF_XL};
use crate::references::{ContentReferenceSet, SelectedStyleReference, NUM_REFERENCES};
use crate::vae::{FvfVae, FvfVaeConfig};

/// Atomic pointer file referencing the active committed VAE training checkpoint generation.
pub const CHECKPOINT_POINTER_FILE: &str = "current_checkpoint.json";
const DEFAULT_MAX_LONG_COORD_ERROR: f64 = 0.05;

fn default_max_long_coord_error() -> f64 {
    DEFAULT_MAX_LONG_COORD_ERROR
}

/// Metadata key storing whether an extended VAE checkpoint has passed the 3-part promotion gate.
pub const PROMOTION_STATUS_KEY: &str = "promotion_status";
pub const PROMOTION_CANDIDATE: &str = "candidate";
pub const PROMOTION_PROMOTED: &str = "promoted";

/// Hyperparameters for Stage 2 `FVF-VAE` extension fine-tuning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VaeTrainConfig {
    pub target_max_len: usize,
    pub learning_rate: f32,
    pub weight_decay: f32,
    pub type_weight: f32,
    pub coord_weight: f32,
    pub kl_weight: f32,
    pub latent_align_weight: f32,
    pub batch_size: usize,
    pub min_batch_size: usize,
    pub seed: u64,
    pub dataset_version: String,
}

impl VaeTrainConfig {
    pub fn default_512(dataset_version: impl Into<String>) -> Self {
        Self {
            target_max_len: 512,
            learning_rate: 1e-4,
            weight_decay: 0.01,
            type_weight: 1.0,
            coord_weight: 3.0,
            kl_weight: 1e-4,
            latent_align_weight: 1.0,
            batch_size: 4,
            min_batch_size: 1,
            seed: 42,
            dataset_version: dataset_version.into(),
        }
    }

    pub fn default_1024(dataset_version: impl Into<String>) -> Self {
        Self {
            target_max_len: 1024,
            batch_size: 2,
            ..Self::default_512(dataset_version)
        }
    }

    pub fn validate(&self) -> GenResult<()> {
        if self.target_max_len != 512 && self.target_max_len != 1024 {
            return Err(GenError::InvalidConfig(format!(
                "Stage 2 target_max_len must be 512 or 1024, got {}",
                self.target_max_len
            )));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(GenError::InvalidConfig("learning_rate must be finite and > 0".into()));
        }
        if self.batch_size == 0 || self.min_batch_size == 0 || self.min_batch_size > self.batch_size {
            return Err(GenError::InvalidConfig(
                "invalid batch_size / min_batch_size bounds".into(),
            ));
        }
        Ok(())
    }

    pub fn adamw_config(&self) -> AdamWConfig {
        AdamWConfig {
            learning_rate: self.learning_rate,
            weight_decay: self.weight_decay,
            ..AdamWConfig::default()
        }
    }

    pub fn backoff_config(&self) -> MemoryBackoffConfig {
        MemoryBackoffConfig {
            initial_batch_size: self.batch_size,
            min_batch_size: self.min_batch_size,
            backoff_factor: 0.5,
        }
    }
}

/// One padded outline sample prepared for Stage 2 `FVF-VAE` fine-tuning.
#[derive(Debug, Clone, PartialEq)]
pub struct VaeTrainingSample {
    pub codepoint: char,
    pub types: Vec<i32>,
    pub coords: Vec<f32>,
}

/// Build a Stage 2 training split from local `kangxi-1716` SVGs, honoring `font-config.json`
/// aliases, excluding `部首标题`/`重复字头`-only entries, and strictly excluding held-out
/// benchmark characters (both raw codepoint and resolved alias target).
pub fn build_kangxi_training_split(
    kangxi: &KangxiSvgIndex,
    codepoints: &[char],
    excluded_kangxi: &BTreeSet<char>,
    held_out: &BTreeSet<char>,
    codec_cfg: &CodecConfig,
    cleanup_cfg: &CleanupConfig,
) -> GenResult<Vec<VaeTrainingSample>> {
    let mut out = Vec::new();
    for &cp in codepoints {
        let resolved = kangxi.resolve_codepoint(cp);
        if excluded_kangxi.contains(&resolved)
            || held_out.contains(&cp)
            || held_out.contains(&resolved)
        {
            continue;
        }
        let Ok(raw) = kangxi.load_svg(cp) else {
            continue;
        };
        let Ok(cleaned) = cleanup_outline(
            &raw,
            llmfont_core::GlyphProvenance::SampleGlyph {
                source_id: format!("kangxi-train-{:04X}", cp as u32),
                rank: 0,
            },
            MetricsPolicy::HanCentered1000,
            cleanup_cfg,
        ) else {
            continue;
        };
        let encoded = encode_outline(&cleaned.to_raw_outline(), codec_cfg)?;
        if encoded.overflowed {
            continue;
        }
        let (types, coords) = encoded.padded("vae_train")?;
        out.push(VaeTrainingSample {
            codepoint: cp,
            types,
            coords,
        });
    }
    Ok(out)
}

/// Scalar breakdown produced by one `train_vae_step`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct VaeStepMetrics {
    pub total_loss: f32,
    pub effective_batch_size: usize,
    pub global_step: u64,
}

/// Serializable training resume state saved alongside `vae.safetensors`.
/// Optimizer moments live in compact binary `adamw_state.safetensors` (`adamw_rel`)
/// for >6x smaller checkpoints and bitwise-equivalent `--resume`; `adamw` is retained
/// only for backward-compatible loading of legacy inline JSON checkpoints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VaeTrainerState {
    #[serde(default)]
    pub checkpoint_id: String,
    #[serde(default)]
    pub weights_sha256: String,
    pub global_step: u64,
    pub rng_seed: u64,
    pub rng_step: u64,
    #[serde(default)]
    pub dataset_cursor: usize,
    pub dataset_version: String,
    pub target_max_len: usize,
    pub promotion_status: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adamw_rel: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adamw_sha256: Option<String>,
    #[serde(default)]
    pub adamw_step: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub adamw: Option<AdamWStateSnapshot>,
}

/// Write an [`AdamWStateSnapshot`] as compact exact FP32 safetensors (`param.{i}.m` / `param.{i}.v`)
/// and return the file's SHA-256 hex digest.
pub fn write_adamw_state_safetensors(
    path: impl AsRef<Path>,
    checkpoint_id: &str,
    snapshot: &AdamWStateSnapshot,
) -> GenResult<String> {
    snapshot.validate()?;
    let mut owned: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(snapshot.params.len() * 2);
    for (idx, param) in snapshot.params.iter().enumerate() {
        let mut m_bytes = Vec::with_capacity(param.m.len() * 4);
        for &v in &param.m {
            m_bytes.extend_from_slice(&v.to_le_bytes());
        }
        let mut v_bytes = Vec::with_capacity(param.v.len() * 4);
        for &v in &param.v {
            v_bytes.extend_from_slice(&v.to_le_bytes());
        }
        owned.push((format!("param.{idx}.m"), param.shape.clone(), m_bytes));
        owned.push((format!("param.{idx}.v"), param.shape.clone(), v_bytes));
    }
    let writes: Vec<SafetensorsTensorWrite<'_>> = owned
        .iter()
        .map(|(name, shape, bytes)| SafetensorsTensorWrite {
            name: name.as_str(),
            dtype: DType::Float32,
            shape: shape.as_slice(),
            bytes: bytes.as_slice(),
        })
        .collect();
    let mut meta = BTreeMap::new();
    meta.insert("checkpoint_id".to_string(), checkpoint_id.to_string());
    meta.insert("adamw_step".to_string(), snapshot.step.to_string());
    meta.insert("param_count".to_string(), snapshot.params.len().to_string());
    let path = path.as_ref();
    write_safetensors_atomic(path, &writes, &meta)?;
    Ok(sha256_hex(&fs::read(path)?))
}

/// Read and strictly verify a compact binary `adamw_state.safetensors` file.
pub fn read_adamw_state_safetensors(
    path: impl AsRef<Path>,
    expected_checkpoint_id: &str,
    expected_step: u64,
    expected_sha256: &str,
) -> GenResult<AdamWStateSnapshot> {
    let path = path.as_ref();
    let raw = fs::read(path)?;
    let actual_sha = sha256_hex(&raw);
    if actual_sha != expected_sha256 {
        return Err(GenError::WeightMismatch(format!(
            "adamw_state SHA-256 mismatch for {expected_checkpoint_id}: expected {expected_sha256}, got {actual_sha}"
        )));
    }
    let asset = SafetensorsAsset::open(path)?;
    let meta = asset.metadata();
    if meta.get("checkpoint_id").map(String::as_str) != Some(expected_checkpoint_id) {
        return Err(GenError::WeightMismatch(format!(
            "adamw_state checkpoint_id={:?} != expected {expected_checkpoint_id:?}",
            meta.get("checkpoint_id")
        )));
    }
    let step = meta
        .get("adamw_step")
        .and_then(|s| s.parse::<u64>().ok())
        .ok_or_else(|| GenError::WeightMismatch("adamw_state missing valid adamw_step".into()))?;
    if step != expected_step {
        return Err(GenError::WeightMismatch(format!(
            "adamw_state step={step} != expected {expected_step}"
        )));
    }
    let param_count = meta
        .get("param_count")
        .and_then(|s| s.parse::<usize>().ok())
        .ok_or_else(|| GenError::WeightMismatch("adamw_state missing valid param_count".into()))?;

    let mut params = Vec::with_capacity(param_count);
    for idx in 0..param_count {
        let m_name = format!("param.{idx}.m");
        let v_name = format!("param.{idx}.v");
        let m_meta = asset
            .tensor_meta(&m_name)
            .ok_or_else(|| GenError::WeightMismatch(format!("missing tensor `{m_name}`")))?;
        let v_meta = asset
            .tensor_meta(&v_name)
            .ok_or_else(|| GenError::WeightMismatch(format!("missing tensor `{v_name}`")))?;
        if m_meta.shape != v_meta.shape
            || m_meta.dtype != DType::Float32
            || v_meta.dtype != DType::Float32
        {
            return Err(GenError::WeightMismatch(format!(
                "adamw_state tensor mismatch for param {idx}: m={m_meta:?} v={v_meta:?}"
            )));
        }
        let shape = m_meta.shape.clone();
        let m_bytes = asset.read_tensor_bytes(&m_name)?;
        let v_bytes = asset.read_tensor_bytes(&v_name)?;
        let m = bytes_to_f32_vec(&m_bytes)?;
        let v = bytes_to_f32_vec(&v_bytes)?;
        params.push(AdamWParamSnapshot { shape, m, v });
    }
    let snap = AdamWStateSnapshot { step, params };
    snap.validate()?;
    Ok(snap)
}

fn bytes_to_f32_vec(bytes: &[u8]) -> GenResult<Vec<f32>> {
    if !bytes.len().is_multiple_of(4) {
        return Err(GenError::WeightMismatch(format!(
            "FP32 tensor byte length {} is not a multiple of 4",
            bytes.len()
        )));
    }
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect())
}

/// Atomic pointer tying one committed checkpoint generation's weights and trainer state.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VaeCheckpointPointer {
    pub checkpoint_id: String,
    pub generation: u64,
    pub weights_rel: String,
    pub state_rel: String,
    pub weights_sha256: String,
    pub global_step: u64,
    pub dataset_cursor: usize,
    pub dataset_version: String,
    pub promotion_status: String,
}

/// Paths produced by `save_vae_training_checkpoint`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VaeCheckpointPaths {
    pub weights_path: PathBuf,
    pub state_path: PathBuf,
}

/// Run one MLX `value_and_grad` + `AdamW` fine-tuning step on `FvfVae`, with automatic
/// Metal cache flush & batch halving via `MemoryPressureController`.
#[allow(clippy::too_many_arguments)]
pub fn train_vae_step(
    vae: &mut FvfVae,
    optimizer: &mut AdamW,
    batch_types: &[i32],
    batch_coords: &[f32],
    teacher_mu: Option<&Array>,
    cfg: &VaeTrainConfig,
    rng_step: u64,
    backoff: &mut MemoryPressureController,
) -> GenResult<VaeStepMetrics> {
    let max_len = vae.config().max_len;
    if max_len != cfg.target_max_len {
        return Err(GenError::WeightMismatch(format!(
            "vae max_len={max_len} does not match train target_max_len={}",
            cfg.target_max_len
        )));
    }
    let row_coords = max_len * 6;
    if batch_types.is_empty()
        || !batch_types.len().is_multiple_of(max_len)
        || batch_coords.len() != batch_types.len() * 6
    {
        return Err(GenError::InvalidConfig(
            "batch_types / batch_coords shape mismatch for train_vae_step".into(),
        ));
    }
    let total_b = batch_types.len() / max_len;
    let vae_cfg = *vae.config();
    let named = vae.parameters_named();
    let param_names: Vec<String> = named.iter().map(|(k, _)| k.clone()).collect();
    let param_arrays: Vec<Array> = named.into_iter().map(|(_, v)| v).collect();
    let argnums: Vec<usize> = (0..param_arrays.len()).collect();

    let (loss_val, grads, eff_b) = backoff.run_with_backoff(|bs| {
        let eff = bs.min(total_b).max(1);
        let t_arr = Array::from_i32(&batch_types[..eff * max_len], &[eff, max_len])?;
        let c_arr = Array::from_f32(&batch_coords[..eff * row_coords], &[eff, max_len, 6])?;
        let teacher_slice = match teacher_mu {
            Some(tm) => {
                let s = tm.shape();
                Some(tm.slice(&[0, 0, 0], &[eff as i32, s[1] as i32, s[2] as i32], None)?)
            }
            None => None,
        };
        let key = Array::random_key(cfg.seed.wrapping_add(rng_step))?;
        let (loss, g) = value_and_grad(&param_arrays, &argnums, |ps| {
            let model = FvfVae::from_named_arrays(
                vae_cfg,
                &param_names
                    .iter()
                    .cloned()
                    .zip(ps.iter().cloned())
                    .collect::<Vec<_>>(),
            )
            .map_err(|e| llmfont_mlx::MlxError::Runtime {
                code: 1,
                message: e.to_string(),
            })?;
            let (type_logits, coord_pred, mu, logvar) = model
                .forward(&t_arr, &c_arr, true, Some(&key))
                .map_err(|e| llmfont_mlx::MlxError::Runtime {
                    code: 1,
                    message: e.to_string(),
                })?;

            let ce = Array::cross_entropy(&type_logits, &t_arr)?.mean(false)?;

            // Active coordinates: MoveTo(1), LineTo(2), QuadTo(3), CurveTo(4).
            let lo = Array::from_i32(&[ElementType::MoveTo as i32], &[1])?;
            let hi = Array::from_i32(&[ElementType::CurveTo as i32], &[1])?;
            let active = t_arr
                .greater_equal(&lo)?
                .logical_and(&t_arr.less_equal(&hi)?)?
                .astype(DType::Float32)?;
            let l1_tok = coord_pred.sub(&c_arr)?.abs()?.sum_axis(-1, false)?;
            let denom = active.sum(false)?.add(&Array::scalar_f32(1e-6)?)?;
            let coord_loss = l1_tok.mul(&active)?.sum(false)?.div(&denom)?;

            let one = Array::scalar_f32(1.0)?;
            let half = Array::scalar_f32(0.5)?;
            let kl = mu
                .square()?
                .add(&logvar.exp()?)?
                .sub(&one)?
                .sub(&logvar)?
                .sum_axes(&[1, 2], false)?
                .mean(false)?
                .mul(&half)?;

            let mut total = ce
                .mul(&Array::scalar_f32(cfg.type_weight)?)?
                .add(&coord_loss.mul(&Array::scalar_f32(cfg.coord_weight)?)?)?
                .add(&kl.mul(&Array::scalar_f32(cfg.kl_weight)?)?)?;

            if let Some(tmu) = &teacher_slice {
                let align = Array::mse_loss(&mu, tmu)?
                    .mul(&Array::scalar_f32(cfg.latent_align_weight)?)?;
                total = total.add(&align)?;
            }
            Ok(total)
        })?;
        eval_all(std::slice::from_ref(&loss))?;
        Ok((loss.item_f32()?, g, eff))
    })?;

    let updated = optimizer.step(&param_arrays, &grads)?;
    vae.replace_parameters(&param_names, updated)?;
    Ok(VaeStepMetrics {
        total_loss: loss_val,
        effective_batch_size: eff_b,
        global_step: optimizer.step_count(),
    })
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn write_atomic_bytes(path: &Path, bytes: &[u8]) -> GenResult<()> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| format!("{e}.tmp"))
        .unwrap_or_else(|| "tmp".to_string());
    let tmp = path.with_extension(ext);
    let mut f = fs::File::create(&tmp)?;
    f.write_all(bytes)?;
    f.sync_all()?;
    drop(f);
    fs::rename(&tmp, path)?;
    Ok(())
}

fn safe_rel_child_path(dir: &Path, rel: &str) -> GenResult<PathBuf> {
    let p = Path::new(rel);
    if rel.is_empty() || !p.components().all(|c| matches!(c, Component::Normal(_))) {
        return Err(GenError::WeightMismatch(format!(
            "checkpoint pointer contains unsafe relative path {rel:?}"
        )));
    }
    Ok(dir.join(p))
}

fn read_checkpoint_pointer(dir: &Path) -> GenResult<VaeCheckpointPointer> {
    let ptr_path = dir.join(CHECKPOINT_POINTER_FILE);
    let raw = fs::read_to_string(&ptr_path).map_err(|e| {
        GenError::WeightMismatch(format!(
            "missing or unreadable checkpoint pointer {}: {e}",
            ptr_path.display()
        ))
    })?;
    serde_json::from_str(&raw).map_err(|e| {
        GenError::WeightMismatch(format!("invalid {CHECKPOINT_POINTER_FILE}: {e}"))
    })
}

/// Atomically persist model weights (`vae.safetensors`) and optimizer/RNG/cursor state
/// (`trainer_state.json`) inside an immutable generation directory, then atomically switch
/// `current_checkpoint.json` so weights and trainer state can never mix across generations.
pub fn save_vae_training_checkpoint(
    dir: impl AsRef<Path>,
    vae: &FvfVae,
    optimizer: &AdamW,
    rng_seed: u64,
    rng_step: u64,
    dataset_version: impl Into<String>,
    promotion_status: &str,
) -> GenResult<VaeCheckpointPaths> {
    save_vae_training_checkpoint_with_cursor(
        dir,
        vae,
        optimizer,
        rng_seed,
        rng_step,
        dataset_version,
        rng_step as usize,
        promotion_status,
    )
}

/// Persist a generation-tied VAE training checkpoint with an explicit `dataset_cursor`.
#[allow(clippy::too_many_arguments)]
pub fn save_vae_training_checkpoint_with_cursor(
    dir: impl AsRef<Path>,
    vae: &FvfVae,
    optimizer: &AdamW,
    rng_seed: u64,
    rng_step: u64,
    dataset_version: impl Into<String>,
    dataset_cursor: usize,
    promotion_status: &str,
) -> GenResult<VaeCheckpointPaths> {
    let dir = dir.as_ref();
    fs::create_dir_all(dir)?;
    let dataset_version = dataset_version.into();
    let global_step = optimizer.step_count();
    let generation = read_checkpoint_pointer(dir)
        .map(|p| p.generation.saturating_add(1))
        .unwrap_or(1);

    let exported = vae.export_all_tensors()?;
    let mut owned_bytes: Vec<(String, Vec<usize>, Vec<u8>)> = Vec::with_capacity(exported.len());
    let mut id_hasher = Sha256::new();
    id_hasher.update(generation.to_le_bytes());
    id_hasher.update(global_step.to_le_bytes());
    id_hasher.update(rng_seed.to_le_bytes());
    id_hasher.update(rng_step.to_le_bytes());
    id_hasher.update((dataset_cursor as u64).to_le_bytes());
    id_hasher.update(dataset_version.as_bytes());
    id_hasher.update(promotion_status.as_bytes());
    for (name, arr) in exported {
        let shape = arr.shape();
        let vals = arr.to_vec_f32()?;
        let mut bytes = Vec::with_capacity(vals.len() * 4);
        for v in vals {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        id_hasher.update(name.as_bytes());
        id_hasher.update(&bytes);
        owned_bytes.push((name, shape, bytes));
    }
    let id_hex = hex::encode(id_hasher.finalize());
    let checkpoint_id = format!("gen-{generation:06}-{}", &id_hex[..16]);

    let rel_dir = format!("checkpoints/{checkpoint_id}");
    let gen_dir = dir.join(&rel_dir);
    fs::create_dir_all(&gen_dir)?;
    let weights_rel = format!("{rel_dir}/vae.safetensors");
    let state_rel = format!("{rel_dir}/trainer_state.json");
    let weights_path = dir.join(&weights_rel);
    let state_path = dir.join(&state_rel);

    let writes: Vec<SafetensorsTensorWrite<'_>> = owned_bytes
        .iter()
        .map(|(name, shape, bytes)| SafetensorsTensorWrite {
            name: name.as_str(),
            dtype: DType::Float32,
            shape: shape.as_slice(),
            bytes: bytes.as_slice(),
        })
        .collect();

    let mut metadata = BTreeMap::new();
    metadata.insert("checkpoint_id".to_string(), checkpoint_id.clone());
    metadata.insert("max_len".to_string(), vae.config().max_len.to_string());
    metadata.insert("rope_theta".to_string(), vae.config().rope_theta.to_string());
    metadata.insert("dataset_version".to_string(), dataset_version.clone());
    metadata.insert("dataset_cursor".to_string(), dataset_cursor.to_string());
    metadata.insert("global_step".to_string(), global_step.to_string());
    metadata.insert("rng_seed".to_string(), rng_seed.to_string());
    metadata.insert("rng_step".to_string(), rng_step.to_string());
    metadata.insert(PROMOTION_STATUS_KEY.to_string(), promotion_status.to_string());
    write_safetensors_atomic(&weights_path, &writes, &metadata)?;

    let weights_sha256 = sha256_hex(&fs::read(&weights_path)?);
    let adamw_snap = optimizer.snapshot()?;
    let adamw_rel = format!("{rel_dir}/adamw_state.safetensors");
    let adamw_path = dir.join(&adamw_rel);
    let adamw_sha256 = write_adamw_state_safetensors(&adamw_path, &checkpoint_id, &adamw_snap)?;
    let state = VaeTrainerState {
        checkpoint_id: checkpoint_id.clone(),
        weights_sha256: weights_sha256.clone(),
        global_step,
        rng_seed,
        rng_step,
        dataset_cursor,
        dataset_version: dataset_version.clone(),
        target_max_len: vae.config().max_len,
        promotion_status: promotion_status.to_string(),
        adamw_rel: Some(adamw_rel),
        adamw_sha256: Some(adamw_sha256),
        adamw_step: adamw_snap.step,
        adamw: None,
    };
    let state_bytes = serde_json::to_vec_pretty(&state)
        .map_err(|e| GenError::InvalidConfig(format!("failed to serialize trainer state: {e}")))?;
    write_atomic_bytes(&state_path, &state_bytes)?;

    let pointer = VaeCheckpointPointer {
        checkpoint_id,
        generation,
        weights_rel,
        state_rel,
        weights_sha256,
        global_step,
        dataset_cursor,
        dataset_version,
        promotion_status: promotion_status.to_string(),
    };
    let ptr_bytes = serde_json::to_vec_pretty(&pointer)
        .map_err(|e| GenError::InvalidConfig(format!("failed to serialize checkpoint pointer: {e}")))?;
    write_atomic_bytes(&dir.join(CHECKPOINT_POINTER_FILE), &ptr_bytes)?;

    // Mirror latest committed weights to dir/vae.safetensors for legacy presence checks;
    // load_vae_training_checkpoint strictly reads through current_checkpoint.json.
    let mirror_tmp = dir.join("vae.safetensors.link.tmp");
    let _ = fs::remove_file(&mirror_tmp);
    fs::hard_link(&weights_path, &mirror_tmp)?;
    fs::rename(&mirror_tmp, dir.join("vae.safetensors"))?;

    Ok(VaeCheckpointPaths {
        weights_path,
        state_path,
    })
}

/// Resume Stage 2 fine-tuning from a committed checkpoint generation, strictly verifying
/// pointer integrity, weights SHA-256, `checkpoint_id`, `max_len`, `global_step`, `adamw.step`,
/// `dataset_version`, `dataset_cursor`, RNG metadata, and `promotion_status`.
pub fn load_vae_training_checkpoint(
    dir: impl AsRef<Path>,
    expected_cfg: FvfVaeConfig,
    adamw_cfg: AdamWConfig,
) -> GenResult<(FvfVae, AdamW, VaeTrainerState)> {
    load_vae_training_checkpoint_inner(dir.as_ref(), expected_cfg, adamw_cfg, None)
}

/// Resume Stage 2 fine-tuning while additionally enforcing matching `rng_seed` and `dataset_version`.
pub fn load_vae_training_checkpoint_for_resume(
    dir: impl AsRef<Path>,
    expected_cfg: FvfVaeConfig,
    adamw_cfg: AdamWConfig,
    expected_seed: u64,
    expected_dataset_version: &str,
) -> GenResult<(FvfVae, AdamW, VaeTrainerState)> {
    load_vae_training_checkpoint_inner(
        dir.as_ref(),
        expected_cfg,
        adamw_cfg,
        Some((expected_seed, expected_dataset_version)),
    )
}

fn load_vae_training_checkpoint_inner(
    dir: &Path,
    expected_cfg: FvfVaeConfig,
    adamw_cfg: AdamWConfig,
    resume_check: Option<(u64, &str)>,
) -> GenResult<(FvfVae, AdamW, VaeTrainerState)> {
    let pointer = read_checkpoint_pointer(dir)?;
    if pointer.checkpoint_id.is_empty() || pointer.weights_sha256.is_empty() {
        return Err(GenError::WeightMismatch(
            "checkpoint pointer missing checkpoint_id or weights_sha256".into(),
        ));
    }
    let weights_path = safe_rel_child_path(dir, &pointer.weights_rel)?;
    let state_path = safe_rel_child_path(dir, &pointer.state_rel)?;

    let actual_sha = sha256_hex(&fs::read(&weights_path)?);
    if actual_sha != pointer.weights_sha256 {
        return Err(GenError::WeightMismatch(format!(
            "weights SHA-256 mismatch for {}: expected {}, got {actual_sha}",
            pointer.checkpoint_id, pointer.weights_sha256
        )));
    }

    let raw_state = fs::read_to_string(&state_path)?;
    let state: VaeTrainerState = serde_json::from_str(&raw_state)
        .map_err(|e| GenError::WeightMismatch(format!("invalid trainer_state.json: {e}")))?;
    if state.checkpoint_id != pointer.checkpoint_id {
        return Err(GenError::WeightMismatch(format!(
            "trainer_state checkpoint_id={:?} != pointer checkpoint_id={:?}",
            state.checkpoint_id, pointer.checkpoint_id
        )));
    }
    if state.weights_sha256 != actual_sha {
        return Err(GenError::WeightMismatch(format!(
            "trainer_state weights_sha256={} != actual {actual_sha}",
            state.weights_sha256
        )));
    }
    if state.target_max_len != expected_cfg.max_len {
        return Err(GenError::WeightMismatch(format!(
            "trainer_state target_max_len={} does not match requested max_len={}",
            state.target_max_len, expected_cfg.max_len
        )));
    }
    let adamw_snapshot = if let Some(rel) = state.adamw_rel.as_deref() {
        let expected_sha = state.adamw_sha256.as_deref().ok_or_else(|| {
            GenError::WeightMismatch("trainer_state has adamw_rel without adamw_sha256".into())
        })?;
        let adamw_path = safe_rel_child_path(dir, rel)?;
        read_adamw_state_safetensors(&adamw_path, &pointer.checkpoint_id, state.adamw_step, expected_sha)?
    } else if let Some(legacy) = state.adamw.clone() {
        legacy
    } else {
        return Err(GenError::WeightMismatch(
            "trainer_state missing both adamw_rel and legacy inline adamw snapshot".into(),
        ));
    };
    if state.global_step != pointer.global_step || state.global_step != adamw_snapshot.step {
        return Err(GenError::WeightMismatch(format!(
            "step mismatch: pointer={} trainer_state={} adamw={}",
            pointer.global_step, state.global_step, adamw_snapshot.step
        )));
    }
    if state.dataset_version != pointer.dataset_version
        || state.dataset_cursor != pointer.dataset_cursor
        || state.promotion_status != pointer.promotion_status
    {
        return Err(GenError::WeightMismatch(
            "trainer_state metadata does not match checkpoint pointer".into(),
        ));
    }
    if let Some((expected_seed, expected_dataset_version)) = resume_check {
        if state.rng_seed != expected_seed {
            return Err(GenError::WeightMismatch(format!(
                "checkpoint rng_seed={} does not match requested seed={expected_seed}",
                state.rng_seed
            )));
        }
        if state.dataset_version != expected_dataset_version {
            return Err(GenError::WeightMismatch(format!(
                "checkpoint dataset_version={:?} does not match requested {expected_dataset_version:?}",
                state.dataset_version
            )));
        }
    }

    let mut asset = SafetensorsAsset::open(&weights_path)?;
    let meta = asset.metadata();
    let check_meta = |key: &str, expected: &str| -> GenResult<()> {
        let got = meta.get(key).map(String::as_str);
        if got != Some(expected) {
            return Err(GenError::WeightMismatch(format!(
                "safetensors metadata {key}={got:?} does not match expected {expected:?}"
            )));
        }
        Ok(())
    };
    check_meta("checkpoint_id", &pointer.checkpoint_id)?;
    check_meta("max_len", &expected_cfg.max_len.to_string())?;
    check_meta("global_step", &state.global_step.to_string())?;
    check_meta("dataset_version", &state.dataset_version)?;
    check_meta("rng_seed", &state.rng_seed.to_string())?;
    check_meta("rng_step", &state.rng_step.to_string())?;
    check_meta("dataset_cursor", &state.dataset_cursor.to_string())?;
    check_meta(PROMOTION_STATUS_KEY, &state.promotion_status)?;

    let vae = FvfVae::from_source(&mut asset, expected_cfg)?;
    let optimizer = AdamW::from_snapshot(adamw_cfg, &adamw_snapshot)?;
    Ok((vae, optimizer, state))
}

/// Load a production `FvfVae` from any `TensorSource`, strictly rejecting extended (`max_len > 256`)
/// checkpoints that have not passed the mandatory 3-part promotion gate.
pub fn load_production_vae(
    source: &mut dyn TensorSource,
    cfg: FvfVaeConfig,
) -> GenResult<FvfVae> {
    let meta_max_len = crate::weights::metadata_max_len(source).ok_or_else(|| {
        GenError::WeightMismatch("production VAE source missing metadata max_len".into())
    })?;
    if meta_max_len != cfg.max_len {
        return Err(GenError::WeightMismatch(format!(
            "configured max_len={} does not match source metadata max_len={meta_max_len}",
            cfg.max_len
        )));
    }
    if cfg.max_len > 256 {
        let status = source
            .metadata()
            .get(PROMOTION_STATUS_KEY)
            .map(String::as_str);
        if status != Some(PROMOTION_PROMOTED) {
            return Err(GenError::WeightMismatch(format!(
                "extended max_len={} VAE has not passed promotion gate (promotion_status={status:?})",
                cfg.max_len
            )));
        }
    }
    FvfVae::from_source(source, cfg)
}

/// Mark a candidate extended VAE checkpoint as `"promoted"` ONLY when `gate_report.passed == true`.
pub fn promote_extended_vae(
    ckpt_dir: impl AsRef<Path>,
    expected_cfg: FvfVaeConfig,
    adamw_cfg: AdamWConfig,
    gate_report: &PromotionGateReport,
) -> GenResult<VaeCheckpointPaths> {
    if !gate_report.passed {
        return Err(GenError::WeightMismatch(format!(
            "refusing to promote extended VAE (max_len={}): gate failed: {:?}",
            gate_report.target_max_len, gate_report.failures
        )));
    }
    if gate_report.target_max_len != expected_cfg.max_len {
        return Err(GenError::WeightMismatch(format!(
            "gate report target_max_len={} != checkpoint max_len={}",
            gate_report.target_max_len, expected_cfg.max_len
        )));
    }
    let (vae, opt, state) = load_vae_training_checkpoint(&ckpt_dir, expected_cfg, adamw_cfg)?;
    save_vae_training_checkpoint_with_cursor(
        ckpt_dir,
        &vae,
        &opt,
        state.rng_seed,
        state.rng_step,
        state.dataset_version,
        state.dataset_cursor,
        PROMOTION_PROMOTED,
    )
}

/// Thresholds for the mandatory 3-part Stage 2 promotion gate.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PromotionGateThresholds {
    pub max_short_iou_drop: f64,
    pub min_long_iou: f64,
    #[serde(default = "default_max_long_coord_error")]
    pub max_long_coord_error: f64,
    pub min_long_topology_integrity: f64,
    pub max_peak_memory_bytes: u64,
    pub max_flow_valid_rate_drop: f64,
    pub max_flow_iou_drop: f64,
}

impl Default for PromotionGateThresholds {
    fn default() -> Self {
        Self {
            max_short_iou_drop: 0.02,
            min_long_iou: 0.85,
            max_long_coord_error: DEFAULT_MAX_LONG_COORD_ERROR,
            min_long_topology_integrity: 0.95,
            max_peak_memory_bytes: 32 * 1024 * 1024 * 1024, // 32 GiB ceiling
            max_flow_valid_rate_drop: 0.02,
            max_flow_iou_drop: 0.03,
        }
    }
}

/// Glyphs strictly partitioned by encoded token length for Stage 2 promotion gating.
#[derive(Debug, Clone, Default)]
pub struct PartitionedGateGlyphs<'a> {
    pub short: Vec<&'a CanonicalGlyph>,
    pub long: Vec<&'a CanonicalGlyph>,
    pub overflowing: Vec<&'a CanonicalGlyph>,
}

/// Partition glyphs by actual encoded token length into `<= base_max_len` (`short`),
/// `(base_max_len, target_max_len]` (`long`), and `> target_max_len` (`overflowing`).
pub fn partition_promotion_gate_glyphs<'a>(
    glyphs: &'a [CanonicalGlyph],
    base_max_len: usize,
    target_max_len: usize,
) -> GenResult<PartitionedGateGlyphs<'a>> {
    let codec_cfg = CodecConfig {
        max_len: target_max_len,
        ..CodecConfig::default()
    };
    let mut out = PartitionedGateGlyphs::default();
    for g in glyphs {
        let enc = encode_outline(&g.to_raw_outline(), &codec_cfg)?;
        if enc.raw_token_len <= base_max_len {
            out.short.push(g);
        } else if enc.raw_token_len <= target_max_len && !enc.overflowed {
            out.long.push(g);
        } else {
            out.overflowing.push(g);
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ShortSeqMetrics {
    pub sample_count: usize,
    pub baseline_mean_iou: f64,
    pub candidate_mean_iou: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LongSeqMetrics {
    pub sample_count: usize,
    pub baseline_mean_iou: f64,
    pub candidate_mean_iou: f64,
    pub mean_coord_error: f64,
    pub topology_integrity_rate: f64,
    pub peak_memory_bytes: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrozenFlowCompatMetrics {
    pub sample_count: usize,
    pub baseline_valid_rate: f64,
    pub candidate_valid_rate: f64,
    pub baseline_mean_iou: f64,
    pub candidate_mean_iou: f64,
}

/// Complete decision record of the mandatory 3-part Stage 2 promotion gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PromotionGateReport {
    pub target_max_len: usize,
    pub short_seq: ShortSeqMetrics,
    pub long_seq: LongSeqMetrics,
    pub frozen_flow_compat: FrozenFlowCompatMetrics,
    pub failures: Vec<String>,
    pub passed: bool,
}

/// Deterministically evaluate all 3 mandatory Stage 2 promotion gate checks.
pub fn evaluate_promotion_gate(
    target_max_len: usize,
    short_seq: ShortSeqMetrics,
    long_seq: LongSeqMetrics,
    frozen_flow_compat: FrozenFlowCompatMetrics,
    thresholds: &PromotionGateThresholds,
) -> PromotionGateReport {
    let mut failures = Vec::new();
    if short_seq.sample_count == 0 {
        failures.push("short-sequence gate has zero samples".to_string());
    } else if short_seq.baseline_mean_iou - short_seq.candidate_mean_iou
        > thresholds.max_short_iou_drop
    {
        failures.push(format!(
            "short-sequence IoU regression: baseline={:.4} candidate={:.4} drop={:.4} > {:.4}",
            short_seq.baseline_mean_iou,
            short_seq.candidate_mean_iou,
            short_seq.baseline_mean_iou - short_seq.candidate_mean_iou,
            thresholds.max_short_iou_drop
        ));
    }

    if long_seq.sample_count == 0 {
        failures.push("long-sequence gate has zero samples".to_string());
    } else {
        if long_seq.candidate_mean_iou < thresholds.min_long_iou {
            failures.push(format!(
                "long-sequence IoU {:.4} < min {:.4}",
                long_seq.candidate_mean_iou, thresholds.min_long_iou
            ));
        }
        if !long_seq.mean_coord_error.is_finite()
            || long_seq.mean_coord_error > thresholds.max_long_coord_error
        {
            failures.push(format!(
                "long-sequence mean_coord_error {:.4} > max {:.4}",
                long_seq.mean_coord_error, thresholds.max_long_coord_error
            ));
        }
        if long_seq.topology_integrity_rate < thresholds.min_long_topology_integrity {
            failures.push(format!(
                "long-sequence topology integrity {:.4} < min {:.4}",
                long_seq.topology_integrity_rate, thresholds.min_long_topology_integrity
            ));
        }
        if long_seq.peak_memory_bytes == 0 {
            failures.push("long-sequence peak memory metric unavailable".to_string());
        } else if long_seq.peak_memory_bytes > thresholds.max_peak_memory_bytes {
            failures.push(format!(
                "long-sequence peak memory {} > max {}",
                long_seq.peak_memory_bytes, thresholds.max_peak_memory_bytes
            ));
        }
    }

    if frozen_flow_compat.sample_count == 0 {
        failures.push("frozen Flow Transformer compatibility gate has zero samples".to_string());
    } else {
        if frozen_flow_compat.baseline_valid_rate - frozen_flow_compat.candidate_valid_rate
            > thresholds.max_flow_valid_rate_drop
        {
            failures.push(format!(
                "frozen Flow valid rate drop {:.4} > max {:.4}",
                frozen_flow_compat.baseline_valid_rate - frozen_flow_compat.candidate_valid_rate,
                thresholds.max_flow_valid_rate_drop
            ));
        }
        if frozen_flow_compat.baseline_mean_iou - frozen_flow_compat.candidate_mean_iou
            > thresholds.max_flow_iou_drop
        {
            failures.push(format!(
                "frozen Flow IoU drop {:.4} > max {:.4}",
                frozen_flow_compat.baseline_mean_iou - frozen_flow_compat.candidate_mean_iou,
                thresholds.max_flow_iou_drop
            ));
        }
    }

    let passed = failures.is_empty();
    PromotionGateReport {
        target_max_len,
        short_seq,
        long_seq,
        frozen_flow_compat,
        failures,
        passed,
    }
}

/// Live MLX runner for the mandatory 3-part Stage 2 promotion gate pairing candidate extended
/// `FvfVae` with the frozen `FlowVecFont-REF/XL` Transformer under fixed conditioning and seed.
#[allow(clippy::too_many_arguments)]
pub fn run_promotion_gate_live(
    baseline_vae: &FvfVae,
    candidate_vae: &FvfVae,
    flow: &FlowModel,
    short_glyphs: &[CanonicalGlyph],
    long_glyphs: &[CanonicalGlyph],
    style_refs: &[SelectedStyleReference; NUM_REFERENCES],
    content_refs: &ContentReferenceSet,
    sampling: &SamplingConfig,
    thresholds: &PromotionGateThresholds,
) -> GenResult<PromotionGateReport> {
    let base_codec = CodecConfig {
        max_len: baseline_vae.config().max_len,
        ..CodecConfig::default()
    };
    let cand_codec = CodecConfig {
        max_len: candidate_vae.config().max_len,
        ..CodecConfig::default()
    };

    let short_part =
        partition_promotion_gate_glyphs(short_glyphs, base_codec.max_len, cand_codec.max_len)?;
    let long_part =
        partition_promotion_gate_glyphs(long_glyphs, base_codec.max_len, cand_codec.max_len)?;
    let short_rejected = short_part.long.len() + short_part.overflowing.len();
    let long_rejected = long_part.short.len() + long_part.overflowing.len();

    let base_short = eval_recon_batch(baseline_vae, &short_part.short, &base_codec)?;
    let cand_short = eval_recon_batch(candidate_vae, &short_part.short, &cand_codec)?;
    let short_seq = ShortSeqMetrics {
        sample_count: short_part.short.len(),
        baseline_mean_iou: base_short.0,
        candidate_mean_iou: cand_short.0,
    };

    let base_long = eval_recon_batch(baseline_vae, &long_part.long, &base_codec)?;
    let cand_long = eval_recon_batch(candidate_vae, &long_part.long, &cand_codec)?;
    let (peak, peak_err) = match memory_stats() {
        Ok(m) if m.peak_bytes > 0 => (m.peak_bytes, None),
        Ok(_) => (0, Some("memory_stats reported 0 peak bytes".to_string())),
        Err(e) => (0, Some(format!("memory_stats failed: {e}"))),
    };
    let long_seq = LongSeqMetrics {
        sample_count: long_part.long.len(),
        baseline_mean_iou: base_long.0,
        candidate_mean_iou: cand_long.0,
        mean_coord_error: cand_long.2,
        topology_integrity_rate: cand_long.1,
        peak_memory_bytes: peak,
    };

    let (base_valid, base_flow_iou) =
        eval_frozen_flow_sample(baseline_vae, flow, style_refs, content_refs, sampling, &base_codec)?;
    let (cand_valid, cand_flow_iou) =
        eval_frozen_flow_sample(candidate_vae, flow, style_refs, content_refs, sampling, &cand_codec)?;
    let flow_compat = FrozenFlowCompatMetrics {
        sample_count: 1,
        baseline_valid_rate: if base_valid { 1.0 } else { 0.0 },
        candidate_valid_rate: if cand_valid { 1.0 } else { 0.0 },
        baseline_mean_iou: base_flow_iou,
        candidate_mean_iou: cand_flow_iou,
    };

    let mut report = evaluate_promotion_gate(
        candidate_vae.config().max_len,
        short_seq,
        long_seq,
        flow_compat,
        thresholds,
    );
    if short_rejected > 0 {
        report.failures.push(format!(
            "{short_rejected} short-sequence gate glyph(s) exceeded baseline max_len={}",
            base_codec.max_len
        ));
    }
    if long_rejected > 0 {
        report.failures.push(format!(
            "{long_rejected} long-sequence gate glyph(s) were outside ({}, {}]",
            base_codec.max_len, cand_codec.max_len
        ));
    }
    if let Some(err) = peak_err {
        if !report.failures.iter().any(|f| f.contains("peak memory")) {
            report.failures.push(format!("long-sequence peak memory unavailable: {err}"));
        }
    }
    report.passed = report.failures.is_empty();
    Ok(report)
}

fn eval_recon_batch(
    vae: &FvfVae,
    glyphs: &[&CanonicalGlyph],
    codec_cfg: &CodecConfig,
) -> GenResult<(f64, f64, f64)> {
    if glyphs.is_empty() {
        return Ok((0.0, 0.0, f64::INFINITY));
    }
    let opts = RasterOptions::new(128, 128);
    let cleanup_cfg = CleanupConfig::default();
    let mut iou_sum = 0.0f64;
    let mut topo_ok_count = 0usize;
    let mut coord_err_sum = 0.0f64;
    let mut coord_err_count = 0usize;

    for g in glyphs {
        let raw = g.to_raw_outline();
        let enc = encode_outline(&raw, codec_cfg)?;
        if enc.overflowed {
            // Overflowing samples cannot be faithfully encoded by a shorter VAE.
            continue;
        }
        let (ts, cs) = enc.padded("gate_eval")?;
        let t_arr = Array::from_i32(&ts, &[1, codec_cfg.max_len])?;
        let c_arr = Array::from_f32(&cs, &[1, codec_cfg.max_len, 6])?;
        let (mu, _) = vae.encode(&t_arr, &c_arr)?;
        let (logits, coords) = vae.decode(&mu)?;
        let pred_types = logits
            .argmax_axis(-1, false)?
            .astype(DType::Int32)?
            .squeeze_axis(0)?
            .to_vec_i32()?;
        let pred_coords = coords.squeeze_axis(0)?.to_vec_f32()?;
        for i in 0..enc.raw_token_len {
            let err: f64 = (0..6)
                .map(|j| (f64::from(pred_coords[i * 6 + j]) - f64::from(cs[i * 6 + j])).abs())
                .sum::<f64>()
                / 6.0;
            coord_err_sum += err;
            coord_err_count += 1;
        }
        if let Ok(decoded) =
            decode_fvf_tokens(&pred_types, &pred_coords, codec_cfg.upem, Some(g.codepoint()))
        {
            let bm_src = rasterize_outline(&raw, &opts)?;
            let bm_dec = rasterize_outline(&decoded, &opts)?;
            iou_sum += bm_src.iou(&bm_dec, 128)?;
            let cleanup_ok = cleanup_outline(
                &decoded,
                llmfont_core::GlyphProvenance::Generated {
                    model: MODEL_ID_REF_XL.to_string(),
                    refs: vec!["promotion_gate_recon".to_string()],
                    repair_round: 0,
                },
                MetricsPolicy::HanCentered1000,
                &cleanup_cfg,
            )
            .is_ok();
            if cleanup_ok && outlines_preserve_topology(&raw, &decoded) {
                topo_ok_count += 1;
            }
        }
    }
    let n = glyphs.len() as f64;
    let mean_coord = if coord_err_count == 0 {
        f64::INFINITY
    } else {
        coord_err_sum / coord_err_count as f64
    };
    Ok((iou_sum / n, topo_ok_count as f64 / n, mean_coord))
}

fn eval_frozen_flow_sample(
    vae: &FvfVae,
    flow: &FlowModel,
    style_refs: &[SelectedStyleReference; NUM_REFERENCES],
    content_refs: &ContentReferenceSet,
    sampling: &SamplingConfig,
    codec_cfg: &CodecConfig,
) -> GenResult<(bool, f64)> {
    let mut s_types = Vec::with_capacity(NUM_REFERENCES * codec_cfg.max_len);
    let mut s_coords = Vec::with_capacity(NUM_REFERENCES * codec_cfg.max_len * 6);
    let mut c_types = Vec::with_capacity(NUM_REFERENCES * codec_cfg.max_len);
    let mut c_coords = Vec::with_capacity(NUM_REFERENCES * codec_cfg.max_len * 6);

    for r in style_refs {
        let enc = encode_outline(&r.glyph.to_raw_outline(), codec_cfg)?;
        let (ts, cs) = enc.padded("gate_style_ref")?;
        s_types.extend_from_slice(&ts);
        s_coords.extend_from_slice(&cs);
    }
    for slot in &content_refs.slots {
        let enc = encode_outline(&slot.outline, codec_cfg)?;
        let (ts, cs) = enc.padded("gate_content_ref")?;
        c_types.extend_from_slice(&ts);
        c_coords.extend_from_slice(&cs);
    }

    let (smu, _) = vae.encode(
        &Array::from_i32(&s_types, &[NUM_REFERENCES, codec_cfg.max_len])?,
        &Array::from_f32(&s_coords, &[NUM_REFERENCES, codec_cfg.max_len, 6])?,
    )?;
    let (cmu, _) = vae.encode(
        &Array::from_i32(&c_types, &[NUM_REFERENCES, codec_cfg.max_len])?,
        &Array::from_f32(&c_coords, &[NUM_REFERENCES, codec_cfg.max_len, 6])?,
    )?;
    let t = vae.config().num_latent_tokens;
    let c = vae.config().latent_dim;
    let latent = flow.sample_latents(
        &smu.reshape(&[1, NUM_REFERENCES, t, c])?,
        &cmu.reshape(&[1, NUM_REFERENCES, t, c])?,
        sampling,
    )?;
    let (logits, coords) = vae.decode(&latent)?;
    let pred_types = logits
        .argmax_axis(-1, false)?
        .astype(DType::Int32)?
        .squeeze_axis(0)?
        .to_vec_i32()?;
    let pred_coords = coords.squeeze_axis(0)?.to_vec_f32()?;
    let Ok(decoded) = decode_fvf_tokens(&pred_types, &pred_coords, codec_cfg.upem, Some(content_refs.codepoint)) else {
        return Ok((false, 0.0));
    };
    let Ok((glyph, _)) = finalize_generated_outline(
        &decoded,
        content_refs.codepoint,
        MODEL_ID_REF_XL,
        vec!["promotion_gate_flow".to_string()],
        0,
        &CleanupConfig::default(),
    ) else {
        return Ok((false, 0.0));
    };
    let opts = RasterOptions::new(128, 128);
    let ref_bm = rasterize_outline(&content_refs.slots[0].outline, &opts)?;
    let dec_bm = rasterize_outline(&glyph.to_raw_outline(), &opts)?;
    Ok((true, ref_bm.iou(&dec_bm, 128)?))
}

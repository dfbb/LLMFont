//! Shared weight-loading and validation helpers over `CheckpointArchive` and `SafetensorsAsset`.

use std::collections::BTreeSet;

use llmfont_mlx::{Array, CheckpointArchive, DType, SafetensorsAsset, TensorMeta};
use serde::{Deserialize, Serialize};

use crate::error::{GenError, GenResult};
use crate::flow::{expected_flow_specs, FlowConfig};
use crate::vae::{expected_vae_specs, FvfVaeConfig};

/// Expected tensor contract entry (`name`, `dtype`, `shape`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TensorSpec {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

impl TensorSpec {
    pub fn f32(name: impl Into<String>, shape: Vec<usize>) -> Self {
        Self {
            name: name.into(),
            dtype: DType::Float32,
            shape,
        }
    }
}

/// Summary returned by `validate_ref_xl_checkpoint` / `validate_ref_xl_safetensors`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightValidationReport {
    pub total_tensors: usize,
    pub vae_tensors: usize,
    pub flow_tensors: usize,
    pub pad_row_norm: f32,
}

/// Uniform read-only weight source abstracting `.ckpt` archives and native `.safetensors` assets.
pub(crate) trait WeightSource {
    fn tensor_names(&self) -> Vec<String>;
    fn tensor_meta(&self, name: &str) -> Option<TensorMeta>;
    fn read_tensor_f32(&mut self, name: &str) -> GenResult<Vec<f32>>;
    fn load_array(&mut self, name: &str) -> GenResult<Array>;
    fn metadata_max_len(&self) -> Option<usize>;
}

impl WeightSource for CheckpointArchive {
    fn tensor_names(&self) -> Vec<String> {
        CheckpointArchive::tensor_names(self)
            .into_iter()
            .map(ToOwned::to_owned)
            .collect()
    }

    fn tensor_meta(&self, name: &str) -> Option<TensorMeta> {
        CheckpointArchive::tensor_meta(self, name).cloned()
    }

    fn read_tensor_f32(&mut self, name: &str) -> GenResult<Vec<f32>> {
        Ok(CheckpointArchive::read_tensor_f32(self, name)?)
    }

    fn load_array(&mut self, name: &str) -> GenResult<Array> {
        Ok(CheckpointArchive::load_array(self, name)?)
    }

    fn metadata_max_len(&self) -> Option<usize> {
        self.hyper_parameters()
            .get("vae_checkpoint")
            .and_then(|v| v.get("max_len"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize)
            .or_else(|| {
                self.hyper_parameters()
                    .get("max_len")
                    .and_then(|v| v.as_u64())
                    .map(|n| n as usize)
            })
    }
}

impl WeightSource for SafetensorsAsset {
    fn tensor_names(&self) -> Vec<String> {
        SafetensorsAsset::tensor_names(self)
            .into_iter()
            .map(ToOwned::to_owned)
            .collect()
    }

    fn tensor_meta(&self, name: &str) -> Option<TensorMeta> {
        SafetensorsAsset::tensor_meta(self, name).cloned()
    }

    fn read_tensor_f32(&mut self, name: &str) -> GenResult<Vec<f32>> {
        let meta = SafetensorsAsset::tensor_meta(self, name)
            .ok_or_else(|| GenError::WeightMismatch(format!("missing tensor {name:?}")))?
            .clone();
        if meta.dtype != DType::Float32 {
            return Err(GenError::WeightMismatch(format!(
                "tensor {name:?} expected f32, got {}",
                meta.dtype.name()
            )));
        }
        let bytes = SafetensorsAsset::read_tensor_bytes(self, name)?;
        let out = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect();
        Ok(out)
    }

    fn load_array(&mut self, name: &str) -> GenResult<Array> {
        Ok(SafetensorsAsset::load_array(self, name)?)
    }

    fn metadata_max_len(&self) -> Option<usize> {
        self.metadata()
            .get("max_len")
            .and_then(|s| s.parse::<usize>().ok())
    }
}

pub(crate) fn reject_str_xl_names(names: &[String]) -> GenResult<()> {
    if names.iter().any(|n| n.contains("character_embedding")) {
        return Err(GenError::UnsupportedModel(
            "FlowVecFont-STR/XL (character_embedding) is out of scope; only FlowVecFont-REF/XL is supported"
                .to_string(),
        ));
    }
    Ok(())
}

pub(crate) fn validate_specs(
    source: &impl WeightSource,
    specs: &[TensorSpec],
    expected_max_len: Option<usize>,
) -> GenResult<()> {
    let names = source.tensor_names();
    reject_str_xl_names(&names)?;
    if let Some(want) = expected_max_len {
        let actual = source.metadata_max_len().ok_or_else(|| {
            GenError::WeightMismatch(format!(
                "checkpoint missing required metadata max_len (expected {want})"
            ))
        })?;
        if want != actual {
            return Err(GenError::WeightMismatch(format!(
                "configured max_len={want} does not match checkpoint metadata max_len={actual}"
            )));
        }
    }
    let available: BTreeSet<&str> = names.iter().map(String::as_str).collect();
    for spec in specs {
        if !available.contains(spec.name.as_str()) {
            return Err(GenError::WeightMismatch(format!(
                "missing required tensor {:?}",
                spec.name
            )));
        }
        let meta = source
            .tensor_meta(&spec.name)
            .ok_or_else(|| GenError::WeightMismatch(format!("missing meta for {:?}", spec.name)))?;
        if meta.shape != spec.shape {
            return Err(GenError::WeightMismatch(format!(
                "tensor {:?} shape mismatch: expected {:?}, got {:?}",
                spec.name, spec.shape, meta.shape
            )));
        }
        if meta.dtype != spec.dtype {
            return Err(GenError::WeightMismatch(format!(
                "tensor {:?} dtype mismatch: expected {}, got {}",
                spec.name,
                spec.dtype.name(),
                meta.dtype.name()
            )));
        }
    }
    Ok(())
}

/// Verify `ElementType::Pad == 0` against `vae.encoder.embed.type_embedding.weight[0]`.
/// Row 0 (`padding_idx = 0`) must have exact L2 norm `0.0`, while rows `1..rows` must be non-zero.
pub fn verify_pad_zero_invariant(weights: &[f32], rows: usize, dim: usize) -> GenResult<f32> {
    if rows < 2 || dim == 0 || weights.len() != rows * dim {
        return Err(GenError::WeightMismatch(format!(
            "invalid type_embedding buffer len={} for shape [{rows}, {dim}]",
            weights.len()
        )));
    }
    let norm0 = row_l2_norm(&weights[..dim]);
    if norm0 != 0.0 {
        return Err(GenError::WeightMismatch(format!(
            "ElementType::PAD invariant violated: type_embedding[0] L2 norm is {norm0}, expected 0.0"
        )));
    }
    for r in 1..rows {
        let nr = row_l2_norm(&weights[r * dim..(r + 1) * dim]);
        if !nr.is_finite() || nr == 0.0 {
            return Err(GenError::WeightMismatch(format!(
                "type_embedding[{r}] has invalid L2 norm {nr}"
            )));
        }
    }
    Ok(norm0)
}

fn row_l2_norm(row: &[f32]) -> f32 {
    row.iter().map(|v| v * v).sum::<f32>().sqrt()
}

/// Validate a `FlowVecFont-REF/XL` `.ckpt` archive without loading tensors onto Metal/GPU.
pub fn validate_ref_xl_checkpoint(
    archive: &mut CheckpointArchive,
    vae_cfg: &FvfVaeConfig,
    flow_cfg: &FlowConfig,
) -> GenResult<WeightValidationReport> {
    validate_ref_xl_source(archive, vae_cfg, flow_cfg)
}

/// Borrowed `WeightSource` wrapper for immutable `SafetensorsAsset`.
pub(crate) struct SafetensorsRef<'a>(pub &'a SafetensorsAsset);

impl WeightSource for SafetensorsRef<'_> {
    fn tensor_names(&self) -> Vec<String> {
        self.0
            .tensor_names()
            .into_iter()
            .map(ToOwned::to_owned)
            .collect()
    }

    fn tensor_meta(&self, name: &str) -> Option<TensorMeta> {
        self.0.tensor_meta(name).cloned()
    }

    fn read_tensor_f32(&mut self, name: &str) -> GenResult<Vec<f32>> {
        let meta = self
            .0
            .tensor_meta(name)
            .ok_or_else(|| GenError::WeightMismatch(format!("missing tensor {name:?}")))?;
        if meta.dtype != DType::Float32 {
            return Err(GenError::WeightMismatch(format!(
                "tensor {name:?} expected f32, got {}",
                meta.dtype.name()
            )));
        }
        let bytes = self.0.read_tensor_bytes(name)?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect())
    }

    fn load_array(&mut self, name: &str) -> GenResult<Array> {
        Ok(self.0.load_array(name)?)
    }

    fn metadata_max_len(&self) -> Option<usize> {
        self.0
            .metadata()
            .get("max_len")
            .and_then(|s| s.parse::<usize>().ok())
    }
}

/// Validate a converted `FlowVecFont-REF/XL` `.safetensors` asset without loading onto Metal/GPU.
pub fn validate_ref_xl_safetensors(
    asset: &SafetensorsAsset,
    vae_cfg: &FvfVaeConfig,
    flow_cfg: &FlowConfig,
) -> GenResult<WeightValidationReport> {
    let mut wrapped = SafetensorsRef(asset);
    validate_ref_xl_source(&mut wrapped, vae_cfg, flow_cfg)
}

fn validate_ref_xl_source(
    source: &mut impl WeightSource,
    vae_cfg: &FvfVaeConfig,
    flow_cfg: &FlowConfig,
) -> GenResult<WeightValidationReport> {
    let vae_specs = expected_vae_specs(vae_cfg);
    let flow_specs = expected_flow_specs(flow_cfg);
    let mut all = Vec::with_capacity(vae_specs.len() + flow_specs.len());
    all.extend_from_slice(&vae_specs);
    all.extend_from_slice(&flow_specs);
    validate_specs(source, &all, Some(vae_cfg.max_len))?;

    let type_emb = source.read_tensor_f32("vae.encoder.embed.type_embedding.weight")?;
    let pad_row_norm = verify_pad_zero_invariant(&type_emb, 7, vae_cfg.d_model)?;

    Ok(WeightValidationReport {
        total_tensors: source.tensor_names().len(),
        vae_tensors: vae_specs.len(),
        flow_tensors: flow_specs.len(),
        pad_row_norm,
    })
}

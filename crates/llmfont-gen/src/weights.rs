//! Shared weight-loading and validation helpers over `llmfont_mlx::TensorSource`.

use std::collections::BTreeSet;

use llmfont_mlx::{Array, DType, TensorSource};
use serde::{Deserialize, Serialize};

use crate::codec::ElementType;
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

/// Summary returned by `validate_ref_xl_source`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeightValidationReport {
    pub total_tensors: usize,
    pub vae_tensors: usize,
    pub flow_tensors: usize,
    pub pad_row_norm: f32,
}

pub(crate) fn metadata_max_len(source: &dyn TensorSource) -> Option<usize> {
    source
        .metadata()
        .get("max_len")
        .and_then(|s| s.parse::<usize>().ok())
}

pub(crate) fn load_array_from_source(source: &mut dyn TensorSource, name: &str) -> GenResult<Array> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        let device = llmfont_mlx::Device::default_device()?;
        Ok(source.load_tensor(name, &device)?)
    }
    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        let info = source.tensor_info(name)?;
        let bytes = source.read_tensor_bytes(name)?;
        Ok(Array::from_raw_bytes(&bytes, &info.shape, info.dtype)?)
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
    source: &dyn TensorSource,
    specs: &[TensorSpec],
    expected_max_len: Option<usize>,
) -> GenResult<()> {
    let names = source.tensor_names();
    reject_str_xl_names(&names)?;
    if let Some(want) = expected_max_len {
        let actual = metadata_max_len(source).ok_or_else(|| {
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
            .tensor_info(&spec.name)
            .map_err(|_| GenError::WeightMismatch(format!("missing meta for {:?}", spec.name)))?;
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

/// Validate a `FlowVecFont-REF/XL` tensor source (`.ckpt`, `.safetensors`, or in-memory)
/// without loading tensors onto Metal/GPU.
pub fn validate_ref_xl_source(
    source: &mut dyn TensorSource,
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
    let pad_row_norm = verify_pad_zero_invariant(&type_emb, ElementType::COUNT, vae_cfg.d_model)?;

    Ok(WeightValidationReport {
        total_tensors: source.tensor_names().len(),
        vae_tensors: vae_specs.len(),
        flow_tensors: flow_specs.len(),
        pad_row_norm,
    })
}

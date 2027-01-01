//! Unified read-only tensor source interface across `.ckpt`, `.safetensors`, and in-memory maps.

use std::collections::BTreeMap;

use half::{bf16, f16};

use crate::safetensors_io::checked_nbytes;
use crate::{Array, DType, Device, MlxError, MlxResult, TensorMeta};

/// Uniform read-only weight source abstracting `.ckpt`/`.pth` archives, single or sharded
/// `.safetensors` assets, and in-memory test fixtures.
pub trait TensorSource {
    /// Returns tensor names sorted deterministically.
    fn tensor_names(&self) -> Vec<String>;

    /// Returns true if the source contains a tensor with `name`.
    fn contains(&self, name: &str) -> bool {
        self.tensor_info(name).is_ok()
    }

    /// Returns dtype, shape, element count, and byte length metadata for `name`.
    fn tensor_info(&self, name: &str) -> MlxResult<TensorMeta>;

    /// Returns normalized string metadata (e.g. `max_len`, `promoted`, `source_sha256`, `model_kind`).
    fn metadata(&self) -> &BTreeMap<String, String>;

    /// Reads the raw contiguous little-endian/native byte payload for `name`.
    fn read_tensor_bytes(&mut self, name: &str) -> MlxResult<Vec<u8>>;

    /// Reads `name` decoded to `f32`, supporting `F32`, `F16`, `BF16`, `I32`, `I64`, and `U8`.
    fn read_tensor_f32(&mut self, name: &str) -> MlxResult<Vec<f32>> {
        let info = self.tensor_info(name)?;
        let bytes = self.read_tensor_bytes(name)?;
        decode_tensor_to_f32(&bytes, info.dtype)
    }

    /// Loads `name` into an MLX [`Array`]. On non-Apple platforms this preserves the
    /// `MlxError::UnsupportedPlatform` contract after validating the tensor lookup.
    fn load_tensor(&mut self, name: &str, device: &Device) -> MlxResult<Array> {
        // MLX allocates arrays in unified memory; creation does not bind to a specific Device.
        let _ = device;
        let info = self.tensor_info(name)?;
        let bytes = self.read_tensor_bytes(name)?;
        Array::from_raw_bytes(&bytes, &info.shape, info.dtype)
    }
}

/// Decodes contiguous little-endian bytes for `F32`, `F16`, `BF16`, `I32`, `I64`, and `U8`.
pub(crate) fn decode_tensor_to_f32(bytes: &[u8], dtype: DType) -> MlxResult<Vec<f32>> {
    fn check_rem(rem: &[u8], dtype: DType) -> MlxResult<()> {
        if !rem.is_empty() {
            return Err(MlxError::InvalidArgument(format!(
                "unaligned byte length for {} tensor (trailing {} bytes)",
                dtype.name(),
                rem.len()
            )));
        }
        Ok(())
    }

    match dtype {
        DType::Float32 => {
            let (chunks, rem) = bytes.as_chunks::<4>();
            check_rem(rem, dtype)?;
            Ok(chunks.iter().map(|&c| f32::from_le_bytes(c)).collect())
        }
        DType::Float16 => {
            let (chunks, rem) = bytes.as_chunks::<2>();
            check_rem(rem, dtype)?;
            Ok(chunks
                .iter()
                .map(|&c| f16::from_le_bytes(c).to_f32())
                .collect())
        }
        DType::BFloat16 => {
            let (chunks, rem) = bytes.as_chunks::<2>();
            check_rem(rem, dtype)?;
            Ok(chunks
                .iter()
                .map(|&c| bf16::from_le_bytes(c).to_f32())
                .collect())
        }
        DType::Int32 => {
            let (chunks, rem) = bytes.as_chunks::<4>();
            check_rem(rem, dtype)?;
            Ok(chunks.iter().map(|&c| i32::from_le_bytes(c) as f32).collect())
        }
        DType::Int64 => {
            let (chunks, rem) = bytes.as_chunks::<8>();
            check_rem(rem, dtype)?;
            Ok(chunks.iter().map(|&c| i64::from_le_bytes(c) as f32).collect())
        }
        DType::Uint8 => Ok(bytes.iter().map(|&b| b as f32).collect()),
        other => Err(MlxError::DTypeMismatch {
            expected: DType::Float32,
            actual: other,
        }),
    }
}

/// Lightweight in-memory [`TensorSource`] adapter for zero-disk unit tests.
#[derive(Debug, Clone, Default)]
pub struct InMemoryTensorSource {
    tensors: BTreeMap<String, (TensorMeta, Vec<u8>)>,
    metadata: BTreeMap<String, String>,
}

impl InMemoryTensorSource {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_metadata(mut self, metadata: BTreeMap<String, String>) -> Self {
        self.metadata = metadata;
        self
    }

    pub fn insert_metadata(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.metadata.insert(key.into(), value.into());
    }

    pub fn insert_bytes(
        &mut self,
        name: impl Into<String>,
        dtype: DType,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    ) -> MlxResult<()> {
        let name = name.into();
        let expected = checked_nbytes(&shape, dtype, &name)?;
        if bytes.len() as u64 != expected {
            return Err(MlxError::InvalidArgument(format!(
                "tensor {name:?} byte length mismatch: expected {expected}, got {}",
                bytes.len()
            )));
        }
        self.tensors
            .insert(name.clone(), (TensorMeta { name, dtype, shape }, bytes));
        Ok(())
    }

    pub fn insert_f32(
        &mut self,
        name: impl Into<String>,
        shape: Vec<usize>,
        data: &[f32],
    ) -> MlxResult<()> {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.insert_bytes(name, DType::Float32, shape, bytes)
    }
}

impl TensorSource for InMemoryTensorSource {
    fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }

    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn tensor_info(&self, name: &str) -> MlxResult<TensorMeta> {
        self.tensors
            .get(name)
            .map(|(meta, _)| meta.clone())
            .ok_or_else(|| MlxError::InvalidArgument(format!("tensor not found: {name:?}")))
    }

    fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    fn read_tensor_bytes(&mut self, name: &str) -> MlxResult<Vec<u8>> {
        self.tensors
            .get(name)
            .map(|(_, bytes)| bytes.clone())
            .ok_or_else(|| MlxError::InvalidArgument(format!("tensor not found: {name:?}")))
    }
}

impl TensorSource for &InMemoryTensorSource {
    fn tensor_names(&self) -> Vec<String> {
        TensorSource::tensor_names(*self)
    }

    fn contains(&self, name: &str) -> bool {
        TensorSource::contains(*self, name)
    }

    fn tensor_info(&self, name: &str) -> MlxResult<TensorMeta> {
        TensorSource::tensor_info(*self, name)
    }

    fn metadata(&self) -> &BTreeMap<String, String> {
        TensorSource::metadata(*self)
    }

    fn read_tensor_bytes(&mut self, name: &str) -> MlxResult<Vec<u8>> {
        self.tensors
            .get(name)
            .map(|(_, bytes)| bytes.clone())
            .ok_or_else(|| MlxError::InvalidArgument(format!("tensor not found: {name:?}")))
    }
}

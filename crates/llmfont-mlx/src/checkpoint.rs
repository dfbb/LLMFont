//! Pure-Rust ZIP/ZIP64 PyTorch checkpoint reader (`.ckpt` / `.pth`).

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use serde::{Deserialize, Serialize};
use zip::CompressionMethod;
use zip::ZipArchive;

use crate::pickle::{parse_pickle_ast, ByteOrder, CheckpointLimits, TensorDescriptor};
use crate::{Array, DType, Device, MlxError, MlxResult, TensorSource};

/// Byte-order handling policy when reading raw PyTorch storage buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ByteOrderPolicy {
    LittleOnly,
    ConvertToNative,
}

/// Canonical tensor metadata shared by checkpoint and safetensors loaders.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

impl TensorMeta {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn nbytes(&self) -> usize {
        self.numel() * self.dtype.size_bytes()
    }
}

#[derive(Debug, Clone)]
struct ArchiveEntryInfo {
    zip_index: usize,
    data_start: u64,
    size: u64,
    stored: bool,
}

fn validate_entry_name(name: &str) -> MlxResult<()> {
    if name.is_empty() || name.contains('\0') || name.contains('\\') || name.starts_with('/') {
        return Err(MlxError::PickleSecurity(format!(
            "invalid archive entry path: {name:?}"
        )));
    }
    for component in name.split('/') {
        if component == ".." {
            return Err(MlxError::PickleSecurity(format!(
                "path traversal in archive entry: {name:?}"
            )));
        }
    }
    Ok(())
}

fn checked_numel(shape: &[usize], name: &str) -> MlxResult<usize> {
    shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d).ok_or_else(|| {
            MlxError::Checkpoint(format!("tensor {name:?} shape overflows usize: {shape:?}"))
        })
    })
}

fn is_c_contiguous(shape: &[usize], strides: &[usize]) -> bool {
    let mut expected = 1usize;
    for (&dim, &stride) in shape.iter().rev().zip(strides.iter().rev()) {
        if dim > 1 && stride != expected {
            return false;
        }
        expected = expected.saturating_mul(dim);
    }
    true
}

fn read_bounded(reader: impl Read, limit: u64, label: &str) -> MlxResult<Vec<u8>> {
    let mut out = Vec::new();
    let read_limit = limit.saturating_add(1);
    reader
        .take(read_limit)
        .read_to_end(&mut out)
        .map_err(|e| MlxError::Checkpoint(format!("failed reading {label}: {e}")))?;
    if (out.len() as u64) > limit {
        return Err(MlxError::Checkpoint(format!(
            "{label} exceeded max allowed size ({limit} bytes)"
        )));
    }
    Ok(out)
}

fn swap_endianness_in_place(bytes: &mut [u8], elem_size: usize) {
    if elem_size <= 1 {
        return;
    }
    for chunk in bytes.chunks_exact_mut(elem_size) {
        chunk.reverse();
    }
}

fn build_checkpoint_metadata(
    hyper_parameters: &BTreeMap<String, serde_json::Value>,
) -> MlxResult<BTreeMap<String, String>> {
    let mut metadata = BTreeMap::new();
    metadata.insert("source_format".to_string(), "pytorch-zip64-ast".to_string());
    let max_len = hyper_parameters
        .get("vae_checkpoint")
        .and_then(|v| v.get("max_len"))
        .and_then(|v| v.as_u64())
        .or_else(|| hyper_parameters.get("max_len").and_then(|v| v.as_u64()));
    if let Some(max_len) = max_len {
        metadata.insert("max_len".to_string(), max_len.to_string());
    }
    if !hyper_parameters.is_empty() {
        metadata.insert(
            "hyper_parameters".to_string(),
            serde_json::to_string(hyper_parameters)?,
        );
    }
    Ok(metadata)
}

/// Safe pure-Rust reader over ZIP/ZIP64 PyTorch `.ckpt` / `.pth` archives.
pub struct CheckpointArchive {
    archive: ZipArchive<BufReader<File>>,
    raw_file: File,
    entries: HashMap<String, ArchiveEntryInfo>,
    root_prefix: String,
    byte_order: ByteOrder,
    limits: CheckpointLimits,
    descriptors: BTreeMap<String, TensorDescriptor>,
    metas: BTreeMap<String, TensorMeta>,
    hyper_parameters: BTreeMap<String, serde_json::Value>,
    metadata: BTreeMap<String, String>,
    ignored_metadata_keys: Vec<String>,
}

impl CheckpointArchive {
    pub fn open(path: impl AsRef<Path>) -> MlxResult<Self> {
        Self::open_with_limits(
            path,
            CheckpointLimits::default(),
            ByteOrderPolicy::ConvertToNative,
        )
    }

    pub fn open_with_limits(
        path: impl AsRef<Path>,
        limits: CheckpointLimits,
        byte_order_policy: ByteOrderPolicy,
    ) -> MlxResult<Self> {
        let path = path.as_ref();
        let file = File::open(path)?;
        let raw_file = File::open(path)?;
        let file_len = raw_file.metadata()?.len();
        let mut archive = ZipArchive::new(BufReader::new(file))
            .map_err(|e| MlxError::Checkpoint(format!("invalid ZIP/ZIP64 archive: {e}")))?;

        if archive.len() > limits.max_archive_entries {
            return Err(MlxError::PickleSecurity(format!(
                "archive entry count ({}) exceeds limit ({})",
                archive.len(),
                limits.max_archive_entries
            )));
        }

        let mut entries = HashMap::with_capacity(archive.len());
        let mut pkl_entries = Vec::new();
        for idx in 0..archive.len() {
            let entry = archive
                .by_index(idx)
                .map_err(|e| MlxError::Checkpoint(format!("failed reading zip entry {idx}: {e}")))?;
            let name = entry.name().to_string();
            validate_entry_name(&name)?;
            let stored = entry.compression() == CompressionMethod::Stored;
            let data_start = entry.data_start();
            let size = entry.size();
            if stored {
                let end = data_start.checked_add(size).ok_or_else(|| {
                    MlxError::Checkpoint(format!("archive entry {name:?} offset overflow"))
                })?;
                if end > file_len {
                    return Err(MlxError::Checkpoint(format!(
                        "archive entry {name:?} exceeds file boundary ({end} > {file_len})"
                    )));
                }
            }
            if name == "data.pkl" || name.ends_with("/data.pkl") {
                pkl_entries.push(name.clone());
            }
            entries.insert(
                name,
                ArchiveEntryInfo {
                    zip_index: idx,
                    data_start,
                    size,
                    stored,
                },
            );
        }

        if pkl_entries.len() != 1 {
            return Err(MlxError::Checkpoint(format!(
                "expected exactly 1 data.pkl entry in checkpoint archive, found {}",
                pkl_entries.len()
            )));
        }
        let pkl_name = pkl_entries.remove(0);
        let root_prefix = pkl_name.strip_suffix("data.pkl").unwrap_or("").to_string();

        // Read optional byteorder marker.
        let byte_order_name = format!("{root_prefix}byteorder");
        let byte_order = if let Some(info) = entries.get(&byte_order_name).cloned() {
            let raw = Self::read_entry_bounded(&mut archive, &mut raw_file.try_clone()?, &info, 64, &byte_order_name)?;
            let text = std::str::from_utf8(&raw)
                .map_err(|_| MlxError::Checkpoint("byteorder entry is not valid UTF-8".into()))?
                .trim();
            match text {
                "little" => ByteOrder::Little,
                "big" => ByteOrder::Big,
                other => {
                    return Err(MlxError::Checkpoint(format!(
                        "unsupported checkpoint byteorder: {other:?}"
                    )));
                }
            }
        } else {
            ByteOrder::Little
        };
        if byte_order == ByteOrder::Big && byte_order_policy == ByteOrderPolicy::LittleOnly {
            return Err(MlxError::Checkpoint(
                "big-endian checkpoint rejected by ByteOrderPolicy::LittleOnly".into(),
            ));
        }

        let pkl_info = entries
            .get(&pkl_name)
            .cloned()
            .ok_or_else(|| MlxError::Checkpoint("missing data.pkl entry".into()))?;
        let pkl_bytes = Self::read_entry_bounded(
            &mut archive,
            &mut raw_file.try_clone()?,
            &pkl_info,
            limits.max_pickle_bytes,
            &pkl_name,
        )?;
        let parsed = parse_pickle_ast(&pkl_bytes, &limits)?;

        let mut metas = BTreeMap::new();
        for (name, desc) in &parsed.tensors {
            let _ = checked_numel(&desc.shape, name)?;
            metas.insert(
                name.clone(),
                TensorMeta {
                    name: name.clone(),
                    dtype: desc.storage.dtype,
                    shape: desc.shape.clone(),
                },
            );
        }

        let metadata = build_checkpoint_metadata(&parsed.hyper_parameters)?;

        Ok(Self {
            archive,
            raw_file,
            entries,
            root_prefix,
            byte_order,
            limits,
            descriptors: parsed.tensors,
            metas,
            hyper_parameters: parsed.hyper_parameters,
            metadata,
            ignored_metadata_keys: parsed.ignored_metadata_keys,
        })
    }

    fn read_entry_bounded(
        archive: &mut ZipArchive<BufReader<File>>,
        raw_file: &mut File,
        info: &ArchiveEntryInfo,
        limit: u64,
        label: &str,
    ) -> MlxResult<Vec<u8>> {
        if info.stored {
            if info.size > limit {
                return Err(MlxError::Checkpoint(format!(
                    "{label} size ({}) exceeds limit ({limit})",
                    info.size
                )));
            }
            raw_file.seek(SeekFrom::Start(info.data_start))?;
            let mut buf = vec![0u8; info.size as usize];
            raw_file.read_exact(&mut buf)?;
            Ok(buf)
        } else {
            let entry = archive
                .by_index(info.zip_index)
                .map_err(|e| MlxError::Checkpoint(format!("failed opening zip entry {label}: {e}")))?;
            read_bounded(entry, limit, label)
        }
    }

    fn read_storage_slice(
        &mut self,
        entry_name: &str,
        start_byte: u64,
        len_bytes: u64,
    ) -> MlxResult<Vec<u8>> {
        let info = self
            .entries
            .get(entry_name)
            .cloned()
            .ok_or_else(|| MlxError::Checkpoint(format!("missing storage entry {entry_name:?}")))?;
        if len_bytes > self.limits.max_decompressed_bytes {
            return Err(MlxError::Checkpoint(format!(
                "storage read ({len_bytes} bytes) exceeds limit ({})",
                self.limits.max_decompressed_bytes
            )));
        }
        let end_byte = start_byte
            .checked_add(len_bytes)
            .ok_or_else(|| MlxError::Checkpoint("storage byte range overflow".into()))?;
        if end_byte > info.size {
            return Err(MlxError::Checkpoint(format!(
                "storage entry {entry_name:?} out of bounds: need [{start_byte}, {end_byte}), size={}",
                info.size
            )));
        }
        if info.stored {
            let file_pos = info
                .data_start
                .checked_add(start_byte)
                .ok_or_else(|| MlxError::Checkpoint("file offset overflow".into()))?;
            self.raw_file.seek(SeekFrom::Start(file_pos))?;
            let mut buf = vec![0u8; len_bytes as usize];
            self.raw_file.read_exact(&mut buf)?;
            Ok(buf)
        } else {
            // Bounded decompression prevents zip bombs before slicing.
            let entry = self
                .archive
                .by_index(info.zip_index)
                .map_err(|e| MlxError::Checkpoint(format!("failed opening {entry_name}: {e}")))?;
            let full = read_bounded(entry, self.limits.max_decompressed_bytes, entry_name)?;
            if end_byte > (full.len() as u64) {
                return Err(MlxError::Checkpoint(format!(
                    "decompressed storage {entry_name:?} shorter than declared range"
                )));
            }
            Ok(full[start_byte as usize..end_byte as usize].to_vec())
        }
    }

    pub fn byte_order(&self) -> ByteOrder {
        self.byte_order
    }

    pub fn root_prefix(&self) -> &str {
        &self.root_prefix
    }

    pub fn tensor_names(&self) -> Vec<&str> {
        self.metas.keys().map(String::as_str).collect()
    }

    pub fn tensor_meta(&self, name: &str) -> Option<&TensorMeta> {
        self.metas.get(name)
    }

    pub fn tensor_descriptor(&self, name: &str) -> Option<&TensorDescriptor> {
        self.descriptors.get(name)
    }

    pub fn hyper_parameters(&self) -> &BTreeMap<String, serde_json::Value> {
        &self.hyper_parameters
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn ignored_metadata_keys(&self) -> &[String] {
        &self.ignored_metadata_keys
    }

    /// Reads one tensor into a contiguous native-endian byte buffer, resolving shared storages
    /// and materializing non-contiguous strides safely.
    pub fn read_tensor_bytes(&mut self, name: &str) -> MlxResult<Vec<u8>> {
        let desc = self
            .descriptors
            .get(name)
            .cloned()
            .ok_or_else(|| MlxError::Checkpoint(format!("tensor not found: {name:?}")))?;
        let elem_size = desc.storage.dtype.size_bytes();
        let numel = checked_numel(&desc.shape, name)?;
        if numel > self.limits.max_tensor_elements {
            return Err(MlxError::Checkpoint(format!(
                "tensor {name:?} element count ({numel}) exceeds limit ({})",
                self.limits.max_tensor_elements
            )));
        }
        let storage_entry = format!("{}data/{}", self.root_prefix, desc.storage.key);
        if !self.entries.contains_key(&storage_entry) {
            return Err(MlxError::Checkpoint(format!(
                "missing storage entry {storage_entry:?} referenced by tensor {name:?}"
            )));
        }
        if numel == 0 {
            return Ok(Vec::new());
        }

        // Compute max linear offset touched by this tensor view (checked for overflow).
        let mut max_rel = 0usize;
        for (&dim, &stride) in desc.shape.iter().zip(desc.strides.iter()) {
            if dim > 1 {
                let term = (dim - 1).checked_mul(stride).ok_or_else(|| {
                    MlxError::Checkpoint(format!("tensor {name:?} stride math overflow"))
                })?;
                max_rel = max_rel.checked_add(term).ok_or_else(|| {
                    MlxError::Checkpoint(format!("tensor {name:?} max offset overflow"))
                })?;
            }
        }
        let max_elem_excl = desc
            .storage_offset
            .checked_add(max_rel)
            .and_then(|v| v.checked_add(1))
            .ok_or_else(|| {
                MlxError::Checkpoint(format!("tensor {name:?} storage offset overflow"))
            })?;
        if max_elem_excl > desc.storage.numel {
            return Err(MlxError::Checkpoint(format!(
                "tensor {name:?} exceeds declared storage numel ({max_elem_excl} > {})",
                desc.storage.numel
            )));
        }

        let out_bytes = numel.checked_mul(elem_size).ok_or_else(|| {
            MlxError::Checkpoint(format!("tensor {name:?} byte count overflow"))
        })?;
        let mut out = if is_c_contiguous(&desc.shape, &desc.strides) {
            let start_byte = (desc.storage_offset as u64)
                .checked_mul(elem_size as u64)
                .ok_or_else(|| MlxError::Checkpoint("storage start byte overflow".into()))?;
            self.read_storage_slice(&storage_entry, start_byte, out_bytes as u64)?
        } else {
            let start_byte = (desc.storage_offset as u64)
                .checked_mul(elem_size as u64)
                .ok_or_else(|| MlxError::Checkpoint("storage start byte overflow".into()))?;
            let span_elems = max_rel.checked_add(1).ok_or_else(|| {
                MlxError::Checkpoint(format!("tensor {name:?} span overflow"))
            })?;
            let span_bytes = (span_elems as u64)
                .checked_mul(elem_size as u64)
                .ok_or_else(|| MlxError::Checkpoint("storage span byte overflow".into()))?;
            let src = self.read_storage_slice(&storage_entry, start_byte, span_bytes)?;
            let mut dst = vec![0u8; out_bytes];
            let rank = desc.shape.len();
            let mut coords = vec![0usize; rank];
            for linear in 0..numel {
                let mut rel = 0usize;
                for d in 0..rank {
                    rel += coords[d] * desc.strides[d];
                }
                let s_off = rel * elem_size;
                let d_off = linear * elem_size;
                dst[d_off..d_off + elem_size].copy_from_slice(&src[s_off..s_off + elem_size]);
                for d in (0..rank).rev() {
                    coords[d] += 1;
                    if coords[d] < desc.shape[d] {
                        break;
                    }
                    coords[d] = 0;
                }
            }
            dst
        };

        if self.byte_order == ByteOrder::Big {
            swap_endianness_in_place(&mut out, elem_size);
        }
        Ok(out)
    }

    pub fn read_tensor_f32(&mut self, name: &str) -> MlxResult<Vec<f32>> {
        let meta = self
            .tensor_meta(name)
            .ok_or_else(|| MlxError::Checkpoint(format!("tensor not found: {name:?}")))?
            .clone();
        if meta.dtype != DType::Float32 {
            return Err(MlxError::DTypeMismatch {
                expected: DType::Float32,
                actual: meta.dtype,
            });
        }
        let bytes = self.read_tensor_bytes(name)?;
        let mut out = Vec::with_capacity(meta.numel());
        let (chunks, _) = bytes.as_chunks::<4>();
        for chunk in chunks {
            out.push(f32::from_le_bytes(*chunk));
        }
        Ok(out)
    }

    /// Loads one tensor directly into an `llmfont_mlx::Array`.
    pub fn load_array(&mut self, name: &str) -> MlxResult<Array> {
        let meta = self
            .tensor_meta(name)
            .ok_or_else(|| MlxError::Checkpoint(format!("tensor not found: {name:?}")))?
            .clone();
        let bytes = self.read_tensor_bytes(name)?;
        Array::from_raw_bytes(&bytes, &meta.shape, meta.dtype)
    }

    /// Streams all tensors in contiguous native-endian layout to an atomic `.safetensors` file.
    pub fn convert_to_safetensors(&mut self, out_path: impl AsRef<Path>) -> MlxResult<()> {
        let metas: Vec<TensorMeta> = self.metas.values().cloned().collect();
        let metadata = self.metadata.clone();
        let _ = crate::safetensors_io::write_safetensors_streaming(
            out_path.as_ref(),
            &metas,
            &metadata,
            |meta, writer| {
                use std::io::Write;
                let bytes = self.read_tensor_bytes(&meta.name)?;
                writer.write_all(&bytes)?;
                Ok(bytes.len() as u64)
            },
        )?;
        Ok(())
    }
}

impl TensorSource for CheckpointArchive {
    fn tensor_names(&self) -> Vec<String> {
        self.metas.keys().cloned().collect()
    }

    fn contains(&self, name: &str) -> bool {
        self.metas.contains_key(name)
    }

    fn tensor_info(&self, name: &str) -> MlxResult<TensorMeta> {
        self.metas
            .get(name)
            .cloned()
            .ok_or_else(|| MlxError::Checkpoint(format!("tensor not found: {name:?}")))
    }

    fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    fn read_tensor_bytes(&mut self, name: &str) -> MlxResult<Vec<u8>> {
        CheckpointArchive::read_tensor_bytes(self, name)
    }

    fn load_tensor(&mut self, name: &str, device: &Device) -> MlxResult<Array> {
        let _ = device;
        self.load_array(name)
    }
}

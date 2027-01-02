//! Native single-file and multi-shard `.safetensors` loader, atomic writer, and content-hashed cache.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use memmap2::Mmap;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::checkpoint::{CheckpointArchive, TensorMeta};
use crate::pickle::CheckpointLimits;
use crate::{Array, DType, Device, MlxError, MlxResult, TensorSource};

static TMP_COUNTER: AtomicU64 = AtomicU64::new(0);

fn dtype_to_st(dtype: DType) -> MlxResult<&'static str> {
    match dtype {
        DType::Bool => Ok("BOOL"),
        DType::Uint8 => Ok("U8"),
        DType::Uint16 => Ok("U16"),
        DType::Uint32 => Ok("U32"),
        DType::Uint64 => Ok("U64"),
        DType::Int8 => Ok("I8"),
        DType::Int16 => Ok("I16"),
        DType::Int32 => Ok("I32"),
        DType::Int64 => Ok("I64"),
        DType::Float16 => Ok("F16"),
        DType::BFloat16 => Ok("BF16"),
        DType::Float32 => Ok("F32"),
        DType::Float64 => Ok("F64"),
        DType::Complex64 => Err(MlxError::Safetensors(
            "Complex64 is not supported in safetensors format".into(),
        )),
    }
}

fn dtype_from_st(s: &str) -> MlxResult<DType> {
    match s {
        "BOOL" => Ok(DType::Bool),
        "U8" => Ok(DType::Uint8),
        "U16" => Ok(DType::Uint16),
        "U32" => Ok(DType::Uint32),
        "U64" => Ok(DType::Uint64),
        "I8" => Ok(DType::Int8),
        "I16" => Ok(DType::Int16),
        "I32" => Ok(DType::Int32),
        "I64" => Ok(DType::Int64),
        "F16" => Ok(DType::Float16),
        "BF16" => Ok(DType::BFloat16),
        "F32" => Ok(DType::Float32),
        "F64" => Ok(DType::Float64),
        other => Err(MlxError::Safetensors(format!(
            "unsupported safetensors dtype: {other:?}"
        ))),
    }
}

fn validate_shard_filename(name: &str) -> MlxResult<()> {
    if name.is_empty()
        || name.contains('/')
        || name.contains('\\')
        || name.contains('\0')
        || name == "."
        || name == ".."
    {
        return Err(MlxError::PickleSecurity(format!(
            "invalid shard filename in safetensors index: {name:?}"
        )));
    }
    Ok(())
}

pub(crate) fn checked_nbytes(shape: &[usize], dtype: DType, name: &str) -> MlxResult<u64> {
    let numel = shape.iter().try_fold(1u64, |acc, &d| {
        acc.checked_mul(d as u64).ok_or_else(|| {
            MlxError::Safetensors(format!("tensor {name:?} shape overflows u64: {shape:?}"))
        })
    })?;
    numel.checked_mul(dtype.size_bytes() as u64).ok_or_else(|| {
        MlxError::Safetensors(format!("tensor {name:?} byte length overflows u64"))
    })
}

fn read_file_bounded(path: &Path, limit: u64, label: &str) -> MlxResult<Vec<u8>> {
    let file = File::open(path)?;
    let mut out = Vec::new();
    file.take(limit.saturating_add(1)).read_to_end(&mut out)?;
    if (out.len() as u64) > limit {
        return Err(MlxError::Safetensors(format!(
            "{label} exceeds header limit ({limit} bytes): {}",
            path.display()
        )));
    }
    Ok(out)
}

#[derive(Debug, Clone)]
struct ShardTensorLoc {
    shard_idx: usize,
    meta: TensorMeta,
    start: u64,
    end: u64,
}

struct MappedShard {
    mmap: Mmap,
    data_start: u64,
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, ShardTensorLoc>,
}

struct ValidatedShardHeader {
    data_start: u64,
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, ShardTensorLoc>,
}

fn read_and_validate_shard_header(
    file: &mut File,
    path: &Path,
    shard_idx: usize,
    limits: &CheckpointLimits,
) -> MlxResult<ValidatedShardHeader> {
    let file_len = file.metadata()?.len();
    if file_len < 8 {
        return Err(MlxError::Safetensors(format!(
            "safetensors file too short ({file_len} bytes): {}",
            path.display()
        )));
    }
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len > limits.max_safetensors_header_bytes {
        return Err(MlxError::Safetensors(format!(
            "safetensors header ({header_len} bytes) exceeds limit ({})",
            limits.max_safetensors_header_bytes
        )));
    }
    let data_start = 8u64
        .checked_add(header_len)
        .ok_or_else(|| MlxError::Safetensors("header offset overflow".into()))?;
    if data_start > file_len {
        return Err(MlxError::Safetensors(format!(
            "safetensors header exceeds file length ({data_start} > {file_len}): {}",
            path.display()
        )));
    }
    let data_len = file_len - data_start;

    let mut header_bytes = vec![0u8; header_len as usize];
    file.read_exact(&mut header_bytes)?;
    let header_json: serde_json::Map<String, serde_json::Value> =
        serde_json::from_slice(&header_bytes)
            .map_err(|e| MlxError::Safetensors(format!("invalid safetensors header JSON: {e}")))?;

    let mut metadata = BTreeMap::new();
    let mut tensors = BTreeMap::new();
    let mut intervals = Vec::new();

    for (name, val) in header_json {
        if name == "__metadata__" {
            let obj = val.as_object().ok_or_else(|| {
                MlxError::Safetensors("safetensors __metadata__ must be a JSON object".into())
            })?;
            for (mk, mv) in obj {
                let ms = mv.as_str().ok_or_else(|| {
                    MlxError::Safetensors(format!(
                        "safetensors __metadata__[{mk:?}] must be a string"
                    ))
                })?;
                metadata.insert(mk.clone(), ms.to_string());
            }
            continue;
        }
        let obj = val.as_object().ok_or_else(|| {
            MlxError::Safetensors(format!("tensor header {name:?} must be JSON object"))
        })?;
        let dtype_str = obj
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or_else(|| MlxError::Safetensors(format!("tensor {name:?} missing dtype")))?;
        let dtype = dtype_from_st(dtype_str)?;
        let shape_arr = obj
            .get("shape")
            .and_then(|v| v.as_array())
            .ok_or_else(|| MlxError::Safetensors(format!("tensor {name:?} missing shape")))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim_val in shape_arr {
            let dim_u64 = dim_val.as_u64().ok_or_else(|| {
                MlxError::Safetensors(format!("tensor {name:?} has invalid shape dim"))
            })?;
            let dim = usize::try_from(dim_u64).map_err(|_| {
                MlxError::Safetensors(format!("tensor {name:?} shape dim overflows usize"))
            })?;
            shape.push(dim);
        }
        let offsets = obj
            .get("data_offsets")
            .and_then(|v| v.as_array())
            .ok_or_else(|| {
                MlxError::Safetensors(format!("tensor {name:?} missing data_offsets"))
            })?;
        if offsets.len() != 2 {
            return Err(MlxError::Safetensors(format!(
                "tensor {name:?} data_offsets must have length 2"
            )));
        }
        let start = offsets[0]
            .as_u64()
            .ok_or_else(|| MlxError::Safetensors(format!("tensor {name:?} invalid start offset")))?;
        let end = offsets[1]
            .as_u64()
            .ok_or_else(|| MlxError::Safetensors(format!("tensor {name:?} invalid end offset")))?;
        if start > end || end > data_len {
            return Err(MlxError::Safetensors(format!(
                "tensor {name:?} offsets [{start}, {end}) out of bounds (data_len={data_len})"
            )));
        }
        let expected = checked_nbytes(&shape, dtype, &name)?;
        if end - start != expected {
            return Err(MlxError::Safetensors(format!(
                "tensor {name:?} byte length mismatch: expected {expected}, got {}",
                end - start
            )));
        }
        intervals.push((start, end));
        tensors.insert(
            name.clone(),
            ShardTensorLoc {
                shard_idx,
                meta: TensorMeta { name, dtype, shape },
                start,
                end,
            },
        );
    }

    intervals.sort_unstable();
    let mut prev_end = 0u64;
    for (s, e) in intervals {
        if s < prev_end {
            return Err(MlxError::Safetensors(format!(
                "overlapping tensor data_offsets in {}",
                path.display()
            )));
        }
        prev_end = e;
    }

    Ok(ValidatedShardHeader {
        data_start,
        metadata,
        tensors,
    })
}

fn map_and_validate_shard(
    path: &Path,
    shard_idx: usize,
    limits: &CheckpointLimits,
) -> MlxResult<MappedShard> {
    let mut file = File::open(path)?;
    let header = read_and_validate_shard_header(&mut file, path, shard_idx, limits)?;
    // Safety: read-only memory mapping of immutable shard file; bounds validated before every slice.
    let mmap = unsafe { Mmap::map(&file)? };
    Ok(MappedShard {
        mmap,
        data_start: header.data_start,
        metadata: header.metadata,
        tensors: header.tensors,
    })
}

/// Summary returned by [`SafetensorsAsset::verify_metadata_only`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedSafetensorsMetadata {
    pub shard_count: usize,
    pub tensor_count: usize,
}

#[derive(Debug, Deserialize)]
struct SafetensorsIndex {
    #[serde(default)]
    metadata: BTreeMap<String, serde_json::Value>,
    weight_map: BTreeMap<String, String>,
}

/// Memory-mapped single-file or multi-shard `.safetensors` asset.
pub struct SafetensorsAsset {
    shards: Vec<MappedShard>,
    tensors: BTreeMap<String, ShardTensorLoc>,
    metadata: BTreeMap<String, String>,
}

impl SafetensorsAsset {
    /// O(1) metadata validation: parses and checks the index JSON (if sharded), every shard's
    /// full `8 + header_len` JSON header, tensor dtype/shape/offset bounds (no overlap, within
    /// file length), and shard presence without mapping or reading tensor payload bytes.
    pub fn verify_metadata_only(path: impl AsRef<Path>) -> MlxResult<VerifiedSafetensorsMetadata> {
        Self::verify_metadata_only_with_limits(path.as_ref(), &CheckpointLimits::default())
    }

    pub(crate) fn verify_metadata_only_with_limits(
        path: &Path,
        limits: &CheckpointLimits,
    ) -> MlxResult<VerifiedSafetensorsMetadata> {
        match resolve_asset_files(path, limits)? {
            ResolvedAssetFiles::Single(resolved) => {
                let mut file = File::open(&resolved)?;
                let header = read_and_validate_shard_header(&mut file, &resolved, 0, limits)?;
                Ok(VerifiedSafetensorsMetadata {
                    shard_count: 1,
                    tensor_count: header.tensors.len(),
                })
            }
            ResolvedAssetFiles::Sharded {
                index_bytes,
                base_dir,
                shard_names,
                ..
            } => {
                let idx: SafetensorsIndex = serde_json::from_slice(&index_bytes)
                    .map_err(|e| MlxError::Safetensors(format!("invalid index JSON: {e}")))?;
                if idx.weight_map.is_empty() {
                    return Err(MlxError::Safetensors("weight_map must not be empty".into()));
                }
                let mut shard_headers: HashMap<String, ValidatedShardHeader> = HashMap::new();
                for (shard_idx, shard_name) in shard_names.iter().enumerate() {
                    let shard_path = base_dir.join(shard_name);
                    let mut file = File::open(&shard_path)?;
                    let header =
                        read_and_validate_shard_header(&mut file, &shard_path, shard_idx, limits)?;
                    shard_headers.insert(shard_name.clone(), header);
                }
                for (tensor_name, shard_name) in &idx.weight_map {
                    let header = &shard_headers[shard_name];
                    if !header.tensors.contains_key(tensor_name) {
                        return Err(MlxError::Safetensors(format!(
                            "tensor {tensor_name:?} listed in weight_map but missing from shard {shard_name:?}"
                        )));
                    }
                }
                Ok(VerifiedSafetensorsMetadata {
                    shard_count: shard_names.len(),
                    tensor_count: idx.weight_map.len(),
                })
            }
        }
    }

    pub fn open(path: impl AsRef<Path>) -> MlxResult<Self> {
        Self::open_with_limits(path, &CheckpointLimits::default())
    }

    pub fn open_with_limits(path: impl AsRef<Path>, limits: &CheckpointLimits) -> MlxResult<Self> {
        let path = path.as_ref();
        let resolved = if path.is_dir() {
            let idx = path.join("model.safetensors.index.json");
            if idx.exists() {
                idx
            } else {
                path.join("model.safetensors")
            }
        } else {
            path.to_path_buf()
        };

        if resolved
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".index.json"))
        {
            Self::open_sharded(&resolved, limits)
        } else {
            let shard = map_and_validate_shard(&resolved, 0, limits)?;
            let tensors = shard.tensors.clone();
            let metadata = shard.metadata.clone();
            Ok(Self {
                shards: vec![shard],
                tensors,
                metadata,
            })
        }
    }

    fn open_sharded(index_path: &Path, limits: &CheckpointLimits) -> MlxResult<Self> {
        let raw = read_file_bounded(
            index_path,
            limits.max_safetensors_header_bytes,
            "safetensors index JSON",
        )?;
        let idx: SafetensorsIndex = serde_json::from_slice(&raw)
            .map_err(|e| MlxError::Safetensors(format!("invalid index JSON: {e}")))?;
        if idx.weight_map.is_empty() {
            return Err(MlxError::Safetensors("weight_map must not be empty".into()));
        }
        let base_dir = index_path
            .parent()
            .ok_or_else(|| MlxError::Safetensors("index path has no parent directory".into()))?;

        let mut shard_lookup: HashMap<String, usize> = HashMap::new();
        let mut shards = Vec::new();
        for shard_name in idx.weight_map.values() {
            validate_shard_filename(shard_name)?;
            if !shard_lookup.contains_key(shard_name) {
                let shard_path = base_dir.join(shard_name);
                let shard_idx = shards.len();
                let mapped = map_and_validate_shard(&shard_path, shard_idx, limits)?;
                shard_lookup.insert(shard_name.clone(), shard_idx);
                shards.push(mapped);
            }
        }

        let mut tensors = BTreeMap::new();
        for (tensor_name, shard_name) in &idx.weight_map {
            let s_idx = shard_lookup[shard_name];
            let loc = shards[s_idx]
                .tensors
                .get(tensor_name)
                .cloned()
                .ok_or_else(|| {
                    MlxError::Safetensors(format!(
                        "tensor {tensor_name:?} listed in weight_map but missing from shard {shard_name:?}"
                    ))
                })?;
            tensors.insert(tensor_name.clone(), loc);
        }

        let mut metadata = BTreeMap::new();
        for (k, v) in idx.metadata {
            if let Some(s) = v.as_str() {
                metadata.insert(k, s.to_string());
            } else {
                metadata.insert(k, v.to_string());
            }
        }
        Ok(Self {
            shards,
            tensors,
            metadata,
        })
    }

    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }

    pub fn tensor_names(&self) -> Vec<&str> {
        self.tensors.keys().map(String::as_str).collect()
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn tensor_meta(&self, name: &str) -> Option<&TensorMeta> {
        self.tensors.get(name).map(|loc| &loc.meta)
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn read_tensor_bytes(&self, name: &str) -> MlxResult<Vec<u8>> {
        let loc = self
            .tensors
            .get(name)
            .ok_or_else(|| MlxError::Safetensors(format!("tensor not found: {name:?}")))?;
        let shard = &self.shards[loc.shard_idx];
        let s = (shard.data_start + loc.start) as usize;
        let e = (shard.data_start + loc.end) as usize;
        Ok(shard.mmap[s..e].to_vec())
    }

    /// Reads a contiguous byte sub-range within a tensor (useful for large embedding tables).
    pub fn read_tensor_slice_bytes(
        &self,
        name: &str,
        byte_offset: u64,
        byte_len: u64,
    ) -> MlxResult<Vec<u8>> {
        let loc = self
            .tensors
            .get(name)
            .ok_or_else(|| MlxError::Safetensors(format!("tensor not found: {name:?}")))?;
        let total = loc.end - loc.start;
        let end = byte_offset
            .checked_add(byte_len)
            .ok_or_else(|| MlxError::Safetensors("tensor slice offset overflow".into()))?;
        if end > total {
            return Err(MlxError::Safetensors(format!(
                "tensor {name:?} slice [{byte_offset}, {end}) exceeds tensor length {total}"
            )));
        }
        let shard = &self.shards[loc.shard_idx];
        let s = (shard.data_start + loc.start + byte_offset) as usize;
        let e = s + (byte_len as usize);
        Ok(shard.mmap[s..e].to_vec())
    }

    /// Loads one tensor into an `llmfont_mlx::Array`, passing the mmap slice directly when
    /// aligned to `dtype.size_bytes()` and copying into an aligned buffer otherwise.
    pub fn load_array(&self, name: &str) -> MlxResult<Array> {
        let loc = self
            .tensors
            .get(name)
            .ok_or_else(|| MlxError::Safetensors(format!("tensor not found: {name:?}")))?;
        let shard = &self.shards[loc.shard_idx];
        let s = (shard.data_start + loc.start) as usize;
        let e = (shard.data_start + loc.end) as usize;
        let slice = &shard.mmap[s..e];
        let align = loc.meta.dtype.size_bytes();
        if (slice.as_ptr() as usize).is_multiple_of(align) {
            Array::from_raw_bytes(slice, &loc.meta.shape, loc.meta.dtype)
        } else {
            let owned = slice.to_vec();
            Array::from_raw_bytes(&owned, &loc.meta.shape, loc.meta.dtype)
        }
    }
}

impl TensorSource for SafetensorsAsset {
    fn tensor_names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }

    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn tensor_info(&self, name: &str) -> MlxResult<TensorMeta> {
        self.tensors
            .get(name)
            .map(|loc| loc.meta.clone())
            .ok_or_else(|| MlxError::Safetensors(format!("tensor not found: {name:?}")))
    }

    fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    fn read_tensor_bytes(&mut self, name: &str) -> MlxResult<Vec<u8>> {
        SafetensorsAsset::read_tensor_bytes(self, name)
    }

    fn load_tensor(&mut self, name: &str, device: &Device) -> MlxResult<Array> {
        let _ = device;
        self.load_array(name)
    }
}

impl TensorSource for &SafetensorsAsset {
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
        SafetensorsAsset::read_tensor_bytes(self, name)
    }

    fn load_tensor(&mut self, name: &str, device: &Device) -> MlxResult<Array> {
        let _ = device;
        self.load_array(name)
    }
}

/// Borrowed contiguous tensor descriptor for writing `.safetensors` files.
pub struct SafetensorsTensorWrite<'a> {
    pub name: &'a str,
    pub dtype: DType,
    pub shape: &'a [usize],
    pub bytes: &'a [u8],
}

fn temp_sibling_path(target: &Path) -> PathBuf {
    let seq = TMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let file_name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("asset");
    target.with_file_name(format!(".{file_name}.tmp.{}.{seq}", std::process::id()))
}

pub(crate) fn write_safetensors_streaming<F>(
    path: &Path,
    metas: &[TensorMeta],
    metadata: &BTreeMap<String, String>,
    mut write_bytes: F,
) -> MlxResult<u64>
where
    F: FnMut(&TensorMeta, &mut BufWriter<File>) -> MlxResult<u64>,
{
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut header = serde_json::Map::new();
    if !metadata.is_empty() {
        let mut meta_obj = serde_json::Map::new();
        for (k, v) in metadata {
            meta_obj.insert(k.clone(), serde_json::Value::String(v.clone()));
        }
        header.insert("__metadata__".to_string(), serde_json::Value::Object(meta_obj));
    }

    let mut cursor = 0u64;
    for meta in metas {
        if meta.name == "__metadata__" {
            return Err(MlxError::Safetensors(
                "reserved tensor name \"__metadata__\" is not allowed in safetensors output".into(),
            ));
        }
        let nbytes = checked_nbytes(&meta.shape, meta.dtype, &meta.name)?;
        let end = cursor
            .checked_add(nbytes)
            .ok_or_else(|| MlxError::Safetensors("output safetensors offset overflow".into()))?;
        let mut entry = serde_json::Map::new();
        entry.insert(
            "dtype".to_string(),
            serde_json::Value::String(dtype_to_st(meta.dtype)?.to_string()),
        );
        entry.insert(
            "shape".to_string(),
            serde_json::Value::Array(meta.shape.iter().map(|&d| (d as u64).into()).collect()),
        );
        entry.insert(
            "data_offsets".to_string(),
            serde_json::Value::Array(vec![cursor.into(), end.into()]),
        );
        if header.insert(meta.name.clone(), serde_json::Value::Object(entry)).is_some() {
            return Err(MlxError::Safetensors(format!(
                "duplicate tensor name in safetensors output: {:?}",
                meta.name
            )));
        }
        cursor = end;
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
    let pad = (8 - (header_bytes.len() % 8)) % 8;
    header_bytes.resize(header_bytes.len() + pad, b' ');

    let tmp_path = temp_sibling_path(path);
    let write_res = (|| -> MlxResult<u64> {
        let file = File::create(&tmp_path)?;
        let mut writer = BufWriter::new(file);
        writer.write_all(&(header_bytes.len() as u64).to_le_bytes())?;
        writer.write_all(&header_bytes)?;
        let mut written_data = 0u64;
        for meta in metas {
            let expected = checked_nbytes(&meta.shape, meta.dtype, &meta.name)?;
            let actual = write_bytes(meta, &mut writer)?;
            if actual != expected {
                return Err(MlxError::Safetensors(format!(
                    "tensor {:?} wrote {actual} bytes, expected {expected}",
                    meta.name
                )));
            }
            written_data += actual;
        }
        writer.flush()?;
        writer.get_ref().sync_all()?;
        Ok(8 + (header_bytes.len() as u64) + written_data)
    })();

    match write_res {
        Ok(total_len) => {
            fs::rename(&tmp_path, path)?;
            Ok(total_len)
        }
        Err(err) => {
            let _ = fs::remove_file(&tmp_path);
            Err(err)
        }
    }
}

/// Writes contiguous tensors into a `.safetensors` file with 8-byte header padding via atomic rename.
pub fn write_safetensors_atomic(
    path: impl AsRef<Path>,
    tensors: &[SafetensorsTensorWrite<'_>],
    metadata: &BTreeMap<String, String>,
) -> MlxResult<()> {
    let metas: Vec<TensorMeta> = tensors
        .iter()
        .map(|t| TensorMeta {
            name: t.name.to_string(),
            dtype: t.dtype,
            shape: t.shape.to_vec(),
        })
        .collect();
    let by_name: HashMap<&str, &[u8]> = tensors.iter().map(|t| (t.name, t.bytes)).collect();
    let _ = write_safetensors_streaming(path.as_ref(), &metas, metadata, |meta, writer| {
        let bytes = by_name[meta.name.as_str()];
        writer.write_all(bytes)?;
        Ok(bytes.len() as u64)
    })?;
    Ok(())
}

fn sha256_file_streaming(path: &Path) -> MlxResult<(u64, String)> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    let mut total = 0u64;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((total, hex::encode(hasher.finalize())))
}

const FINGERPRINT_HEADER_BYTES: u64 = 64 * 1024;

/// Fast metadata + bounded-header fingerprint (`size + mtime_ns + header_sha256`)
/// for `<5ms` cache-hit preflight checks before triggering full SHA-256 verification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileFingerprint {
    pub name: String,
    pub size: u64,
    pub mtime_ns: u128,
    pub header_sha256: String,
}

/// Fast fingerprint covering a single asset file or a sharded `.index.json` and all shards.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AssetFingerprint {
    /// `"single"` or `"sharded"`.
    pub kind: String,
    pub files: Vec<FileFingerprint>,
}

enum ResolvedAssetFiles {
    Single(PathBuf),
    Sharded {
        index_path: PathBuf,
        index_bytes: Vec<u8>,
        base_dir: PathBuf,
        shard_names: Vec<String>,
    },
}

fn resolve_asset_files(path: &Path, limits: &CheckpointLimits) -> MlxResult<ResolvedAssetFiles> {
    let resolved = if path.is_dir() {
        let idx = path.join("model.safetensors.index.json");
        if idx.exists() {
            idx
        } else {
            path.join("model.safetensors")
        }
    } else {
        path.to_path_buf()
    };

    if resolved
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|n| n.ends_with(".index.json"))
    {
        let index_bytes = read_file_bounded(
            &resolved,
            limits.max_safetensors_header_bytes,
            "safetensors index JSON",
        )?;
        let idx: SafetensorsIndex = serde_json::from_slice(&index_bytes)
            .map_err(|e| MlxError::Safetensors(format!("invalid index JSON: {e}")))?;
        let base_dir = resolved
            .parent()
            .ok_or_else(|| MlxError::Safetensors("index path has no parent directory".into()))?
            .to_path_buf();
        let mut shard_names: Vec<String> = idx.weight_map.values().cloned().collect();
        shard_names.sort();
        shard_names.dedup();
        for name in &shard_names {
            validate_shard_filename(name)?;
        }
        Ok(ResolvedAssetFiles::Sharded {
            index_path: resolved,
            index_bytes,
            base_dir,
            shard_names,
        })
    } else {
        Ok(ResolvedAssetFiles::Single(resolved))
    }
}

fn sha256_file_prefix(path: &Path, max_bytes: u64) -> MlxResult<String> {
    let file = File::open(path)?;
    let mut reader = file.take(max_bytes);
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 8192];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn compute_file_fingerprint_named(path: &Path, name: String) -> MlxResult<FileFingerprint> {
    let meta = fs::metadata(path)?;
    let size = meta.len();
    let mtime_ns = meta
        .modified()?
        .duration_since(std::time::UNIX_EPOCH)
        .map_err(|e| {
            MlxError::Safetensors(format!(
                "file mtime precedes UNIX_EPOCH for {}: {e}",
                path.display()
            ))
        })?
        .as_nanos();
    let header_sha256 = sha256_file_prefix(path, FINGERPRINT_HEADER_BYTES)?;
    Ok(FileFingerprint {
        name,
        size,
        mtime_ns,
        header_sha256,
    })
}

/// Computes a fast (`size + mtime_ns + first 64 KiB SHA-256`) fingerprint for any single file.
pub fn compute_file_fingerprint(path: impl AsRef<Path>) -> MlxResult<FileFingerprint> {
    let path = path.as_ref();
    let name = path
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| MlxError::Safetensors(format!("invalid UTF-8 file name: {}", path.display())))?
        .to_string();
    compute_file_fingerprint_named(path, name)
}

/// Computes a fast fingerprint covering a single asset file or a sharded `.index.json` + all shards.
pub fn compute_asset_fingerprint(path: impl AsRef<Path>) -> MlxResult<AssetFingerprint> {
    compute_asset_fingerprint_with_limits(path.as_ref(), &CheckpointLimits::default())
}

pub(crate) fn compute_asset_fingerprint_with_limits(
    path: &Path,
    limits: &CheckpointLimits,
) -> MlxResult<AssetFingerprint> {
    match resolve_asset_files(path, limits)? {
        ResolvedAssetFiles::Single(resolved) => Ok(AssetFingerprint {
            kind: "single".into(),
            files: vec![compute_file_fingerprint(&resolved)?],
        }),
        ResolvedAssetFiles::Sharded {
            index_path,
            index_bytes,
            base_dir,
            shard_names,
        } => {
            let mut files = Vec::with_capacity(1 + shard_names.len());
            let idx_name = index_path
                .file_name()
                .and_then(|n| n.to_str())
                .ok_or_else(|| {
                    MlxError::Safetensors(format!(
                        "invalid UTF-8 index file name: {}",
                        index_path.display()
                    ))
                })?
                .to_string();
            let idx_meta = fs::metadata(&index_path)?;
            let idx_mtime_ns = idx_meta
                .modified()?
                .duration_since(std::time::UNIX_EPOCH)
                .map_err(|e| {
                    MlxError::Safetensors(format!(
                        "file mtime precedes UNIX_EPOCH for {}: {e}",
                        index_path.display()
                    ))
                })?
                .as_nanos();
            // Hash the full index JSON (typically ~100 KB, already read & bounded above).
            files.push(FileFingerprint {
                name: idx_name,
                size: idx_meta.len(),
                mtime_ns: idx_mtime_ns,
                header_sha256: hex::encode(Sha256::digest(&index_bytes)),
            });
            for name in shard_names {
                let shard_path = base_dir.join(&name);
                files.push(compute_file_fingerprint_named(&shard_path, name)?);
            }
            Ok(AssetFingerprint {
                kind: "sharded".into(),
                files,
            })
        }
    }
}

/// Computes a full content SHA-256 identity covering single files or sharded `.index.json` + all shards.
/// Multi-shard digests are computed in parallel across scoped OS threads (capped at
/// `available_parallelism`) and folded in deterministic sorted shard-name order.
pub fn compute_asset_hash(path: impl AsRef<Path>) -> MlxResult<String> {
    compute_asset_hash_with_limits(path.as_ref(), &CheckpointLimits::default())
}

fn hash_shards_parallel(base_dir: &Path, shard_names: &[String]) -> MlxResult<Vec<(u64, String)>> {
    if shard_names.len() <= 1 {
        let mut out = Vec::with_capacity(shard_names.len());
        for name in shard_names {
            out.push(sha256_file_streaming(&base_dir.join(name))?);
        }
        return Ok(out);
    }

    let max_workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1);
    let workers = shard_names.len().min(max_workers);
    let chunk_size = shard_names.len().div_ceil(workers);
    let mut results: Vec<Option<MlxResult<(u64, String)>>> =
        (0..shard_names.len()).map(|_| None).collect();

    std::thread::scope(|scope| {
        for (name_chunk, res_chunk) in shard_names
            .chunks(chunk_size)
            .zip(results.chunks_mut(chunk_size))
        {
            scope.spawn(move || {
                for (name, slot) in name_chunk.iter().zip(res_chunk.iter_mut()) {
                    *slot = Some(sha256_file_streaming(&base_dir.join(name)));
                }
            });
        }
    });

    results
        .into_iter()
        .map(|slot| {
            slot.expect("every shard slot populated by worker thread")
        })
        .collect()
}

pub(crate) fn compute_asset_hash_with_limits(
    path: &Path,
    limits: &CheckpointLimits,
) -> MlxResult<String> {
    match resolve_asset_files(path, limits)? {
        ResolvedAssetFiles::Sharded {
            index_bytes,
            base_dir,
            shard_names,
            ..
        } => {
            let shard_hashes = hash_shards_parallel(&base_dir, &shard_names)?;
            let mut combined = Sha256::new();
            combined.update(b"llmfont-sharded-safetensors-v1\n");
            combined.update((index_bytes.len() as u64).to_le_bytes());
            combined.update(&index_bytes);
            for (name, (len, digest)) in shard_names.iter().zip(shard_hashes) {
                combined.update(name.as_bytes());
                combined.update(b"\n");
                combined.update(len.to_le_bytes());
                combined.update(digest.as_bytes());
                combined.update(b"\n");
            }
            Ok(hex::encode(combined.finalize()))
        }
        ResolvedAssetFiles::Single(resolved) => {
            let (len, digest) = sha256_file_streaming(&resolved)?;
            let mut combined = Sha256::new();
            combined.update(b"llmfont-single-asset-v1\n");
            combined.update(len.to_le_bytes());
            combined.update(digest.as_bytes());
            Ok(hex::encode(combined.finalize()))
        }
    }
}

/// Outcome returned by [`verify_safetensors_asset_fast`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedSafetensorsAsset {
    pub metadata: VerifiedSafetensorsMetadata,
    pub fingerprint: AssetFingerprint,
    /// Verified full content SHA-256 when full hashing ran or when `expected_sha256` was echoed
    /// on an O(1) fingerprint hit; `None` when the fast path hit with `expected_sha256 == None`.
    pub sha256: Option<String>,
    pub fast_path_hit: bool,
}

/// Preflight verifier for single-file or sharded `.safetensors` assets.
///
/// - When `expected_fingerprint` matches the on-disk [`AssetFingerprint`] (and any supplied
///   `expected_sha256` is valid lowercase hex), validates via O(1)
///   [`SafetensorsAsset::verify_metadata_only`] without hashing multi-GB payloads.
/// - Otherwise runs [`SafetensorsAsset::verify_metadata_only`] plus full streaming
///   [`compute_asset_hash`], rejecting the asset if `expected_sha256` does not match.
pub fn verify_safetensors_asset_fast(
    path: impl AsRef<Path>,
    expected_sha256: Option<&str>,
    expected_fingerprint: Option<&AssetFingerprint>,
) -> MlxResult<VerifiedSafetensorsAsset> {
    verify_safetensors_asset_fast_with_limits(
        path.as_ref(),
        expected_sha256,
        expected_fingerprint,
        &CheckpointLimits::default(),
    )
}

pub(crate) fn verify_safetensors_asset_fast_with_limits(
    path: &Path,
    expected_sha256: Option<&str>,
    expected_fingerprint: Option<&AssetFingerprint>,
    limits: &CheckpointLimits,
) -> MlxResult<VerifiedSafetensorsAsset> {
    if let Some(expected) = expected_sha256 {
        if !is_valid_sha256_hex(expected) {
            return Err(MlxError::Safetensors(format!(
                "expected SHA-256 is malformed for {}",
                path.display()
            )));
        }
    }

    let fingerprint = compute_asset_fingerprint_with_limits(path, limits)?;
    let metadata = SafetensorsAsset::verify_metadata_only_with_limits(path, limits)?;
    if expected_fingerprint.is_some_and(|exp| exp == &fingerprint) {
        return Ok(VerifiedSafetensorsAsset {
            metadata,
            fingerprint,
            sha256: expected_sha256.map(str::to_owned),
            fast_path_hit: true,
        });
    }

    let actual_sha256 = compute_asset_hash_with_limits(path, limits)?;
    if let Some(expected) = expected_sha256 {
        if actual_sha256 != expected {
            return Err(MlxError::Safetensors(format!(
                "safetensors asset SHA-256 mismatch for {} (expected {expected}, got {actual_sha256})",
                path.display()
            )));
        }
    }
    Ok(VerifiedSafetensorsAsset {
        metadata,
        fingerprint,
        sha256: Some(actual_sha256),
        fast_path_hit: false,
    })
}

const CACHE_MANIFEST_SCHEMA_VERSION: u32 = 2;

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CacheManifest {
    #[serde(default)]
    schema_version: u32,
    source_hash: String,
    cache_sha256: String,
    byte_len: u64,
    tensor_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    cached_fingerprint: Option<AssetFingerprint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    manifest_seal: Option<String>,
}

fn compute_manifest_seal(manifest: &CacheManifest) -> MlxResult<String> {
    let fp_json = serde_json::to_vec(&manifest.cached_fingerprint)?;
    let mut hasher = Sha256::new();
    hasher.update(b"llmfont-cache-manifest-v2\n");
    hasher.update(manifest.schema_version.to_le_bytes());
    hasher.update(manifest.source_hash.as_bytes());
    hasher.update(b"\n");
    hasher.update(manifest.cache_sha256.as_bytes());
    hasher.update(b"\n");
    hasher.update(manifest.byte_len.to_le_bytes());
    hasher.update((manifest.tensor_count as u64).to_le_bytes());
    hasher.update(fp_json);
    Ok(hex::encode(hasher.finalize()))
}

fn write_cache_manifest(meta_path: &Path, manifest: &mut CacheManifest) -> MlxResult<()> {
    manifest.manifest_seal = Some(compute_manifest_seal(manifest)?);
    let meta_tmp = temp_sibling_path(meta_path);
    fs::write(&meta_tmp, serde_json::to_vec(manifest)?)?;
    fs::rename(&meta_tmp, meta_path)?;
    Ok(())
}

/// Outcome returned by [`SafetensorsCache::ensure_checkpoint_cached`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheResult {
    pub path: PathBuf,
    pub cache_key: String,
    pub cache_hit: bool,
    pub tensor_count: usize,
}

/// Verified on-disk metadata returned by [`SafetensorsCache::verify_cached`] and
/// [`SafetensorsCache::verify_cached_fast`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedSafetensorsStatus {
    pub path: PathBuf,
    pub cache_key: String,
    pub cache_sha256: String,
    pub byte_len: u64,
    pub tensor_count: usize,
    /// `true` when verified via the O(1) `AssetFingerprint` + metadata fast path;
    /// `false` when full streaming SHA-256 verification ran.
    pub fast_path_hit: bool,
}

/// Content-hashed atomic local `.safetensors` cache for converted `.ckpt` / `.pth` checkpoints.
#[derive(Debug, Clone)]
pub struct SafetensorsCache {
    cache_dir: PathBuf,
    limits: CheckpointLimits,
}

impl SafetensorsCache {
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            cache_dir: cache_dir.into(),
            limits: CheckpointLimits::default(),
        }
    }

    pub fn with_limits(mut self, limits: CheckpointLimits) -> Self {
        self.limits = limits;
        self
    }

    fn load_and_validate_manifest(
        &self,
        cache_key: &str,
    ) -> MlxResult<(PathBuf, PathBuf, CacheManifest)> {
        validate_shard_filename(cache_key)?;
        let data_path = self.cache_dir.join(format!("{cache_key}.safetensors"));
        let meta_path = self.cache_dir.join(format!("{cache_key}.meta.json"));
        if !data_path.is_file() {
            return Err(MlxError::Safetensors(format!(
                "missing cached safetensors {}",
                data_path.display()
            )));
        }
        if !meta_path.is_file() {
            return Err(MlxError::Safetensors(format!(
                "missing cached safetensors metadata {}",
                meta_path.display()
            )));
        }
        let raw_meta = fs::read(&meta_path)?;
        let manifest: CacheManifest = serde_json::from_slice(&raw_meta).map_err(|e| {
            MlxError::Safetensors(format!(
                "invalid cached safetensors metadata {}: {e}",
                meta_path.display()
            ))
        })?;
        if manifest.schema_version != CACHE_MANIFEST_SCHEMA_VERSION {
            return Err(MlxError::Safetensors(format!(
                "cached safetensors schema mismatch (expected {CACHE_MANIFEST_SCHEMA_VERSION}, got {})",
                manifest.schema_version
            )));
        }
        if manifest.source_hash != cache_key {
            return Err(MlxError::Safetensors(format!(
                "cached safetensors source_hash mismatch (expected {cache_key}, got {})",
                manifest.source_hash
            )));
        }
        if !is_valid_sha256_hex(&manifest.cache_sha256) {
            return Err(MlxError::Safetensors(format!(
                "cached safetensors cache_sha256 is malformed for {cache_key}"
            )));
        }
        Ok((data_path, meta_path, manifest))
    }

    /// Verifies both `{cache_key}.safetensors` and `{cache_key}.meta.json` using full streaming
    /// SHA-256 plus safetensors header/`tensor_count` checks.
    pub fn verify_cached(&self, cache_key: &str) -> MlxResult<CachedSafetensorsStatus> {
        let (data_path, _, manifest) = self.load_and_validate_manifest(cache_key)?;
        let (byte_len, actual_sha) = sha256_file_streaming(&data_path)?;
        if byte_len != manifest.byte_len {
            return Err(MlxError::Safetensors(format!(
                "cached safetensors byte length mismatch (expected {}, got {byte_len})",
                manifest.byte_len
            )));
        }
        if actual_sha != manifest.cache_sha256 {
            return Err(MlxError::Safetensors(format!(
                "cached safetensors SHA-256 mismatch (expected {}, got {actual_sha})",
                manifest.cache_sha256
            )));
        }
        let asset = SafetensorsAsset::open_with_limits(&data_path, &self.limits)?;
        let actual_tensors = asset.tensor_names().len();
        if actual_tensors != manifest.tensor_count {
            return Err(MlxError::Safetensors(format!(
                "cached safetensors tensor_count mismatch (expected {}, got {actual_tensors})",
                manifest.tensor_count
            )));
        }
        Ok(CachedSafetensorsStatus {
            path: data_path,
            cache_key: cache_key.to_string(),
            cache_sha256: manifest.cache_sha256,
            byte_len,
            tensor_count: manifest.tensor_count,
            fast_path_hit: false,
        })
    }

    /// Verifies `{cache_key}.meta.json` (`schema_version`, `source_hash`, `cache_sha256` format,
    /// `byte_len`, `tensor_count`) and takes the O(1) `AssetFingerprint` +
    /// [`SafetensorsAsset::verify_metadata_only`] fast path when the sealed fingerprint matches
    /// the on-disk `.safetensors` file.
    ///
    /// Legacy schema v2 manifests without a fingerprint, unsealed/altered manifests, or stale
    /// fingerprints automatically fall back to full streaming SHA-256 + metadata verification and
    /// atomically refresh the recorded fingerprint on success.
    pub fn verify_cached_fast(&self, cache_key: &str) -> MlxResult<CachedSafetensorsStatus> {
        let (data_path, meta_path, mut manifest) = self.load_and_validate_manifest(cache_key)?;
        let file_len = fs::metadata(&data_path)?.len();
        if file_len != manifest.byte_len {
            return Err(MlxError::Safetensors(format!(
                "cached safetensors byte length mismatch (expected {}, got {file_len})",
                manifest.byte_len
            )));
        }

        let seal_ok = manifest.manifest_seal.as_deref().is_some_and(|seal| {
            compute_manifest_seal(&manifest).is_ok_and(|expected| seal == expected)
        });
        let disk_fp = compute_asset_fingerprint_with_limits(&data_path, &self.limits).ok();
        if seal_ok
            && manifest.cached_fingerprint.is_some()
            && disk_fp.as_ref() == manifest.cached_fingerprint.as_ref()
        {
            let verified = SafetensorsAsset::verify_metadata_only_with_limits(&data_path, &self.limits)?;
            if verified.tensor_count != manifest.tensor_count {
                return Err(MlxError::Safetensors(format!(
                    "cached safetensors tensor_count mismatch (expected {}, got {})",
                    manifest.tensor_count, verified.tensor_count
                )));
            }
            return Ok(CachedSafetensorsStatus {
                path: data_path,
                cache_key: cache_key.to_string(),
                cache_sha256: manifest.cache_sha256,
                byte_len: file_len,
                tensor_count: manifest.tensor_count,
                fast_path_hit: true,
            });
        }

        let (byte_len, actual_sha) = sha256_file_streaming(&data_path)?;
        if byte_len != manifest.byte_len {
            return Err(MlxError::Safetensors(format!(
                "cached safetensors byte length mismatch (expected {}, got {byte_len})",
                manifest.byte_len
            )));
        }
        if actual_sha != manifest.cache_sha256 {
            return Err(MlxError::Safetensors(format!(
                "cached safetensors SHA-256 mismatch (expected {}, got {actual_sha})",
                manifest.cache_sha256
            )));
        }
        let verified = SafetensorsAsset::verify_metadata_only_with_limits(&data_path, &self.limits)?;
        if verified.tensor_count != manifest.tensor_count {
            return Err(MlxError::Safetensors(format!(
                "cached safetensors tensor_count mismatch (expected {}, got {})",
                manifest.tensor_count, verified.tensor_count
            )));
        }

        manifest.cached_fingerprint = Some(compute_asset_fingerprint_with_limits(&data_path, &self.limits)?);
        write_cache_manifest(&meta_path, &mut manifest)?;
        Ok(CachedSafetensorsStatus {
            path: data_path,
            cache_key: cache_key.to_string(),
            cache_sha256: manifest.cache_sha256,
            byte_len,
            tensor_count: manifest.tensor_count,
            fast_path_hit: false,
        })
    }

    pub fn ensure_checkpoint_cached(&self, ckpt_path: impl AsRef<Path>) -> MlxResult<CacheResult> {
        let ckpt_path = ckpt_path.as_ref();
        fs::create_dir_all(&self.cache_dir)?;
        let cache_key = compute_asset_hash(ckpt_path)?;
        let data_path = self.cache_dir.join(format!("{cache_key}.safetensors"));
        let meta_path = self.cache_dir.join(format!("{cache_key}.meta.json"));

        if let Ok(status) = self.verify_cached_fast(&cache_key) {
            return Ok(CacheResult {
                path: status.path,
                cache_key: status.cache_key,
                cache_hit: true,
                tensor_count: status.tensor_count,
            });
        }

        let mut arch = CheckpointArchive::open_with_limits(
            ckpt_path,
            self.limits,
            crate::ByteOrderPolicy::ConvertToNative,
        )?;
        let tensor_count = arch.tensor_names().len();
        arch.convert_to_safetensors(&data_path)?;
        let (byte_len, cache_sha256) = sha256_file_streaming(&data_path)?;
        let cached_fingerprint = Some(compute_asset_fingerprint_with_limits(&data_path, &self.limits)?);
        let mut manifest = CacheManifest {
            schema_version: CACHE_MANIFEST_SCHEMA_VERSION,
            source_hash: cache_key.clone(),
            cache_sha256,
            byte_len,
            tensor_count,
            cached_fingerprint,
            manifest_seal: None,
        };
        write_cache_manifest(&meta_path, &mut manifest)?;

        Ok(CacheResult {
            path: data_path,
            cache_key,
            cache_hit: false,
            tensor_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shard_index_bounded_read_rejects_oversized_index_before_full_alloc() {
        let dir = std::env::temp_dir().join(format!("llmfont_mlx_s04_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let idx = dir.join("model.safetensors.index.json");
        fs::write(&idx, vec![b' '; 128]).unwrap();

        let tiny = CheckpointLimits {
            max_safetensors_header_bytes: 32,
            ..CheckpointLimits::default()
        };
        assert!(matches!(
            SafetensorsAsset::open_with_limits(&idx, &tiny),
            Err(MlxError::Safetensors(_))
        ));
        assert!(matches!(
            compute_asset_hash_with_limits(&idx, &tiny),
            Err(MlxError::Safetensors(_))
        ));

        let _ = fs::remove_dir_all(&dir);
    }
}

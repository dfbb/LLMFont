use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use half::{bf16, f16};
use llmfont_mlx::{
    write_safetensors_atomic, CachedSafetensorsStatus, CheckpointArchive, DType,
    InMemoryTensorSource, MlxError, SafetensorsAsset, SafetensorsCache, SafetensorsTensorWrite,
    TensorSource,
};

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

fn make_temp_dir(label: &str) -> PathBuf {
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "llmfont_mlx_ts_{label}_{}_{seq}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn binunicode(s: &str) -> Vec<u8> {
    let mut out = vec![b'X'];
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    out
}

fn global(module: &str, name: &str) -> Vec<u8> {
    format!("c{module}\n{name}\n").into_bytes()
}

fn build_ckpt_with_max_len(path: &Path, values: &[f32], max_len: u8) {
    // Lightning dict: {"state_dict": OrderedDict([("w", tensor)]), "hyper_parameters": {"max_len": max_len}}
    let mut b = vec![0x80, 0x02, b'}', b'('];
    b.extend_from_slice(&binunicode("state_dict"));
    b.extend_from_slice(&global("collections", "OrderedDict"));
    b.push(b')');
    b.push(b'R');
    b.push(b'(');
    b.extend_from_slice(&binunicode("w"));
    b.extend_from_slice(&global("torch._utils", "_rebuild_tensor_v2"));
    b.push(b'(');
    b.push(b'(');
    b.extend_from_slice(&binunicode("storage"));
    b.extend_from_slice(&global("torch", "FloatStorage"));
    b.extend_from_slice(&binunicode("0"));
    b.extend_from_slice(&binunicode("cpu"));
    b.extend_from_slice(&[b'K', values.len() as u8]);
    b.push(b't');
    b.push(b'Q');
    b.extend_from_slice(&[b'K', 0]);
    b.extend_from_slice(&[b'(', b'K', 2, b'K', 3, b't']);
    b.extend_from_slice(&[b'(', b'K', 3, b'K', 1, b't']);
    b.push(0x89);
    b.extend_from_slice(&global("collections", "OrderedDict"));
    b.push(b')');
    b.push(b'R');
    b.push(b't');
    b.push(b'R');
    b.push(b'u');

    b.extend_from_slice(&binunicode("hyper_parameters"));
    b.push(b'}');
    b.extend_from_slice(&binunicode("max_len"));
    b.extend_from_slice(&[b'K', max_len]);
    b.push(b's');
    b.push(b'u');
    b.push(b'.');

    let f = File::create(path).unwrap();
    let mut zw = zip::ZipWriter::new(f);
    let opts =
        zip::write::SimpleFileOptions::default().compression_method(zip::CompressionMethod::Stored);
    let raw: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    zw.start_file("tiny/data.pkl", opts).unwrap();
    zw.write_all(&b).unwrap();
    zw.start_file("tiny/data/0", opts).unwrap();
    zw.write_all(&raw).unwrap();
    zw.finish().unwrap();
}

fn assert_common_contract<S: TensorSource>(source: &mut S, expected_values: &[f32]) {
    assert_eq!(source.tensor_names(), vec!["w".to_string()]);
    assert!(source.contains("w"));
    assert!(!source.contains("missing"));

    let info = source.tensor_info("w").unwrap();
    assert_eq!(info.name, "w");
    assert_eq!(info.dtype, DType::Float32);
    assert_eq!(info.shape, vec![2, 3]);
    assert_eq!(info.numel(), 6);
    assert_eq!(info.nbytes(), 24);

    assert_eq!(
        source.metadata().get("max_len").map(String::as_str),
        Some("255")
    );

    let expected_bytes: Vec<u8> = expected_values
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(source.read_tensor_bytes("w").unwrap(), expected_bytes);
    assert_eq!(source.read_tensor_f32("w").unwrap(), expected_values);
    assert!(source.tensor_info("missing").is_err());
    assert!(source.read_tensor_bytes("missing").is_err());
    assert!(source.read_tensor_f32("missing").is_err());

    #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
    {
        assert!(matches!(
            source.load_tensor("w", &llmfont_mlx::Device),
            Err(MlxError::UnsupportedPlatform(_))
        ));
    }
}

#[test]
fn tensor_source_unifies_checkpoint_safetensors_sharded_and_in_memory() {
    let dir = make_temp_dir("unify");
    let values = [0.5f32, -1.25, 2.0, 3.5, 4.0, -5.75];

    // 1. InMemoryTensorSource (owned and shared ref).
    let mut mem = InMemoryTensorSource::new()
        .with_metadata(BTreeMap::from([("max_len".into(), "255".into())]));
    mem.insert_f32("w", vec![2, 3], &values).unwrap();
    assert_common_contract(&mut mem, &values);
    let mut mem_ref: &InMemoryTensorSource = &mem;
    assert_common_contract(&mut mem_ref, &values);

    // 2. CheckpointArchive (.ckpt / .pth).
    let ckpt_path = dir.join("model.ckpt");
    build_ckpt_with_max_len(&ckpt_path, &values, 255);
    let mut arch = CheckpointArchive::open(&ckpt_path).unwrap();
    assert_common_contract(&mut arch, &values);

    // 3. Single-file SafetensorsAsset (owned and shared ref).
    let st_path = dir.join("model.safetensors");
    arch.convert_to_safetensors(&st_path).unwrap();
    let mut st = SafetensorsAsset::open(&st_path).unwrap();
    assert_common_contract(&mut st, &values);
    let mut st_ref: &SafetensorsAsset = &st;
    assert_common_contract(&mut st_ref, &values);

    // 4. Sharded SafetensorsAsset.
    let shard_dir = dir.join("sharded");
    fs::create_dir_all(&shard_dir).unwrap();
    let shard1 = shard_dir.join("model-00001-of-00002.safetensors");
    let shard2 = shard_dir.join("model-00002-of-00002.safetensors");
    let a_bytes: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = [3i32, -4].iter().flat_map(|v| v.to_le_bytes()).collect();
    write_safetensors_atomic(
        &shard1,
        &[SafetensorsTensorWrite {
            name: "a",
            dtype: DType::Float32,
            shape: &[2],
            bytes: &a_bytes,
        }],
        &BTreeMap::new(),
    )
    .unwrap();
    write_safetensors_atomic(
        &shard2,
        &[SafetensorsTensorWrite {
            name: "b",
            dtype: DType::Int32,
            shape: &[2],
            bytes: &b_bytes,
        }],
        &BTreeMap::new(),
    )
    .unwrap();
    fs::write(
        shard_dir.join("model.safetensors.index.json"),
        serde_json::json!({
            "metadata": {"model_kind": "sharded_test"},
            "weight_map": {
                "a": "model-00001-of-00002.safetensors",
                "b": "model-00002-of-00002.safetensors"
            }
        })
        .to_string(),
    )
    .unwrap();
    let mut sharded = SafetensorsAsset::open(&shard_dir).unwrap();
    assert_eq!(sharded.tensor_names(), vec!["a", "b"]);
    assert_eq!(
        sharded.metadata().get("model_kind").map(String::as_str),
        Some("sharded_test")
    );
    assert_eq!(sharded.read_tensor_f32("a").unwrap(), vec![1.0, 2.0]);
    assert_eq!(sharded.read_tensor_f32("b").unwrap(), vec![3.0, -4.0]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn tensor_source_read_tensor_f32_decodes_all_supported_dtypes_and_validates_buffers() {
    let mut mem = InMemoryTensorSource::new();
    mem.insert_f32("f32", vec![2], &[1.5, -2.5]).unwrap();
    mem.insert_bytes(
        "f16",
        DType::Float16,
        vec![2],
        [f16::from_f32(0.5), f16::from_f32(-3.0)]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    )
    .unwrap();
    mem.insert_bytes(
        "bf16",
        DType::BFloat16,
        vec![2],
        [bf16::from_f32(2.0), bf16::from_f32(-4.5)]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    )
    .unwrap();
    mem.insert_bytes(
        "i32",
        DType::Int32,
        vec![2],
        [-7i32, 9].iter().flat_map(|v| v.to_le_bytes()).collect(),
    )
    .unwrap();
    mem.insert_bytes(
        "i64",
        DType::Int64,
        vec![2],
        [-11i64, 13]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
    )
    .unwrap();
    mem.insert_bytes("u8", DType::Uint8, vec![3], vec![0, 128, 255])
        .unwrap();
    mem.insert_bytes("flag", DType::Bool, vec![1], vec![1])
        .unwrap();

    assert_eq!(mem.read_tensor_f32("f32").unwrap(), vec![1.5, -2.5]);
    assert_eq!(mem.read_tensor_f32("f16").unwrap(), vec![0.5, -3.0]);
    assert_eq!(mem.read_tensor_f32("bf16").unwrap(), vec![2.0, -4.5]);
    assert_eq!(mem.read_tensor_f32("i32").unwrap(), vec![-7.0, 9.0]);
    assert_eq!(mem.read_tensor_f32("i64").unwrap(), vec![-11.0, 13.0]);
    assert_eq!(mem.read_tensor_f32("u8").unwrap(), vec![0.0, 128.0, 255.0]);
    assert!(matches!(
        mem.read_tensor_f32("flag"),
        Err(MlxError::DTypeMismatch {
            expected: DType::Float32,
            actual: DType::Bool
        })
    ));
    assert!(mem
        .insert_bytes("bad", DType::Float32, vec![2], vec![0, 1, 2])
        .is_err());
}

#[test]
fn safetensors_cache_verify_cached_validates_data_and_manifest_integrity() {
    let dir = make_temp_dir("verify_cached");
    let ckpt_path = dir.join("model.ckpt");
    build_ckpt_with_max_len(&ckpt_path, &[0.5, -1.25, 2.0, 3.5, 4.0, -5.75], 255);

    let cache_dir = dir.join("cache");
    let cache = SafetensorsCache::new(&cache_dir);
    let created = cache.ensure_checkpoint_cached(&ckpt_path).unwrap();
    assert!(!created.cache_hit);

    let status: CachedSafetensorsStatus = cache.verify_cached(&created.cache_key).unwrap();
    assert_eq!(status.path, created.path);
    assert_eq!(status.cache_key, created.cache_key);
    assert_eq!(status.tensor_count, 1);
    assert_eq!(status.byte_len, fs::metadata(&created.path).unwrap().len());
    assert_eq!(status.cache_sha256.len(), 64);

    // Path traversal key rejected.
    assert!(matches!(
        cache.verify_cached("../escape"),
        Err(MlxError::PickleSecurity(_))
    ));

    // Tampered .safetensors rejected.
    let orig_data = fs::read(&created.path).unwrap();
    let mut bad_data = orig_data.clone();
    let last = bad_data.len() - 1;
    bad_data[last] ^= 0xFF;
    fs::write(&created.path, &bad_data).unwrap();
    assert!(matches!(
        cache.verify_cached(&created.cache_key),
        Err(MlxError::Safetensors(_))
    ));
    fs::write(&created.path, &orig_data).unwrap();

    // Tampered .meta.json (wrong cache_sha256 and corrupt JSON) rejected.
    let meta_path = cache_dir.join(format!("{}.meta.json", created.cache_key));
    let orig_meta = fs::read(&meta_path).unwrap();
    let mut meta_json: serde_json::Value = serde_json::from_slice(&orig_meta).unwrap();
    meta_json["cache_sha256"] = serde_json::Value::String("0".repeat(64));
    fs::write(&meta_path, serde_json::to_vec(&meta_json).unwrap()).unwrap();
    assert!(matches!(
        cache.verify_cached(&created.cache_key),
        Err(MlxError::Safetensors(_))
    ));
    fs::write(&meta_path, b"{not-json").unwrap();
    assert!(cache.verify_cached(&created.cache_key).is_err());

    // Missing .meta.json rejected.
    fs::remove_file(&meta_path).unwrap();
    assert!(matches!(
        cache.verify_cached(&created.cache_key),
        Err(MlxError::Safetensors(_))
    ));

    // Missing .safetensors rejected (restore meta first).
    fs::write(&meta_path, &orig_meta).unwrap();
    fs::remove_file(&created.path).unwrap();
    assert!(matches!(
        cache.verify_cached(&created.cache_key),
        Err(MlxError::Safetensors(_))
    ));

    let _ = fs::remove_dir_all(&dir);
}

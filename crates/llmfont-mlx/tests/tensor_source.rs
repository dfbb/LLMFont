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

#[test]
fn safetensors_cache_verify_cached_fast_uses_fingerprint_and_rejects_tampering() {
    use std::time::{Duration, UNIX_EPOCH};

    let dir = make_temp_dir("verify_cached_fast");
    let ckpt_path = dir.join("model.ckpt");
    build_ckpt_with_max_len(&ckpt_path, &[0.5, -1.25, 2.0, 3.5, 4.0, -5.75], 255);

    let cache_dir = dir.join("cache");
    let cache = SafetensorsCache::new(&cache_dir);
    let created = cache.ensure_checkpoint_cached(&ckpt_path).unwrap();
    assert!(!created.cache_hit);

    // Full verify_cached always runs full SHA-256 (fast_path_hit == false).
    let full = cache.verify_cached(&created.cache_key).unwrap();
    assert!(!full.fast_path_hit);

    // verify_cached_fast hits the O(1) fingerprint fast path right after cache creation.
    let fast = cache.verify_cached_fast(&created.cache_key).unwrap();
    assert!(fast.fast_path_hit);
    assert_eq!(fast.path, created.path);
    assert_eq!(fast.cache_key, created.cache_key);
    assert_eq!(fast.cache_sha256, full.cache_sha256);
    assert_eq!(fast.byte_len, full.byte_len);
    assert_eq!(fast.tensor_count, 1);

    // Path traversal rejected.
    assert!(matches!(
        cache.verify_cached_fast("../escape"),
        Err(MlxError::PickleSecurity(_))
    ));

    // Legacy schema v2 manifest (no fingerprint) falls back to full SHA-256 and refreshes manifest.
    let meta_path = cache_dir.join(format!("{}.meta.json", created.cache_key));
    let v2_legacy = serde_json::json!({
        "schema_version": 2,
        "source_hash": full.cache_key,
        "cache_sha256": full.cache_sha256,
        "byte_len": full.byte_len,
        "tensor_count": full.tensor_count,
    });
    fs::write(&meta_path, serde_json::to_vec(&v2_legacy).unwrap()).unwrap();
    let migrated = cache.verify_cached_fast(&created.cache_key).unwrap();
    assert!(!migrated.fast_path_hit);
    let after_migration = cache.verify_cached_fast(&created.cache_key).unwrap();
    assert!(after_migration.fast_path_hit);

    // Changing mtime without altering contents forces full SHA-256 fallback and refreshes fingerprint.
    let shifted_time = UNIX_EPOCH + Duration::from_secs(1_700_000_000);
    File::open(&created.path)
        .unwrap()
        .set_modified(shifted_time)
        .unwrap();
    let after_touch = cache.verify_cached_fast(&created.cache_key).unwrap();
    assert!(!after_touch.fast_path_hit);
    let after_refresh = cache.verify_cached_fast(&created.cache_key).unwrap();
    assert!(after_refresh.fast_path_hit);

    // Any .meta.json tampering must fail immediately (never silently pass).
    let valid_meta = fs::read(&meta_path).unwrap();
    let mutate_and_assert_err = |mutate: &dyn Fn(&mut serde_json::Value)| {
        let mut val: serde_json::Value = serde_json::from_slice(&valid_meta).unwrap();
        mutate(&mut val);
        fs::write(&meta_path, serde_json::to_vec(&val).unwrap()).unwrap();
        assert!(
            matches!(
                cache.verify_cached_fast(&created.cache_key),
                Err(MlxError::Safetensors(_))
            ),
            "tampered meta should be rejected: {val}"
        );
    };
    mutate_and_assert_err(&|v| v["schema_version"] = serde_json::json!(1));
    mutate_and_assert_err(&|v| {
        v.as_object_mut().unwrap().remove("schema_version");
    });
    mutate_and_assert_err(&|v| v["source_hash"] = serde_json::json!("f".repeat(64)));
    mutate_and_assert_err(&|v| v["cache_sha256"] = serde_json::json!("not-hex"));
    mutate_and_assert_err(&|v| v["cache_sha256"] = serde_json::json!("0".repeat(64)));
    mutate_and_assert_err(&|v| v["byte_len"] = serde_json::json!(full.byte_len + 1));
    mutate_and_assert_err(&|v| v["tensor_count"] = serde_json::json!(2));

    fs::write(&meta_path, b"{corrupt").unwrap();
    assert!(cache.verify_cached_fast(&created.cache_key).is_err());

    // Restore valid manifest, then tamper .safetensors header, size, and payload.
    fs::write(&meta_path, &valid_meta).unwrap();
    let orig_data = fs::read(&created.path).unwrap();

    let mut bad_header = orig_data.clone();
    bad_header[8] = b'!';
    fs::write(&created.path, &bad_header).unwrap();
    assert!(matches!(
        cache.verify_cached_fast(&created.cache_key),
        Err(MlxError::Safetensors(_))
    ));

    let mut truncated = orig_data.clone();
    truncated.pop();
    fs::write(&created.path, &truncated).unwrap();
    assert!(matches!(
        cache.verify_cached_fast(&created.cache_key),
        Err(MlxError::Safetensors(_))
    ));

    let mut bad_payload = orig_data;
    let last = bad_payload.len() - 1;
    bad_payload[last] ^= 0xFF;
    fs::write(&created.path, &bad_payload).unwrap();
    assert!(matches!(
        cache.verify_cached_fast(&created.cache_key),
        Err(MlxError::Safetensors(_))
    ));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn verify_safetensors_asset_fast_handles_sharded_and_single_preflight() {
    use std::time::{Duration, UNIX_EPOCH};

    use llmfont_mlx::{compute_asset_hash, verify_safetensors_asset_fast};

    let dir = make_temp_dir("asset_fast");
    let shard_dir = dir.join("sharded");
    fs::create_dir_all(&shard_dir).unwrap();
    let shard1 = shard_dir.join("model-00001-of-00002.safetensors");
    let shard2 = shard_dir.join("model-00002-of-00002.safetensors");
    let a_bytes: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = [3.0f32, 4.0].iter().flat_map(|v| v.to_le_bytes()).collect();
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
            dtype: DType::Float32,
            shape: &[2],
            bytes: &b_bytes,
        }],
        &BTreeMap::new(),
    )
    .unwrap();
    fs::write(
        shard_dir.join("model.safetensors.index.json"),
        serde_json::json!({
            "weight_map": {
                "a": "model-00001-of-00002.safetensors",
                "b": "model-00002-of-00002.safetensors"
            }
        })
        .to_string(),
    )
    .unwrap();

    // First preflight (no stored fingerprint or hash) runs full SHA-256.
    let initial = verify_safetensors_asset_fast(&shard_dir, None, None).unwrap();
    assert!(!initial.fast_path_hit);
    assert_eq!(initial.metadata.shard_count, 2);
    assert_eq!(initial.metadata.tensor_count, 2);
    let expected_sha = compute_asset_hash(&shard_dir).unwrap();
    assert_eq!(initial.sha256.as_deref(), Some(expected_sha.as_str()));

    // Matching fingerprint + expected hash hits O(1) fast path and echoes hash.
    let fast_with_sha =
        verify_safetensors_asset_fast(&shard_dir, Some(&expected_sha), Some(&initial.fingerprint))
            .unwrap();
    assert!(fast_with_sha.fast_path_hit);
    assert_eq!(fast_with_sha.sha256.as_deref(), Some(expected_sha.as_str()));

    // Matching fingerprint without expected hash also hits fast path and leaves sha256 = None.
    let fast_no_sha =
        verify_safetensors_asset_fast(&shard_dir, None, Some(&initial.fingerprint)).unwrap();
    assert!(fast_no_sha.fast_path_hit);
    assert!(fast_no_sha.sha256.is_none());

    // Malformed expected SHA-256 fails immediately even when fingerprint matches.
    assert!(matches!(
        verify_safetensors_asset_fast(&shard_dir, Some("not-a-sha"), Some(&initial.fingerprint)),
        Err(MlxError::Safetensors(_))
    ));

    // Stale fingerprint (mtime bumped) falls back to full SHA-256.
    File::open(&shard1)
        .unwrap()
        .set_modified(UNIX_EPOCH + Duration::from_secs(1_700_000_123))
        .unwrap();
    let fallback =
        verify_safetensors_asset_fast(&shard_dir, Some(&expected_sha), Some(&initial.fingerprint))
            .unwrap();
    assert!(!fallback.fast_path_hit);
    assert_eq!(fallback.sha256.as_deref(), Some(expected_sha.as_str()));

    // Wrong expected SHA-256 fails on fallback.
    let wrong_sha = "0".repeat(64);
    assert!(matches!(
        verify_safetensors_asset_fast(&shard_dir, Some(&wrong_sha), Some(&initial.fingerprint)),
        Err(MlxError::Safetensors(_))
    ));

    // Single-file asset upgrade path (expected_sha256 = None) returns the new hash after content change.
    let single_initial = verify_safetensors_asset_fast(&shard1, None, None).unwrap();
    assert!(!single_initial.fast_path_hit);
    let single_fast =
        verify_safetensors_asset_fast(&shard1, None, Some(&single_initial.fingerprint)).unwrap();
    assert!(single_fast.fast_path_hit);
    let new_bytes: Vec<u8> = [9.0f32, 10.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    write_safetensors_atomic(
        &shard1,
        &[SafetensorsTensorWrite {
            name: "a",
            dtype: DType::Float32,
            shape: &[2],
            bytes: &new_bytes,
        }],
        &BTreeMap::new(),
    )
    .unwrap();
    let upgraded =
        verify_safetensors_asset_fast(&shard1, None, Some(&single_initial.fingerprint)).unwrap();
    assert!(!upgraded.fast_path_hit);
    assert_ne!(upgraded.sha256, single_initial.sha256);
    assert_eq!(upgraded.sha256.as_deref(), Some(compute_asset_hash(&shard1).unwrap().as_str()));

    // Missing shard fails even when old fingerprint is provided.
    fs::remove_file(&shard2).unwrap();
    assert!(verify_safetensors_asset_fast(&shard_dir, Some(&expected_sha), Some(&fallback.fingerprint)).is_err());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn opened_tensor_source_open_path_dispatches_all_supported_formats() {
    use llmfont_mlx::OpenedTensorSource;

    let dir = make_temp_dir("open_path");
    let values = [0.5f32, -1.25, 2.0, 3.5, 4.0, -5.75];

    // 1. .ckpt
    let ckpt_path = dir.join("model.ckpt");
    build_ckpt_with_max_len(&ckpt_path, &values, 255);
    let mut from_ckpt = OpenedTensorSource::open_path(&ckpt_path).unwrap();
    assert_common_contract(&mut from_ckpt, &values);

    // 2. .PTH (uppercase extension)
    let pth_path = dir.join("model.PTH");
    fs::copy(&ckpt_path, &pth_path).unwrap();
    let mut from_pth = OpenedTensorSource::open_path(&pth_path).unwrap();
    assert_common_contract(&mut from_pth, &values);

    // 3. single .safetensors
    let st_path = dir.join("model.safetensors");
    CheckpointArchive::open(&ckpt_path)
        .unwrap()
        .convert_to_safetensors(&st_path)
        .unwrap();
    let mut from_st = OpenedTensorSource::open_path(&st_path).unwrap();
    assert_common_contract(&mut from_st, &values);

    // 4. sharded directory and explicit .safetensors.index.json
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
    let index_path = shard_dir.join("model.safetensors.index.json");
    fs::write(
        &index_path,
        serde_json::json!({
            "metadata": {"model_kind": "sharded_open_path"},
            "weight_map": {
                "a": "model-00001-of-00002.safetensors",
                "b": "model-00002-of-00002.safetensors"
            }
        })
        .to_string(),
    )
    .unwrap();
    let mut from_dir = OpenedTensorSource::open_path(&shard_dir).unwrap();
    assert_eq!(from_dir.tensor_names(), vec!["a", "b"]);
    assert_eq!(
        from_dir.metadata().get("model_kind").map(String::as_str),
        Some("sharded_open_path")
    );
    assert_eq!(from_dir.read_tensor_f32("a").unwrap(), vec![1.0, 2.0]);
    assert_eq!(from_dir.read_tensor_f32("b").unwrap(), vec![3.0, -4.0]);

    let mut from_index = OpenedTensorSource::open_path(&index_path).unwrap();
    assert_eq!(from_index.tensor_names(), vec!["a", "b"]);
    assert_eq!(from_index.read_tensor_f32("b").unwrap(), vec![3.0, -4.0]);

    // 5. Unsupported extension and empty directory rejected.
    let txt_path = dir.join("notes.txt");
    fs::write(&txt_path, b"not weights").unwrap();
    assert!(matches!(
        OpenedTensorSource::open_path(&txt_path),
        Err(MlxError::InvalidArgument(_))
    ));
    let empty_dir = dir.join("empty");
    fs::create_dir_all(&empty_dir).unwrap();
    assert!(OpenedTensorSource::open_path(&empty_dir).is_err());

    let _ = fs::remove_dir_all(&dir);
}

use llmfont_mlx::{
    parse_pickle_ast, ByteOrder, CheckpointLimits, DType, MlxError, ParsedCheckpointPickle,
};

fn proto2(body: &[u8]) -> Vec<u8> {
    let mut out = vec![0x80, 0x02];
    out.extend_from_slice(body);
    out.push(b'.'); // STOP
    out
}

fn binunicode(s: &str) -> Vec<u8> {
    let mut out = vec![b'X'];
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
    out
}

fn binint1(v: u8) -> Vec<u8> {
    vec![b'K', v]
}

fn global(module: &str, name: &str) -> Vec<u8> {
    format!("c{module}\n{name}\n").into_bytes()
}

fn build_tensor_pickle(storage_type: &str, shape: &[u8], strides: &[u8], offset: u8) -> Vec<u8> {
    // OrderedDict([( 'w', _rebuild_tensor_v2(('storage', FloatStorage, '0', 'cpu', 6), off, shape, strides, False, OrderedDict()) )])
    let mut b = Vec::new();
    b.extend_from_slice(&global("collections", "OrderedDict"));
    b.push(b')'); // EMPTY_TUPLE
    b.push(b'R'); // REDUCE -> OrderedDict()
    b.push(b'('); // MARK
    b.extend_from_slice(&binunicode("w"));
    b.extend_from_slice(&global("torch._utils", "_rebuild_tensor_v2"));
    b.push(b'('); // MARK for _rebuild_tensor_v2 args
    b.push(b'('); // MARK for storage tuple
    b.extend_from_slice(&binunicode("storage"));
    b.extend_from_slice(&global("torch", storage_type));
    b.extend_from_slice(&binunicode("0"));
    b.extend_from_slice(&binunicode("cpu"));
    b.extend_from_slice(&binint1(6));
    b.push(b't'); // TUPLE
    b.push(b'Q'); // BINPERSID
    b.extend_from_slice(&binint1(offset));
    b.push(b'(');
    for &d in shape {
        b.extend_from_slice(&binint1(d));
    }
    b.push(b't'); // shape tuple
    b.push(b'(');
    for &s in strides {
        b.extend_from_slice(&binint1(s));
    }
    b.push(b't'); // strides tuple
    b.push(0x89); // NEWFALSE
    b.extend_from_slice(&global("collections", "OrderedDict"));
    b.push(b')');
    b.push(b'R');
    b.push(b't'); // args tuple
    b.push(b'R'); // REDUCE _rebuild_tensor_v2
    b.push(b'u'); // SETITEMS
    proto2(&b)
}

#[test]
fn passive_pickle_parses_lightning_state_dict_and_flat_dict_safely() {
    let bytes = build_tensor_pickle("FloatStorage", &[2, 3], &[3, 1], 0);
    let parsed: ParsedCheckpointPickle =
        parse_pickle_ast(&bytes, &CheckpointLimits::default()).unwrap();
    assert_eq!(parsed.tensors.len(), 1);
    let t = &parsed.tensors["w"];
    assert_eq!(t.storage.dtype, DType::Float32);
    assert_eq!(t.storage.key, "0");
    assert_eq!(t.storage.numel, 6);
    assert_eq!(t.storage_offset, 0);
    assert_eq!(t.shape, vec![2, 3]);
    assert_eq!(t.strides, vec![3, 1]);
    let _ = ByteOrder::Little;
}

#[test]
fn passive_pickle_rejects_malicious_globals_and_disallowed_opcodes() {
    let limits = CheckpointLimits::default();

    // os.system('id')
    let mut evil = global("os", "system");
    evil.extend_from_slice(&binunicode("id"));
    evil.push(0x85); // TUPLE1
    evil.push(b'R'); // REDUCE
    assert!(matches!(
        parse_pickle_ast(&proto2(&evil), &limits),
        Err(MlxError::PickleSecurity(_))
    ));

    // builtins.eval('1+1')
    let mut evil2 = global("builtins", "eval");
    evil2.extend_from_slice(&binunicode("1+1"));
    evil2.push(0x85);
    evil2.push(b'R');
    assert!(matches!(
        parse_pickle_ast(&proto2(&evil2), &limits),
        Err(MlxError::PickleSecurity(_))
    ));

    // Disallowed INST opcode ('i')
    assert!(matches!(
        parse_pickle_ast(&proto2(b"(ios\nsystem\n"), &limits),
        Err(MlxError::PickleSecurity(_))
    ));

    // Disallowed global constructor inside state_dict
    let mut bad_sd = b"(".to_vec();
    bad_sd.extend_from_slice(&binunicode("state_dict"));
    bad_sd.extend_from_slice(&global("collections", "OrderedDict"));
    bad_sd.push(b')');
    bad_sd.push(b'R');
    bad_sd.push(b'(');
    bad_sd.extend_from_slice(&binunicode("bad"));
    bad_sd.extend_from_slice(&global("some_mod", "bad_ctor"));
    bad_sd.push(b')');
    bad_sd.push(b'R');
    bad_sd.push(b's');
    let mut root = b"}".to_vec();
    root.extend_from_slice(&bad_sd);
    root.push(b'u');
    assert!(matches!(
        parse_pickle_ast(&proto2(&root), &limits),
        Err(MlxError::PickleSecurity(_))
    ));

    // Op limit and size limit enforced
    let tiny_limits = CheckpointLimits {
        max_pickle_bytes: 8,
        ..CheckpointLimits::default()
    };
    assert!(matches!(
        parse_pickle_ast(&build_tensor_pickle("FloatStorage", &[2, 3], &[3, 1], 0), &tiny_limits),
        Err(MlxError::PickleSecurity(_))
    ));

    // Deep nesting exceeds recursion depth limit
    let mut deep = Vec::new();
    for _ in 0..80 {
        deep.push(b'(');
        deep.extend_from_slice(&binint1(1));
    }
    deep.extend(std::iter::repeat_n(b't', 80));
    let depth_limits = CheckpointLimits {
        max_recursion_depth: 32,
        ..CheckpointLimits::default()
    };
    assert!(matches!(
        parse_pickle_ast(&proto2(&deep), &depth_limits),
        Err(MlxError::PickleSecurity(_))
    ));
}

#[test]
fn checkpoint_archive_handles_shared_strided_big_endian_and_rejects_bad_archives() {
    use std::io::Write;
    use llmfont_mlx::{ByteOrderPolicy, CheckpointArchive};

    // Helper: build a synthetic PyTorch zip with custom entries and pickle bytes.
    fn write_zip(path: &std::path::Path, entries: &[(&str, &[u8])], deflate: bool) {
        let f = std::fs::File::create(path).unwrap();
        let mut zw = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default().compression_method(if deflate {
            zip::CompressionMethod::Deflated
        } else {
            zip::CompressionMethod::Stored
        });
        for (name, data) in entries {
            zw.start_file(*name, opts).unwrap();
            zw.write_all(data).unwrap();
        }
        zw.finish().unwrap();
    }

    let tmp_dir = std::env::temp_dir().join(format!("llmfont_mlx_ckpt_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // Shared storage with 6 big-endian f32 values [0, 1, 2, 3, 4, 5]:
    //  - "a": offset 0, shape [2, 3], strides [3, 1] (contiguous)
    //  - "b": offset 0, shape [3, 2], strides [1, 3] (transposed non-contiguous)
    //  - "c": offset 2, shape [2],    strides [2]    (strided slice: [2, 4])
    let raw_be: Vec<u8> = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    let mut b = Vec::new();
    b.extend_from_slice(&global("collections", "OrderedDict"));
    b.push(b')');
    b.push(b'R');
    b.push(b'(');
    for (name, offset, shape, strides) in [
        ("a", 0u8, vec![2u8, 3], vec![3u8, 1]),
        ("b", 0u8, vec![3u8, 2], vec![1u8, 3]),
        ("c", 2u8, vec![2u8], vec![2u8]),
    ] {
        b.extend_from_slice(&binunicode(name));
        b.extend_from_slice(&global("torch._utils", "_rebuild_tensor_v2"));
        b.push(b'(');
        b.push(b'(');
        b.extend_from_slice(&binunicode("storage"));
        b.extend_from_slice(&global("torch", "FloatStorage"));
        b.extend_from_slice(&binunicode("0"));
        b.extend_from_slice(&binunicode("cpu"));
        b.extend_from_slice(&binint1(6));
        b.push(b't');
        b.push(b'Q');
        b.extend_from_slice(&binint1(offset));
        b.push(b'(');
        for d in shape {
            b.extend_from_slice(&binint1(d));
        }
        b.push(b't');
        b.push(b'(');
        for s in strides {
            b.extend_from_slice(&binint1(s));
        }
        b.push(b't');
        b.push(0x89);
        b.extend_from_slice(&global("collections", "OrderedDict"));
        b.push(b')');
        b.push(b'R');
        b.push(b't');
        b.push(b'R');
    }
    b.push(b'u');
    let pkl = proto2(&b);

    let ok_path = tmp_dir.join("shared_be.pth");
    write_zip(
        &ok_path,
        &[
            ("myroot/data.pkl", &pkl),
            ("myroot/byteorder", b"big"),
            ("myroot/data/0", &raw_be),
        ],
        false,
    );
    let mut arch = CheckpointArchive::open_with_limits(
        &ok_path,
        CheckpointLimits::default(),
        ByteOrderPolicy::ConvertToNative,
    )
    .unwrap();
    assert_eq!(arch.byte_order(), ByteOrder::Big);
    assert_eq!(
        arch.read_tensor_f32("a").unwrap(),
        vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    );
    assert_eq!(
        arch.read_tensor_f32("b").unwrap(),
        vec![0.0, 3.0, 1.0, 4.0, 2.0, 5.0]
    );
    assert_eq!(arch.read_tensor_f32("c").unwrap(), vec![2.0, 4.0]);

    // LittleOnly rejects big-endian checkpoints.
    assert!(matches!(
        CheckpointArchive::open_with_limits(
            &ok_path,
            CheckpointLimits::default(),
            ByteOrderPolicy::LittleOnly
        ),
        Err(MlxError::Checkpoint(_))
    ));

    // Path traversal entry rejected.
    let trav_path = tmp_dir.join("trav.pth");
    write_zip(
        &trav_path,
        &[("myroot/data.pkl", &pkl), ("../evil", b"x")],
        false,
    );
    assert!(matches!(
        CheckpointArchive::open(&trav_path),
        Err(MlxError::PickleSecurity(_))
    ));

    // Out-of-bounds storage offset rejected.
    let oob_pkl = build_tensor_pickle("FloatStorage", &[2, 3], &[3, 1], 1);
    let oob_path = tmp_dir.join("oob.pth");
    write_zip(
        &oob_path,
        &[("myroot/data.pkl", &oob_pkl), ("myroot/data/0", &raw_be)],
        false,
    );
    let mut oob_arch = CheckpointArchive::open(&oob_path).unwrap();
    assert!(matches!(
        oob_arch.read_tensor_bytes("w"),
        Err(MlxError::Checkpoint(_))
    ));

    // Deflated zip bomb blocked by max_decompressed_bytes limit.
    let bomb_data = vec![0u8; 64 * 1024];
    let bomb_path = tmp_dir.join("bomb.pth");
    write_zip(
        &bomb_path,
        &[("myroot/data.pkl", &pkl), ("myroot/data/0", &bomb_data)],
        true,
    );
    let tiny = CheckpointLimits {
        max_decompressed_bytes: 1024,
        ..CheckpointLimits::default()
    };
    let mut bomb_arch =
        CheckpointArchive::open_with_limits(&bomb_path, tiny, ByteOrderPolicy::ConvertToNative)
            .unwrap();
    assert!(matches!(
        bomb_arch.read_tensor_bytes("a"),
        Err(MlxError::Checkpoint(_))
    ));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn checkpoint_archive_reads_real_flowvecfont_zip64_and_fontdiffuser_pths() {
    use llmfont_mlx::CheckpointArchive;

    let fvf_path = std::path::Path::new(
        "/Users/dfbb/Sites/apps/LLMFont/models/flowvecfont/flowvecfont-ref-xl/model.ckpt",
    );
    if fvf_path.exists() {
        let mut arch = CheckpointArchive::open(fvf_path).unwrap();
        assert_eq!(arch.byte_order(), ByteOrder::Little);
        assert!(arch.tensor_names().len() > 500);
        let meta = arch.tensor_meta("vae.encoder.latent_token").unwrap().clone();
        assert_eq!(meta.dtype, DType::Float32);
        let vals = arch.read_tensor_f32("vae.encoder.latent_token").unwrap();
        assert_eq!(vals.len(), meta.numel());
        assert!(vals.iter().all(|v| v.is_finite()));
        assert!(!arch.hyper_parameters().is_empty());
    }

    let fd_dir = std::path::Path::new("/Users/dfbb/Sites/apps/LLMFont/models/fontdiffuser/ckpt");
    for name in [
        "content_encoder.pth",
        "style_encoder.pth",
        "unet.pth",
        "scr_210000.pth",
    ] {
        let p = fd_dir.join(name);
        if p.exists() {
            let mut arch = CheckpointArchive::open(&p).unwrap();
            let first = arch.tensor_names()[0].to_string();
            let meta = arch.tensor_meta(&first).unwrap().clone();
            let raw = arch.read_tensor_bytes(&first).unwrap();
            assert_eq!(raw.len(), meta.numel() * meta.dtype.size_bytes());
        }
    }
}

#[test]
fn safetensors_single_sharded_integrity_and_atomic_cache_round_trip() {
    use std::collections::BTreeMap;
    use llmfont_mlx::{
        compute_asset_hash, write_safetensors_atomic, CacheResult, CheckpointArchive,
        SafetensorsAsset, SafetensorsCache, SafetensorsTensorWrite,
    };

    let tmp_dir = std::env::temp_dir().join(format!("llmfont_mlx_st_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // Single-file atomic write & read round-trip with 8-byte header padding check.
    let single_path = tmp_dir.join("single.safetensors");
    let w_bytes: Vec<u8> = [1.5f32, -2.5, 3.0, 4.25]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let i_bytes: Vec<u8> = [7i32, -9]
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let mut meta = BTreeMap::new();
    meta.insert("format".to_string(), "llmfont-test".to_string());
    write_safetensors_atomic(
        &single_path,
        &[
            SafetensorsTensorWrite {
                name: "w",
                dtype: DType::Float32,
                shape: &[2, 2],
                bytes: &w_bytes,
            },
            SafetensorsTensorWrite {
                name: "idx",
                dtype: DType::Int32,
                shape: &[2],
                bytes: &i_bytes,
            },
        ],
        &meta,
    )
    .unwrap();

    // Verify 8-byte header alignment padding.
    let raw_file = std::fs::read(&single_path).unwrap();
    let hlen = u64::from_le_bytes(raw_file[..8].try_into().unwrap());
    assert_eq!(hlen % 8, 0);

    let asset = SafetensorsAsset::open(&single_path).unwrap();
    assert_eq!(asset.tensor_names(), vec!["idx", "w"]);
    assert_eq!(asset.read_tensor_bytes("w").unwrap(), w_bytes);
    assert_eq!(asset.read_tensor_bytes("idx").unwrap(), i_bytes);
    assert_eq!(asset.metadata().get("format").map(String::as_str), Some("llmfont-test"));

    // Multi-shard asset + integrity failures.
    let shard_dir = tmp_dir.join("sharded");
    std::fs::create_dir_all(&shard_dir).unwrap();
    write_safetensors_atomic(
        shard_dir.join("model-00001-of-00002.safetensors"),
        &[SafetensorsTensorWrite {
            name: "a",
            dtype: DType::Float32,
            shape: &[2, 2],
            bytes: &w_bytes,
        }],
        &BTreeMap::new(),
    )
    .unwrap();
    write_safetensors_atomic(
        shard_dir.join("model-00002-of-00002.safetensors"),
        &[SafetensorsTensorWrite {
            name: "b",
            dtype: DType::Int32,
            shape: &[2],
            bytes: &i_bytes,
        }],
        &BTreeMap::new(),
    )
    .unwrap();
    let index_json = serde_json::json!({
        "metadata": { "total_size": 24 },
        "weight_map": {
            "a": "model-00001-of-00002.safetensors",
            "b": "model-00002-of-00002.safetensors"
        }
    });
    let index_path = shard_dir.join("model.safetensors.index.json");
    std::fs::write(&index_path, serde_json::to_vec(&index_json).unwrap()).unwrap();

    let sharded = SafetensorsAsset::open(&shard_dir).unwrap();
    assert_eq!(sharded.tensor_names(), vec!["a", "b"]);
    assert_eq!(sharded.read_tensor_bytes("a").unwrap(), w_bytes);
    assert_eq!(sharded.read_tensor_bytes("b").unwrap(), i_bytes);

    let hash1 = compute_asset_hash(&shard_dir).unwrap();
    let hash2 = compute_asset_hash(&index_path).unwrap();
    assert_eq!(hash1, hash2);

    // Tampering with shard 2 changes full content hash.
    let mut s2 = std::fs::read(shard_dir.join("model-00002-of-00002.safetensors")).unwrap();
    let last = s2.len() - 1;
    s2[last] ^= 0x01;
    std::fs::write(shard_dir.join("model-00002-of-00002.safetensors"), &s2).unwrap();
    assert_ne!(compute_asset_hash(&shard_dir).unwrap(), hash1);

    // Path traversal in weight_map rejected.
    let bad_dir = tmp_dir.join("bad_sharded");
    std::fs::create_dir_all(&bad_dir).unwrap();
    std::fs::write(
        bad_dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({
            "weight_map": { "a": "../single.safetensors" }
        }))
        .unwrap(),
    )
    .unwrap();
    assert!(matches!(
        SafetensorsAsset::open(&bad_dir),
        Err(MlxError::PickleSecurity(_))
    ));

    // Missing tensor in shard rejected.
    std::fs::write(
        bad_dir.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({
            "weight_map": { "missing_tensor": "model-00001-of-00002.safetensors" }
        }))
        .unwrap(),
    )
    .unwrap();
    std::fs::copy(
        shard_dir.join("model-00001-of-00002.safetensors"),
        bad_dir.join("model-00001-of-00002.safetensors"),
    )
    .unwrap();
    assert!(matches!(
        SafetensorsAsset::open(&bad_dir),
        Err(MlxError::Safetensors(_))
    ));

    // Out-of-bounds offset in raw safetensors header rejected.
    let oob_path = tmp_dir.join("oob.safetensors");
    let hdr = r#"{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,16]}}   "#;
    let mut oob = Vec::new();
    oob.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    oob.extend_from_slice(hdr.as_bytes());
    oob.extend_from_slice(&[0u8; 8]);
    std::fs::write(&oob_path, &oob).unwrap();
    assert!(matches!(
        SafetensorsAsset::open(&oob_path),
        Err(MlxError::Safetensors(_))
    ));

    // Atomic cache: first call converts, second hits cache, tampering forces clean rebuild.
    let ckpt_path = tmp_dir.join("tiny.pth");
    {
        use std::io::Write;
        let f = std::fs::File::create(&ckpt_path).unwrap();
        let mut zw = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        let pkl = build_tensor_pickle("FloatStorage", &[2, 3], &[3, 1], 0);
        let raw: Vec<u8> = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        zw.start_file("tiny/data.pkl", opts).unwrap();
        zw.write_all(&pkl).unwrap();
        zw.start_file("tiny/data/0", opts).unwrap();
        zw.write_all(&raw).unwrap();
        zw.finish().unwrap();
    }
    let cache = SafetensorsCache::new(tmp_dir.join("cache"));
    let r1: CacheResult = cache.ensure_checkpoint_cached(&ckpt_path).unwrap();
    assert!(!r1.cache_hit);
    assert_eq!(r1.tensor_count, 1);

    let r2 = cache.ensure_checkpoint_cached(&ckpt_path).unwrap();
    assert!(r2.cache_hit);
    assert_eq!(r2.cache_key, r1.cache_key);
    assert_eq!(r2.path, r1.path);

    let cached_asset = SafetensorsAsset::open(&r2.path).unwrap();
    assert_eq!(cached_asset.tensor_meta("w").unwrap().shape, vec![2, 3]);
    drop(cached_asset);

    // Tamper cached file -> rebuilt cleanly with cache_hit=false.
    let mut bad = std::fs::read(&r1.path).unwrap();
    let end = bad.len() - 1;
    bad[end] ^= 0xFF;
    std::fs::write(&r1.path, &bad).unwrap();
    let r3 = cache.ensure_checkpoint_cached(&ckpt_path).unwrap();
    assert!(!r3.cache_hit);
    assert_eq!(r3.cache_key, r1.cache_key);

    // Direct CheckpointArchive::convert_to_safetensors check.
    let conv_out = tmp_dir.join("direct.safetensors");
    let mut arch = CheckpointArchive::open(&ckpt_path).unwrap();
    arch.convert_to_safetensors(&conv_out).unwrap();
    assert_eq!(SafetensorsAsset::open(&conv_out).unwrap().tensor_names(), vec!["w"]);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn safetensors_loads_real_starvector_8b_sharded_index_and_embed_tokens_meta() {
    use llmfont_mlx::SafetensorsAsset;

    let sv_dir = std::path::Path::new(
        "/Users/dfbb/Sites/apps/LLMFont/models/starvector/starvector-8b-im2svg",
    );
    if !sv_dir.exists() {
        return;
    }
    let asset = SafetensorsAsset::open(sv_dir).unwrap();
    assert_eq!(asset.shard_count(), 4);
    assert_eq!(asset.tensor_names().len(), 921);
    let emb_name = "model.svg_transformer.transformer.model.embed_tokens.weight";
    let meta = asset.tensor_meta(emb_name).unwrap();
    assert_eq!(meta.dtype, DType::BFloat16);
    assert_eq!(meta.shape, vec![49_157, 4_608]);
    assert_eq!(meta.nbytes(), 49_157 * 4_608 * 2);

    // Read a single row (token 49153 = <svg-start>) via byte slice helper without copying 453 MB.
    let row = asset.read_tensor_slice_bytes(emb_name, 49_153 * 4_608 * 2, 4_608 * 2).unwrap();
    assert_eq!(row.len(), 4_608 * 2);
}

#[test]
fn bool_raw_bytes_rejects_non_binary_values() {
    use llmfont_mlx::Array;

    assert!(matches!(
        Array::from_raw_bytes(&[2], &[1], DType::Bool),
        Err(MlxError::InvalidArgument(_))
    ));
    assert!(matches!(
        Array::from_raw_bytes(&[0, 1, 255], &[3], DType::Bool),
        Err(MlxError::InvalidArgument(_))
    ));
    // Valid 0/1 bytes pass validation (on Linux this returns UnsupportedPlatform, not InvalidArgument).
    assert!(!matches!(
        Array::from_raw_bytes(&[0, 1], &[2], DType::Bool),
        Err(MlxError::InvalidArgument(_))
    ));
}

#[test]
fn pickle_enforces_true_ast_depth_without_marks_and_bounds_expansion() {
    let limits = CheckpointLimits {
        max_recursion_depth: 16,
        ..CheckpointLimits::default()
    };

    // Repeated TUPLE1 keeps marks.len() == 0 and stack.len() == 1 while nesting AST deeply.
    let mut deep_tuple1 = vec![b'N'];
    deep_tuple1.extend(std::iter::repeat_n(0x85u8, 24));
    assert!(matches!(
        parse_pickle_ast(&proto2(&deep_tuple1), &limits),
        Err(MlxError::PickleSecurity(_))
    ));

    // Self-referential list cycle: `a = []; a.append(a)`.
    let mut cyclic = vec![b']', b'q', 0, b'h', 0, b'a'];
    cyclic.push(b'0');
    assert!(matches!(
        parse_pickle_ast(&proto2(&cyclic), &limits),
        Err(MlxError::PickleSecurity(_))
    ));

    // Combined chain depth via mutation of an inner container:
    // A = []; outer = [A] (10 deep); inner = [[]] (10 deep); A.append(inner) -> depth 20 > 16.
    let mut split = Vec::new();
    split.extend_from_slice(&[b']', b'q', 0]); // stack: [A] (memo 0 = A, depth 1)
    for _ in 0..9 {
        // Wrap previous top inside a new list via memo 1 + APPEND.
        split.extend_from_slice(&[b'q', 1, b'0', b']', b'h', 1, b'a']);
    }
    // Stack: [outer] (depth 10). Build inner chain (depth 10).
    split.push(b']');
    for _ in 0..9 {
        split.extend_from_slice(&[b'q', 2, b'0', b']', b'h', 2, b'a']);
    }
    // Stack: [outer, inner]. Append inner to A (memo 0), then pop inner? Leave outer as root.
    split.extend_from_slice(&[b'q', 3, b'0', b'h', 0, b'h', 3, b'a', b'0']);
    assert!(matches!(
        parse_pickle_ast(&proto2(&split), &limits),
        Err(MlxError::PickleSecurity(_))
    ));

    // Exponential tuple DAG inside hyper_parameters must not blow up memory/CPU.
    let mut dag = Vec::new();
    dag.push(b'}');
    dag.extend_from_slice(&binunicode("hyper_parameters"));
    dag.push(b'}');
    dag.extend_from_slice(&binunicode("bomb"));
    dag.extend_from_slice(&binint1(1));
    for _ in 0..40 {
        dag.extend_from_slice(&[b'2', 0x86]); // DUP, TUPLE2 -> t = (t, t)
    }
    dag.push(b's');
    dag.push(b's');
    let dag_limits = CheckpointLimits {
        max_recursion_depth: 64,
        max_stack_depth: 1024,
        ..CheckpointLimits::default()
    };
    let res = parse_pickle_ast(&proto2(&dag), &dag_limits);
    assert!(res.is_err());
}

#[test]
fn safetensors_rejects_reserved_metadata_tensor_and_non_string_metadata() {
    use std::collections::BTreeMap;
    use llmfont_mlx::{write_safetensors_atomic, SafetensorsAsset, SafetensorsTensorWrite};

    let tmp_dir = std::env::temp_dir().join(format!("llmfont_mlx_s05_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // Writer must reject reserved "__metadata__" tensor even when metadata map is empty.
    let out = tmp_dir.join("reserved.safetensors");
    let raw = [0u8; 4];
    assert!(matches!(
        write_safetensors_atomic(
            &out,
            &[SafetensorsTensorWrite {
                name: "__metadata__",
                dtype: DType::Float32,
                shape: &[1],
                bytes: &raw,
            }],
            &BTreeMap::new(),
        ),
        Err(MlxError::Safetensors(_))
    ));
    assert!(!out.exists());

    // Reader must reject non-object "__metadata__" and non-string metadata values.
    for bad_hdr in [
        r#"{"__metadata__":"oops"} "#,
        r#"{"__metadata__":{"k":123}}      "#,
    ] {
        assert_eq!(bad_hdr.len() % 8, 0);
        let p = tmp_dir.join("bad_meta.safetensors");
        let mut buf = Vec::new();
        buf.extend_from_slice(&(bad_hdr.len() as u64).to_le_bytes());
        buf.extend_from_slice(bad_hdr.as_bytes());
        std::fs::write(&p, &buf).unwrap();
        assert!(
            matches!(SafetensorsAsset::open(&p), Err(MlxError::Safetensors(_))),
            "expected error for header: {bad_hdr}"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn checkpoint_conversion_and_cache_preserve_vae_max_len_and_hyper_parameters() {
    use std::io::Write;
    use llmfont_mlx::{CheckpointArchive, SafetensorsAsset, SafetensorsCache};

    let tmp_dir = std::env::temp_dir().join(format!("llmfont_mlx_p04_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // Build root dict: {"state_dict": OrderedDict([("w", tensor)]), "hyper_parameters": {"vae_checkpoint": {"max_len": 256}, "lr": 1}}
    let mut b = Vec::new();
    b.push(b'}');
    b.push(b'(');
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
    b.extend_from_slice(&binint1(6));
    b.push(b't');
    b.push(b'Q');
    b.extend_from_slice(&binint1(0));
    b.push(b'(');
    b.extend_from_slice(&binint1(2));
    b.extend_from_slice(&binint1(3));
    b.push(b't');
    b.push(b'(');
    b.extend_from_slice(&binint1(3));
    b.extend_from_slice(&binint1(1));
    b.push(b't');
    b.push(0x89);
    b.extend_from_slice(&global("collections", "OrderedDict"));
    b.push(b')');
    b.push(b'R');
    b.push(b't');
    b.push(b'R');
    b.push(b'u'); // state_dict SETITEMS
    b.extend_from_slice(&binunicode("hyper_parameters"));
    b.push(b'}');
    b.push(b'(');
    b.extend_from_slice(&binunicode("vae_checkpoint"));
    b.push(b'}');
    b.extend_from_slice(&binunicode("max_len"));
    b.push(b'M');
    b.extend_from_slice(&256u16.to_le_bytes());
    b.push(b's');
    b.extend_from_slice(&binunicode("tag"));
    b.extend_from_slice(&binunicode("ref-xl"));
    b.push(b'u');
    b.push(b'u');
    let pkl = proto2(&b);

    let ckpt_path = tmp_dir.join("model.ckpt");
    {
        let f = std::fs::File::create(&ckpt_path).unwrap();
        let mut zw = zip::ZipWriter::new(f);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        let raw: Vec<u8> = [0.0f32, 1.0, 2.0, 3.0, 4.0, 5.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        zw.start_file("model/data.pkl", opts).unwrap();
        zw.write_all(&pkl).unwrap();
        zw.start_file("model/data/0", opts).unwrap();
        zw.write_all(&raw).unwrap();
        zw.finish().unwrap();
    }

    let conv_out = tmp_dir.join("model.safetensors");
    let mut arch = CheckpointArchive::open(&ckpt_path).unwrap();
    arch.convert_to_safetensors(&conv_out).unwrap();
    let asset = SafetensorsAsset::open(&conv_out).unwrap();
    assert_eq!(asset.metadata().get("max_len").map(String::as_str), Some("256"));
    let hp_json: serde_json::Value =
        serde_json::from_str(asset.metadata().get("hyper_parameters").unwrap()).unwrap();
    assert_eq!(hp_json["vae_checkpoint"]["max_len"], 256);
    assert_eq!(hp_json["tag"], "ref-xl");

    // Cache also preserves metadata and invalidates legacy manifests lacking schema_version.
    let cache = SafetensorsCache::new(tmp_dir.join("cache"));
    let r1 = cache.ensure_checkpoint_cached(&ckpt_path).unwrap();
    assert!(!r1.cache_hit);
    let cached = SafetensorsAsset::open(&r1.path).unwrap();
    assert_eq!(cached.metadata().get("max_len").map(String::as_str), Some("256"));
    drop(cached);

    // Simulate pre-fix manifest without schema_version -> must rebuild cache.
    let meta_path = tmp_dir.join("cache").join(format!("{}.meta.json", r1.cache_key));
    let mut legacy_meta: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&meta_path).unwrap()).unwrap();
    legacy_meta.as_object_mut().unwrap().remove("schema_version");
    std::fs::write(&meta_path, serde_json::to_vec(&legacy_meta).unwrap()).unwrap();
    let r2 = cache.ensure_checkpoint_cached(&ckpt_path).unwrap();
    assert!(!r2.cache_hit);

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn parallel_sharded_hash_preserves_exact_digest_and_fingerprints_detect_changes() {
    use std::collections::BTreeMap;

    use llmfont_mlx::{
        compute_asset_fingerprint, compute_asset_hash, compute_file_fingerprint,
        write_safetensors_atomic, DType, SafetensorsAsset, SafetensorsTensorWrite,
    };
    use sha2::{Digest, Sha256};

    let tmp_dir = std::env::temp_dir().join(format!(
        "llmfont_mlx_perf1_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();

    // Build 4 shards with unsorted insertion order in weight_map to exercise sorted combination.
    let mut weight_map = serde_json::Map::new();
    let shard_names = [
        "model-00001-of-00004.safetensors",
        "model-00002-of-00004.safetensors",
        "model-00003-of-00004.safetensors",
        "model-00004-of-00004.safetensors",
    ];
    for (i, name) in shard_names.iter().enumerate().rev() {
        let bytes = vec![(i as u8).wrapping_mul(37).wrapping_add(11); 16];
        write_safetensors_atomic(
            tmp_dir.join(name),
            &[SafetensorsTensorWrite {
                name: &format!("t{i}"),
                dtype: DType::Float32,
                shape: &[4],
                bytes: &bytes,
            }],
            &BTreeMap::new(),
        )
        .unwrap();
        weight_map.insert(format!("t{i}"), serde_json::Value::String((*name).into()));
    }
    let idx_bytes = serde_json::to_vec(&serde_json::json!({ "weight_map": weight_map })).unwrap();
    let idx_path = tmp_dir.join("model.safetensors.index.json");
    std::fs::write(&idx_path, &idx_bytes).unwrap();

    // Independently compute expected v1 digest directly from the specification formula.
    let mut expected = Sha256::new();
    expected.update(b"llmfont-sharded-safetensors-v1\n");
    expected.update((idx_bytes.len() as u64).to_le_bytes());
    expected.update(&idx_bytes);
    for name in shard_names {
        let raw = std::fs::read(tmp_dir.join(name)).unwrap();
        let digest = hex::encode(Sha256::digest(&raw));
        expected.update(name.as_bytes());
        expected.update(b"\n");
        expected.update((raw.len() as u64).to_le_bytes());
        expected.update(digest.as_bytes());
        expected.update(b"\n");
    }
    let expected_hex = hex::encode(expected.finalize());
    assert_eq!(compute_asset_hash(&tmp_dir).unwrap(), expected_hex);
    assert_eq!(compute_asset_hash(&idx_path).unwrap(), expected_hex);

    // Asset fingerprint covers index + 4 sorted shards.
    let fp1 = compute_asset_fingerprint(&tmp_dir).unwrap();
    assert_eq!(fp1.kind, "sharded");
    assert_eq!(fp1.files.len(), 5);
    assert_eq!(fp1.files[0].name, "model.safetensors.index.json");
    assert_eq!(fp1.files[1].name, shard_names[0]);
    assert_eq!(fp1.files[4].name, shard_names[3]);
    assert!(fp1.files.iter().all(|f| f.size > 0 && f.mtime_ns > 0 && f.header_sha256.len() == 64));
    assert_eq!(compute_asset_fingerprint(&idx_path).unwrap(), fp1);

    // Modifying a shard byte changes its header_sha256 (small file fits in header window).
    let shard2_path = tmp_dir.join(shard_names[1]);
    let mut s2 = std::fs::read(&shard2_path).unwrap();
    let last = s2.len() - 1;
    s2[last] ^= 0xFF;
    std::fs::write(&shard2_path, &s2).unwrap();
    let fp2 = compute_asset_fingerprint(&tmp_dir).unwrap();
    assert_ne!(fp2.files[2].header_sha256, fp1.files[2].header_sha256);

    // Single arbitrary file fingerprint (e.g. GlyphWiki dump or ckpt).
    let dump = tmp_dir.join("dump.txt");
    std::fs::write(&dump, b"u4e00 99:0:0:10:100:190:100\n").unwrap();
    let dfp1 = compute_file_fingerprint(&dump).unwrap();
    assert_eq!(dfp1.name, "dump.txt");
    assert_eq!(dfp1.size, 28);
    assert_eq!(dfp1.header_sha256.len(), 64);
    std::fs::write(&dump, b"u4e00 99:0:0:10:100:190:101\n").unwrap();
    let dfp2 = compute_file_fingerprint(&dump).unwrap();
    assert_ne!(dfp2.header_sha256, dfp1.header_sha256);

    // Single-file asset fingerprint.
    let single_fp = compute_asset_fingerprint(&dump).unwrap();
    assert_eq!(single_fp.kind, "single");
    assert_eq!(single_fp.files.len(), 1);
    assert_eq!(single_fp.files[0], dfp2);

    // index.json fingerprint must hash full file contents (>64 KiB), not just first 64 KiB.
    let big_dir = tmp_dir.join("big_idx");
    std::fs::create_dir_all(&big_dir).unwrap();
    let w_bytes = [0u8; 16];
    write_safetensors_atomic(
        big_dir.join("model-00001-of-00001.safetensors"),
        &[SafetensorsTensorWrite {
            name: "w",
            dtype: DType::Float32,
            shape: &[4],
            bytes: &w_bytes,
        }],
        &BTreeMap::new(),
    )
    .unwrap();
    let padding = "x".repeat(70 * 1024);
    let idx_v1 = serde_json::to_vec(&serde_json::json!({
        "metadata": { "pad": padding },
        "weight_map": { "w": "model-00001-of-00001.safetensors" }
    }))
    .unwrap();
    assert!(idx_v1.len() > 64 * 1024);
    let big_idx_path = big_dir.join("model.safetensors.index.json");
    std::fs::write(&big_idx_path, &idx_v1).unwrap();
    let big_fp1 = compute_asset_fingerprint(&big_dir).unwrap();
    assert_eq!(
        big_fp1.files[0].header_sha256,
        hex::encode(Sha256::digest(&idx_v1)),
        "index.json fingerprint must cover entire file"
    );

    // verify_metadata_only validates header, tensor offsets, and shard presence in O(1).
    let meta = SafetensorsAsset::verify_metadata_only(&big_dir).expect("valid metadata");
    assert_eq!(meta.shard_count, 1);
    assert_eq!(meta.tensor_count, 1);

    // Deleting a referenced shard or corrupting header JSON fails verify_metadata_only.
    let shard_path = big_dir.join("model-00001-of-00001.safetensors");
    let shard_bak = std::fs::read(&shard_path).unwrap();
    std::fs::remove_file(&shard_path).unwrap();
    assert!(SafetensorsAsset::verify_metadata_only(&big_dir).is_err());

    let mut corrupt = shard_bak;
    corrupt[8] = b'{';
    corrupt[9] = b'!';
    std::fs::write(&shard_path, &corrupt).unwrap();
    assert!(SafetensorsAsset::verify_metadata_only(&big_dir).is_err());

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

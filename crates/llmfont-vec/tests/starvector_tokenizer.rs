use std::collections::BTreeMap;
use std::path::PathBuf;

use llmfont_mlx::{write_safetensors_atomic, DType, SafetensorsAsset, SafetensorsTensorWrite};
use llmfont_vec::{
    validate_starvector_contract, StarVectorModelConfig, StarVectorTokenizer, VecError,
    EMBED_TOKENS_KEY, EXPECTED_BASE_VOCAB_SIZE, EXPECTED_CAPTION_START_TOKEN_ID,
    EXPECTED_EMBEDDING_ROWS, EXPECTED_HIDDEN_SIZE, EXPECTED_IMAGE_START_TOKEN_ID,
    EXPECTED_PAD_TOKEN_ID, EXPECTED_SVG_END_TOKEN_ID, EXPECTED_SVG_START_TOKEN_ID,
};

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[test]
fn real_starvector_8b_tokenizer_config_and_sharded_embedding_pass_mf03_contract() {
    let model_dir = repo_root().join("models/starvector/starvector-8b-im2svg");
    let cfg = StarVectorModelConfig::from_model_dir(&model_dir).expect("load config.json");
    assert_eq!(cfg.vocab_size, EXPECTED_BASE_VOCAB_SIZE);
    assert_eq!(cfg.hidden_size, EXPECTED_HIDDEN_SIZE);
    assert_eq!(cfg.num_hidden_layers, 32);
    assert_eq!(cfg.num_attention_heads, 36);
    assert_eq!(cfg.num_kv_heads, 4);
    assert_eq!(cfg.image_size, 384);
    assert_eq!(cfg.num_patches(), 576);
    assert_eq!(cfg.rope_theta, 1_000_000.0);

    let tok = StarVectorTokenizer::from_model_dir(&model_dir).expect("load tokenizer");
    assert_eq!(tok.base_vocab_size(), EXPECTED_BASE_VOCAB_SIZE);
    assert_eq!(tok.vocab_size(), EXPECTED_EMBEDDING_ROWS);
    let sp = tok.special_tokens();
    assert_eq!(sp.pad, EXPECTED_PAD_TOKEN_ID);
    assert_eq!(sp.svg_start, EXPECTED_SVG_START_TOKEN_ID);
    assert_eq!(sp.image_start, EXPECTED_IMAGE_START_TOKEN_ID);
    assert_eq!(sp.caption_start, EXPECTED_CAPTION_START_TOKEN_ID);
    assert_eq!(sp.svg_end, EXPECTED_SVG_END_TOKEN_ID);

    let asset = SafetensorsAsset::open(&model_dir).expect("open 4-shard safetensors");
    validate_starvector_contract(&cfg, &tok, &asset).expect("MF-03 cross-check must pass");

    // Round-trip SVG markup + special tokens through pure-Rust byte-level BPE.
    let prompt = "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 100 100\"><path d=\"M 10 20 L 80 20 Z\"/></svg>";
    let ids = tok.encode(prompt).expect("encode SVG");
    assert!(!ids.is_empty());
    let decoded = tok.decode(&ids, true).expect("decode SVG");
    assert_eq!(decoded, prompt);

    let tagged = format!("<svg-start>{prompt}<svg-end>");
    let tagged_ids = tok.encode(&tagged).expect("encode tagged SVG");
    assert_eq!(tagged_ids[0], EXPECTED_SVG_START_TOKEN_ID);
    assert_eq!(*tagged_ids.last().unwrap(), EXPECTED_SVG_END_TOKEN_ID);
    assert_eq!(tok.decode(&tagged_ids, true).unwrap(), prompt);

    // Incremental token-by-token byte decoding matches full decode byte-for-byte.
    let mut inc_bytes = Vec::new();
    for &id in &tagged_ids {
        tok.push_decoded_token_bytes(id, true, &mut inc_bytes)
            .expect("incremental decode");
    }
    assert_eq!(String::from_utf8_lossy(&inc_bytes), prompt);
}

#[test]
fn rejects_vocab_embedding_and_special_token_mismatches() {
    let dir = std::env::temp_dir().join(format!(
        "llmfont-vec-mf03-mismatch-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Build a minimal valid synthetic tokenizer (base=4, 5 added -> 9 total).
    let mut vocab = BTreeMap::new();
    vocab.insert("<|endoftext|>".into(), 0);
    vocab.insert("a".into(), 1);
    vocab.insert("b".into(), 2);
    vocab.insert("c".into(), 3);
    let mut added = BTreeMap::new();
    added.insert("[PAD]".into(), 4);
    added.insert("<svg-start>".into(), 5);
    added.insert("<image-start>".into(), 6);
    added.insert("<caption-start>".into(), 7);
    added.insert("<svg-end>".into(), 8);
    let tok = StarVectorTokenizer::from_parts(vocab.clone(), vec![], added.clone(), BTreeMap::new(), 4)
        .expect("synthetic tokenizer");

    let cfg = StarVectorModelConfig {
        hidden_size: 4,
        image_encoder_type: "siglip_384".into(),
        image_size: 16,
        max_length_train: 64,
        num_attention_heads: 2,
        num_hidden_layers: 1,
        num_kv_heads: 1,
        vocab_size: 4,
        adapter_norm: "layer_norm".into(),
        torch_dtype: "float32".into(),
        vision_hidden_size: 4,
        vision_intermediate_size: 8,
        vision_num_heads: 2,
        vision_num_layers: 1,
        vision_patch_size: 8,
        vision_layer_norm_eps: 1e-6,
        lm_intermediate_size: 8,
        lm_layer_norm_eps: 1e-5,
        rope_theta: 1_000_000.0,
        sliding_window: 64,
    };

    // Wrong embed_tokens row count (4 instead of 9).
    let bad_path = dir.join("bad_rows.safetensors");
    let data = vec![0u8; 4 * 4 * 4];
    write_safetensors_atomic(
        &bad_path,
        &[SafetensorsTensorWrite {
            name: EMBED_TOKENS_KEY,
            dtype: DType::Float32,
            shape: &[4, 4],
            bytes: &data,
        }],
        &BTreeMap::new(),
    )
    .unwrap();
    let bad_asset = SafetensorsAsset::open(&bad_path).unwrap();
    assert!(matches!(
        validate_starvector_contract(&cfg, &tok, &bad_asset),
        Err(VecError::ModelLoad(_))
    ));

    // Wrong special token ID rejected at tokenizer construction.
    let mut bad_added = added;
    bad_added.insert("<svg-end>".into(), 99);
    assert!(matches!(
        StarVectorTokenizer::from_parts(vocab, vec![], bad_added, BTreeMap::new(), 4),
        Err(VecError::Tokenizer(_))
    ));

    let _ = std::fs::remove_dir_all(&dir);
}

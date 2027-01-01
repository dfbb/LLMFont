use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;

use llmfont_mlx::TensorSource;
use serde::{Deserialize, Serialize};

use crate::error::{VecError, VecResult};

pub const EXPECTED_BASE_VOCAB_SIZE: usize = 49_152;
pub const EXPECTED_EMBEDDING_ROWS: usize = 49_157;
pub const EXPECTED_HIDDEN_SIZE: usize = 4_608;
pub const EXPECTED_PAD_TOKEN_ID: u32 = 49_152;
pub const EXPECTED_SVG_START_TOKEN_ID: u32 = 49_153;
pub const EXPECTED_IMAGE_START_TOKEN_ID: u32 = 49_154;
pub const EXPECTED_CAPTION_START_TOKEN_ID: u32 = 49_155;
pub const EXPECTED_SVG_END_TOKEN_ID: u32 = 49_156;
pub const EMBED_TOKENS_KEY: &str = "model.svg_transformer.transformer.model.embed_tokens.weight";

const TOKEN_PAD: &str = "[PAD]";
const TOKEN_SVG_START: &str = "<svg-start>";
const TOKEN_IMAGE_START: &str = "<image-start>";
const TOKEN_CAPTION_START: &str = "<caption-start>";
const TOKEN_SVG_END: &str = "<svg-end>";

/// The 5 added SVG control tokens required by `StarVector-8B` (MF-03).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SvgSpecialTokens {
    pub pad: u32,
    pub svg_start: u32,
    pub image_start: u32,
    pub caption_start: u32,
    pub svg_end: u32,
}

impl Default for SvgSpecialTokens {
    fn default() -> Self {
        Self {
            pad: EXPECTED_PAD_TOKEN_ID,
            svg_start: EXPECTED_SVG_START_TOKEN_ID,
            image_start: EXPECTED_IMAGE_START_TOKEN_ID,
            caption_start: EXPECTED_CAPTION_START_TOKEN_ID,
            svg_end: EXPECTED_SVG_END_TOKEN_ID,
        }
    }
}

/// Model architecture configuration loaded from `config.json` (plus StarCoder2/SigLIP constants).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StarVectorModelConfig {
    pub hidden_size: usize,
    pub image_encoder_type: String,
    pub image_size: usize,
    pub max_length_train: usize,
    pub num_attention_heads: usize,
    pub num_hidden_layers: usize,
    pub num_kv_heads: usize,
    pub vocab_size: usize,
    #[serde(default = "default_adapter_norm")]
    pub adapter_norm: String,
    #[serde(default = "default_torch_dtype")]
    pub torch_dtype: String,
    #[serde(default = "default_vision_hidden")]
    pub vision_hidden_size: usize,
    #[serde(default = "default_vision_intermediate")]
    pub vision_intermediate_size: usize,
    #[serde(default = "default_vision_heads")]
    pub vision_num_heads: usize,
    #[serde(default = "default_vision_layers")]
    pub vision_num_layers: usize,
    #[serde(default = "default_patch_size")]
    pub vision_patch_size: usize,
    #[serde(default = "default_vision_norm_eps")]
    pub vision_layer_norm_eps: f32,
    #[serde(default = "default_lm_intermediate")]
    pub lm_intermediate_size: usize,
    #[serde(default = "default_lm_norm_eps")]
    pub lm_layer_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    #[serde(default = "default_sliding_window")]
    pub sliding_window: usize,
}

fn default_adapter_norm() -> String {
    "layer_norm".into()
}
fn default_torch_dtype() -> String {
    "bfloat16".into()
}
fn default_vision_hidden() -> usize {
    1024
}
fn default_vision_intermediate() -> usize {
    4096
}
fn default_vision_heads() -> usize {
    16
}
fn default_vision_layers() -> usize {
    24
}
fn default_patch_size() -> usize {
    16
}
fn default_vision_norm_eps() -> f32 {
    1e-6
}
fn default_lm_intermediate() -> usize {
    18_432
}
fn default_lm_norm_eps() -> f32 {
    1e-5
}
fn default_rope_theta() -> f32 {
    1_000_000.0
}
fn default_sliding_window() -> usize {
    4096
}

impl StarVectorModelConfig {
    pub fn from_model_dir(dir: &Path) -> VecResult<Self> {
        let text = fs::read_to_string(dir.join("config.json"))?;
        let cfg: Self = serde_json::from_str(&text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> VecResult<()> {
        if self.hidden_size == 0 || self.num_attention_heads == 0 || self.num_kv_heads == 0 {
            return Err(VecError::ModelLoad(
                "LM hidden_size/heads must be > 0".into(),
            ));
        }
        if !self.hidden_size.is_multiple_of(self.num_attention_heads) {
            return Err(VecError::ModelLoad(format!(
                "hidden_size {} not divisible by num_attention_heads {}",
                self.hidden_size, self.num_attention_heads
            )));
        }
        if !self.num_attention_heads.is_multiple_of(self.num_kv_heads) {
            return Err(VecError::ModelLoad(format!(
                "num_attention_heads {} not divisible by num_kv_heads {}",
                self.num_attention_heads, self.num_kv_heads
            )));
        }
        if self.vision_patch_size == 0 || !self.image_size.is_multiple_of(self.vision_patch_size) {
            return Err(VecError::ModelLoad(format!(
                "image_size {} not divisible by vision_patch_size {}",
                self.image_size, self.vision_patch_size
            )));
        }
        if self.vision_hidden_size == 0
            || self.vision_num_heads == 0
            || !self.vision_hidden_size.is_multiple_of(self.vision_num_heads)
        {
            return Err(VecError::ModelLoad(
                "vision_hidden_size must be divisible by vision_num_heads".into(),
            ));
        }
        if self.adapter_norm != "layer_norm" {
            return Err(VecError::ModelLoad(format!(
                "unsupported adapter_norm {:?}, expected 'layer_norm'",
                self.adapter_norm
            )));
        }
        Ok(())
    }

    pub fn num_patches(&self) -> usize {
        let grid = self.image_size / self.vision_patch_size;
        grid * grid
    }
}

#[derive(Debug, Deserialize)]
struct AddedTokenMeta {
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Deserialize)]
struct TokenizerConfigFile {
    #[serde(default)]
    added_tokens_decoder: BTreeMap<String, AddedTokenMeta>,
    #[serde(default)]
    vocab_size: Option<usize>,
}

/// Pure-Rust byte-level BPE tokenizer matching StarVector-8B `GPT2Tokenizer` files.
#[derive(Debug, Clone)]
pub struct StarVectorTokenizer {
    vocab: BTreeMap<String, u32>,
    id_to_token: BTreeMap<u32, String>,
    merge_ranks: HashMap<(String, String), usize>,
    added_literals: Vec<(String, u32)>,
    special_ids: BTreeSet<u32>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    special_tokens: SvgSpecialTokens,
    base_vocab_size: usize,
    total_vocab_size: usize,
}

impl StarVectorTokenizer {
    pub fn from_model_dir(dir: &Path) -> VecResult<Self> {
        let vocab_text = fs::read_to_string(dir.join("vocab.json"))?;
        let vocab: BTreeMap<String, u32> = serde_json::from_str(&vocab_text)?;
        let base_vocab_size = vocab.len();

        let merges_text = fs::read_to_string(dir.join("merges.txt"))?;
        let mut merges = Vec::new();
        for line in merges_text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut parts = trimmed.split_whitespace();
            let (Some(a), Some(b), None) = (parts.next(), parts.next(), parts.next()) else {
                return Err(VecError::Tokenizer(format!(
                    "malformed merges.txt line: {line:?}"
                )));
            };
            merges.push((a.to_string(), b.to_string()));
        }

        let added_text = fs::read_to_string(dir.join("added_tokens.json"))?;
        let added_tokens: BTreeMap<String, u32> = serde_json::from_str(&added_text)?;

        let mut special_flags = BTreeMap::new();
        let mut decoder_literals: BTreeMap<String, u32> = BTreeMap::new();
        let tc_path = dir.join("tokenizer_config.json");
        if tc_path.exists() {
            let tc_text = fs::read_to_string(&tc_path)?;
            let tc: TokenizerConfigFile = serde_json::from_str(&tc_text)?;
            if let Some(vs) = tc.vocab_size {
                if vs != base_vocab_size {
                    return Err(VecError::Tokenizer(format!(
                        "tokenizer_config.json vocab_size ({vs}) != vocab.json length ({base_vocab_size})"
                    )));
                }
            }
            for (id_str, meta) in tc.added_tokens_decoder {
                let id: u32 = id_str.parse().map_err(|_| {
                    VecError::Tokenizer(format!("invalid added token id {id_str:?}"))
                })?;
                if meta.special {
                    special_flags.insert(id, true);
                }
                decoder_literals.insert(meta.content, id);
            }
        }
        // Ensure all base added special tokens (e.g. <|endoftext|>) participate in literal splitting.
        for (tok, id) in decoder_literals {
            if let Some(&existing) = vocab.get(&tok) {
                if existing != id {
                    return Err(VecError::Tokenizer(format!(
                        "tokenizer_config token {tok:?} id {id} mismatches vocab.json id {existing}"
                    )));
                }
            } else if let Some(&existing) = added_tokens.get(&tok) {
                if existing != id {
                    return Err(VecError::Tokenizer(format!(
                        "tokenizer_config token {tok:?} id {id} mismatches added_tokens.json id {existing}"
                    )));
                }
            }
        }

        Self::from_parts(vocab, merges, added_tokens, special_flags, base_vocab_size)
    }

    pub fn from_parts(
        vocab: BTreeMap<String, u32>,
        merges: Vec<(String, String)>,
        added_tokens: BTreeMap<String, u32>,
        special_flags: BTreeMap<u32, bool>,
        base_vocab_size: usize,
    ) -> VecResult<Self> {
        if vocab.len() != base_vocab_size {
            return Err(VecError::Tokenizer(format!(
                "base_vocab_size ({base_vocab_size}) does not match vocab length ({})",
                vocab.len()
            )));
        }

        let require_added = |name: &str, expected_offset: usize| -> VecResult<u32> {
            let &id = added_tokens.get(name).ok_or_else(|| {
                VecError::Tokenizer(format!("missing required SVG special token {name:?}"))
            })?;
            let expected = (base_vocab_size + expected_offset) as u32;
            if id != expected {
                return Err(VecError::Tokenizer(format!(
                    "special token {name:?} has id {id}, expected {expected}"
                )));
            }
            Ok(id)
        };

        let special_tokens = SvgSpecialTokens {
            pad: require_added(TOKEN_PAD, 0)?,
            svg_start: require_added(TOKEN_SVG_START, 1)?,
            image_start: require_added(TOKEN_IMAGE_START, 2)?,
            caption_start: require_added(TOKEN_CAPTION_START, 3)?,
            svg_end: require_added(TOKEN_SVG_END, 4)?,
        };

        let mut merged_vocab = vocab;
        for (tok, id) in &added_tokens {
            if let Some(prev) = merged_vocab.insert(tok.clone(), *id) {
                if prev != *id {
                    return Err(VecError::Tokenizer(format!(
                        "token {tok:?} has conflicting ids {prev} vs {id}"
                    )));
                }
            }
        }

        let mut id_to_token = BTreeMap::new();
        for (tok, &id) in &merged_vocab {
            if let Some(prev) = id_to_token.insert(id, tok.clone()) {
                return Err(VecError::Tokenizer(format!(
                    "duplicate vocab id {id} mapped to {prev:?} and {tok:?}"
                )));
            }
        }

        let mut special_ids: BTreeSet<u32> = special_flags
            .into_iter()
            .filter_map(|(id, is_special)| is_special.then_some(id))
            .collect();
        for id in [
            special_tokens.pad,
            special_tokens.svg_start,
            special_tokens.image_start,
            special_tokens.caption_start,
            special_tokens.svg_end,
        ] {
            special_ids.insert(id);
        }

        let mut added_literals: Vec<(String, u32)> = added_tokens.into_iter().collect();
        for &id in &special_ids {
            if let Some(tok) = id_to_token.get(&id) {
                if !added_literals.iter().any(|(t, _)| t == tok) {
                    added_literals.push((tok.clone(), id));
                }
            }
        }
        // Longest literal first so greedy matching never splits a longer special token.
        added_literals.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        let mut merge_ranks = HashMap::with_capacity(merges.len());
        for (rank, pair) in merges.into_iter().enumerate() {
            merge_ranks.entry(pair).or_insert(rank);
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_tables();
        let total_vocab_size = merged_vocab.len();

        if total_vocab_size != base_vocab_size + 5 {
            return Err(VecError::Tokenizer(format!(
                "expected total vocab {} (base {base_vocab_size} + 5 SVG tokens), got {total_vocab_size}",
                base_vocab_size + 5
            )));
        }

        Ok(Self {
            vocab: merged_vocab,
            id_to_token,
            merge_ranks,
            added_literals,
            special_ids,
            byte_to_char,
            char_to_byte,
            special_tokens,
            base_vocab_size,
            total_vocab_size,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.total_vocab_size
    }

    pub fn base_vocab_size(&self) -> usize {
        self.base_vocab_size
    }

    pub fn special_tokens(&self) -> SvgSpecialTokens {
        self.special_tokens
    }

    pub fn vocab(&self) -> &BTreeMap<String, u32> {
        &self.vocab
    }

    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(&id).map(String::as_str)
    }

    pub fn encode(&self, text: &str) -> VecResult<Vec<u32>> {
        let mut out = Vec::new();
        let mut cursor = 0usize;
        while cursor < text.len() {
            let rest = &text[cursor..];
            if let Some((lit, id)) = self.added_literals.iter().find(|(l, _)| rest.starts_with(l.as_str())) {
                out.push(*id);
                cursor += lit.len();
                continue;
            }
            // Advance up to the next literal added token match.
            let mut next_lit = rest.len();
            for offset in 1..rest.len() {
                if !rest.is_char_boundary(offset) {
                    continue;
                }
                if self
                    .added_literals
                    .iter()
                    .any(|(l, _)| rest[offset..].starts_with(l.as_str()))
                {
                    next_lit = offset;
                    break;
                }
            }
            let segment = &rest[..next_lit];
            for piece in pretokenize_gpt2(segment) {
                let encoded: String = piece
                    .as_bytes()
                    .iter()
                    .map(|&b| self.byte_to_char[b as usize])
                    .collect();
                for tok in bpe_merge(&encoded, &self.merge_ranks) {
                    let id = self.vocab.get(&tok).copied().ok_or_else(|| {
                        VecError::Tokenizer(format!("token {tok:?} missing from vocabulary"))
                    })?;
                    out.push(id);
                }
            }
            cursor += next_lit;
        }
        Ok(out)
    }

    /// Append decoded raw bytes for a single token id (matching [`Self::decode`] byte-for-byte)
    /// so autoregressive loops can scan stop markers incrementally in `O(T)` time.
    pub fn push_decoded_token_bytes(
        &self,
        id: u32,
        skip_special_tokens: bool,
        out: &mut Vec<u8>,
    ) -> VecResult<()> {
        if skip_special_tokens && self.special_ids.contains(&id) {
            return Ok(());
        }
        let tok = self.id_to_token.get(&id).ok_or_else(|| {
            VecError::Tokenizer(format!(
                "token id {id} out of range (vocab {})",
                self.total_vocab_size
            ))
        })?;
        if self.special_ids.contains(&id) {
            out.extend_from_slice(tok.as_bytes());
            return Ok(());
        }
        for ch in tok.chars() {
            if let Some(&b) = self.char_to_byte.get(&ch) {
                out.push(b);
            } else {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
        }
        Ok(())
    }

    pub fn decode(&self, ids: &[u32], skip_special_tokens: bool) -> VecResult<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            self.push_decoded_token_bytes(id, skip_special_tokens, &mut bytes)?;
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }
}

/// Cross-check `config.json`, tokenizer vocabulary + 5 SVG special tokens, and
/// the actual sharded safetensors `embed_tokens.weight` shape (MF-03).
pub fn validate_starvector_contract(
    config: &StarVectorModelConfig,
    tokenizer: &StarVectorTokenizer,
    source: &dyn TensorSource,
) -> VecResult<()> {
    config.validate()?;
    if tokenizer.base_vocab_size() != config.vocab_size {
        return Err(VecError::ModelLoad(format!(
            "tokenizer base vocab ({}) != config.vocab_size ({})",
            tokenizer.base_vocab_size(),
            config.vocab_size
        )));
    }
    let expected_rows = config.vocab_size + 5;
    if tokenizer.vocab_size() != expected_rows {
        return Err(VecError::ModelLoad(format!(
            "tokenizer total vocab ({}) != expected {expected_rows} (base {} + 5 SVG tokens)",
            tokenizer.vocab_size(),
            config.vocab_size
        )));
    }

    let sp = tokenizer.special_tokens();
    for (name, id) in [
        (TOKEN_PAD, sp.pad),
        (TOKEN_SVG_START, sp.svg_start),
        (TOKEN_IMAGE_START, sp.image_start),
        (TOKEN_CAPTION_START, sp.caption_start),
        (TOKEN_SVG_END, sp.svg_end),
    ] {
        if (id as usize) >= expected_rows {
            return Err(VecError::ModelLoad(format!(
                "special token {name:?} id {id} exceeds embedding rows {expected_rows}"
            )));
        }
    }

    let embed_meta = source.tensor_info(EMBED_TOKENS_KEY).map_err(|e| {
        VecError::ModelLoad(format!("missing tensor {EMBED_TOKENS_KEY:?}: {e}"))
    })?;
    if embed_meta.shape != vec![expected_rows, config.hidden_size] {
        return Err(VecError::ModelLoad(format!(
            "embed_tokens.weight shape {:?} != expected [{expected_rows}, {}]",
            embed_meta.shape, config.hidden_size
        )));
    }

    let check_shape = |key: &str, expected: Vec<usize>| -> VecResult<()> {
        let meta = source
            .tensor_info(key)
            .map_err(|e| VecError::ModelLoad(format!("missing required tensor {key:?}: {e}")))?;
        if meta.shape != expected {
            return Err(VecError::ModelLoad(format!(
                "tensor {key:?} shape {:?} != expected {expected:?}",
                meta.shape
            )));
        }
        Ok(())
    };

    let vh = config.vision_hidden_size;
    let vi = config.vision_intermediate_size;
    let np = config.num_patches();
    let ps = config.vision_patch_size;
    let h = config.hidden_size;
    let li = config.lm_intermediate_size;
    let kv_dim = (h / config.num_attention_heads) * config.num_kv_heads;

    check_shape(
        "model.image_encoder.visual_encoder.embeddings.patch_embedding.weight",
        vec![vh, 3, ps, ps],
    )?;
    check_shape(
        "model.image_encoder.visual_encoder.embeddings.position_embedding.weight",
        vec![np, vh],
    )?;
    check_shape(
        "model.image_encoder.visual_encoder.post_layernorm.weight",
        vec![vh],
    )?;
    for l in 0..config.vision_num_layers {
        let p = format!("model.image_encoder.visual_encoder.encoder.layers.{l}");
        check_shape(&format!("{p}.layer_norm1.weight"), vec![vh])?;
        check_shape(&format!("{p}.self_attn.q_proj.weight"), vec![vh, vh])?;
        check_shape(&format!("{p}.self_attn.k_proj.weight"), vec![vh, vh])?;
        check_shape(&format!("{p}.self_attn.v_proj.weight"), vec![vh, vh])?;
        check_shape(&format!("{p}.self_attn.out_proj.weight"), vec![vh, vh])?;
        check_shape(&format!("{p}.layer_norm2.weight"), vec![vh])?;
        check_shape(&format!("{p}.mlp.fc1.weight"), vec![vi, vh])?;
        check_shape(&format!("{p}.mlp.fc2.weight"), vec![vh, vi])?;
    }

    check_shape("model.image_projection.c_fc.weight", vec![vh * 2, vh])?;
    check_shape("model.image_projection.c_proj.weight", vec![h, vh * 2])?;
    check_shape("model.image_projection.norm.weight", vec![np, h])?;
    check_shape("model.svg_transformer.transformer.model.norm.weight", vec![h])?;
    for l in 0..config.num_hidden_layers {
        let p = format!("model.svg_transformer.transformer.model.layers.{l}");
        check_shape(&format!("{p}.input_layernorm.weight"), vec![h])?;
        check_shape(&format!("{p}.self_attn.q_proj.weight"), vec![h, h])?;
        check_shape(&format!("{p}.self_attn.k_proj.weight"), vec![kv_dim, h])?;
        check_shape(&format!("{p}.self_attn.v_proj.weight"), vec![kv_dim, h])?;
        check_shape(&format!("{p}.self_attn.o_proj.weight"), vec![h, h])?;
        check_shape(&format!("{p}.post_attention_layernorm.weight"), vec![h])?;
        check_shape(&format!("{p}.mlp.c_fc.weight"), vec![li, h])?;
        check_shape(&format!("{p}.mlp.c_proj.weight"), vec![h, li])?;
    }

    Ok(())
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut is_direct = [false; 256];
    for b in 33u8..=126 {
        is_direct[b as usize] = true;
    }
    for b in 161u8..=172 {
        is_direct[b as usize] = true;
    }
    for b in 174u8..=255 {
        is_direct[b as usize] = true;
    }

    let mut byte_to_char = ['\0'; 256];
    let mut char_to_byte = HashMap::with_capacity(256);
    let mut next_extra = 256u32;
    for b in 0u8..=255 {
        let ch = if is_direct[b as usize] {
            char::from(b)
        } else {
            let c = char::from_u32(next_extra).expect("valid unicode scalar");
            next_extra += 1;
            c
        };
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b);
    }
    (byte_to_char, char_to_byte)
}

fn pretokenize_gpt2(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let rest = &text[i..];
        if let Some(c_len) = match_contraction(rest) {
            chunks.push(&text[i..i + c_len]);
            i += c_len;
            continue;
        }
        let mut chars = rest.char_indices();
        let (_, first) = chars.next().unwrap();
        let mut end = first.len_utf8();

        let lead_space = first == ' ';
        let next_opt = chars.next();

        if lead_space {
            if let Some((_, ch)) = next_opt {
                if ch.is_alphabetic() {
                    end = consume_while(rest, end, char::is_alphabetic);
                    chunks.push(&text[i..i + end]);
                    i += end;
                    continue;
                }
                if ch.is_numeric() {
                    end = consume_while(rest, end, char::is_numeric);
                    chunks.push(&text[i..i + end]);
                    i += end;
                    continue;
                }
                if !ch.is_whitespace() {
                    end = consume_while(rest, end, |c| !c.is_whitespace() && !c.is_alphanumeric());
                    chunks.push(&text[i..i + end]);
                    i += end;
                    continue;
                }
            }
        }

        if first.is_alphabetic() {
            end = consume_while(rest, end, char::is_alphabetic);
        } else if first.is_numeric() {
            end = consume_while(rest, end, char::is_numeric);
        } else if !first.is_whitespace() {
            end = consume_while(rest, end, |c| !c.is_whitespace() && !c.is_alphanumeric());
        } else {
            // Whitespace run: stop before the last whitespace char if followed by non-whitespace.
            let ws_end = consume_while(rest, end, char::is_whitespace);
            if ws_end < rest.len() {
                let ws_slice = &rest[..ws_end];
                if let Some((last_idx, _)) = ws_slice.char_indices().next_back() {
                    if last_idx > 0 {
                        end = last_idx;
                    } else {
                        end = ws_end;
                    }
                } else {
                    end = ws_end;
                }
            } else {
                end = ws_end;
            }
        }

        chunks.push(&text[i..i + end]);
        i += end;
    }
    chunks
}

fn match_contraction(s: &str) -> Option<usize> {
    for pat in ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"] {
        if s.starts_with(pat) {
            return Some(pat.len());
        }
    }
    None
}

fn consume_while(s: &str, start: usize, pred: fn(char) -> bool) -> usize {
    let mut end = start;
    for (idx, ch) in s[start..].char_indices() {
        if pred(ch) {
            end = start + idx + ch.len_utf8();
        } else {
            break;
        }
    }
    end
}

fn bpe_merge(word: &str, merge_ranks: &HashMap<(String, String), usize>) -> Vec<String> {
    let mut symbols: Vec<String> = word.chars().map(|c| c.to_string()).collect();
    if symbols.len() <= 1 || merge_ranks.is_empty() {
        return symbols;
    }
    loop {
        let mut best_rank = usize::MAX;
        let mut best_pair: Option<(String, String)> = None;
        for w in symbols.windows(2) {
            if let Some(&rank) = merge_ranks.get(&(w[0].clone(), w[1].clone())) {
                if rank < best_rank {
                    best_rank = rank;
                    best_pair = Some((w[0].clone(), w[1].clone()));
                }
            }
        }
        let Some((a, b)) = best_pair else {
            break;
        };
        let mut merged = Vec::with_capacity(symbols.len());
        let mut i = 0;
        while i < symbols.len() {
            if i + 1 < symbols.len() && symbols[i] == a && symbols[i + 1] == b {
                merged.push(format!("{a}{b}"));
                i += 2;
            } else {
                merged.push(symbols[i].clone());
                i += 1;
            }
        }
        symbols = merged;
        if symbols.len() <= 1 {
            break;
        }
    }
    symbols
}

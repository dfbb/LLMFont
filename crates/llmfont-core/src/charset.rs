use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{CoreError, CoreResult};

/// Version tag of the canonical GBK / GB 18030-2022 Target Charset manifest.
pub const TARGET_CHARSET_VERSION: &str = "gbk-gb18030-2022-v1";

pub const GBK2_HAN_COUNT: usize = 6_763;
pub const GBK3_HAN_COUNT: usize = 6_080;
pub const GBK4_HAN_COUNT: usize = 8_160;
pub const TOTAL_HAN_COUNT: usize = 21_003;

pub const ASCII_FALLBACK_COUNT: usize = 95;
pub const GBK1_FALLBACK_COUNT: usize = 715;
pub const GBK5_FALLBACK_COUNT: usize = 153;
pub const BASE_FALLBACK_COUNT: usize = 963;

/// One of the 14 legacy PUA slots in GBK `0xFE51..=0xFEA0` remapped to standard
/// GB 18030-2022 Unicode scalar values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct LegacyPuaMapping {
    pub gbk_code: u16,
    pub legacy_pua: char,
    pub gb18030_2022: char,
}

/// Exact GBK `0xFE51..=0xFEA0` legacy PUA to GB 18030-2022 standard mapping.
pub const LEGACY_PUA_MAPPINGS: [LegacyPuaMapping; 14] = [
    LegacyPuaMapping { gbk_code: 0xFE51, legacy_pua: '\u{E816}', gb18030_2022: '\u{20087}' },
    LegacyPuaMapping { gbk_code: 0xFE52, legacy_pua: '\u{E817}', gb18030_2022: '\u{20089}' },
    LegacyPuaMapping { gbk_code: 0xFE53, legacy_pua: '\u{E818}', gb18030_2022: '\u{200CC}' },
    LegacyPuaMapping { gbk_code: 0xFE59, legacy_pua: '\u{E81E}', gb18030_2022: '\u{9FB4}' },
    LegacyPuaMapping { gbk_code: 0xFE61, legacy_pua: '\u{E826}', gb18030_2022: '\u{9FB5}' },
    LegacyPuaMapping { gbk_code: 0xFE66, legacy_pua: '\u{E82B}', gb18030_2022: '\u{9FB6}' },
    LegacyPuaMapping { gbk_code: 0xFE67, legacy_pua: '\u{E82C}', gb18030_2022: '\u{9FB7}' },
    LegacyPuaMapping { gbk_code: 0xFE6C, legacy_pua: '\u{E831}', gb18030_2022: '\u{215D7}' },
    LegacyPuaMapping { gbk_code: 0xFE6D, legacy_pua: '\u{E832}', gb18030_2022: '\u{9FB8}' },
    LegacyPuaMapping { gbk_code: 0xFE76, legacy_pua: '\u{E83B}', gb18030_2022: '\u{2298F}' },
    LegacyPuaMapping { gbk_code: 0xFE7E, legacy_pua: '\u{E843}', gb18030_2022: '\u{9FB9}' },
    LegacyPuaMapping { gbk_code: 0xFE90, legacy_pua: '\u{E854}', gb18030_2022: '\u{9FBA}' },
    LegacyPuaMapping { gbk_code: 0xFE91, legacy_pua: '\u{E855}', gb18030_2022: '\u{241FE}' },
    LegacyPuaMapping { gbk_code: 0xFEA0, legacy_pua: '\u{E864}', gb18030_2022: '\u{9FBB}' },
];

/// Logical source block inside the GBK / CP936 Target Charset.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CharsetBlock {
    Ascii,
    Gbk1,
    Gbk2,
    Gbk3,
    Gbk4,
    Gbk5,
    Cp936Euro,
}

/// Domain role of a Target Charset entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CharsetRole {
    HanCharacter,
    FallbackSymbol,
}

/// Single codepoint entry in the versioned Target Charset manifest.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct CharsetEntry {
    pub codepoint: char,
    pub gbk_code: u16,
    pub block: CharsetBlock,
    pub role: CharsetRole,
    pub is_space: bool,
    pub is_plane2: bool,
    pub legacy_pua_alias: Option<char>,
}

/// Serializable, SHA-256-verified Target Charset manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TargetCharsetManifest {
    pub version: String,
    pub include_cp936_euro: bool,
    pub han_count: usize,
    pub fallback_count: usize,
    pub sha256: String,
    pub legacy_pua_aliases: Vec<LegacyPuaMapping>,
    pub entries: Vec<CharsetEntry>,
}

impl TargetCharsetManifest {
    /// Compute canonical SHA-256 hex digest over manifest fields excluding `sha256`.
    pub fn compute_sha256(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(self.version.as_bytes());
        hasher.update([u8::from(self.include_cp936_euro)]);
        hasher.update((self.han_count as u64).to_be_bytes());
        hasher.update((self.fallback_count as u64).to_be_bytes());
        hasher.update((self.legacy_pua_aliases.len() as u64).to_be_bytes());
        for m in &self.legacy_pua_aliases {
            hasher.update(m.gbk_code.to_be_bytes());
            hasher.update((m.legacy_pua as u32).to_be_bytes());
            hasher.update((m.gb18030_2022 as u32).to_be_bytes());
        }
        hasher.update((self.entries.len() as u64).to_be_bytes());
        for e in &self.entries {
            hasher.update((e.codepoint as u32).to_be_bytes());
            hasher.update(e.gbk_code.to_be_bytes());
            hasher.update([block_tag(e.block), role_tag(e.role)]);
            hasher.update([u8::from(e.is_space), u8::from(e.is_plane2)]);
            match e.legacy_pua_alias {
                Some(ch) => {
                    hasher.update([1u8]);
                    hasher.update((ch as u32).to_be_bytes());
                }
                None => hasher.update([0u8]),
            }
        }
        hex::encode(hasher.finalize())
    }

    /// Verify that `self.sha256` matches the computed canonical digest.
    pub fn verify_sha256(&self) -> CoreResult<()> {
        let expected = self.compute_sha256();
        if self.sha256 != expected {
            return Err(CoreError::CharsetManifest(format!(
                "SHA-256 mismatch: expected {expected}, got {}",
                self.sha256
            )));
        }
        Ok(())
    }

    /// Serialize manifest to canonical JSON.
    pub fn to_json(&self) -> CoreResult<String> {
        Ok(serde_json::to_string(self)?)
    }
}

/// Verified, indexed GBK / GB 18030-2022 Target Charset for O(1) lookups.
#[derive(Debug, Clone)]
pub struct TargetCharset {
    manifest: TargetCharsetManifest,
    han_chars: Vec<char>,
    fallback_chars: Vec<char>,
    han_set: HashSet<char>,
    fallback_set: HashSet<char>,
    space_set: HashSet<char>,
    pua_alias_map: HashMap<char, char>,
    block_counts: HashMap<CharsetBlock, usize>,
}

impl TargetCharset {
    /// Return the default 21,003 Han + 963 Fallback Symbol Target Charset (without CP936 Euro `0x80`).
    pub fn standard() -> CoreResult<Self> {
        Self::with_cp936_euro(false)
    }

    /// Cached reference to the default standard Target Charset (963 Fallback Symbols).
    pub fn standard_cached() -> &'static Self {
        static CACHE: OnceLock<TargetCharset> = OnceLock::new();
        CACHE.get_or_init(|| Self::standard().expect("built-in TargetCharset must be valid"))
    }

    /// Build the Target Charset with optional CP936 Euro (`0x80 -> U+20AC`),
    /// yielding 963 (`false`) or 964 (`true`) Fallback Symbols.
    pub fn with_cp936_euro(include_cp936_euro: bool) -> CoreResult<Self> {
        let manifest = build_manifest(include_cp936_euro)?;
        Self::from_manifest(manifest)
    }

    /// Parse JSON and validate SHA-256 plus exact GBK / GB 18030-2022 invariants.
    pub fn from_manifest_json(json: &str) -> CoreResult<Self> {
        let manifest: TargetCharsetManifest = serde_json::from_str(json)?;
        Self::from_manifest(manifest)
    }

    /// Validate a manifest's SHA-256, exact counts, exclusions, and canonical entries.
    pub fn from_manifest(manifest: TargetCharsetManifest) -> CoreResult<Self> {
        if manifest.version != TARGET_CHARSET_VERSION {
            return Err(CoreError::CharsetManifest(format!(
                "unsupported version: expected {TARGET_CHARSET_VERSION}, got {}",
                manifest.version
            )));
        }
        manifest.verify_sha256()?;

        if manifest.legacy_pua_aliases != LEGACY_PUA_MAPPINGS {
            return Err(CoreError::CharsetManifest(
                "legacy PUA alias table does not match GB 18030-2022 specification".into(),
            ));
        }

        let expected_fallback = BASE_FALLBACK_COUNT + usize::from(manifest.include_cp936_euro);
        if manifest.han_count != TOTAL_HAN_COUNT {
            return Err(CoreError::CharsetManifest(format!(
                "expected {TOTAL_HAN_COUNT} Han characters, got {}",
                manifest.han_count
            )));
        }
        if manifest.fallback_count != expected_fallback {
            return Err(CoreError::CharsetManifest(format!(
                "expected {expected_fallback} Fallback Symbols, got {}",
                manifest.fallback_count
            )));
        }

        let mut han_chars = Vec::with_capacity(TOTAL_HAN_COUNT);
        let mut fallback_chars = Vec::with_capacity(expected_fallback);
        let mut han_set = HashSet::with_capacity(TOTAL_HAN_COUNT);
        let mut fallback_set = HashSet::with_capacity(expected_fallback);
        let mut space_set = HashSet::new();
        let mut seen_gbk_codes = HashSet::with_capacity(manifest.entries.len());
        let mut block_counts: HashMap<CharsetBlock, usize> = HashMap::new();

        for entry in &manifest.entries {
            if is_pua(entry.codepoint) {
                return Err(CoreError::CharsetManifest(format!(
                    "PUA codepoint U+{:04X} is forbidden in Target Charset",
                    entry.codepoint as u32
                )));
            }
            if is_control(entry.codepoint) {
                return Err(CoreError::CharsetManifest(format!(
                    "control codepoint U+{:04X} is forbidden in Target Charset",
                    entry.codepoint as u32
                )));
            }
            if !seen_gbk_codes.insert(entry.gbk_code) {
                return Err(CoreError::CharsetManifest(format!(
                    "duplicate GBK code 0x{:04X}",
                    entry.gbk_code
                )));
            }
            *block_counts.entry(entry.block).or_insert(0) += 1;
            if entry.is_space {
                space_set.insert(entry.codepoint);
            }
            match entry.role {
                CharsetRole::HanCharacter => {
                    if !han_set.insert(entry.codepoint) {
                        return Err(CoreError::CharsetManifest(format!(
                            "duplicate Han codepoint U+{:04X}",
                            entry.codepoint as u32
                        )));
                    }
                    han_chars.push(entry.codepoint);
                }
                CharsetRole::FallbackSymbol => {
                    if !fallback_set.insert(entry.codepoint) {
                        return Err(CoreError::CharsetManifest(format!(
                            "duplicate Fallback codepoint U+{:04X}",
                            entry.codepoint as u32
                        )));
                    }
                    fallback_chars.push(entry.codepoint);
                }
            }
        }

        if han_chars.len() != TOTAL_HAN_COUNT || fallback_chars.len() != expected_fallback {
            return Err(CoreError::CharsetManifest(format!(
                "entry count mismatch: han={}, fallback={}",
                han_chars.len(),
                fallback_chars.len()
            )));
        }
        if han_chars.iter().any(|ch| fallback_set.contains(ch)) {
            return Err(CoreError::CharsetManifest(
                "Han Characters and Fallback Symbols must be disjoint".into(),
            ));
        }

        // Verify exact block counts and guard against arbitrary CJK extension padding.
        let expected_blocks = [
            (CharsetBlock::Ascii, ASCII_FALLBACK_COUNT),
            (CharsetBlock::Gbk1, GBK1_FALLBACK_COUNT),
            (CharsetBlock::Gbk2, GBK2_HAN_COUNT),
            (CharsetBlock::Gbk3, GBK3_HAN_COUNT),
            (CharsetBlock::Gbk4, GBK4_HAN_COUNT),
            (CharsetBlock::Gbk5, GBK5_FALLBACK_COUNT),
            (CharsetBlock::Cp936Euro, usize::from(manifest.include_cp936_euro)),
        ];
        for (block, count) in expected_blocks {
            let actual = block_counts.get(&block).copied().unwrap_or(0);
            if actual != count {
                return Err(CoreError::CharsetManifest(format!(
                    "block {block:?} count mismatch: expected {count}, got {actual}"
                )));
            }
        }

        let canonical = build_manifest(manifest.include_cp936_euro)?;
        if manifest.entries != canonical.entries {
            return Err(CoreError::CharsetManifest(
                "manifest entries diverge from canonical GBK / GB 18030-2022 set".into(),
            ));
        }

        let pua_alias_map = manifest
            .legacy_pua_aliases
            .iter()
            .map(|m| (m.legacy_pua, m.gb18030_2022))
            .collect();

        Ok(Self {
            manifest,
            han_chars,
            fallback_chars,
            han_set,
            fallback_set,
            space_set,
            pua_alias_map,
            block_counts,
        })
    }

    pub fn manifest(&self) -> &TargetCharsetManifest {
        &self.manifest
    }

    pub fn sha256(&self) -> &str {
        &self.manifest.sha256
    }

    pub fn contains(&self, ch: char) -> bool {
        self.han_set.contains(&ch) || self.fallback_set.contains(&ch)
    }

    pub fn is_han(&self, ch: char) -> bool {
        self.han_set.contains(&ch)
    }

    pub fn is_fallback(&self, ch: char) -> bool {
        self.fallback_set.contains(&ch)
    }

    pub fn is_space(&self, ch: char) -> bool {
        self.space_set.contains(&ch)
    }

    pub fn han_chars(&self) -> &[char] {
        &self.han_chars
    }

    pub fn fallback_chars(&self) -> &[char] {
        &self.fallback_chars
    }

    pub fn plane2_han_chars(&self) -> Vec<char> {
        self.han_chars
            .iter()
            .copied()
            .filter(|&ch| (ch as u32) >= 0x20000)
            .collect()
    }

    pub fn legacy_pua_aliases(&self) -> &[LegacyPuaMapping] {
        &self.manifest.legacy_pua_aliases
    }

    pub fn resolve_legacy_pua(&self, pua: char) -> Option<char> {
        self.pua_alias_map.get(&pua).copied()
    }

    pub fn block_count(&self, block: CharsetBlock) -> usize {
        self.block_counts.get(&block).copied().unwrap_or(0)
    }
}

fn build_manifest(include_cp936_euro: bool) -> CoreResult<TargetCharsetManifest> {
    let mut entries = Vec::with_capacity(
        TOTAL_HAN_COUNT + BASE_FALLBACK_COUNT + usize::from(include_cp936_euro),
    );

    // Printable ASCII 0x20..=0x7E (95 Fallback Symbols).
    for b in 0x20u8..=0x7Eu8 {
        let ch = b as char;
        entries.push(CharsetEntry {
            codepoint: ch,
            gbk_code: u16::from(b),
            block: CharsetBlock::Ascii,
            role: CharsetRole::FallbackSymbol,
            is_space: ch == ' ',
            is_plane2: false,
            legacy_pua_alias: None,
        });
    }

    // Optional CP936 single-byte Euro 0x80 -> U+20AC.
    if include_cp936_euro {
        entries.push(CharsetEntry {
            codepoint: '\u{20AC}',
            gbk_code: 0x0080,
            block: CharsetBlock::Cp936Euro,
            role: CharsetRole::FallbackSymbol,
            is_space: false,
            is_plane2: false,
            legacy_pua_alias: None,
        });
    }

    // GBK/1: 0xA1A1..=0xA9FE, assigned non-PUA in GBK 1.0 (715 Fallback Symbols).
    for b1 in 0xA1u8..=0xA9u8 {
        for b2 in 0xA1u8..=0xFEu8 {
            let gbk_code = (u16::from(b1) << 8) | u16::from(b2);
            if is_gb18030_only_symbol_slot(gbk_code) {
                continue;
            }
            let ch = decode_gb18030_pair(b1, b2)?;
            if is_pua(ch) || is_control(ch) {
                continue;
            }
            entries.push(CharsetEntry {
                codepoint: ch,
                gbk_code,
                block: CharsetBlock::Gbk1,
                role: CharsetRole::FallbackSymbol,
                is_space: ch == '\u{3000}',
                is_plane2: (ch as u32) >= 0x20000,
                legacy_pua_alias: None,
            });
        }
    }

    // GBK/5: 0xA840..=0xA9A0 (b2 != 0x7F), assigned non-PUA in GBK 1.0 (153 Fallback Symbols; includes U+3007).
    for b1 in 0xA8u8..=0xA9u8 {
        for b2 in 0x40u8..=0xA0u8 {
            if b2 == 0x7F {
                continue;
            }
            let gbk_code = (u16::from(b1) << 8) | u16::from(b2);
            if is_gb18030_only_symbol_slot(gbk_code) {
                continue;
            }
            let ch = decode_gb18030_pair(b1, b2)?;
            if is_pua(ch) || is_control(ch) {
                continue;
            }
            entries.push(CharsetEntry {
                codepoint: ch,
                gbk_code,
                block: CharsetBlock::Gbk5,
                role: CharsetRole::FallbackSymbol,
                is_space: false,
                is_plane2: (ch as u32) >= 0x20000,
                legacy_pua_alias: None,
            });
        }
    }

    // GBK/2: 0xB0A1..=0xF7FE excluding 0xD7FA..=0xD7FE (6,763 Han Characters).
    for b1 in 0xB0u8..=0xF7u8 {
        for b2 in 0xA1u8..=0xFEu8 {
            if b1 == 0xD7 && (0xFA..=0xFE).contains(&b2) {
                continue;
            }
            let gbk_code = (u16::from(b1) << 8) | u16::from(b2);
            let ch = decode_gb18030_pair(b1, b2)?;
            entries.push(CharsetEntry {
                codepoint: ch,
                gbk_code,
                block: CharsetBlock::Gbk2,
                role: CharsetRole::HanCharacter,
                is_space: false,
                is_plane2: (ch as u32) >= 0x20000,
                legacy_pua_alias: None,
            });
        }
    }

    // GBK/3: 0x8140..=0xA0FE (b2 != 0x7F) (6,080 Han Characters).
    for b1 in 0x81u8..=0xA0u8 {
        for b2 in 0x40u8..=0xFEu8 {
            if b2 == 0x7F {
                continue;
            }
            let gbk_code = (u16::from(b1) << 8) | u16::from(b2);
            let ch = decode_gb18030_pair(b1, b2)?;
            entries.push(CharsetEntry {
                codepoint: ch,
                gbk_code,
                block: CharsetBlock::Gbk3,
                role: CharsetRole::HanCharacter,
                is_space: false,
                is_plane2: (ch as u32) >= 0x20000,
                legacy_pua_alias: None,
            });
        }
    }

    // GBK/4: 0xAA40..=0xFEA0 (b2 != 0x7F) (8,160 Han Characters, including 14 GB 18030-2022 overrides).
    for b1 in 0xAAu8..=0xFEu8 {
        for b2 in 0x40u8..=0xA0u8 {
            if b2 == 0x7F {
                continue;
            }
            let gbk_code = (u16::from(b1) << 8) | u16::from(b2);
            let (ch, alias) = match legacy_override_for_gbk(gbk_code) {
                Some(m) => (m.gb18030_2022, Some(m.legacy_pua)),
                None => (decode_gb18030_pair(b1, b2)?, None),
            };
            entries.push(CharsetEntry {
                codepoint: ch,
                gbk_code,
                block: CharsetBlock::Gbk4,
                role: CharsetRole::HanCharacter,
                is_space: false,
                is_plane2: (ch as u32) >= 0x20000,
                legacy_pua_alias: alias,
            });
        }
    }

    entries.sort_by_key(|e| (e.codepoint as u32, e.gbk_code));

    let mut manifest = TargetCharsetManifest {
        version: TARGET_CHARSET_VERSION.to_string(),
        include_cp936_euro,
        han_count: TOTAL_HAN_COUNT,
        fallback_count: BASE_FALLBACK_COUNT + usize::from(include_cp936_euro),
        sha256: String::new(),
        legacy_pua_aliases: LEGACY_PUA_MAPPINGS.to_vec(),
        entries,
    };
    manifest.sha256 = manifest.compute_sha256();
    Ok(manifest)
}

fn decode_gb18030_pair(b1: u8, b2: u8) -> CoreResult<char> {
    let bytes = [b1, b2];
    let (decoded, _, had_errors) = encoding_rs::GB18030.decode(&bytes);
    if had_errors {
        return Err(CoreError::CharsetManifest(format!(
            "failed to decode GB18030 pair 0x{b1:02X}{b2:02X}"
        )));
    }
    let mut chars = decoded.chars();
    match (chars.next(), chars.next()) {
        (Some(ch), None) => Ok(ch),
        _ => Err(CoreError::CharsetManifest(format!(
            "GB18030 pair 0x{b1:02X}{b2:02X} did not decode to a single scalar value"
        ))),
    }
}

/// Slots in GBK/1 and GBK/5 that are unassigned/PUA in GBK 1.0 (CP936) and only assigned
/// non-PUA Unicode scalar values in GB 18030-2000/2005/2022.
fn is_gb18030_only_symbol_slot(gbk_code: u16) -> bool {
    matches!(
        gbk_code,
        0xA2E3
            | 0xA6D9..=0xA6DF
            | 0xA6EC
            | 0xA6ED
            | 0xA6F3
            | 0xA8BC
            | 0xA8BF
            | 0xA989..=0xA995
    )
}

fn legacy_override_for_gbk(gbk_code: u16) -> Option<LegacyPuaMapping> {
    LEGACY_PUA_MAPPINGS
        .iter()
        .copied()
        .find(|m| m.gbk_code == gbk_code)
}

fn is_pua(ch: char) -> bool {
    ('\u{E000}'..='\u{F8FF}').contains(&ch)
}

fn is_control(ch: char) -> bool {
    matches!(ch as u32, 0x00..=0x1F | 0x7F..=0x9F)
}

fn block_tag(block: CharsetBlock) -> u8 {
    match block {
        CharsetBlock::Ascii => 0,
        CharsetBlock::Gbk1 => 1,
        CharsetBlock::Gbk2 => 2,
        CharsetBlock::Gbk3 => 3,
        CharsetBlock::Gbk4 => 4,
        CharsetBlock::Gbk5 => 5,
        CharsetBlock::Cp936Euro => 6,
    }
}

fn role_tag(role: CharsetRole) -> u8 {
    match role {
        CharsetRole::HanCharacter => 0,
        CharsetRole::FallbackSymbol => 1,
    }
}

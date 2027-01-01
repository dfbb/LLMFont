use std::collections::HashSet;

use llmfont_core::{CharsetBlock, CharsetRole, TargetCharset, TARGET_CHARSET_VERSION};

#[test]
fn han_characters_match_exact_gbk_counts_and_gb18030_2022_mappings() {
    let cs = TargetCharset::standard().expect("standard target charset");
    assert_eq!(cs.manifest().version, TARGET_CHARSET_VERSION);
    assert_eq!(cs.block_count(CharsetBlock::Gbk2), 6_763);
    assert_eq!(cs.block_count(CharsetBlock::Gbk3), 6_080);
    assert_eq!(cs.block_count(CharsetBlock::Gbk4), 8_160);
    assert_eq!(cs.han_chars().len(), 21_003);

    let han_set: HashSet<char> = cs.han_chars().iter().copied().collect();
    assert_eq!(han_set.len(), 21_003, "no duplicate Han codepoints");

    let expected_overrides = [
        (0xFE51u16, '\u{E816}', '\u{20087}'),
        (0xFE52, '\u{E817}', '\u{20089}'),
        (0xFE53, '\u{E818}', '\u{200CC}'),
        (0xFE59, '\u{E81E}', '\u{9FB4}'),
        (0xFE61, '\u{E826}', '\u{9FB5}'),
        (0xFE66, '\u{E82B}', '\u{9FB6}'),
        (0xFE67, '\u{E82C}', '\u{9FB7}'),
        (0xFE6C, '\u{E831}', '\u{215D7}'),
        (0xFE6D, '\u{E832}', '\u{9FB8}'),
        (0xFE76, '\u{E83B}', '\u{2298F}'),
        (0xFE7E, '\u{E843}', '\u{9FB9}'),
        (0xFE90, '\u{E854}', '\u{9FBA}'),
        (0xFE91, '\u{E855}', '\u{241FE}'),
        (0xFEA0, '\u{E864}', '\u{9FBB}'),
    ];
    assert_eq!(cs.legacy_pua_aliases().len(), 14);
    for (gbk_code, pua, std_cp) in expected_overrides {
        assert_eq!(cs.resolve_legacy_pua(pua), Some(std_cp));
        assert!(cs.is_han(std_cp), "expected {std_cp:?} in Han set");
        assert!(!cs.contains(pua), "legacy PUA {pua:?} must not be primary entry");
        let entry = cs
            .manifest()
            .entries
            .iter()
            .find(|e| e.gbk_code == gbk_code)
            .expect("override entry present");
        assert_eq!(entry.codepoint, std_cp);
        assert_eq!(entry.legacy_pua_alias, Some(pua));
        assert_eq!(entry.role, CharsetRole::HanCharacter);
        assert_eq!(entry.is_plane2, (std_cp as u32) >= 0x20000);
    }

    let mut plane2 = cs.plane2_han_chars();
    plane2.sort_unstable();
    assert_eq!(
        plane2,
        vec![
            '\u{20087}',
            '\u{20089}',
            '\u{200CC}',
            '\u{215D7}',
            '\u{2298F}',
            '\u{241FE}',
        ]
    );

    // Compatibility Han ideographs are pinned as Han characters in GBK/4.
    assert!(cs.is_han('\u{F92C}'));
    assert!(cs.is_han('\u{FA29}'));

    // Arbitrary CJK extension codepoints outside GBK must not be padded in.
    assert!(!cs.contains('\u{20000}'));
    assert!(!cs.contains('\u{20088}'));
    assert!(!cs.contains('\u{2B740}'));

    // Strictly exclude unassigned PUA.
    for cp in 0xE000u32..=0xF8FFu32 {
        let ch = char::from_u32(cp).unwrap();
        assert!(!cs.contains(ch), "PUA U+{cp:04X} must be excluded");
    }
}

#[test]
fn fallback_symbols_exact_963_and_964_with_optional_cp936_euro() {
    let cs_std = TargetCharset::standard().expect("standard target charset");
    assert_eq!(cs_std.block_count(CharsetBlock::Ascii), 95);
    assert_eq!(cs_std.block_count(CharsetBlock::Gbk1), 715);
    assert_eq!(cs_std.block_count(CharsetBlock::Gbk5), 153);
    assert_eq!(cs_std.block_count(CharsetBlock::Cp936Euro), 0);
    assert_eq!(cs_std.fallback_chars().len(), 963);
    assert!(!cs_std.contains('\u{20AC}'));

    // Pinned special assignments.
    assert!(cs_std.is_fallback('\u{3007}'));
    assert!(cs_std.is_fallback(' '));
    assert!(cs_std.is_space(' '));
    assert!(cs_std.is_fallback('\u{3000}'));
    assert!(cs_std.is_space('\u{3000}'));
    assert!(!cs_std.is_space('A'));
    assert!(!cs_std.is_han('\u{3007}'));
    assert!(cs_std.is_fallback('~'));

    // Control characters strictly excluded.
    for cp in (0x00u32..=0x1Fu32).chain(0x7Fu32..=0x9Fu32) {
        let ch = char::from_u32(cp).unwrap();
        assert!(!cs_std.contains(ch), "control U+{cp:04X} must be excluded");
    }

    // Disjointness between Han Characters and Fallback Symbols.
    for &ch in cs_std.fallback_chars() {
        assert!(!cs_std.is_han(ch), "overlap on {ch:?}");
    }

    let cs_euro = TargetCharset::with_cp936_euro(true).expect("euro target charset");
    assert_eq!(cs_euro.han_chars().len(), 21_003);
    assert_eq!(cs_euro.fallback_chars().len(), 964);
    assert_eq!(cs_euro.block_count(CharsetBlock::Cp936Euro), 1);
    assert!(cs_euro.is_fallback('\u{20AC}'));
    assert!(!cs_euro.is_space('\u{20AC}'));
    assert_ne!(cs_std.sha256(), cs_euro.sha256());
}

#[test]
fn manifest_sha256_round_trips_and_rejects_tampering() {
    let cs = TargetCharset::standard().expect("standard target charset");
    let json = cs.manifest().to_json().expect("serialize manifest");
    let parsed = TargetCharset::from_manifest_json(&json).expect("verify manifest");
    assert_eq!(parsed.sha256(), cs.sha256());
    assert_eq!(parsed.han_chars().len(), 21_003);
    assert_eq!(parsed.fallback_chars().len(), 963);

    // Tamper SHA-256 digest.
    let mut bad_hash = cs.manifest().clone();
    bad_hash.sha256 = "0".repeat(64);
    let err = TargetCharset::from_manifest(bad_hash).unwrap_err();
    assert!(err.to_string().to_lowercase().contains("sha"));

    // Tamper entry with PUA codepoint and recompute SHA-256 to ensure structural check runs too.
    let mut bad_pua = cs.manifest().clone();
    bad_pua.entries[0].codepoint = '\u{E000}';
    bad_pua.sha256 = bad_pua.compute_sha256();
    assert!(TargetCharset::from_manifest(bad_pua).is_err());

    // Tamper by padding an extra arbitrary CJK extension Han character.
    let mut padded = cs.manifest().clone();
    let mut extra = padded.entries[0];
    extra.codepoint = '\u{20000}';
    extra.role = CharsetRole::HanCharacter;
    extra.block = CharsetBlock::Gbk4;
    padded.entries.push(extra);
    padded.han_count += 1;
    padded.sha256 = padded.compute_sha256();
    assert!(TargetCharset::from_manifest(padded).is_err());
}

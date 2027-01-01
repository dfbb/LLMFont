use std::fs;
use std::path::Path;
use std::time::Instant;

use llmfont_core::{TargetCharset, TOTAL_HAN_COUNT};
use llmfont_kage::{
    extract_skeleton, render_skeleton, ExpansionLimits, GlyphStandard, GlyphWikiIndex, KageStyle,
    VariantRegion,
};

#[test]
fn real_glyphwiki_dump_compiles_compact_gbk_closure_with_pinned_versions() {
    let newest = Path::new("/Users/dfbb/Sites/apps/LLMFont/3rd/glyphwiki/dump_newest_only.txt");
    let all_versions =
        Path::new("/Users/dfbb/Sites/apps/LLMFont/3rd/glyphwiki/dump_all_versions.txt");
    if !newest.exists() || !all_versions.exists() {
        eprintln!("skipping real_glyphwiki test: local dumps not present");
        return;
    }

    let charset = TargetCharset::standard_cached();
    let t_compile = Instant::now();
    let idx = GlyphWikiIndex::compile_from_dumps(newest, Some(all_versions), charset)
        .expect("compile real GlyphWiki GBK closure");
    let compile_ms = t_compile.elapsed().as_millis();

    let diag = idx.diagnostics();
    assert_eq!(diag.han_covered, TOTAL_HAN_COUNT, "all 21,003 GBK Han chars must be covered");
    assert!(diag.han_missing.is_empty(), "missing Han: {:?}", diag.han_missing);
    assert!(diag.all_versions_source_present);
    assert!(
        !diag.pinned_versions_found.is_empty(),
        "expected pinned @<N> versions to be fetched from dump_all_versions"
    );
    assert!(
        diag.indexed_entries < 200_000,
        "compact closure should be far smaller than full dump, got {}",
        diag.indexed_entries
    );

    // Save & reload compact index and check size + millisecond lookup speed.
    let tmp_idx = std::env::temp_dir().join(format!(
        "llmfont-real-gbk-{}.idx",
        std::process::id()
    ));
    idx.save_to_path(&tmp_idx).expect("save compact index");
    let size_mb = fs::metadata(&tmp_idx).expect("metadata").len() as f64 / (1024.0 * 1024.0);
    let t_load = Instant::now();
    let loaded = GlyphWikiIndex::load_from_path(&tmp_idx).expect("load compact index");
    let load_ms = t_load.elapsed().as_millis();
    let _ = fs::remove_file(&tmp_idx);

    assert_eq!(loaded.len(), idx.len());
    assert!(size_mb < 64.0, "compact index unexpectedly large: {size_mb:.2} MB");

    // Verify u6c38 (永) variant priority and alias-chain handling.
    let yong_gb = loaded
        .resolve_codepoint('永', GlyphStandard::Gb)
        .expect("永 gb");
    assert_eq!(yong_gb.final_name, "u6c38-g");
    assert_eq!(yong_gb.region, VariantRegion::Gb);
    assert!(!yong_gb.used_japan_fallback);

    let yong_trad = loaded
        .resolve_codepoint('永', GlyphStandard::Traditional)
        .expect("永 trad");
    assert_eq!(yong_trad.final_name, "u6c38-t");
    assert_eq!(yong_trad.region, VariantRegion::Taiwan);
    assert!(!yong_trad.used_japan_fallback);

    let yong_k = loaded
        .resolve_name("u6c38-k", GlyphStandard::Traditional)
        .expect("u6c38-k alias chain");
    assert_eq!(yong_k.alias_chain, vec!["u6c38-k", "u6c38-j"]);
    assert_eq!(yong_k.final_name, "u6c38-j");
    assert!(yong_k.used_japan_fallback);

    let yong_sk = extract_skeleton(&loaded, '永', GlyphStandard::Gb, ExpansionLimits::default())
        .expect("永 skeleton");
    assert!(!yong_sk.has_reliable_decomposition, "pure-stroke u6c38-g has no 99: decomposition");
    assert_eq!(yong_sk.stroke_count, 7);

    // Verify u566c (噬) selectively fetched pinned u7b6e-j@2 from dump_all_versions.
    assert!(
        loaded.get_raw("u7b6e-j@2").is_some(),
        "u7b6e-j@2 must be fetched from dump_all_versions.txt"
    );
    let shi_sk = extract_skeleton(&loaded, '噬', GlyphStandard::Gb, ExpansionLimits::default())
        .expect("噬 skeleton");
    assert!(shi_sk.structural_basis_available);
    assert!(shi_sk.missing_pinned_versions.is_empty());

    // Render sample real glyphs into canonical 1000 UPM RawOutlines.
    let yong_mincho = render_skeleton(&yong_sk, Some('永'), KageStyle::Mincho).expect("render 永");
    assert!(yong_mincho.is_finite() && yong_mincho.has_contours());
    let shi_gothic = render_skeleton(&shi_sk, Some('噬'), KageStyle::Gothic).expect("render 噬");
    assert!(shi_gothic.is_finite() && shi_gothic.has_contours());

    // Sweep all 21,003 Han chars under both standards for skeleton extraction health + latency.
    let t_query = Instant::now();
    let mut gb_whole_j = 0usize;
    let mut gb_sub_j = 0usize;
    let mut gb_missing_basis = 0usize;
    let mut gb_errors = 0usize;
    let mut trad_whole_j = 0usize;
    let mut trad_sub_j = 0usize;
    let mut trad_errors = 0usize;

    for &ch in charset.han_chars() {
        match extract_skeleton(&loaded, ch, GlyphStandard::Gb, ExpansionLimits::default()) {
            Ok(sk) => {
                if sk.variant.used_japan_fallback {
                    gb_whole_j += 1;
                }
                if !sk.subcomponent_japan_fallbacks.is_empty() {
                    gb_sub_j += 1;
                }
                if !sk.structural_basis_available {
                    gb_missing_basis += 1;
                }
            }
            Err(e) => {
                eprintln!("gb_error at U+{:04X} ({ch}): {e}", ch as u32);
                gb_errors += 1;
            }
        }
        match extract_skeleton(&loaded, ch, GlyphStandard::Traditional, ExpansionLimits::default()) {
            Ok(sk) => {
                if sk.variant.used_japan_fallback {
                    trad_whole_j += 1;
                }
                if !sk.subcomponent_japan_fallbacks.is_empty() {
                    trad_sub_j += 1;
                }
            }
            Err(e) => {
                eprintln!("trad_error at U+{:04X} ({ch}): {e}", ch as u32);
                trad_errors += 1;
            }
        }
    }
    let avg_us = t_query.elapsed().as_micros() as f64 / (TOTAL_HAN_COUNT as f64 * 2.0);

    eprintln!(
        "real_glyphwiki: compile={compile_ms}ms load={load_ms}ms size={size_mb:.2}MB \
         entries={} pinned_found={} pinned_missing={} missing_comp={} cycles={} invalid={} \
         gb_whole_j={gb_whole_j} gb_sub_j={gb_sub_j} gb_missing_basis={gb_missing_basis} gb_errors={gb_errors} \
         trad_whole_j={trad_whole_j} trad_sub_j={trad_sub_j} trad_errors={trad_errors} avg_skeleton_us={avg_us:.1}",
        diag.indexed_entries,
        diag.pinned_versions_found.len(),
        diag.missing_pinned_versions.len(),
        diag.missing_components.len(),
        diag.cycles.len(),
        diag.invalid_kage_entries.len(),
    );

    assert_eq!(gb_errors, 0, "all 21,003 GBK Han chars must extract without errors under gb");
    assert_eq!(trad_errors, 0, "all 21,003 GBK Han chars must extract without errors under traditional");
    assert!(avg_us < 1000.0, "skeleton query should be sub-millisecond, got {avg_us:.1} us");
}

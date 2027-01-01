use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use llmfont_core::TargetCharset;
use llmfont_kage::{GlyphStandard, GlyphWikiIndex, VariantRegion};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(prefix: &str) -> Self {
        let id = COUNTER.fetch_add(1, Ordering::SeqCst);
        let dir = std::env::temp_dir().join(format!(
            "llmfont-kage-{prefix}-{}-{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn write(&self, rel: &str, content: &str) -> PathBuf {
        let path = self.0.join(rel);
        fs::write(&path, content).expect("write temp file");
        path
    }

    fn path(&self, rel: &str) -> PathBuf {
        self.0.join(rel)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn format_psql_dump(rows: &[(&str, &str, &str)]) -> String {
    let mut out = String::from(" name | related | data \n------+---------+------\n");
    for (name, related, data) in rows {
        out.push_str(&format!(" {name} | {related} | {data}\n"));
    }
    out.push_str(&format!("({} 行)\n", rows.len()));
    out
}

#[test]
fn regional_variant_priority_follows_alias_chains_and_persists_compact_index() {
    let tmp = TempDir::new("variants");
    let newest = tmp.write(
        "dump_newest_only.txt",
        &format_psql_dump(&[
            // U+6C38 永: bare -> -j, -k -> -j, -g direct, -t direct
            ("u6c38", "u6c38", "99:0:0:0:0:200:200:u6c38-j"),
            ("u6c38-g", "u6c38", "1:0:2:34:60:100:60$1:22:4:100:60:100:183"),
            ("u6c38-t", "u6c38", "1:0:2:34:60:100:60$1:22:4:100:60:100:180"),
            ("u6c38-k", "u6c38", "99:0:0:0:0:200:200:u6c38-j"),
            ("u6c38-j", "u6c38", "1:0:2:34:60:100:60$1:22:4:100:60:100:175"),
            // U+4E00 一: only -k -> -j and -g direct (traditional MUST pick -g over -k -> -j!)
            ("u4e00", "u4e00", "99:0:0:0:0:200:200:u4e00-k"),
            ("u4e00-k", "u4e00", "99:0:0:0:0:200:200:u4e00-j"),
            ("u4e00-g", "u4e00", "1:0:0:20:100:180:100"),
            ("u4e00-j", "u4e00", "1:0:0:20:105:180:105"),
            // U+4E01 丁: -t -> -k (direct) and -g direct
            ("u4e01", "u4e01", "99:0:0:0:0:200:200:u4e01-j"),
            ("u4e01-t", "u4e01", "99:0:0:0:0:200:200:u4e01-k"),
            ("u4e01-k", "u4e01", "1:0:0:20:40:180:40"),
            ("u4e01-g", "u4e01", "1:0:0:20:45:180:45"),
            ("u4e01-j", "u4e01", "1:0:0:20:50:180:50"),
            // U+4E03 七: only -j reachable via bare -> -j (must flag used_japan_fallback)
            ("u4e03", "u4e03", "99:0:0:0:0:200:200:u4e03-j"),
            ("u4e03-j", "u4e03", "1:0:0:20:90:180:90"),
            // Unrelated glyph outside GBK closure must be dropped from compiled index
            ("u99999_unrelated", "u3013", "1:0:0:10:10:50:50"),
        ]),
    );

    let charset = TargetCharset::standard_cached();
    let idx = GlyphWikiIndex::compile_from_dumps(&newest, None, charset).expect("compile index");
    let saved = tmp.path("gbk.idx");
    idx.save_to_path(&saved).expect("save index");
    let loaded = GlyphWikiIndex::load_from_path(&saved).expect("load index");

    assert!(loaded.get_raw("u99999_unrelated").is_none());

    let yong_gb = loaded
        .resolve_codepoint('永', GlyphStandard::Gb)
        .expect("resolve 永 gb");
    assert_eq!(yong_gb.requested_name, "u6c38");
    assert_eq!(yong_gb.final_name, "u6c38-g");
    assert_eq!(yong_gb.region, VariantRegion::Gb);
    assert!(!yong_gb.used_japan_fallback);

    let yong_trad = loaded
        .resolve_codepoint('永', GlyphStandard::Traditional)
        .expect("resolve 永 traditional");
    assert_eq!(yong_trad.final_name, "u6c38-t");
    assert_eq!(yong_trad.region, VariantRegion::Taiwan);
    assert!(!yong_trad.used_japan_fallback);

    // Explicitly asking for u6c38-k resolves alias chain to u6c38-j
    let yong_k = loaded
        .resolve_name("u6c38-k", GlyphStandard::Traditional)
        .expect("resolve u6c38-k");
    assert_eq!(yong_k.alias_chain, vec!["u6c38-k", "u6c38-j"]);
    assert_eq!(yong_k.final_name, "u6c38-j");
    assert_eq!(yong_k.region, VariantRegion::Japan);
    assert!(yong_k.used_japan_fallback);

    // Traditional prefers -g (Gb) over -k -> -j (Japan)
    let yi_trad = loaded
        .resolve_codepoint('一', GlyphStandard::Traditional)
        .expect("resolve 一 traditional");
    assert_eq!(yi_trad.final_name, "u4e00-g");
    assert_eq!(yi_trad.region, VariantRegion::Gb);
    assert!(!yi_trad.used_japan_fallback);

    // Alias chain -t -> -k records full chain and resolved region Korea
    let ding_trad = loaded
        .resolve_codepoint('丁', GlyphStandard::Traditional)
        .expect("resolve 丁 traditional");
    assert_eq!(ding_trad.alias_chain, vec!["u4e01-t", "u4e01-k"]);
    assert_eq!(ding_trad.final_name, "u4e01-k");
    assert_eq!(ding_trad.region, VariantRegion::Korea);
    assert!(!ding_trad.used_japan_fallback);

    // Fallback to -j is flagged explicitly
    let qi_gb = loaded
        .resolve_codepoint('七', GlyphStandard::Gb)
        .expect("resolve 七 gb");
    assert_eq!(qi_gb.alias_chain, vec!["u4e03", "u4e03-j"]);
    assert_eq!(qi_gb.final_name, "u4e03-j");
    assert!(qi_gb.used_japan_fallback);
}

#[test]
fn pinned_versions_are_fetched_selectively_and_missing_pins_are_never_stripped() {
    let tmp = TempDir::new("pinned");
    let newest = tmp.write(
        "dump_newest_only.txt",
        &format_psql_dump(&[
            // U+566C 噬 references pinned u7b6e-j@2 (NOT present in dump_newest_only)
            ("u566c", "u566c", "99:0:0:0:0:170:200:u53e3-01$99:0:0:52:0:197:202:u7b6e-j@2"),
            ("u566c-g", "u566c", "99:0:0:0:0:200:200:u566c"),
            ("u53e3-01", "u53e3", "1:0:0:20:20:100:20"),
            // Unpinned newer version exists in dump_newest_only; MUST NOT silently satisfy @2!
            ("u7b6e-j", "u7b6e", "1:0:0:10:10:190:190"),
            // U+566D 噭 references missing pinned version u9999-t@9
            ("u566d", "u566d", "99:0:0:0:0:200:200:u9999-t@9"),
            // U+4E0A 上 has a cycle with u4e0b
            ("u4e0a", "u4e0a", "99:0:0:0:0:100:200:u4e0b"),
            ("u4e0b", "u4e0b", "99:0:0:100:0:200:200:u4e0a"),
            // U+4E09 三 has invalid KAGE syntax
            ("u4e09", "u4e09", "1:0:0:bad:20:100:20"),
        ]),
    );
    let all_versions = tmp.write(
        "dump_all_versions.txt",
        &format_psql_dump(&[
            // PostgreSQL dump escapes `@` as `\@` in column 1!
            // Nested pinned version: u7b6e-j@2 references u5deb-j@3 (two-hop pinned fetch!)
            ("u7b6e-j\\@2", "u7b6e", "99:0:0:0:0:200:167:u7af9-03$99:0:0:0:60:200:195:u5deb-j@3"),
            ("u7af9-03", "u7af9", "1:0:0:10:10:190:10"),
            ("u5deb-j\\@3", "u5deb", "1:0:0:10:100:190:100"),
            // Unreferenced historical version MUST NOT be indexed
            ("u7b6e-j\\@1", "u7b6e", "1:0:0:5:5:50:50"),
            ("unrelated\\@42", "u3013", "1:0:0:1:1:2:2"),
        ]),
    );

    let charset = TargetCharset::standard_cached();

    // Case 1: with dump_all_versions.txt
    let idx = GlyphWikiIndex::compile_from_dumps(&newest, Some(&all_versions), charset)
        .expect("compile with all_versions");
    assert_eq!(
        idx.get_raw("u7b6e-j@2"),
        Some("99:0:0:0:0:200:167:u7af9-03$99:0:0:0:60:200:195:u5deb-j@3")
    );
    assert_eq!(idx.get_raw("u5deb-j@3"), Some("1:0:0:10:100:190:100"));
    assert!(idx.get_raw("u7b6e-j@1").is_none());
    assert!(idx.get_raw("unrelated@42").is_none());

    let diag = idx.diagnostics();
    assert!(diag.all_versions_source_present);
    assert!(diag.pinned_versions_found.contains(&"u7b6e-j@2".to_string()));
    assert!(diag.pinned_versions_found.contains(&"u5deb-j@3".to_string()));
    assert_eq!(diag.missing_pinned_versions, vec!["u9999-t@9"]);
    assert!(!diag.cycles.is_empty(), "cycle u4e0a <-> u4e0b must be reported");
    assert!(
        diag.invalid_kage_entries.iter().any(|(n, _)| n == "u4e09"),
        "invalid KAGE entry u4e09 must be reported"
    );

    // Case 2: without dump_all_versions.txt, @2 is NOT silently stripped or satisfied by unpinned u7b6e-j
    let idx_no_hist =
        GlyphWikiIndex::compile_from_dumps(&newest, None, charset).expect("compile without hist");
    assert!(idx_no_hist.get_raw("u7b6e-j@2").is_none());
    assert!(!idx_no_hist.diagnostics().all_versions_source_present);
    assert!(idx_no_hist
        .diagnostics()
        .missing_pinned_versions
        .contains(&"u7b6e-j@2".to_string()));
    assert!(idx_no_hist
        .diagnostics()
        .missing_pinned_versions
        .contains(&"u9999-t@9".to_string()));
}

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fmt;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::Path;
use std::str::FromStr;

use llmfont_core::TargetCharset;
use serde::{Deserialize, Serialize};

use crate::error::{KageError, KageResult};
use crate::kage_syntax::{
    codepoint_to_glyph_name, has_pinned_version, is_bare_unicode_name, parse_kage_records,
    region_of_name, unescape_dump_name, whole_char_alias_target, KageRecord, VariantRegion,
};

const INDEX_MAGIC: &str = "LLMFONT-KAGE-IDX-V1";
const MAX_ALIAS_DEPTH: usize = 32;

/// Target Chinese glyph standard controlling GlyphWiki regional variant priority.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GlyphStandard {
    /// Simplified GB priority: `-g` -> bare -> `-t` -> `-j`.
    Gb,
    /// Traditional priority: `-t`/`-k` -> bare -> `-g` -> `-j` (preferring `-t` over `-k`).
    Traditional,
}

impl GlyphStandard {
    pub fn candidate_suffixes(self) -> &'static [&'static str] {
        match self {
            Self::Gb => &["-g", "", "-t", "-j"],
            Self::Traditional => &["-t", "-k", "", "-g", "-j"],
        }
    }

    pub fn region_rank(self, region: VariantRegion) -> u8 {
        match self {
            Self::Gb => match region {
                VariantRegion::Gb => 0,
                VariantRegion::Neutral => 1,
                VariantRegion::Taiwan => 2,
                VariantRegion::Korea => 3,
                VariantRegion::Japan => 4,
            },
            Self::Traditional => match region {
                VariantRegion::Taiwan => 0,
                VariantRegion::Korea => 1,
                VariantRegion::Neutral => 2,
                VariantRegion::Gb => 3,
                VariantRegion::Japan => 4,
            },
        }
    }
}

impl fmt::Display for GlyphStandard {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gb => f.write_str("gb"),
            Self::Traditional => f.write_str("traditional"),
        }
    }
}

impl FromStr for GlyphStandard {
    type Err = KageError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gb" => Ok(Self::Gb),
            "traditional" => Ok(Self::Traditional),
            other => Err(KageError::InvalidFormat(format!(
                "unknown glyph standard `{other}` (expected `gb` or `traditional`)"
            ))),
        }
    }
}

/// Result of resolving regional variant priority and whole-character alias chains.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ResolvedVariant {
    pub requested_name: String,
    pub selected_candidate: String,
    pub alias_chain: Vec<String>,
    pub final_name: String,
    pub region: VariantRegion,
    pub used_japan_fallback: bool,
}

/// Diagnostics recorded when compiling the offline GBK recursive-closure index.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IndexDiagnostics {
    pub total_source_entries: usize,
    pub indexed_entries: usize,
    pub han_covered: usize,
    pub han_missing: Vec<String>,
    pub cycles: Vec<Vec<String>>,
    pub missing_components: Vec<String>,
    pub pinned_versions_found: Vec<String>,
    pub missing_pinned_versions: Vec<String>,
    pub invalid_kage_entries: Vec<(String, String)>,
    pub all_versions_source_present: bool,
}

/// Compact offline GlyphWiki GBK recursive-closure index.
#[derive(Debug, Clone)]
pub struct GlyphWikiIndex {
    entries: HashMap<String, String>,
    diagnostics: IndexDiagnostics,
}

impl GlyphWikiIndex {
    /// Construct an index directly from an in-memory map (useful for callers/tests).
    pub fn from_entries(entries: BTreeMap<String, String>, diagnostics: IndexDiagnostics) -> Self {
        Self {
            entries: entries.into_iter().collect(),
            diagnostics,
        }
    }

    /// Compile a compact GBK recursive-closure index from `dump_newest_only.txt`.
    /// `dump_all_versions_path` is scanned selectively only for pinned `@<N>` references.
    pub fn compile_from_dumps(
        dump_newest_path: &Path,
        dump_all_versions_path: Option<&Path>,
        charset: &TargetCharset,
    ) -> KageResult<Self> {
        let all_entries = read_newest_dump(dump_newest_path)?;
        let total_source_entries = all_entries.len();

        let mut indexed: HashMap<String, String> = HashMap::new();
        let mut queue: VecDeque<String> = VecDeque::new();
        let mut queued: HashSet<String> = HashSet::new();
        let mut han_missing = Vec::new();
        let mut han_covered = 0usize;

        for &ch in charset.han_chars() {
            let bare = codepoint_to_glyph_name(ch);
            let mut found_any = false;
            for suf in ["-g", "-t", "-k", "", "-j"] {
                let candidate = if suf.is_empty() {
                    bare.clone()
                } else {
                    format!("{bare}{suf}")
                };
                if all_entries.contains_key(&candidate) {
                    found_any = true;
                    if queued.insert(candidate.clone()) {
                        queue.push_back(candidate);
                    }
                }
            }
            if found_any {
                han_covered += 1;
            } else {
                han_missing.push(bare);
            }
        }
        han_missing.sort();

        let mut missing_components: BTreeSet<String> = BTreeSet::new();
        let mut missing_pinned: BTreeSet<String> = BTreeSet::new();
        let mut pinned_found: BTreeSet<String> = BTreeSet::new();
        let mut invalid_kage_entries: Vec<(String, String)> = Vec::new();

        drain_closure(
            &mut queue,
            &mut queued,
            &all_entries,
            &mut indexed,
            &mut missing_components,
            &mut missing_pinned,
            &mut invalid_kage_entries,
        );

        // Selectively fetch pinned `@<N>` versions from `dump_all_versions` without loading full history.
        if let Some(all_versions_path) = dump_all_versions_path {
            const MAX_PIN_PASSES: usize = 8;
            for _ in 0..MAX_PIN_PASSES {
                if missing_pinned.is_empty() {
                    break;
                }
                let wanted: HashSet<String> = missing_pinned.iter().cloned().collect();
                let fetched = fetch_pinned_versions(all_versions_path, &wanted)?;
                if fetched.is_empty() {
                    break;
                }
                for (name, data) in fetched {
                    missing_pinned.remove(&name);
                    pinned_found.insert(name.clone());
                    enqueue_children(
                        &name,
                        &data,
                        &all_entries,
                        &mut queued,
                        &mut queue,
                        &mut invalid_kage_entries,
                    );
                    indexed.insert(name, data);
                }
                drain_closure(
                    &mut queue,
                    &mut queued,
                    &all_entries,
                    &mut indexed,
                    &mut missing_components,
                    &mut missing_pinned,
                    &mut invalid_kage_entries,
                );
            }
        }

        let cycles = detect_cycles(&indexed);
        invalid_kage_entries.sort();

        let diagnostics = IndexDiagnostics {
            total_source_entries,
            indexed_entries: indexed.len(),
            han_covered,
            han_missing,
            cycles,
            missing_components: missing_components.into_iter().collect(),
            pinned_versions_found: pinned_found.into_iter().collect(),
            missing_pinned_versions: missing_pinned.into_iter().collect(),
            invalid_kage_entries,
            all_versions_source_present: dump_all_versions_path.is_some(),
        };

        Ok(Self {
            entries: indexed,
            diagnostics,
        })
    }

    /// Persist the compact closure index atomically (write temp file, then rename).
    pub fn save_to_path(&self, path: &Path) -> KageResult<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let tmp_path = path.with_extension(format!("tmp-{}", std::process::id()));
        {
            let file = File::create(&tmp_path)?;
            let mut w = BufWriter::with_capacity(128 * 1024, file);
            writeln!(w, "{INDEX_MAGIC}")?;
            let diag_json = serde_json::to_string(&self.diagnostics)?;
            writeln!(w, "{diag_json}")?;
            let mut keys: Vec<&String> = self.entries.keys().collect();
            keys.sort();
            for key in keys {
                let data = &self.entries[key];
                writeln!(w, "{key}\t{data}")?;
            }
            w.flush()?;
        }
        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    /// Load a compact closure index previously written by `save_to_path`.
    pub fn load_from_path(path: &Path) -> KageResult<Self> {
        let file = File::open(path)?;
        let mut reader = BufReader::with_capacity(128 * 1024, file);
        let mut line = String::new();

        reader.read_line(&mut line)?;
        if line.trim_end() != INDEX_MAGIC {
            return Err(KageError::InvalidFormat(format!(
                "unexpected index header: `{}`",
                line.trim_end()
            )));
        }

        line.clear();
        reader.read_line(&mut line)?;
        let diagnostics: IndexDiagnostics = serde_json::from_str(line.trim_end())?;

        let mut entries = HashMap::with_capacity(diagnostics.indexed_entries);
        loop {
            line.clear();
            let read = reader.read_line(&mut line)?;
            if read == 0 {
                break;
            }
            let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
            if trimmed.is_empty() {
                continue;
            }
            let Some((name, data)) = trimmed.split_once('\t') else {
                return Err(KageError::InvalidFormat(format!(
                    "malformed index line: `{trimmed}`"
                )));
            };
            entries.insert(name.to_string(), data.to_string());
        }

        Ok(Self {
            entries,
            diagnostics,
        })
    }

    pub fn get_raw(&self, name: &str) -> Option<&str> {
        self.entries.get(name).map(String::as_str)
    }

    pub fn diagnostics(&self) -> &IndexDiagnostics {
        &self.diagnostics
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn has_codepoint(&self, codepoint: char, standard: GlyphStandard) -> bool {
        self.resolve_codepoint(codepoint, standard).is_ok()
    }

    /// Resolve a Unicode codepoint using `standard` priority across all whole-character alias chains.
    pub fn resolve_codepoint(
        &self,
        codepoint: char,
        standard: GlyphStandard,
    ) -> KageResult<ResolvedVariant> {
        self.resolve_name(&codepoint_to_glyph_name(codepoint), standard)
    }

    /// Resolve a GlyphWiki name. Bare `uXXXX` names apply `standard` regional variant priority
    /// across full whole-character alias chains; explicitly suffixed or pinned names are followed
    /// verbatim without stripping suffixes or `@<N>`.
    pub fn resolve_name(
        &self,
        name: &str,
        standard: GlyphStandard,
    ) -> KageResult<ResolvedVariant> {
        if !is_bare_unicode_name(name) {
            return self.follow_alias_chain(name, name);
        }

        let mut best: Option<(u8, usize, ResolvedVariant)> = None;
        for (idx, suf) in standard.candidate_suffixes().iter().enumerate() {
            let candidate = if suf.is_empty() {
                name.to_string()
            } else {
                format!("{name}{suf}")
            };
            if !self.entries.contains_key(&candidate) {
                continue;
            }
            let resolved = self.follow_alias_chain(name, &candidate)?;
            let rank = standard.region_rank(resolved.region);
            let replace = match &best {
                None => true,
                Some((best_rank, best_idx, _)) => (rank, idx) < (*best_rank, *best_idx),
            };
            if replace {
                best = Some((rank, idx, resolved));
            }
        }

        best.map(|(_, _, r)| r)
            .ok_or_else(|| KageError::MissingEntry(name.to_string()))
    }

    pub(crate) fn follow_alias_chain(
        &self,
        requested_name: &str,
        start_candidate: &str,
    ) -> KageResult<ResolvedVariant> {
        if !self.entries.contains_key(start_candidate) {
            return if has_pinned_version(start_candidate) {
                Err(KageError::MissingPinnedVersion(start_candidate.to_string()))
            } else {
                Err(KageError::MissingEntry(start_candidate.to_string()))
            };
        }

        let mut chain = vec![start_candidate.to_string()];
        let mut seen = HashSet::new();
        seen.insert(start_candidate.to_string());
        let mut current = start_candidate.to_string();

        loop {
            if chain.len() > MAX_ALIAS_DEPTH {
                return Err(KageError::DepthLimit {
                    name: current,
                    limit: MAX_ALIAS_DEPTH,
                });
            }
            let Some(raw) = self.entries.get(&current) else {
                break;
            };
            let records = parse_kage_records(&current, raw)?;
            let Some(target) = whole_char_alias_target(&records) else {
                break;
            };
            if !self.entries.contains_key(target) {
                break;
            }
            if !seen.insert(target.to_string()) {
                let mut cycle = chain;
                cycle.push(target.to_string());
                return Err(KageError::Cycle { chain: cycle });
            }
            chain.push(target.to_string());
            current = target.to_string();
        }

        let region = region_of_name(&current);
        Ok(ResolvedVariant {
            requested_name: requested_name.to_string(),
            selected_candidate: start_candidate.to_string(),
            alias_chain: chain,
            final_name: current,
            region,
            used_japan_fallback: region == VariantRegion::Japan,
        })
    }
}

fn read_newest_dump(path: &Path) -> KageResult<HashMap<String, String>> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(256 * 1024, file);
    let mut entries = HashMap::new();
    let mut line = String::new();
    let mut header_skipped = false;

    loop {
        line.clear();
        let read = reader.read_line(&mut line)?;
        if read == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() || trimmed.starts_with('(') {
            continue;
        }
        let mut parts = trimmed.split('|');
        let (Some(name_col), Some(_related), Some(data_col), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        let name = unescape_dump_name(name_col.trim());
        if !header_skipped && name == "name" {
            header_skipped = true;
            continue;
        }
        if name.is_empty() || name.chars().all(|c| c == '-') {
            continue;
        }
        entries.insert(name, data_col.trim().to_string());
    }

    Ok(entries)
}

fn drain_closure(
    queue: &mut VecDeque<String>,
    queued: &mut HashSet<String>,
    all_entries: &HashMap<String, String>,
    indexed: &mut HashMap<String, String>,
    missing_components: &mut BTreeSet<String>,
    missing_pinned: &mut BTreeSet<String>,
    invalid_kage_entries: &mut Vec<(String, String)>,
) {
    while let Some(name) = queue.pop_front() {
        if indexed.contains_key(&name) {
            continue;
        }
        let Some(data) = all_entries.get(&name) else {
            if has_pinned_version(&name) {
                missing_pinned.insert(name);
            } else {
                missing_components.insert(name);
            }
            continue;
        };
        indexed.insert(name.clone(), data.clone());
        enqueue_children(
            &name,
            data,
            all_entries,
            queued,
            queue,
            invalid_kage_entries,
        );
    }
}

/// Fast streaming scan over `dump_all_versions.txt` that extracts only requested `@<N>` names.
fn fetch_pinned_versions(
    path: &Path,
    wanted: &HashSet<String>,
) -> KageResult<Vec<(String, String)>> {
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(512 * 1024, file);
    let mut buf: Vec<u8> = Vec::with_capacity(1024);
    let mut found = Vec::with_capacity(wanted.len());
    let mut remaining = wanted.len();

    while remaining > 0 {
        buf.clear();
        let read = reader.read_until(b'\n', &mut buf)?;
        if read == 0 {
            break;
        }
        let Some(pipe_pos) = buf.iter().position(|&b| b == b'|') else {
            continue;
        };
        let raw_name = trim_ascii_bytes(&buf[..pipe_pos]);
        if raw_name.is_empty() || raw_name == b"name" || raw_name[0] == b'-' || raw_name[0] == b'(' {
            continue;
        }
        // Only pinned rows contain `@` in `dump_all_versions.txt`.
        if !raw_name.contains(&b'@') {
            continue;
        }
        let Ok(raw_name_str) = std::str::from_utf8(raw_name) else {
            continue;
        };
        let name = unescape_dump_name(raw_name_str);
        if !wanted.contains(&name) {
            continue;
        }
        let Ok(line_str) = std::str::from_utf8(&buf) else {
            continue;
        };
        let trimmed = line_str.trim_end_matches(&['\r', '\n'][..]);
        let mut parts = trimmed.split('|');
        let (Some(_n), Some(_rel), Some(data_col), None) =
            (parts.next(), parts.next(), parts.next(), parts.next())
        else {
            continue;
        };
        found.push((name, data_col.trim().to_string()));
        remaining -= 1;
    }

    Ok(found)
}

fn trim_ascii_bytes(mut s: &[u8]) -> &[u8] {
    while let Some((first, rest)) = s.split_first() {
        if first.is_ascii_whitespace() {
            s = rest;
        } else {
            break;
        }
    }
    while let Some((last, rest)) = s.split_last() {
        if last.is_ascii_whitespace() {
            s = rest;
        } else {
            break;
        }
    }
    s
}

/// Detect directed cycles in the indexed `99:...` component dependency graph (iterative 3-color DFS).
fn detect_cycles(entries: &HashMap<String, String>) -> Vec<Vec<String>> {
    const UNVISITED: u8 = 0;
    const VISITING: u8 = 1;
    const DONE: u8 = 2;

    let mut state: HashMap<&str, u8> = HashMap::with_capacity(entries.len());
    let mut cycles: Vec<Vec<String>> = Vec::new();
    let mut seen_cycle_keys: HashSet<String> = HashSet::new();

    let mut roots: Vec<&str> = entries.keys().map(String::as_str).collect();
    roots.sort_unstable();

    // Cache parsed outgoing component edges only during cycle detection.
    let mut edges: HashMap<&str, Vec<String>> = HashMap::with_capacity(entries.len());
    for (k, v) in entries {
        if let Ok(recs) = parse_kage_records(k, v) {
            let deps: Vec<String> = recs
                .into_iter()
                .filter_map(|r| match r {
                    KageRecord::Component(c) => Some(c.name),
                    _ => None,
                })
                .collect();
            if !deps.is_empty() {
                edges.insert(k.as_str(), deps);
            }
        }
    }

    let mut stack: Vec<(&str, usize)> = Vec::new();
    let mut path: Vec<&str> = Vec::new();

    for root in roots {
        if state.get(root).copied().unwrap_or(UNVISITED) != UNVISITED {
            continue;
        }
        state.insert(root, VISITING);
        stack.push((root, 0));
        path.push(root);

        while let Some((node, next_idx)) = stack.last_mut() {
            let deps = edges.get(*node).map(Vec::as_slice).unwrap_or(&[]);
            if *next_idx >= deps.len() {
                state.insert(*node, DONE);
                stack.pop();
                path.pop();
                continue;
            }
            let dep = deps[*next_idx].as_str();
            *next_idx += 1;
            if !entries.contains_key(dep) {
                continue;
            }
            match state.get(dep).copied().unwrap_or(UNVISITED) {
                UNVISITED => {
                    state.insert(dep, VISITING);
                    stack.push((dep, 0));
                    path.push(dep);
                }
                VISITING => {
                    if let Some(pos) = path.iter().position(|&n| n == dep) {
                        let mut cycle: Vec<String> =
                            path[pos..].iter().map(|s| (*s).to_string()).collect();
                        cycle.push(dep.to_string());
                        let key = cycle.join("->");
                        if seen_cycle_keys.insert(key) {
                            cycles.push(cycle);
                        }
                    }
                }
                _ => {}
            }
        }
    }

    cycles
}

fn enqueue_children(
    entry_name: &str,
    data: &str,
    all_entries: &HashMap<String, String>,
    queued: &mut HashSet<String>,
    queue: &mut VecDeque<String>,
    invalid_kage_entries: &mut Vec<(String, String)>,
) {
    let records = match parse_kage_records(entry_name, data) {
        Ok(r) => r,
        Err(err) => {
            invalid_kage_entries.push((entry_name.to_string(), err.to_string()));
            return;
        }
    };
    for rec in records {
        if let KageRecord::Component(comp) = rec {
            if queued.insert(comp.name.clone()) {
                queue.push_back(comp.name.clone());
            }
            if is_bare_unicode_name(&comp.name) {
                for suf in ["-g", "-t", "-k", "-j"] {
                    let variant = format!("{}{suf}", comp.name);
                    if all_entries.contains_key(&variant) && queued.insert(variant.clone()) {
                        queue.push_back(variant);
                    }
                }
            }
        }
    }
}

//! Deterministic 4-way **Style Reference** retrieval and 4-way **Content Reference** assembly.

use std::collections::BTreeSet;
use std::fmt;
use std::fs;
use std::path::Path;

use llmfont_core::{CanonicalGlyph, GlyphProvenance, KangxiSvgIndex, RawOutline, ReadOnlyFont};
use llmfont_kage::{
    codepoint_to_glyph_name, render_kage, skeleton_similarity, ExpansionLimits, GlyphStandard,
    GlyphWikiIndex, KageStyle, StructuralSkeleton,
};
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};
use serde::{Deserialize, Serialize};

use crate::error::{GenError, GenResult};

/// Required number of **Style References** and **Content References** for `FlowVecFont-REF/XL`.
pub const NUM_REFERENCES: usize = 4;

/// Eligible **Sample Glyph** candidate paired with its precomputed **Structural Skeleton**.
#[derive(Debug, Clone)]
pub struct StyleReferenceCandidate {
    pub codepoint: char,
    pub glyph: CanonicalGlyph,
    pub skeleton: StructuralSkeleton,
    /// Optional content/artifact hash (e.g. SQLite sample hash) carried through retrieval for cache keys.
    pub artifact_hash: Option<String>,
}

impl StyleReferenceCandidate {
    pub fn new(codepoint: char, glyph: CanonicalGlyph, skeleton: StructuralSkeleton) -> Self {
        Self {
            codepoint,
            glyph,
            skeleton,
            artifact_hash: None,
        }
    }

    pub fn with_artifact_hash(mut self, hash: impl Into<String>) -> Self {
        self.artifact_hash = Some(hash.into());
        self
    }

    pub fn source_id(&self) -> Option<&str> {
        sample_source_id(&self.glyph)
    }
}

/// One deterministically retrieved **Style Reference**.
#[derive(Debug, Clone)]
pub struct SelectedStyleReference {
    pub codepoint: char,
    pub glyph: CanonicalGlyph,
    pub score: f64,
    pub rank: usize,
    /// Optional content/artifact hash propagated from [`StyleReferenceCandidate::artifact_hash`].
    pub artifact_hash: Option<String>,
}

impl SelectedStyleReference {
    pub fn source_id(&self) -> Option<&str> {
        sample_source_id(&self.glyph)
    }
}

fn sample_source_id(glyph: &CanonicalGlyph) -> Option<&str> {
    match glyph.provenance() {
        GlyphProvenance::SampleGlyph { source_id, .. } => Some(source_id.as_str()),
        _ => None,
    }
}

/// Deterministically retrieve 4 **Style References** for a **Missing Glyph** ranked by
/// `llmfont_kage::skeleton_similarity` (recursive `99:...` component trees, `200×200` placement
/// boxes, shared root components, layout classification, and stroke count/density).
///
/// Excludes `target_codepoint` to prevent leakage, breaks ties deterministically by ascending
/// codepoint, and fails with `GenError::InsufficientStyleReferences` if fewer than 4 eligible
/// candidates exist — never duplicating samples.
pub fn retrieve_style_references(
    target_skeleton: &StructuralSkeleton,
    target_codepoint: char,
    candidates: &[StyleReferenceCandidate],
) -> GenResult<[SelectedStyleReference; NUM_REFERENCES]> {
    let mut scored: Vec<(f64, char, &CanonicalGlyph, Option<&str>)> = candidates
        .iter()
        .filter(|c| c.codepoint != target_codepoint)
        .map(|c| {
            let score = skeleton_similarity(target_skeleton, &c.skeleton);
            (score, c.codepoint, &c.glyph, c.artifact_hash.as_deref())
        })
        .collect();

    // Deduplicate by codepoint so a repeated candidate cannot mask a shortage.
    scored.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.total_cmp(&a.0)));
    scored.dedup_by_key(|entry| entry.1);

    if scored.len() < NUM_REFERENCES {
        return Err(GenError::InsufficientStyleReferences {
            available: scored.len(),
            required: NUM_REFERENCES,
        });
    }

    scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut out = Vec::with_capacity(NUM_REFERENCES);
    for (rank, (score, codepoint, glyph, artifact_hash)) in
        scored.into_iter().take(NUM_REFERENCES).enumerate()
    {
        out.push(SelectedStyleReference {
            codepoint,
            glyph: glyph.clone(),
            score,
            rank,
            artifact_hash: artifact_hash.map(str::to_string),
        });
    }
    Ok(out.try_into().expect("exactly NUM_REFERENCES elements"))
}

/// The 4 standard **Content Reference** sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum ContentRefSource {
    NotoSerifSc,
    NotoSansSc,
    Kangxi1716,
    Kage,
}

impl ContentRefSource {
    /// Canonical 4-slot order used for `FlowVecFont-REF/XL` conditioning.
    pub const SLOT_ORDER: [Self; NUM_REFERENCES] = [
        Self::NotoSerifSc,
        Self::NotoSansSc,
        Self::Kangxi1716,
        Self::Kage,
    ];

    /// Deterministic fallback priority order specified in Ticket 11 / spec §6.
    pub const FALLBACK_ORDER: [Self; NUM_REFERENCES] = [
        Self::NotoSerifSc,
        Self::Kage,
        Self::NotoSansSc,
        Self::Kangxi1716,
    ];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::NotoSerifSc => "noto-serif-sc",
            Self::NotoSansSc => "noto-sans-sc",
            Self::Kangxi1716 => "kangxi-1716",
            Self::Kage => "kage",
        }
    }
}

impl fmt::Display for ContentRefSource {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// One assembled **Content Reference** slot. Stores a pre-cleanup `RawOutline` (never a
/// delivery-grade `CanonicalGlyph`) so raw KAGE outlines cannot enter the final font directly.
#[derive(Debug, Clone)]
pub struct ContentRefSlot {
    pub slot_source: ContentRefSource,
    pub actual_source: ContentRefSource,
    pub substituted: bool,
    pub outline: RawOutline,
}

/// Complete 4-slot **Content Reference** bundle with substitution provenance records.
#[derive(Debug, Clone)]
pub struct ContentReferenceSet {
    pub codepoint: char,
    pub slots: [ContentRefSlot; NUM_REFERENCES],
}

impl ContentReferenceSet {
    /// Return human-readable provenance tags for any slot that fell back to another source.
    pub fn substitution_records(&self) -> Vec<String> {
        self.slots
            .iter()
            .filter(|s| s.substituted)
            .map(|s| {
                format!(
                    "content-slot[{}]->{}",
                    s.slot_source.as_str(),
                    s.actual_source.as_str()
                )
            })
            .collect()
    }

    /// Return provenance identifiers for all 4 slots (including substitution annotations).
    pub fn provenance_refs(&self) -> [String; NUM_REFERENCES] {
        std::array::from_fn(|i| {
            let s = &self.slots[i];
            if s.substituted {
                format!("content:{}->{}", s.slot_source, s.actual_source)
            } else {
                format!("content:{}", s.actual_source)
            }
        })
    }

    /// Clean each raw **Content Reference** outline into a `CanonicalGlyph` suitable for
    /// **Quality Gate** or **Contact Sheet** rendering (`NotoFallback`, `HanCentered1000`).
    pub fn cleaned_glyphs(&self, cleanup_config: &CleanupConfig) -> Vec<CanonicalGlyph> {
        self.slots
            .iter()
            .filter_map(|s| {
                cleanup_outline(
                    &s.outline,
                    GlyphProvenance::NotoFallback,
                    MetricsPolicy::HanCentered1000,
                    cleanup_config,
                )
                .ok()
            })
            .collect()
    }
}

/// Read-only **Content Reference** providers.
#[derive(Clone, Copy)]
pub struct ContentRefProviders<'a> {
    pub noto_serif_sc: Option<&'a ReadOnlyFont>,
    pub noto_sans_sc: Option<&'a ReadOnlyFont>,
    pub kangxi: Option<&'a KangxiSvgIndex>,
    /// Codepoints excluded from `kangxi-1716` (e.g., entries that only exist as `部首标题` /
    /// `重复字头`, or held-out benchmark characters to prevent answer leakage).
    pub kangxi_excluded: Option<&'a BTreeSet<char>>,
    pub kage_index: Option<&'a GlyphWikiIndex>,
    pub kage_standard: GlyphStandard,
    pub kage_style: KageStyle,
    pub kage_limits: ExpansionLimits,
}

/// Load codepoints from `<root>/sources/字头清单.csv` that appear ONLY as `部首标题` or `重复字头`
/// (never as a primary `字头` entry). Codepoints that have a real `字头` row (such as `一`) remain eligible.
pub fn load_kangxi_excluded_codepoints(dataset_root: impl AsRef<Path>) -> GenResult<BTreeSet<char>> {
    let csv_path = dataset_root.as_ref().join("sources").join("字头清单.csv");
    let text = fs::read_to_string(&csv_path)?;
    let mut primary = BTreeSet::new();
    let mut excluded_candidates = BTreeSet::new();

    for (line_idx, raw_line) in text.lines().enumerate() {
        let line = raw_line.trim_start_matches('\u{feff}');
        if line_idx == 0 || line.trim().is_empty() {
            continue;
        }
        let mut fields = line.split(',');
        let _ch = fields.next();
        let Some(uni) = fields.next() else {
            continue;
        };
        let _file = fields.next();
        let Some(category) = fields.next() else {
            continue;
        };
        let Some(hex) = uni.strip_prefix("U+").or_else(|| uni.strip_prefix("u+")) else {
            continue;
        };
        let Ok(cp_u32) = u32::from_str_radix(hex, 16) else {
            continue;
        };
        let Some(ch) = char::from_u32(cp_u32) else {
            continue;
        };
        match category.trim() {
            "字头" => {
                primary.insert(ch);
            }
            "部首标题" | "重复字头" => {
                excluded_candidates.insert(ch);
            }
            _ => {}
        }
    }

    Ok(excluded_candidates.difference(&primary).copied().collect())
}

/// Assemble 4 **Content References** for `codepoint` from `Noto Serif SC`, `Noto Sans SC`,
/// `kangxi-1716`, and pure-Rust KAGE outlines.
///
/// Missing slots are filled deterministically in `Noto Serif SC -> KAGE -> Noto Sans SC -> kangxi-1716`
/// order, recording every substitution explicitly.
pub fn assemble_content_references(
    codepoint: char,
    providers: &ContentRefProviders<'_>,
) -> GenResult<ContentReferenceSet> {
    let loaded = [
        load_source(ContentRefSource::NotoSerifSc, codepoint, providers),
        load_source(ContentRefSource::NotoSansSc, codepoint, providers),
        load_source(ContentRefSource::Kangxi1716, codepoint, providers),
        load_source(ContentRefSource::Kage, codepoint, providers),
    ];

    let fallback_idx = ContentRefSource::FALLBACK_ORDER
        .iter()
        .find_map(|&src| {
            let idx = slot_index(src);
            loaded[idx].is_some().then_some(idx)
        })
        .ok_or(GenError::MissingContentReference { codepoint })?;
    let fallback_source = ContentRefSource::SLOT_ORDER[fallback_idx];

    let slots = std::array::from_fn(|i| {
        let slot_source = ContentRefSource::SLOT_ORDER[i];
        if let Some(outline) = loaded[i].clone() {
            ContentRefSlot {
                slot_source,
                actual_source: slot_source,
                substituted: false,
                outline,
            }
        } else {
            ContentRefSlot {
                slot_source,
                actual_source: fallback_source,
                substituted: true,
                outline: loaded[fallback_idx].clone().expect("fallback present"),
            }
        }
    });

    Ok(ContentReferenceSet { codepoint, slots })
}

fn slot_index(src: ContentRefSource) -> usize {
    match src {
        ContentRefSource::NotoSerifSc => 0,
        ContentRefSource::NotoSansSc => 1,
        ContentRefSource::Kangxi1716 => 2,
        ContentRefSource::Kage => 3,
    }
}

fn load_source(
    source: ContentRefSource,
    codepoint: char,
    providers: &ContentRefProviders<'_>,
) -> Option<RawOutline> {
    let outline = match source {
        ContentRefSource::NotoSerifSc => providers.noto_serif_sc?.read_outline(codepoint).ok()??,
        ContentRefSource::NotoSansSc => providers.noto_sans_sc?.read_outline(codepoint).ok()??,
        ContentRefSource::Kangxi1716 => {
            let kangxi = providers.kangxi?;
            let resolved = kangxi.resolve_codepoint(codepoint);
            if let Some(excl) = providers.kangxi_excluded {
                if excl.contains(&resolved) {
                    return None;
                }
            }
            kangxi.load_svg(codepoint).ok()?
        }
        ContentRefSource::Kage => {
            let index = providers.kage_index?;
            let name = codepoint_to_glyph_name(codepoint);
            render_kage(
                index,
                &name,
                Some(codepoint),
                providers.kage_standard,
                providers.kage_style,
                providers.kage_limits,
            )
            .ok()?
        }
    };
    outline.has_contours().then_some(outline)
}

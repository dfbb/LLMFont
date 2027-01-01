use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use llmfont_core::{
    rasterize_outline, BBox, CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, Point,
    RasterOptions, RawOutline, ReadOnlyFont, TargetCharset, CANONICAL_ASCENDER,
    CANONICAL_DESCENDER, CANONICAL_UPEM,
};
use llmfont_pathops::{cleanup_outline, CleanupConfig, MetricsPolicy};
use serde::{Deserialize, Serialize};

use crate::error::{TtfError, TtfResult};

const PROPORTIONAL_SCALE_MIN: f64 = 0.88;
const PROPORTIONAL_SCALE_MAX: f64 = 1.02;
const FULLWIDTH_SCALE_MIN: f64 = 0.85;
const FULLWIDTH_SCALE_MAX: f64 = 1.00;
const REF_RASTER_SIZE: u32 = 64;
const MAX_HEIGHT_SAMPLES: usize = 24;
const DEFAULT_MEDIAN_HAN_HEIGHT: f64 = 750.0;
const DEFAULT_FULLWIDTH_REF_HEIGHT: f64 = 800.0;

fn default_median_han_height() -> f64 {
    DEFAULT_MEDIAN_HAN_HEIGHT
}

/// Deterministic family pairing between Han calligraphy style and Noto fallbacks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StylePairing {
    Serif,
    Sans,
}

impl StylePairing {
    /// Ordered slot lookup for matching Fallback Symbols under this pairing.
    pub const fn fallback_order(self) -> [NotoFontSlot; 6] {
        match self {
            Self::Serif => [
                NotoFontSlot::SerifSc,
                NotoFontSlot::Serif,
                NotoFontSlot::SansSc,
                NotoFontSlot::Sans,
                NotoFontSlot::Symbols,
                NotoFontSlot::Math,
            ],
            Self::Sans => [
                NotoFontSlot::SansSc,
                NotoFontSlot::Sans,
                NotoFontSlot::SerifSc,
                NotoFontSlot::Serif,
                NotoFontSlot::Symbols,
                NotoFontSlot::Math,
            ],
        }
    }
}

/// Logical slot for the five required OFL-licensed Noto fallback assets plus optional `Math`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum NotoFontSlot {
    SerifSc,
    SansSc,
    Serif,
    Sans,
    Symbols,
    Math,
}

impl NotoFontSlot {
    pub const ALL: [Self; 6] = [
        Self::SerifSc,
        Self::SansSc,
        Self::Serif,
        Self::Sans,
        Self::Symbols,
        Self::Math,
    ];

    pub const REQUIRED: [Self; 5] = [
        Self::SerifSc,
        Self::SansSc,
        Self::Serif,
        Self::Sans,
        Self::Symbols,
    ];

    pub const fn is_optional(self) -> bool {
        matches!(self, Self::Math)
    }

    pub const fn asset_name(self) -> &'static str {
        match self {
            Self::SerifSc => "Noto Serif SC",
            Self::SansSc => "Noto Sans SC",
            Self::Serif => "Noto Serif",
            Self::Sans => "Noto Sans",
            Self::Symbols => "Noto Sans Symbols",
            Self::Math => "Noto Sans Math",
        }
    }

    pub const fn manifest_key(self) -> &'static str {
        match self {
            Self::SerifSc => "serif_sc",
            Self::SansSc => "sans_sc",
            Self::Serif => "serif",
            Self::Sans => "sans",
            Self::Symbols => "symbols",
            Self::Math => "math",
        }
    }
}

/// Target font style metrics used to match Noto Fallback Symbol optical size and baseline.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TargetStyleMetrics {
    pub stroke_density: f64,
    pub baseline_y: f64,
    pub target_upem: f64,
    #[serde(default = "default_median_han_height")]
    pub median_han_height: f64,
}

impl TargetStyleMetrics {
    pub const fn default_1000_upm() -> Self {
        Self {
            stroke_density: 0.25,
            baseline_y: 0.0,
            target_upem: CANONICAL_UPEM,
            median_han_height: DEFAULT_MEDIAN_HAN_HEIGHT,
        }
    }

    /// Estimate target calligraphy stroke density and median visual em-height
    /// deterministically from representative Han glyphs.
    pub fn from_han_glyphs(glyphs: &[CanonicalGlyph]) -> TtfResult<Self> {
        let opts = RasterOptions::new(REF_RASTER_SIZE, REF_RASTER_SIZE);
        let total_px = f64::from(REF_RASTER_SIZE * REF_RASTER_SIZE);
        let mut densities = Vec::new();
        let mut heights = Vec::new();
        for g in glyphs.iter().filter(|g| !g.contours().is_empty()) {
            let bm = rasterize_outline(&g.to_raw_outline(), &opts)?;
            densities.push(bm.ink_count(128) as f64 / total_px);
            if let Some(bb) = g.bbox() {
                let h = bb.height();
                if h.is_finite() && h > 0.0 {
                    heights.push(h);
                }
            }
        }
        if densities.is_empty() {
            return Err(TtfError::InvalidFallbackStyle(
                "cannot derive target style metrics from zero non-empty Han glyphs".into(),
            ));
        }
        let stroke_density = median(&mut densities).clamp(0.02, 0.90);
        let median_han_height = if heights.is_empty() {
            DEFAULT_MEDIAN_HAN_HEIGHT
        } else {
            median(&mut heights).clamp(1.0, CANONICAL_UPEM)
        };
        Ok(Self {
            stroke_density,
            baseline_y: 0.0,
            target_upem: CANONICAL_UPEM,
            median_han_height,
        })
    }

    fn validate(&self) -> TtfResult<()> {
        if !self.stroke_density.is_finite()
            || !(0.0..=1.0).contains(&self.stroke_density)
            || !self.baseline_y.is_finite()
            || !self.target_upem.is_finite()
            || self.target_upem <= 0.0
            || !self.median_han_height.is_finite()
            || self.median_han_height < 0.0
        {
            return Err(TtfError::InvalidFallbackStyle(format!(
                "invalid TargetStyleMetrics: {self:?}"
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct SlotRefHeights {
    proportional_height: f64,
    fullwidth_height: f64,
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let mid = values.len() / 2;
    if values.len().is_multiple_of(2) {
        (values[mid - 1] + values[mid]) * 0.5
    } else {
        values[mid]
    }
}

/// Provenance record describing how a Fallback Symbol was matched from Noto assets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FallbackGlyphSource {
    pub codepoint: char,
    pub slot: NotoFontSlot,
    pub family_name: String,
    pub advance_width: f64,
    pub scale: f64,
    pub baseline_shift: f64,
}

/// Shared `noto-manifest.json` slot mapping (five required slots plus optional `math`).
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct NotoPinManifest {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serif_sc: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sans_sc: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serif: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sans: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbols: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub math: Option<String>,
}

impl NotoPinManifest {
    pub fn filename_for(&self, slot: NotoFontSlot) -> Option<&str> {
        match slot {
            NotoFontSlot::SerifSc => self.serif_sc.as_deref(),
            NotoFontSlot::SansSc => self.sans_sc.as_deref(),
            NotoFontSlot::Serif => self.serif.as_deref(),
            NotoFontSlot::Sans => self.sans.as_deref(),
            NotoFontSlot::Symbols => self.symbols.as_deref(),
            NotoFontSlot::Math => self.math.as_deref(),
        }
    }
}

/// Local OFL Noto bundle used to validate coverage and materialize Fallback Symbols.
#[derive(Debug, Clone)]
pub struct NotoBundle {
    pairing: StylePairing,
    fonts: BTreeMap<NotoFontSlot, ReadOnlyFont>,
}

impl NotoBundle {
    /// Construct a bundle from already-loaded `ReadOnlyFont` faces.
    pub fn from_fonts(pairing: StylePairing, fonts: BTreeMap<NotoFontSlot, ReadOnlyFont>) -> Self {
        Self { pairing, fonts }
    }

    /// Load all five required Noto assets from a local directory via `noto-manifest.json`
    /// or deterministic filename matching (`NotoSerifSC*`, `NotoSansSC*`, `NotoSerif*`,
    /// `NotoSans*`, `NotoSansSymbols*`).
    pub fn from_dir(dir: impl AsRef<Path>, pairing: StylePairing) -> TtfResult<Self> {
        let dir = dir.as_ref();
        if !dir.is_dir() {
            return Err(TtfError::MissingFallbackAsset(format!(
                "Noto bundle directory does not exist: {}",
                dir.display()
            )));
        }

        let manifest_path = dir.join("noto-manifest.json");
        let slot_paths = if manifest_path.is_file() {
            load_paths_from_manifest(dir, &manifest_path)?
        } else {
            discover_noto_paths(dir)?
        };

        let mut fonts = BTreeMap::new();
        for slot in NotoFontSlot::ALL {
            let Some(path) = slot_paths.get(&slot) else {
                if slot.is_optional() {
                    continue;
                }
                return Err(TtfError::MissingFallbackAsset(format!(
                    "{} ({}) not found in {}",
                    slot.asset_name(),
                    slot.manifest_key(),
                    dir.display()
                )));
            };
            let font = ReadOnlyFont::from_path(path).map_err(|e| {
                TtfError::MissingFallbackAsset(format!(
                    "failed to load {} from {}: {e}",
                    slot.asset_name(),
                    path.display()
                ))
            })?;
            fonts.insert(slot, font);
        }
        Ok(Self { pairing, fonts })
    }

    pub fn pairing(&self) -> StylePairing {
        self.pairing
    }

    /// Pre-flight check ensuring 100% `cmap` coverage of all Fallback Symbols in `charset`.
    /// Returns the winning `(codepoint, slot)` assignment for each symbol.
    pub fn verify_fallback_coverage(
        &self,
        charset: &TargetCharset,
    ) -> TtfResult<Vec<(char, NotoFontSlot)>> {
        self.verify_fallback_coverage_with_pairing(self.pairing, charset)
    }

    pub(crate) fn verify_fallback_coverage_with_pairing(
        &self,
        pairing: StylePairing,
        charset: &TargetCharset,
    ) -> TtfResult<Vec<(char, NotoFontSlot)>> {
        let order = pairing.fallback_order();
        let mut assignments = Vec::with_capacity(charset.fallback_chars().len());
        let mut missing = Vec::new();
        for &ch in charset.fallback_chars() {
            if let Some(slot) = order
                .into_iter()
                .find(|s| self.fonts.get(s).is_some_and(|f| f.has_char(ch)))
            {
                assignments.push((ch, slot));
            } else {
                missing.push(ch);
            }
        }
        if !missing.is_empty() {
            return Err(TtfError::MissingFallbackCoverage { missing });
        }
        Ok(assignments)
    }

    /// Materialize a single Fallback Symbol from the bundle while strictly refusing Han Characters.
    pub fn materialize_symbol(
        &self,
        ch: char,
        charset: &TargetCharset,
        style: &TargetStyleMetrics,
        cleanup_config: &CleanupConfig,
    ) -> TtfResult<(CanonicalGlyph, FallbackGlyphSource)> {
        style.validate()?;
        if charset.is_han(ch) {
            return Err(TtfError::HanNotoForbidden { codepoint: ch });
        }
        if !charset.is_fallback(ch) {
            return Err(TtfError::InvalidFallbackStyle(format!(
                "codepoint U+{:04X} is not a Fallback Symbol in Target Charset",
                ch as u32
            )));
        }
        let slot = self
            .pairing
            .fallback_order()
            .into_iter()
            .find(|s| self.fonts.get(s).is_some_and(|f| f.has_char(ch)))
            .ok_or_else(|| TtfError::MissingFallbackCoverage { missing: vec![ch] })?;
        let font = &self.fonts[&slot];
        let ref_heights = self.estimate_slot_ref_heights(font, charset, style.target_upem)?;
        self.materialize_with_slot(ch, slot, font, ref_heights, charset, style, cleanup_config)
    }

    /// Pre-flight verify coverage and materialize all 963/964 Fallback Symbols in `charset`.
    /// Never populates any of the 21,003 Han Characters.
    pub fn materialize_fallbacks(
        &self,
        charset: &TargetCharset,
        style: &TargetStyleMetrics,
        cleanup_config: &CleanupConfig,
    ) -> TtfResult<(Vec<CanonicalGlyph>, Vec<FallbackGlyphSource>)> {
        self.materialize_fallbacks_with_pairing(self.pairing, charset, style, cleanup_config)
    }

    pub(crate) fn materialize_fallbacks_with_pairing(
        &self,
        pairing: StylePairing,
        charset: &TargetCharset,
        style: &TargetStyleMetrics,
        cleanup_config: &CleanupConfig,
    ) -> TtfResult<(Vec<CanonicalGlyph>, Vec<FallbackGlyphSource>)> {
        style.validate()?;
        let assignments = self.verify_fallback_coverage_with_pairing(pairing, charset)?;

        let mut slot_heights = BTreeMap::new();
        for &(_, slot) in &assignments {
            if let std::collections::btree_map::Entry::Vacant(e) = slot_heights.entry(slot) {
                let h = self.estimate_slot_ref_heights(
                    &self.fonts[&slot],
                    charset,
                    style.target_upem,
                )?;
                e.insert(h);
            }
        }

        let mut glyphs = Vec::with_capacity(assignments.len());
        let mut sources = Vec::with_capacity(assignments.len());
        for (ch, slot) in assignments {
            if charset.is_han(ch) {
                return Err(TtfError::HanNotoForbidden { codepoint: ch });
            }
            let font = &self.fonts[&slot];
            let ref_heights = slot_heights[&slot];
            let (glyph, source) = self.materialize_with_slot(
                ch,
                slot,
                font,
                ref_heights,
                charset,
                style,
                cleanup_config,
            )?;
            glyphs.push(glyph);
            sources.push(source);
        }
        Ok((glyphs, sources))
    }

    fn estimate_slot_ref_heights(
        &self,
        font: &ReadOnlyFont,
        charset: &TargetCharset,
        target_upem: f64,
    ) -> TtfResult<SlotRefHeights> {
        let upem_ratio = target_upem / CANONICAL_UPEM;
        let mut alnum_heights = Vec::new();
        for ch in ('A'..='Z').chain('0'..='9') {
            if !font.has_char(ch) {
                continue;
            }
            if let Some(outline) = font.read_outline(ch)? {
                if let Some(bb) = outline_bbox(&outline) {
                    let h = bb.height() * upem_ratio;
                    if h.is_finite() && h > 0.0 {
                        alnum_heights.push(h);
                    }
                }
            }
        }

        let mut prop_fallback_heights = Vec::new();
        let mut fw_heights = Vec::new();
        for &ch in charset.fallback_chars() {
            if prop_fallback_heights.len() >= MAX_HEIGHT_SAMPLES
                && fw_heights.len() >= MAX_HEIGHT_SAMPLES
            {
                break;
            }
            if charset.is_space(ch) || is_box_drawing(ch) || ch.is_ascii_punctuation() || !font.has_char(ch) {
                continue;
            }
            if let Some(outline) = font.read_outline(ch)? {
                let Some(bb) = outline_bbox(&outline) else {
                    continue;
                };
                let adv = outline.advance_width.unwrap_or(CANONICAL_UPEM) * upem_ratio;
                let h = bb.height() * upem_ratio;
                if !h.is_finite() || h <= 0.0 {
                    continue;
                }
                if (adv - target_upem).abs() <= 1.0 {
                    if fw_heights.len() < MAX_HEIGHT_SAMPLES && h >= 0.45 * target_upem {
                        fw_heights.push(h);
                    }
                } else if prop_fallback_heights.len() < MAX_HEIGHT_SAMPLES && h >= 0.25 * target_upem {
                    prop_fallback_heights.push(h);
                }
            }
        }

        let proportional_height = if alnum_heights.len() >= 3 {
            median(&mut alnum_heights)
        } else if !prop_fallback_heights.is_empty() {
            median(&mut prop_fallback_heights)
        } else {
            0.0
        };
        let fullwidth_height = if !fw_heights.is_empty() {
            median(&mut fw_heights)
        } else {
            0.0
        };

        Ok(SlotRefHeights {
            proportional_height,
            fullwidth_height,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn materialize_with_slot(
        &self,
        ch: char,
        slot: NotoFontSlot,
        font: &ReadOnlyFont,
        ref_heights: SlotRefHeights,
        charset: &TargetCharset,
        style: &TargetStyleMetrics,
        cleanup_config: &CleanupConfig,
    ) -> TtfResult<(CanonicalGlyph, FallbackGlyphSource)> {
        let mut outline = font.read_outline(ch)?.ok_or_else(|| {
            TtfError::MissingFallbackCoverage { missing: vec![ch] }
        })?;
        let upem_ratio = style.target_upem / CANONICAL_UPEM;
        let base_advance = outline.advance_width.unwrap_or(CANONICAL_UPEM) * upem_ratio;
        if !base_advance.is_finite() || base_advance <= 0.0 {
            return Err(TtfError::InvalidFallbackStyle(format!(
                "non-positive advance width {base_advance} for U+{:04X}",
                ch as u32
            )));
        }

        if charset.is_space(ch) {
            let glyph = CanonicalGlyph::try_new_for_charset(
                ch,
                Vec::new(),
                base_advance,
                GlyphProvenance::NotoFallback,
                charset,
            )?;
            let source = FallbackGlyphSource {
                codepoint: ch,
                slot,
                family_name: slot.asset_name().to_string(),
                advance_width: base_advance,
                scale: 1.0,
                baseline_shift: 0.0,
            };
            return Ok((glyph, source));
        }

        let is_fullwidth = (base_advance - style.target_upem).abs() <= 1.0;
        let (scale, baseline_shift, final_advance, center) =
            if is_box_drawing(ch) || style.median_han_height <= 0.0 {
                (1.0, 0.0, base_advance, None)
            } else if is_fullwidth {
                let ref_h = if ref_heights.fullwidth_height > 0.0 {
                    ref_heights.fullwidth_height
                } else {
                    DEFAULT_FULLWIDTH_REF_HEIGHT * upem_ratio
                };
                let s = (style.median_han_height / ref_h)
                    .clamp(FULLWIDTH_SCALE_MIN, FULLWIDTH_SCALE_MAX);
                let cx = 0.5 * base_advance;
                let cy = 0.5 * (CANONICAL_ASCENDER + CANONICAL_DESCENDER) * upem_ratio;
                // Keep fullwidth CJK punctuation/symbols locked strictly to the em advance grid.
                (s, style.baseline_y, base_advance, Some((cx, cy)))
            } else {
                let s = if ref_heights.proportional_height > 0.0 {
                    (style.median_han_height / ref_heights.proportional_height)
                        .clamp(PROPORTIONAL_SCALE_MIN, PROPORTIONAL_SCALE_MAX)
                } else {
                    1.0
                };
                (s, style.baseline_y, base_advance * s, None)
            };

        if (upem_ratio - 1.0).abs() > 1e-9
            || (scale - 1.0).abs() > 1e-9
            || baseline_shift.abs() > 1e-9
        {
            outline = transform_outline(&outline, upem_ratio, scale, center, baseline_shift);
        }

        let glyph = cleanup_outline(
            &outline,
            GlyphProvenance::NotoFallback,
            MetricsPolicy::PreserveMetrics {
                advance_width: final_advance,
            },
            cleanup_config,
        )?;
        let source = FallbackGlyphSource {
            codepoint: ch,
            slot,
            family_name: slot.asset_name().to_string(),
            advance_width: final_advance,
            scale,
            baseline_shift,
        };
        Ok((glyph, source))
    }
}

fn is_box_drawing(ch: char) -> bool {
    matches!(ch as u32, 0x2500..=0x257F)
}

fn outline_bbox(outline: &RawOutline) -> Option<BBox> {
    outline
        .contours
        .iter()
        .filter_map(CubicContour::bbox)
        .reduce(BBox::union)
}

fn transform_outline(
    outline: &RawOutline,
    upem_ratio: f64,
    scale: f64,
    center: Option<(f64, f64)>,
    baseline_shift: f64,
) -> RawOutline {
    let map_pt = |p: Point| {
        let sx = p.x * upem_ratio;
        let sy = p.y * upem_ratio;
        if let Some((cx, cy)) = center {
            Point::new(cx + (sx - cx) * scale, cy + (sy - cy) * scale + baseline_shift)
        } else {
            Point::new(sx * scale, sy * scale + baseline_shift)
        }
    };
    let contours = outline
        .contours
        .iter()
        .map(|c| {
            CubicContour::new(
                c.segments
                    .iter()
                    .map(|s| CubicSegment::new(map_pt(s.p0), map_pt(s.p1), map_pt(s.p2), map_pt(s.p3)))
                    .collect(),
            )
        })
        .collect();
    RawOutline::new(
        outline.codepoint,
        contours,
        outline.fill_rule,
        outline.advance_width.map(|w| {
            if center.is_some() {
                w * upem_ratio
            } else {
                w * upem_ratio * scale
            }
        }),
    )
}

fn load_paths_from_manifest(
    dir: &Path,
    manifest_path: &Path,
) -> TtfResult<BTreeMap<NotoFontSlot, std::path::PathBuf>> {
    let text = fs::read_to_string(manifest_path)?;
    let manifest: NotoPinManifest = serde_json::from_str(&text)
        .map_err(|e| TtfError::MissingFallbackAsset(format!("invalid noto-manifest.json: {e}")))?;
    let mut map = BTreeMap::new();
    for slot in NotoFontSlot::ALL {
        if let Some(rel) = manifest.filename_for(slot) {
            map.insert(slot, dir.join(rel));
        }
    }
    Ok(map)
}

fn discover_noto_paths(dir: &Path) -> TtfResult<BTreeMap<NotoFontSlot, std::path::PathBuf>> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir)? {
        let path = entry?.path();
        if !path.is_file() {
            continue;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(str::to_ascii_lowercase);
        if !matches!(ext.as_deref(), Some("ttf" | "otf")) {
            continue;
        }
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
            let norm: String = stem
                .chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .map(|c| c.to_ascii_lowercase())
                .collect();
            entries.push((norm, path));
        }
    }
    entries.sort_by(|a, b| a.0.cmp(&b.0));

    let mut map = BTreeMap::new();
    for (norm, path) in entries {
        let slot = if norm.starts_with("notoserifsc") {
            Some(NotoFontSlot::SerifSc)
        } else if norm.starts_with("notosanssc") {
            Some(NotoFontSlot::SansSc)
        } else if norm.starts_with("notosanssymbols") {
            Some(NotoFontSlot::Symbols)
        } else if norm.starts_with("notosansmath") {
            Some(NotoFontSlot::Math)
        } else if norm.starts_with("notoserif") {
            Some(NotoFontSlot::Serif)
        } else if norm.starts_with("notosans") {
            Some(NotoFontSlot::Sans)
        } else {
            None
        };
        if let Some(s) = slot {
            map.entry(s).or_insert(path);
        }
    }
    Ok(map)
}

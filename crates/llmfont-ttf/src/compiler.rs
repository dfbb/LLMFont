use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use font_types::{Fixed, LongDateTime, NameId, Tag, Version16Dot16};
use llmfont_core::{
    CanonicalGlyph, GlyphProvenance, TargetCharset, CANONICAL_ASCENDER, CANONICAL_DESCENDER,
    CANONICAL_UPEM,
};
use llmfont_pathops::CleanupConfig;
use read_fonts::tables::glyf::CurvePoint;
use serde::{Deserialize, Serialize};
use write_fonts::tables::cmap::{Cmap, CmapSubtable, EncodingRecord, PlatformId, SequentialMapGroup};
use write_fonts::tables::glyf::{
    Bbox as WfBbox, Contour as WfContour, Glyph, GlyfLocaBuilder, SimpleGlyph,
};
use write_fonts::tables::head::{Flags as HeadFlags, Head};
use write_fonts::tables::hhea::Hhea;
use write_fonts::tables::hmtx::{Hmtx, LongMetric};
use write_fonts::tables::maxp::Maxp;
use write_fonts::tables::name::{Name, NameRecord};
use write_fonts::tables::os2::{Os2, SelectionFlags};
use write_fonts::tables::post::Post;
use write_fonts::FontBuilder;

use crate::cu2qu::{convert_glyph_to_quad, QuadContour};
use crate::error::{TtfError, TtfResult};
use crate::noto::{FallbackGlyphSource, NotoBundle, StylePairing, TargetStyleMetrics};
use crate::quantized_outline::READBACK_CU2QU_SLACK;
use crate::verify::{verify_ttf_bytes, verify_ttf_file, ReadbackExpectations, ReadbackReport};

static TMP_FILE_COUNTER: AtomicUsize = AtomicUsize::new(0);

const UNICODE_BMP_ENCODING: u16 = 3;
const UNICODE_FULL_ENCODING: u16 = 4;
const WINDOWS_BMP_ENCODING: u16 = 1;
const WINDOWS_FULL_ENCODING: u16 = 10;
const LANG_EN_US: u16 = 0x0409;
const LANG_ZH_CN: u16 = 0x0804;

/// Metadata written into the TrueType `name`, `head`, and `OS/2` tables.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FontMetadata {
    pub family_en: String,
    pub family_zh: Option<String>,
    pub style_en: String,
    pub style_zh: Option<String>,
    pub version: String,
    pub version_number: f64,
    pub unique_id: Option<String>,
    pub postscript_name: Option<String>,
    pub copyright: String,
    pub license: String,
    pub license_url: Option<String>,
    pub vendor_id: [u8; 4],
    pub weight_class: u16,
}

impl Default for FontMetadata {
    fn default() -> Self {
        Self {
            family_en: "LLMFont".into(),
            family_zh: None,
            style_en: "Regular".into(),
            style_zh: Some("常规体".into()),
            version: "1.000".into(),
            version_number: 1.0,
            unique_id: None,
            postscript_name: None,
            copyright: "Generated with LLMFont".into(),
            license: "Fallback symbols derived from Noto Fonts under SIL Open Font License 1.1 (OFL-1.1).".into(),
            license_url: Some("https://openfontlicense.org".into()),
            vendor_id: *b"LLMF",
            weight_class: 400,
        }
    }
}

/// Output format of the TrueType `post` table.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum PostTableFormat {
    #[default]
    Version3,
    Version2,
}

/// Compilation options controlling `cu2qu`, metadata, PUA aliases, and read-back verification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CompileOptions {
    pub metadata: FontMetadata,
    pub post_format: PostTableFormat,
    pub include_legacy_pua_aliases: bool,
    pub cu2qu_max_error: f64,
    pub verify_readback: bool,
    pub sample_iou_threshold: f64,
    pub sample_raster_size: u32,
    #[serde(default)]
    pub confirmed_sample_codepoints: Option<Vec<char>>,
    #[serde(default)]
    pub fallback_sources: Vec<FallbackGlyphSource>,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            metadata: FontMetadata::default(),
            post_format: PostTableFormat::Version3,
            include_legacy_pua_aliases: true,
            cu2qu_max_error: 1.0,
            verify_readback: true,
            sample_iou_threshold: 0.95,
            sample_raster_size: 128,
            confirmed_sample_codepoints: None,
            fallback_sources: Vec::new(),
        }
    }
}

/// High-level delivery options controlling metadata, Noto pairing, subset policy,
/// cleanup, `cu2qu`, and binary read-back verification.
///
/// The CP936 euro flag (`963` vs `964` Fallback Symbols) is derived directly from
/// the supplied `TargetCharset` so it cannot drift from compiled coverage.
#[derive(Debug, Clone, PartialEq)]
pub struct DeliveryOptions {
    pub metadata: FontMetadata,
    pub post_format: PostTableFormat,
    pub include_legacy_pua_aliases: bool,
    pub noto_pairing: Option<StylePairing>,
    pub allow_subset: bool,
    pub cleanup_config: CleanupConfig,
    pub cu2qu_max_error: f64,
    pub verify_readback: bool,
    pub sample_iou_threshold: f64,
    pub sample_raster_size: u32,
}

impl Default for DeliveryOptions {
    fn default() -> Self {
        Self {
            metadata: FontMetadata::default(),
            post_format: PostTableFormat::Version3,
            include_legacy_pua_aliases: true,
            noto_pairing: None,
            allow_subset: false,
            cleanup_config: CleanupConfig::default(),
            cu2qu_max_error: 1.0,
            verify_readback: true,
            sample_iou_threshold: 0.95,
            sample_raster_size: 128,
        }
    }
}

/// Compiled `.ttf` binary alongside structural summary and verification report.
#[derive(Debug, Clone)]
pub struct CompiledFont {
    pub bytes: Vec<u8>,
    pub num_glyphs: u16,
    pub loca_format: u8,
    pub cmap_count: usize,
    pub max_cu2qu_error: f64,
    pub glyph_id_map: BTreeMap<char, u16>,
    pub fallback_sources: Vec<FallbackGlyphSource>,
    pub report: ReadbackReport,
}

/// Assemble Han glyphs, style-matched Noto Fallback Symbols, provenance checks,
/// `cu2qu` conversion, TrueType compilation, and read-back verification into bytes.
///
/// `confirmed_sample_codepoints` is required (non-optional); pass an empty set
/// only when the workspace genuinely contains zero Sample Glyphs.
pub fn deliver_ttf_bytes(
    han_glyphs: &[CanonicalGlyph],
    confirmed_sample_codepoints: &BTreeSet<char>,
    noto_bundle: &NotoBundle,
    charset: &TargetCharset,
    options: &DeliveryOptions,
) -> TtfResult<CompiledFont> {
    deliver_inner(
        han_glyphs,
        confirmed_sample_codepoints,
        noto_bundle,
        charset,
        options,
        None,
    )
}

/// Assemble and atomically deliver a verified `.ttf` file via sibling temp file,
/// on-disk `verify_ttf_file`, and atomic rename (cleaning the temp file on error).
///
/// `confirmed_sample_codepoints` is required (non-optional); pass an empty set
/// only when the workspace genuinely contains zero Sample Glyphs.
pub fn deliver_ttf_to_file(
    path: impl AsRef<Path>,
    han_glyphs: &[CanonicalGlyph],
    confirmed_sample_codepoints: &BTreeSet<char>,
    noto_bundle: &NotoBundle,
    charset: &TargetCharset,
    options: &DeliveryOptions,
) -> TtfResult<CompiledFont> {
    deliver_inner(
        han_glyphs,
        confirmed_sample_codepoints,
        noto_bundle,
        charset,
        options,
        Some(path.as_ref()),
    )
}

fn deliver_inner(
    han_glyphs: &[CanonicalGlyph],
    confirmed_sample_codepoints: &BTreeSet<char>,
    noto_bundle: &NotoBundle,
    charset: &TargetCharset,
    options: &DeliveryOptions,
    write_path: Option<&Path>,
) -> TtfResult<CompiledFont> {
    let mut compile_opts = CompileOptions {
        metadata: options.metadata.clone(),
        post_format: options.post_format,
        include_legacy_pua_aliases: options.include_legacy_pua_aliases,
        cu2qu_max_error: options.cu2qu_max_error,
        verify_readback: options.verify_readback,
        sample_iou_threshold: options.sample_iou_threshold,
        sample_raster_size: options.sample_raster_size,
        confirmed_sample_codepoints: Some(confirmed_sample_codepoints.iter().copied().collect()),
        fallback_sources: Vec::new(),
    };
    validate_options(&compile_opts)?;

    if han_glyphs.is_empty() {
        return Err(TtfError::Build(
            "cannot deliver font with zero Han glyphs".into(),
        ));
    }

    let mut han_cps = HashSet::with_capacity(han_glyphs.len());
    let mut actual_samples = BTreeSet::new();
    for g in han_glyphs {
        let ch = g.codepoint();
        if charset.is_han(ch) && matches!(g.provenance(), GlyphProvenance::NotoFallback) {
            return Err(TtfError::HanNotoForbidden { codepoint: ch });
        }
        if !han_cps.insert(ch) {
            return Err(TtfError::DuplicateCodepoint { codepoint: ch });
        }
        if matches!(g.provenance(), GlyphProvenance::SampleGlyph { .. }) {
            actual_samples.insert(ch);
        }
    }

    if !options.allow_subset {
        for &ch in charset.han_chars() {
            if !han_cps.contains(&ch) {
                return Err(TtfError::MissingCodepoint { codepoint: ch });
            }
        }
    }

    if actual_samples != *confirmed_sample_codepoints {
        return Err(TtfError::Verification(format!(
            "Sample Glyph identity mismatch: expected {} confirmed sample(s), found {}",
            confirmed_sample_codepoints.len(),
            actual_samples.len()
        )));
    }

    let style_metrics = if han_glyphs.iter().any(|g| !g.contours().is_empty()) {
        TargetStyleMetrics::from_han_glyphs(han_glyphs)?
    } else {
        TargetStyleMetrics::default_1000_upm()
    };
    let pairing = options.noto_pairing.unwrap_or_else(|| noto_bundle.pairing());
    let (fallback_glyphs, fallback_sources) = noto_bundle.materialize_fallbacks_with_pairing(
        pairing,
        charset,
        &style_metrics,
        &options.cleanup_config,
    )?;

    let mut all_glyphs = Vec::with_capacity(han_glyphs.len() + fallback_glyphs.len());
    all_glyphs.extend(han_glyphs.iter().cloned());
    all_glyphs.extend(fallback_glyphs);

    compile_opts.fallback_sources = fallback_sources;
    compile_inner(
        &all_glyphs,
        charset,
        &compile_opts,
        !options.allow_subset,
        write_path,
    )
}

/// Compile a complete **Target Charset** (all 21,003 Han Characters + 963/964 Fallback Symbols)
/// into a validated TrueType `.ttf` binary.
pub fn compile_ttf(
    glyphs: &[CanonicalGlyph],
    charset: &TargetCharset,
    options: &CompileOptions,
) -> TtfResult<CompiledFont> {
    compile_inner(glyphs, charset, options, true, None)
}

/// Compile a subset of `CanonicalGlyph`s (for partial/synthetic builds or staged checks)
/// into a validated TrueType `.ttf` binary.
pub fn compile_ttf_subset(
    glyphs: &[CanonicalGlyph],
    charset: &TargetCharset,
    options: &CompileOptions,
) -> TtfResult<CompiledFont> {
    compile_inner(glyphs, charset, options, false, None)
}

/// Compile a subset (or full set when all Target Charset glyphs are supplied) atomically
/// to `path`, then re-read and verify the written file directly from disk.
pub fn compile_and_write_ttf(
    path: impl AsRef<Path>,
    glyphs: &[CanonicalGlyph],
    charset: &TargetCharset,
    options: &CompileOptions,
) -> TtfResult<CompiledFont> {
    let require_full = glyphs.len() >= charset.han_chars().len() + charset.fallback_chars().len();
    compile_inner(glyphs, charset, options, require_full, Some(path.as_ref()))
}

fn compile_inner(
    glyphs: &[CanonicalGlyph],
    charset: &TargetCharset,
    options: &CompileOptions,
    require_full_charset: bool,
    write_path: Option<&Path>,
) -> TtfResult<CompiledFont> {
    validate_options(options)?;

    // Deduplicate check and deterministic codepoint ordering (maximizes cmap Format 4 compression).
    let mut by_cp: BTreeMap<char, &CanonicalGlyph> = BTreeMap::new();
    for g in glyphs {
        if charset.is_han(g.codepoint())
            && matches!(g.provenance(), llmfont_core::GlyphProvenance::NotoFallback)
        {
            return Err(TtfError::HanNotoForbidden {
                codepoint: g.codepoint(),
            });
        }
        if by_cp.insert(g.codepoint(), g).is_some() {
            return Err(TtfError::DuplicateCodepoint {
                codepoint: g.codepoint(),
            });
        }
    }

    if require_full_charset {
        for &ch in charset.han_chars() {
            if !by_cp.contains_key(&ch) {
                return Err(TtfError::MissingCodepoint { codepoint: ch });
            }
        }
        for &ch in charset.fallback_chars() {
            if !by_cp.contains_key(&ch) {
                return Err(TtfError::MissingCodepoint { codepoint: ch });
            }
        }
    }

    let total_glyphs = 1usize + by_cp.len();
    if total_glyphs > u16::MAX as usize {
        return Err(TtfError::Build(format!(
            "glyph count {total_glyphs} exceeds TrueType u16 limit (65535)"
        )));
    }

    let mut glyf_loca = GlyfLocaBuilder::new();
    let mut hmtx_metrics = Vec::with_capacity(total_glyphs);
    let mut glyph_names = Vec::with_capacity(total_glyphs);
    let mut glyph_id_map = BTreeMap::new();

    let mut max_points: usize = 0;
    let mut max_contours: usize = 0;
    let mut global_x_min = i16::MAX;
    let mut global_y_min = i16::MAX;
    let mut global_x_max = i16::MIN;
    let mut global_y_max = i16::MIN;
    let mut has_non_empty = false;

    let mut adv_max: u16 = 0;
    let mut min_lsb = i16::MAX;
    let mut min_rsb = i16::MAX;
    let mut x_max_extent = i16::MIN;
    let mut adv_sum: u64 = 0;
    let mut adv_count: u64 = 0;
    let mut max_cu2qu_error = 0.0_f64;

    // gid 0: hollow .notdef box (CW outer, CCW inner).
    let notdef = build_notdef_glyph();
    let notdef_bbox = notdef.bbox;
    max_points = max_points.max(8);
    max_contours = max_contours.max(2);
    update_global_bounds(
        notdef_bbox,
        550,
        &mut has_non_empty,
        &mut global_x_min,
        &mut global_y_min,
        &mut global_x_max,
        &mut global_y_max,
        &mut min_lsb,
        &mut min_rsb,
        &mut x_max_extent,
    );
    adv_max = adv_max.max(550);
    glyf_loca
        .add_glyph(&Glyph::Simple(notdef))
        .map_err(|e| TtfError::Build(format!("failed to encode .notdef: {e}")))?;
    hmtx_metrics.push(LongMetric::new(550, notdef_bbox.x_min));
    glyph_names.push(".notdef".to_string());

    let mut space_codepoints = Vec::new();
    let mut non_space_codepoints = Vec::new();
    let mut proven_quads = options.verify_readback.then(HashMap::new);
    let mut has_ascii = false;
    let mut has_cjk = false;
    let mut has_plane2 = false;

    for (idx, (&ch, &glyph)) in by_cp.iter().enumerate() {
        let gid = u16::try_from(idx + 1).expect("total_glyphs validated <= u16::MAX");
        let is_space = charset.is_space(ch) || ch == ' ' || ch == '\u{3000}';
        let adv_f = glyph.advance_width();
        if !adv_f.is_finite() || adv_f < 0.0 || adv_f > f64::from(u16::MAX) {
            return Err(TtfError::Build(format!(
                "invalid advance_width {adv_f} for U+{:04X}",
                ch as u32
            )));
        }
        let adv = adv_f.round() as u16;
        if is_space && adv == 0 {
            return Err(TtfError::Build(format!(
                "space glyph U+{:04X} must have positive advance_width",
                ch as u32
            )));
        }
        if !is_space && glyph.contours().is_empty() {
            return Err(TtfError::EmptyGlyphOutline { codepoint: ch });
        }

        if (ch as u32) <= 0x7F {
            has_ascii = true;
        }
        if (0x4E00..=0x9FFF).contains(&(ch as u32)) {
            has_cjk = true;
        }
        if (ch as u32) >= 0x20000 {
            has_plane2 = true;
        }

        let (ttf_glyph, lsb) = if glyph.contours().is_empty() {
            space_codepoints.push(ch);
            (Glyph::Empty, 0i16)
        } else {
            non_space_codepoints.push(ch);
            let qg = convert_glyph_to_quad(glyph, options.cu2qu_max_error)?;
            max_cu2qu_error = max_cu2qu_error.max(qg.max_error);
            let sg = simple_glyph_from_quad_contours(&qg.contours)?;
            if let Some(ref mut map) = proven_quads {
                map.insert(ch, qg);
            }
            let pts: usize = sg.contours.iter().map(|c| c.len()).sum();
            max_points = max_points.max(pts);
            max_contours = max_contours.max(sg.contours.len());
            let bb = sg.bbox;
            update_global_bounds(
                bb,
                adv,
                &mut has_non_empty,
                &mut global_x_min,
                &mut global_y_min,
                &mut global_x_max,
                &mut global_y_max,
                &mut min_lsb,
                &mut min_rsb,
                &mut x_max_extent,
            );
            adv_sum += u64::from(adv);
            adv_count += 1;
            (Glyph::Simple(sg), bb.x_min)
        };

        adv_max = adv_max.max(adv);
        glyf_loca
            .add_glyph(&ttf_glyph)
            .map_err(|e| TtfError::Build(format!("failed to encode U+{:04X}: {e}", ch as u32)))?;
        hmtx_metrics.push(LongMetric::new(adv, lsb));
        glyph_names.push(format_glyph_name(ch));
        glyph_id_map.insert(ch, gid);
    }

    if !has_non_empty {
        global_x_min = 0;
        global_y_min = 0;
        global_x_max = 0;
        global_y_max = 0;
        min_lsb = 0;
        min_rsb = 0;
        x_max_extent = 0;
    }

    // Build cmap mappings including optional legacy PUA aliases pointing to the exact same gid.
    let mut cmap_map: BTreeMap<char, u16> = glyph_id_map.clone();
    let mut applied_pua_aliases = Vec::new();
    if options.include_legacy_pua_aliases {
        let seen_pua: HashSet<char> = charset.legacy_pua_aliases().iter().map(|m| m.legacy_pua).collect();
        for mapping in charset.legacy_pua_aliases() {
            if let Some(&target_gid) = glyph_id_map.get(&mapping.gb18030_2022) {
                if seen_pua.contains(&mapping.legacy_pua) {
                    cmap_map.insert(mapping.legacy_pua, target_gid);
                    applied_pua_aliases.push((mapping.legacy_pua, mapping.gb18030_2022));
                }
            }
        }
    }

    let mappings: Vec<(char, u16)> = cmap_map.iter().map(|(&c, &g)| (c, g)).collect();
    let cmap = build_cmap(&mappings)?;

    let (glyf, loca, loca_format_enum) = glyf_loca.build();
    let loca_format = loca_format_enum as u8;
    let num_glyphs = total_glyphs as u16;

    let ascender = CANONICAL_ASCENDER as i16;
    let descender = CANONICAL_DESCENDER as i16;
    // Deterministic OpenType LongDateTime: 2026-01-01T00:00:00Z (seconds since 1904-01-01T00:00:00Z).
    const DETERMINISTIC_HEAD_TIMESTAMP: i64 = 3_850_070_400;
    let head = Head {
        font_revision: Fixed::from_f64(options.metadata.version_number),
        checksum_adjustment: 0,
        magic_number: 0x5F0F_3CF5,
        flags: HeadFlags::BASELINE_AT_Y_0 | HeadFlags::LSB_AT_X_0,
        units_per_em: CANONICAL_UPEM as u16,
        created: LongDateTime::new(DETERMINISTIC_HEAD_TIMESTAMP),
        modified: LongDateTime::new(DETERMINISTIC_HEAD_TIMESTAMP),
        x_min: global_x_min,
        y_min: global_y_min,
        x_max: global_x_max,
        y_max: global_y_max,
        mac_style: Default::default(),
        lowest_rec_ppem: 8,
        font_direction_hint: 2,
        index_to_loc_format: i16::from(loca_format),
    };

    let hhea = Hhea {
        ascender: ascender.into(),
        descender: descender.into(),
        line_gap: 0.into(),
        advance_width_max: adv_max.into(),
        min_left_side_bearing: min_lsb.into(),
        min_right_side_bearing: min_rsb.into(),
        x_max_extent: x_max_extent.into(),
        caret_slope_rise: 1,
        caret_slope_run: 0,
        caret_offset: 0,
        number_of_h_metrics: num_glyphs,
    };

    let maxp = Maxp {
        num_glyphs,
        max_points: Some(u16::try_from(max_points).map_err(|_| TtfError::Build("max_points overflow".into()))?),
        max_contours: Some(u16::try_from(max_contours).map_err(|_| TtfError::Build("max_contours overflow".into()))?),
        max_composite_points: Some(0),
        max_composite_contours: Some(0),
        max_zones: Some(2),
        max_twilight_points: Some(0),
        max_storage: Some(0),
        max_function_defs: Some(0),
        max_instruction_defs: Some(0),
        max_stack_elements: Some(0),
        max_size_of_instructions: Some(0),
        max_component_elements: Some(0),
        max_component_depth: Some(0),
    };

    let avg_width = adv_sum
        .checked_div(adv_count)
        .map_or(500, |v| v.clamp(1, i16::MAX as u64) as i16);
    let first_bmp = mappings
        .iter()
        .map(|(c, _)| *c as u32)
        .filter(|&cp| cp <= 0xFFFF)
        .min()
        .unwrap_or(0) as u16;
    let last_bmp = mappings
        .iter()
        .map(|(c, _)| *c as u32)
        .filter(|&cp| cp <= 0xFFFF)
        .max()
        .unwrap_or(0) as u16;
    let win_ascent = (CANONICAL_ASCENDER as u16).max(global_y_max.max(0) as u16);
    let win_descent = ((-CANONICAL_DESCENDER) as u16).max((-global_y_min.min(0)) as u16);
    let mut ur1 = 0u32;
    if has_ascii {
        ur1 |= 1; // Basic Latin
    }
    let mut ur2 = 0u32;
    if has_plane2 {
        ur2 |= 1 << (57 - 32); // Non-Plane 0
    }
    if has_cjk {
        ur2 |= 1 << (59 - 32); // CJK Unified Ideographs
    }
    let os2 = Os2 {
        x_avg_char_width: avg_width,
        us_weight_class: options.metadata.weight_class,
        us_width_class: 5,
        fs_type: 0,
        y_subscript_x_size: 650,
        y_subscript_y_size: 600,
        y_subscript_x_offset: 0,
        y_subscript_y_offset: 75,
        y_superscript_x_size: 650,
        y_superscript_y_size: 600,
        y_superscript_x_offset: 0,
        y_superscript_y_offset: 350,
        y_strikeout_size: 50,
        y_strikeout_position: 260,
        s_family_class: 0,
        panose_10: [0; 10],
        ul_unicode_range_1: ur1,
        ul_unicode_range_2: ur2,
        ul_unicode_range_3: 0,
        ul_unicode_range_4: 0,
        ach_vend_id: Tag::new(&options.metadata.vendor_id),
        fs_selection: SelectionFlags::REGULAR | SelectionFlags::USE_TYPO_METRICS,
        us_first_char_index: first_bmp,
        us_last_char_index: last_bmp,
        s_typo_ascender: ascender,
        s_typo_descender: descender,
        s_typo_line_gap: 0,
        us_win_ascent: win_ascent,
        us_win_descent: win_descent,
        ul_code_page_range_1: Some(1 | (1 << 18)), // Latin 1 + GBK
        ul_code_page_range_2: Some(0),
        sx_height: Some(500),
        s_cap_height: Some(700),
        us_default_char: Some(0),
        us_break_char: Some(32),
        us_max_context: Some(0),
        us_lower_optical_point_size: None,
        us_upper_optical_point_size: None,
    };

    let hmtx = Hmtx::new(hmtx_metrics, Vec::new());
    let name = build_name_table(&options.metadata);
    let post = match options.post_format {
        PostTableFormat::Version3 => Post {
            version: Version16Dot16::VERSION_3_0,
            underline_position: (-100).into(),
            underline_thickness: 50.into(),
            ..Post::default()
        },
        PostTableFormat::Version2 => {
            let mut p = Post::new_v2(glyph_names.iter().map(String::as_str));
            p.underline_position = (-100).into();
            p.underline_thickness = 50.into();
            p
        }
    };

    let mut builder = FontBuilder::new();
    builder.add_table(&head).map_err(|e| TtfError::Build(e.to_string()))?;
    builder.add_table(&hhea).map_err(|e| TtfError::Build(e.to_string()))?;
    builder.add_table(&maxp).map_err(|e| TtfError::Build(e.to_string()))?;
    builder.add_table(&os2).map_err(|e| TtfError::Build(e.to_string()))?;
    builder.add_table(&hmtx).map_err(|e| TtfError::Build(e.to_string()))?;
    builder.add_table(&cmap).map_err(|e| TtfError::Build(e.to_string()))?;
    builder.add_table(&loca).map_err(|e| TtfError::Build(e.to_string()))?;
    builder.add_table(&glyf).map_err(|e| TtfError::Build(e.to_string()))?;
    builder.add_table(&name).map_err(|e| TtfError::Build(e.to_string()))?;
    builder.add_table(&post).map_err(|e| TtfError::Build(e.to_string()))?;
    let bytes = builder.build();

    // Write to a sibling temp file and complete read-back verification before replacing `target_path`.
    let tmp_path = match write_path {
        Some(target_path) => Some(write_temp_file(target_path, &bytes)?),
        None => None,
    };

    let report = if options.verify_readback {
        let expectations = ReadbackExpectations {
            expected_codepoints: by_cp.keys().copied().collect(),
            legacy_pua_aliases: applied_pua_aliases,
            space_codepoints,
            non_space_codepoints,
            original_glyphs: by_cp.values().map(|g| (*g).clone()).collect(),
            expected_sample_codepoints: options.confirmed_sample_codepoints.clone(),
            max_cu2qu_error: options.cu2qu_max_error + READBACK_CU2QU_SLACK,
            sample_iou_threshold: options.sample_iou_threshold,
            sample_raster_size: options.sample_raster_size,
            check_winding_and_intersections: true,
            proven_quads,
        };
        let verified = match tmp_path.as_deref() {
            Some(tmp) => verify_ttf_file(tmp, &expectations),
            None => verify_ttf_bytes(&bytes, &expectations),
        };
        match verified {
            Ok(rep) => rep,
            Err(err) => {
                if let Some(tmp) = tmp_path.as_deref() {
                    let _ = fs::remove_file(tmp);
                }
                return Err(err);
            }
        }
    } else {
        ReadbackReport {
            num_glyphs,
            upem: CANONICAL_UPEM as u16,
            loca_format,
            cmap_format4_count: mappings.iter().filter(|(c, _)| (*c as u32) <= 0xFFFF).count(),
            cmap_format12_count: mappings.len(),
            verified_codepoints: 0,
            verified_samples: 0,
            min_sample_iou: None,
            max_cu2qu_error,
            checksum_valid: false,
        }
    };

    if let (Some(tmp), Some(target_path)) = (tmp_path.as_deref(), write_path) {
        if let Err(err) = fs::rename(tmp, target_path) {
            let _ = fs::remove_file(tmp);
            return Err(err.into());
        }
    }

    Ok(CompiledFont {
        bytes,
        num_glyphs,
        loca_format,
        cmap_count: cmap_map.len(),
        max_cu2qu_error,
        glyph_id_map,
        fallback_sources: options.fallback_sources.clone(),
        report,
    })
}

fn validate_options(options: &CompileOptions) -> TtfResult<()> {
    let m = &options.metadata;
    if m.family_en.trim().is_empty() {
        return Err(TtfError::InvalidMetadata("family_en must not be empty".into()));
    }
    if m.style_en.trim().is_empty() {
        return Err(TtfError::InvalidMetadata("style_en must not be empty".into()));
    }
    if m.version.trim().is_empty() {
        return Err(TtfError::InvalidMetadata("version must not be empty".into()));
    }
    if !m.version_number.is_finite() || m.version_number <= 0.0 {
        return Err(TtfError::InvalidMetadata(format!(
            "version_number must be finite and > 0, got {}",
            m.version_number
        )));
    }
    if !(1..=1000).contains(&m.weight_class) {
        return Err(TtfError::InvalidMetadata(format!(
            "weight_class must be in 1..=1000, got {}",
            m.weight_class
        )));
    }
    if !options.cu2qu_max_error.is_finite() || options.cu2qu_max_error <= 0.0 {
        return Err(TtfError::InvalidMetadata(format!(
            "cu2qu_max_error must be finite and > 0, got {}",
            options.cu2qu_max_error
        )));
    }
    Ok(())
}

fn build_notdef_glyph() -> SimpleGlyph {
    let outer = WfContour::from(vec![
        CurvePoint::on_curve(100, 0),
        CurvePoint::on_curve(100, 700),
        CurvePoint::on_curve(450, 700),
        CurvePoint::on_curve(450, 0),
    ]);
    let inner = WfContour::from(vec![
        CurvePoint::on_curve(150, 50),
        CurvePoint::on_curve(400, 50),
        CurvePoint::on_curve(400, 650),
        CurvePoint::on_curve(150, 650),
    ]);
    let mut sg = SimpleGlyph {
        bbox: WfBbox::default(),
        contours: vec![outer, inner],
        instructions: Vec::new(),
    };
    sg.recompute_bounding_box();
    sg
}

fn simple_glyph_from_quad_contours(contours: &[QuadContour]) -> TtfResult<SimpleGlyph> {
    let wf_contours: Vec<WfContour> = contours
        .iter()
        .map(|c| {
            WfContour::from(
                c.points
                    .iter()
                    .map(|p| CurvePoint {
                        x: p.x,
                        y: p.y,
                        on_curve: p.on_curve,
                    })
                    .collect::<Vec<_>>(),
            )
        })
        .collect();
    let mut sg = SimpleGlyph {
        bbox: WfBbox::default(),
        contours: wf_contours,
        instructions: Vec::new(),
    };
    sg.recompute_bounding_box();
    Ok(sg)
}

#[allow(clippy::too_many_arguments)]
fn update_global_bounds(
    bb: WfBbox,
    adv: u16,
    has_non_empty: &mut bool,
    gx0: &mut i16,
    gy0: &mut i16,
    gx1: &mut i16,
    gy1: &mut i16,
    min_lsb: &mut i16,
    min_rsb: &mut i16,
    x_max_extent: &mut i16,
) {
    *has_non_empty = true;
    *gx0 = (*gx0).min(bb.x_min);
    *gy0 = (*gy0).min(bb.y_min);
    *gx1 = (*gx1).max(bb.x_max);
    *gy1 = (*gy1).max(bb.y_max);
    *min_lsb = (*min_lsb).min(bb.x_min);
    let rsb = (i32::from(adv) - i32::from(bb.x_max)).clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
    *min_rsb = (*min_rsb).min(rsb);
    *x_max_extent = (*x_max_extent).max(bb.x_max);
}

fn build_cmap(sorted_mappings: &[(char, u16)]) -> TtfResult<Cmap> {
    let mut records = Vec::with_capacity(4);

    let bmp: Vec<(char, u16)> = sorted_mappings
        .iter()
        .copied()
        .filter(|(c, _)| (*c as u32) <= 0xFFFF)
        .collect();
    if !bmp.is_empty() {
        let f4 = build_cmap_format_4(&bmp)?;
        records.push(EncodingRecord::new(
            PlatformId::Unicode,
            UNICODE_BMP_ENCODING,
            f4.clone(),
        ));
        records.push(EncodingRecord::new(
            PlatformId::Windows,
            WINDOWS_BMP_ENCODING,
            f4,
        ));
    }

    let f12 = build_cmap_format_12(sorted_mappings);
    records.push(EncodingRecord::new(
        PlatformId::Unicode,
        UNICODE_FULL_ENCODING,
        f12.clone(),
    ));
    records.push(EncodingRecord::new(
        PlatformId::Windows,
        WINDOWS_FULL_ENCODING,
        f12,
    ));

    // Encoding records are ordered by (platform_id, encoding_id): (0,3), (0,4), (3,1), (3,10).
    records.sort_by_key(|r| (r.platform_id, r.encoding_id));
    Ok(Cmap::new(records))
}

fn build_cmap_format_4(bmp: &[(char, u16)]) -> TtfResult<CmapSubtable> {
    // Group consecutive codepoints with constant (gid - cp) delta so Format 4 stays minimal.
    let mut start_code = Vec::new();
    let mut end_code = Vec::new();
    let mut id_delta = Vec::new();
    let mut id_range_offsets = Vec::new();
    let glyph_id_array = Vec::new();

    let mut seg_start = bmp[0].0 as u32;
    let mut seg_end = seg_start;
    let mut seg_delta = i32::from(bmp[0].1) - seg_start as i32;

    for &(ch, gid) in &bmp[1..] {
        let cp = ch as u32;
        let delta = i32::from(gid) - cp as i32;
        if cp == seg_end + 1 && delta == seg_delta {
            seg_end = cp;
        } else {
            push_f4_segment(
                seg_start,
                seg_end,
                seg_delta,
                &mut start_code,
                &mut end_code,
                &mut id_delta,
                &mut id_range_offsets,
            );
            seg_start = cp;
            seg_end = cp;
            seg_delta = delta;
        }
    }
    push_f4_segment(
        seg_start,
        seg_end,
        seg_delta,
        &mut start_code,
        &mut end_code,
        &mut id_delta,
        &mut id_range_offsets,
    );

    // Mandatory terminating segment.
    start_code.push(0xFFFF);
    end_code.push(0xFFFF);
    id_delta.push(1);
    id_range_offsets.push(0);

    let subtable_len = 16usize + start_code.len() * 8;
    if subtable_len > u16::MAX as usize {
        return Err(TtfError::Build(format!(
            "cmap Format 4 subtable size {subtable_len} exceeds 16-bit limit (65535)"
        )));
    }

    Ok(CmapSubtable::format_4(
        0,
        end_code,
        start_code,
        id_delta,
        id_range_offsets,
        glyph_id_array,
    ))
}

fn push_f4_segment(
    start: u32,
    end: u32,
    delta: i32,
    start_code: &mut Vec<u16>,
    end_code: &mut Vec<u16>,
    id_delta: &mut Vec<i16>,
    id_range_offsets: &mut Vec<u16>,
) {
    start_code.push(start as u16);
    end_code.push(end as u16);
    let wrapped = delta.rem_euclid(0x10000) as u16 as i16;
    id_delta.push(wrapped);
    id_range_offsets.push(0);
}

fn build_cmap_format_12(sorted_mappings: &[(char, u16)]) -> CmapSubtable {
    let mut groups = Vec::new();
    if let Some(&(first_ch, first_gid)) = sorted_mappings.first() {
        let mut start_cp = first_ch as u32;
        let mut last_cp = start_cp;
        let mut start_gid = u32::from(first_gid);
        let mut last_gid = start_gid;

        for &(ch, gid) in &sorted_mappings[1..] {
            let cp = ch as u32;
            let g = u32::from(gid);
            if cp == last_cp + 1 && g == last_gid + 1 {
                last_cp = cp;
                last_gid = g;
            } else {
                groups.push(SequentialMapGroup::new(
                    start_cp,
                    last_cp,
                    start_gid,
                ));
                start_cp = cp;
                last_cp = cp;
                start_gid = g;
                last_gid = g;
            }
        }
        groups.push(SequentialMapGroup::new(
            start_cp,
            last_cp,
            start_gid,
        ));
    }
    CmapSubtable::format_12(0, groups)
}

fn build_name_table(meta: &FontMetadata) -> Name {
    let full_en = format!("{} {}", meta.family_en, meta.style_en);
    let ps_name = meta
        .postscript_name
        .clone()
        .unwrap_or_else(|| sanitize_ps_name(&format!("{}-{}", meta.family_en, meta.style_en)));
    let unique_id = meta
        .unique_id
        .clone()
        .unwrap_or_else(|| format!("{};{}", meta.version, ps_name));
    let version_str = if meta.version.starts_with("Version ") {
        meta.version.clone()
    } else {
        format!("Version {}", meta.version)
    };

    let mut records = vec![
        win_name(LANG_EN_US, NameId::COPYRIGHT_NOTICE, &meta.copyright),
        win_name(LANG_EN_US, NameId::FAMILY_NAME, &meta.family_en),
        win_name(LANG_EN_US, NameId::SUBFAMILY_NAME, &meta.style_en),
        win_name(LANG_EN_US, NameId::UNIQUE_ID, &unique_id),
        win_name(LANG_EN_US, NameId::FULL_NAME, &full_en),
        win_name(LANG_EN_US, NameId::VERSION_STRING, &version_str),
        win_name(LANG_EN_US, NameId::POSTSCRIPT_NAME, &ps_name),
        win_name(LANG_EN_US, NameId::LICENSE_DESCRIPTION, &meta.license),
        win_name(LANG_EN_US, NameId::TYPOGRAPHIC_FAMILY_NAME, &meta.family_en),
        win_name(
            LANG_EN_US,
            NameId::TYPOGRAPHIC_SUBFAMILY_NAME,
            &meta.style_en,
        ),
    ];
    if let Some(ref url) = meta.license_url {
        records.push(win_name(LANG_EN_US, NameId::LICENSE_URL, url));
    }

    if let Some(ref family_zh) = meta.family_zh {
        let style_zh = meta.style_zh.as_deref().unwrap_or(&meta.style_en);
        let full_zh = format!("{family_zh} {style_zh}");
        records.push(win_name(LANG_ZH_CN, NameId::FAMILY_NAME, family_zh));
        records.push(win_name(LANG_ZH_CN, NameId::SUBFAMILY_NAME, style_zh));
        records.push(win_name(LANG_ZH_CN, NameId::FULL_NAME, &full_zh));
        records.push(win_name(
            LANG_ZH_CN,
            NameId::TYPOGRAPHIC_FAMILY_NAME,
            family_zh,
        ));
        records.push(win_name(
            LANG_ZH_CN,
            NameId::TYPOGRAPHIC_SUBFAMILY_NAME,
            style_zh,
        ));
    }

    records.sort();
    Name::new(records)
}

fn win_name(lang_id: u16, name_id: NameId, value: &str) -> NameRecord {
    NameRecord::new(
        PlatformId::Windows as u16,
        WINDOWS_BMP_ENCODING,
        lang_id,
        name_id,
        value.to_string().into(),
    )
}

fn sanitize_ps_name(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '-' || *c == '_')
        .take(63)
        .collect();
    if cleaned.is_empty() {
        "LLMFont-Regular".into()
    } else {
        cleaned
    }
}

fn format_glyph_name(ch: char) -> String {
    let cp = ch as u32;
    if cp <= 0xFFFF {
        format!("uni{cp:04X}")
    } else {
        format!("u{cp:05X}")
    }
}

fn write_temp_file(path: &Path, bytes: &[u8]) -> TtfResult<PathBuf> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let id = TMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let fname = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("font.ttf");
    let tmp = path.with_file_name(format!(".{fname}.tmp-{}-{id}", std::process::id()));
    fs::write(&tmp, bytes)?;
    Ok(tmp)
}

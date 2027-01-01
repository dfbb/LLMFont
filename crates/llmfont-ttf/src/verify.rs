use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use font_types::{GlyphId, Tag, Version16Dot16};
use kurbo::{ParamCurve, ParamCurveNearest};
use llmfont_core::{
    rasterize_contours, BBox, CanonicalGlyph, CubicContour, FillRule, GlyphProvenance,
    RasterOptions, TargetCharset, CANONICAL_ASCENDER, CANONICAL_DESCENDER, CANONICAL_UPEM,
};
use llmfont_pathops::{try_find_self_intersections, DEFAULT_MIN_CONTOUR_AREA};
use read_fonts::tables::cmap::CmapSubtable;
use read_fonts::tables::glyf::{Glyph as RfGlyph, SimpleGlyph as RfSimpleGlyph};
use read_fonts::tables::compute_checksum;
use read_fonts::{FontRef, TableProvider};
use serde::{Deserialize, Serialize};
use skrifa::instance::{LocationRef, Size};
use skrifa::outline::{DrawSettings, OutlinePen};
use skrifa::MetadataProvider;

use crate::cu2qu::{decode_quad_contour_to_cubic, QuadPoint};
use crate::error::{TtfError, TtfResult};

const REQUIRED_TABLES: [&[u8; 4]; 10] = [
    b"head", b"hhea", b"maxp", b"OS/2", b"hmtx", b"loca", b"glyf", b"cmap", b"name", b"post",
];
const HEAD_CHECKSUM_MAGIC: u32 = 0xB1B0_AFBA;
const HEAD_MAGIC: u32 = 0x5F0F_3CF5;
const ERROR_SUBDIV_MAX_DEPTH: u32 = 14;
/// Quantization slack added on top of `cu2qu_max_error` when verifying `i16`-rounded `.ttf` outlines.
pub(crate) const READBACK_CU2QU_SLACK: f64 = 1.5;

/// Expected invariants checked during mandatory binary `.ttf` read-back verification.
#[derive(Debug, Clone)]
pub struct ReadbackExpectations {
    pub expected_codepoints: Vec<char>,
    pub legacy_pua_aliases: Vec<(char, char)>,
    pub space_codepoints: Vec<char>,
    pub non_space_codepoints: Vec<char>,
    pub original_glyphs: Vec<CanonicalGlyph>,
    pub expected_sample_codepoints: Option<Vec<char>>,
    pub max_cu2qu_error: f64,
    pub sample_iou_threshold: f64,
    pub sample_raster_size: u32,
    pub check_winding_and_intersections: bool,
}

impl Default for ReadbackExpectations {
    fn default() -> Self {
        Self {
            expected_codepoints: Vec::new(),
            legacy_pua_aliases: Vec::new(),
            space_codepoints: Vec::new(),
            non_space_codepoints: Vec::new(),
            original_glyphs: Vec::new(),
            expected_sample_codepoints: None,
            max_cu2qu_error: 2.5,
            sample_iou_threshold: 0.95,
            sample_raster_size: 128,
            check_winding_and_intersections: true,
        }
    }
}

/// Summary report emitted by binary `.ttf` read-back verification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReadbackReport {
    pub num_glyphs: u16,
    pub upem: u16,
    pub loca_format: u8,
    pub cmap_format4_count: usize,
    pub cmap_format12_count: usize,
    pub verified_codepoints: usize,
    pub verified_samples: usize,
    pub min_sample_iou: Option<f64>,
    pub max_cu2qu_error: f64,
    pub checksum_valid: bool,
}

/// Read a `.ttf` from disk and verify every binary, table, coverage, outline, and Sample Glyph invariant.
pub fn verify_ttf_file(
    path: impl AsRef<Path>,
    expectations: &ReadbackExpectations,
) -> TtfResult<ReadbackReport> {
    let bytes = fs::read(path)?;
    verify_ttf_bytes(&bytes, expectations)
}

/// Parse raw `.ttf` bytes and verify every binary, table, coverage, outline, and Sample Glyph invariant.
pub fn verify_ttf_bytes(
    bytes: &[u8],
    expectations: &ReadbackExpectations,
) -> TtfResult<ReadbackReport> {
    let font = FontRef::new(bytes)
        .map_err(|e| TtfError::Verification(format!("failed to parse SFNT binary: {e}")))?;

    // 1. Required tables + table checksums + head.checkSumAdjustment.
    verify_required_tables_and_checksums(&font, bytes)?;

    // 2. head + loca + maxp consistency.
    let head = font
        .head()
        .map_err(|e| TtfError::Verification(format!("invalid head table: {e}")))?;
    if head.magic_number() != HEAD_MAGIC {
        return Err(TtfError::Verification(format!(
            "invalid head magic_number: 0x{:08X}",
            head.magic_number()
        )));
    }
    let upem = head.units_per_em();
    if upem != CANONICAL_UPEM as u16 {
        return Err(TtfError::Verification(format!(
            "expected units_per_em 1000, got {upem}"
        )));
    }
    let loca_format = head.index_to_loc_format();
    if loca_format != 0 && loca_format != 1 {
        return Err(TtfError::Verification(format!(
            "invalid head.index_to_loc_format: {loca_format}"
        )));
    }

    let maxp = font
        .maxp()
        .map_err(|e| TtfError::Verification(format!("invalid maxp table: {e}")))?;
    if maxp.version() != Version16Dot16::VERSION_1_0 {
        return Err(TtfError::Verification(format!(
            "expected TrueType maxp version 1.0, got {:?}",
            maxp.version()
        )));
    }
    let num_glyphs = maxp.num_glyphs();
    let glyf_bytes = font
        .table_data(Tag::new(b"glyf"))
        .ok_or_else(|| TtfError::Verification("missing glyf table".into()))?;
    let loca = font
        .loca(None)
        .map_err(|e| TtfError::Verification(format!("invalid loca table: {e}")))?;
    if loca.len() != usize::from(num_glyphs) {
        return Err(TtfError::Verification(format!(
            "loca glyph count {} != maxp.num_glyphs ({num_glyphs})",
            loca.len()
        )));
    }
    let mut prev_off = 0u32;
    for i in 0..=usize::from(num_glyphs) {
        let off = loca
            .get_raw(i)
            .ok_or_else(|| TtfError::Verification(format!("missing loca entry {i}")))?;
        if off < prev_off {
            return Err(TtfError::Verification(format!(
                "non-monotonic loca offset at {i}: {off} < {prev_off}"
            )));
        }
        if off as usize > glyf_bytes.len() {
            return Err(TtfError::Verification(format!(
                "loca offset {off} exceeds glyf length {}",
                glyf_bytes.len()
            )));
        }
        prev_off = off;
    }

    // 3. hhea / hmtx / OS/2 / name / post consistency.
    let hhea = font
        .hhea()
        .map_err(|e| TtfError::Verification(format!("invalid hhea table: {e}")))?;
    let hmtx = font
        .hmtx()
        .map_err(|e| TtfError::Verification(format!("invalid hmtx table: {e}")))?;
    let os2 = font
        .os2()
        .map_err(|e| TtfError::Verification(format!("invalid OS/2 table: {e}")))?;
    if hhea.ascender().to_i16() != CANONICAL_ASCENDER as i16
        || hhea.descender().to_i16() != CANONICAL_DESCENDER as i16
    {
        return Err(TtfError::Verification(format!(
            "hhea ascender/descender mismatch: {}/{}",
            hhea.ascender().to_i16(),
            hhea.descender().to_i16()
        )));
    }
    if os2.s_typo_ascender() != CANONICAL_ASCENDER as i16
        || os2.s_typo_descender() != CANONICAL_DESCENDER as i16
    {
        return Err(TtfError::Verification(format!(
            "OS/2 sTypoAscender/sTypoDescender mismatch: {}/{}",
            os2.s_typo_ascender(),
            os2.s_typo_descender()
        )));
    }
    if hhea.number_of_h_metrics() == 0 || hhea.number_of_h_metrics() > num_glyphs {
        return Err(TtfError::Verification(format!(
            "invalid hhea.number_of_h_metrics: {}",
            hhea.number_of_h_metrics()
        )));
    }

    let name = font
        .name()
        .map_err(|e| TtfError::Verification(format!("invalid name table: {e}")))?;
    for rec in name.name_record() {
        rec.string(name.string_data())
            .map_err(|e| TtfError::Verification(format!("invalid name string record: {e}")))?;
    }
    let post = font
        .post()
        .map_err(|e| TtfError::Verification(format!("invalid post table: {e}")))?;
    if post.version() == Version16Dot16::VERSION_2_0 {
        if post.num_glyphs() != Some(num_glyphs) {
            return Err(TtfError::Verification(format!(
                "post v2 num_glyphs {:?} != maxp.num_glyphs {num_glyphs}",
                post.num_glyphs()
            )));
        }
    } else if post.version() != Version16Dot16::VERSION_3_0 {
        return Err(TtfError::Verification(format!(
            "unsupported post table version: {:?}",
            post.version()
        )));
    }

    // 4. cmap Format 4 & Format 12 integrity, BMP parity, zero .notdef, and PUA aliases.
    let (f4_map, f12_map) = verify_cmap(&font, num_glyphs, expectations)?;

    // 5. glyf integrity, maxp bounds, hmtx consistency, winding/self-intersections, Sample IoU.
    let glyf = font
        .glyf()
        .map_err(|e| TtfError::Verification(format!("invalid glyf table: {e}")))?;
    let mut actual_max_points: u16 = 0;
    let mut actual_max_contours: u16 = 0;
    let mut actual_adv_max: u16 = 0;

    let head_bb = (head.x_min(), head.y_min(), head.x_max(), head.y_max());
    for gid_u16 in 0..num_glyphs {
        let gid = GlyphId::new(u32::from(gid_u16));
        let adv = hmtx
            .advance(gid)
            .ok_or_else(|| TtfError::Verification(format!("missing hmtx advance for gid {gid_u16}")))?;
        let lsb = hmtx
            .side_bearing(gid)
            .ok_or_else(|| TtfError::Verification(format!("missing hmtx LSB for gid {gid_u16}")))?;
        actual_adv_max = actual_adv_max.max(adv);

        match loca
            .get_glyf(gid, &glyf)
            .map_err(|e| TtfError::Verification(format!("failed to read glyf {gid_u16}: {e}")))?
        {
            Some(RfGlyph::Simple(sg)) => {
                let (pts, cnt) = verify_simple_glyph_bounds(&sg, gid_u16, head_bb)?;
                if lsb != sg.x_min() {
                    return Err(TtfError::Verification(format!(
                        "LSB mismatch for gid {gid_u16}: hmtx={lsb}, glyf.xMin={}",
                        sg.x_min()
                    )));
                }
                actual_max_points = actual_max_points.max(pts);
                actual_max_contours = actual_max_contours.max(cnt);
            }
            Some(RfGlyph::Composite(_)) => {
                return Err(TtfError::Verification(format!(
                    "unexpected composite glyph at gid {gid_u16}"
                )));
            }
            None => {
                if lsb != 0 {
                    return Err(TtfError::Verification(format!(
                        "empty glyph gid {gid_u16} must have LSB 0, got {lsb}"
                    )));
                }
            }
        }
    }

    if maxp.max_points().unwrap_or(0) < actual_max_points {
        return Err(TtfError::Verification(format!(
            "maxp.max_points {:?} < actual {actual_max_points}",
            maxp.max_points()
        )));
    }
    if maxp.max_contours().unwrap_or(0) < actual_max_contours {
        return Err(TtfError::Verification(format!(
            "maxp.max_contours {:?} < actual {actual_max_contours}",
            maxp.max_contours()
        )));
    }
    if hhea.advance_width_max().to_u16() != actual_adv_max {
        return Err(TtfError::Verification(format!(
            "hhea.advance_width_max {} != actual {actual_adv_max}",
            hhea.advance_width_max().to_u16()
        )));
    }

    let space_set: HashSet<char> = expectations.space_codepoints.iter().copied().collect();
    for &ch in &expectations.space_codepoints {
        let gid = *f12_map
            .get(&ch)
            .ok_or_else(|| TtfError::Verification(format!("space U+{:04X} missing from cmap", ch as u32)))?;
        let adv = hmtx.advance(GlyphId::new(u32::from(gid))).unwrap_or(0);
        if adv == 0 {
            return Err(TtfError::Verification(format!(
                "space U+{:04X} has zero advance width",
                ch as u32
            )));
        }
    }

    for &ch in &expectations.non_space_codepoints {
        let gid = *f12_map.get(&ch).ok_or_else(|| {
            TtfError::Verification(format!("glyph U+{:04X} missing from cmap", ch as u32))
        })?;
        let rf_glyph = loca
            .get_glyf(GlyphId::new(u32::from(gid)), &glyf)
            .map_err(|e| TtfError::Verification(format!("read glyf for U+{:04X}: {e}", ch as u32)))?;
        match rf_glyph {
            Some(RfGlyph::Simple(sg)) if sg.number_of_contours() > 0 => {}
            _ => {
                return Err(TtfError::Verification(format!(
                    "non-space glyph U+{:04X} (gid {gid}) has empty outline",
                    ch as u32
                )));
            }
        }
    }

    // 6. Per-glyph outline semantics, cu2qu deviation, and Sample Glyph faithful-retention IoU.
    let charset = TargetCharset::standard_cached();
    let expected_sample_set: Option<HashSet<char>> = expectations
        .expected_sample_codepoints
        .as_ref()
        .map(|list| list.iter().copied().collect());
    if let Some(ref expected_samples) = expected_sample_set {
        let actual_samples: HashSet<char> = expectations
            .original_glyphs
            .iter()
            .filter(|g| matches!(g.provenance(), GlyphProvenance::SampleGlyph { .. }))
            .map(CanonicalGlyph::codepoint)
            .collect();
        if actual_samples != *expected_samples {
            return Err(TtfError::Verification(format!(
                "Sample Glyph identity mismatch: expected {} confirmed sample(s), found {}",
                expected_samples.len(),
                actual_samples.len()
            )));
        }
    }

    let sk_font = skrifa::FontRef::new(bytes)
        .map_err(|e| TtfError::Verification(format!("skrifa parse failed: {e}")))?;

    let per_glyph_ctx = PerGlyphVerifyCtx {
        expectations,
        charset,
        f12_map: &f12_map,
        space_set: &space_set,
        expected_sample_set: expected_sample_set.as_ref(),
        hmtx: &hmtx,
        loca: &loca,
        glyf: &glyf,
        sk_font: &sk_font,
    };

    let (worst_cu2qu_err, verified_samples, min_sample_iou) = verify_original_glyphs(&per_glyph_ctx)?;

    if let Some(ref expected_samples) = expected_sample_set {
        if verified_samples != expected_samples.len() {
            return Err(TtfError::Verification(format!(
                "verified Sample Glyph count {verified_samples} != expected {}",
                expected_samples.len()
            )));
        }
    }

    Ok(ReadbackReport {
        num_glyphs,
        upem,
        loca_format: loca_format as u8,
        cmap_format4_count: f4_map.len(),
        cmap_format12_count: f12_map.len(),
        verified_codepoints: expectations.expected_codepoints.len(),
        verified_samples,
        min_sample_iou,
        max_cu2qu_error: worst_cu2qu_err,
        checksum_valid: true,
    })
}

const PARALLEL_VERIFY_THRESHOLD: usize = 64;

struct PerGlyphVerifyCtx<'a> {
    expectations: &'a ReadbackExpectations,
    charset: &'a TargetCharset,
    f12_map: &'a HashMap<char, u16>,
    space_set: &'a HashSet<char>,
    expected_sample_set: Option<&'a HashSet<char>>,
    hmtx: &'a read_fonts::tables::hmtx::Hmtx<'a>,
    loca: &'a read_fonts::tables::loca::Loca<'a>,
    glyf: &'a read_fonts::tables::glyf::Glyf<'a>,
    sk_font: &'a skrifa::FontRef<'a>,
}

#[derive(Default)]
struct VerifyChunkStats {
    worst_cu2qu_err: f64,
    verified_samples: usize,
    min_sample_iou: Option<f64>,
}

impl VerifyChunkStats {
    fn merge(&mut self, other: Self) {
        self.worst_cu2qu_err = self.worst_cu2qu_err.max(other.worst_cu2qu_err);
        self.verified_samples += other.verified_samples;
        if let Some(iou) = other.min_sample_iou {
            self.min_sample_iou = Some(self.min_sample_iou.map_or(iou, |prev| prev.min(iou)));
        }
    }
}

fn verify_original_glyphs(ctx: &PerGlyphVerifyCtx<'_>) -> TtfResult<(f64, usize, Option<f64>)> {
    let glyphs = &ctx.expectations.original_glyphs;
    let total = if glyphs.len() < PARALLEL_VERIFY_THRESHOLD {
        verify_glyph_chunk(ctx, glyphs)?
    } else {
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(glyphs.len())
            .max(1);
        let chunk_size = glyphs.len().div_ceil(workers);
        let chunk_results: Vec<TtfResult<VerifyChunkStats>> = std::thread::scope(|scope| {
            let handles: Vec<_> = glyphs
                .chunks(chunk_size)
                .map(|chunk| scope.spawn(move || verify_glyph_chunk(ctx, chunk)))
                .collect();
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        Err(TtfError::Verification("parallel glyph verification thread panicked".into()))
                    })
                })
                .collect()
        });
        let mut merged = VerifyChunkStats::default();
        for res in chunk_results {
            merged.merge(res?);
        }
        merged
    };
    Ok((
        total.worst_cu2qu_err,
        total.verified_samples,
        total.min_sample_iou,
    ))
}

fn verify_glyph_chunk(
    ctx: &PerGlyphVerifyCtx<'_>,
    chunk: &[CanonicalGlyph],
) -> TtfResult<VerifyChunkStats> {
    let mut stats = VerifyChunkStats::default();
    let opts = RasterOptions {
        width: ctx.expectations.sample_raster_size,
        height: ctx.expectations.sample_raster_size,
        view_box: BBox::canonical_em_box(),
        supersample: 2,
    };

    for orig in chunk {
        let ch = orig.codepoint();
        let gid = *ctx.f12_map.get(&ch).ok_or_else(|| {
            TtfError::Verification(format!("original glyph U+{:04X} missing from cmap", ch as u32))
        })?;
        let actual_adv = ctx.hmtx.advance(GlyphId::new(u32::from(gid))).ok_or_else(|| {
            TtfError::Verification(format!("missing hmtx advance for U+{:04X}", ch as u32))
        })?;
        let expected_adv = orig.advance_width().round() as u16;
        if actual_adv != expected_adv {
            return Err(TtfError::Verification(format!(
                "advance width mismatch for U+{:04X}: ttf={actual_adv}, expected={expected_adv} (orig={})",
                ch as u32,
                orig.advance_width()
            )));
        }
        if ctx.charset.is_han(ch) && actual_adv != CANONICAL_UPEM as u16 {
            return Err(TtfError::Verification(format!(
                "Han Character U+{:04X} advance width must be {}, got {actual_adv}",
                ch as u32, CANONICAL_UPEM as u16
            )));
        }

        if ctx.space_set.contains(&ch) || orig.contours().is_empty() {
            if actual_adv == 0 {
                return Err(TtfError::Verification(format!(
                    "empty/space glyph U+{:04X} has non-positive advance {actual_adv}",
                    ch as u32
                )));
            }
            continue;
        }

        let Some(RfGlyph::Simple(sg)) = ctx
            .loca
            .get_glyf(GlyphId::new(u32::from(gid)), ctx.glyf)
            .map_err(|e| TtfError::Verification(format!("read glyf U+{:04X}: {e}", ch as u32)))?
        else {
            return Err(TtfError::Verification(format!(
                "expected simple glyph for U+{:04X}",
                ch as u32
            )));
        };

        let decoded = decode_rf_simple_glyph(&sg, ch)?;
        let orig_sig = significant_contours(orig.contours());
        let decoded_sig_count = decoded
            .iter()
            .filter(|c| is_significant_contour(c))
            .count();
        let (compare_orig, expected_count) = if orig_sig.is_empty() {
            (orig.contours(), orig.contours().len())
        } else {
            (orig_sig.as_slice(), orig_sig.len())
        };
        let contour_count_changed = if orig_sig.is_empty() {
            decoded.len() != expected_count
        } else {
            decoded_sig_count != expected_count
        };
        verify_counter_and_outer_retention(compare_orig, &decoded, ch)?;

        if ctx.expectations.check_winding_and_intersections {
            verify_winding_and_intersections(&decoded, ch)?;
        }

        let is_sample = ctx.expected_sample_set.map_or_else(
            || matches!(orig.provenance(), GlyphProvenance::SampleGlyph { .. }),
            |set| set.contains(&ch),
        );
        if ctx.expectations.check_winding_and_intersections || is_sample || contour_count_changed {
            let err =
                contour_set_max_error(compare_orig, &decoded, ctx.expectations.max_cu2qu_error);
            stats.worst_cu2qu_err = stats.worst_cu2qu_err.max(err);
            if err > ctx.expectations.max_cu2qu_error {
                return Err(TtfError::Verification(format!(
                    "cu2qu error {err:.3} exceeds bound {:.3} for U+{:04X}",
                    ctx.expectations.max_cu2qu_error, ch as u32
                )));
            }
        }

        if is_sample {
            // Confirm skrifa draws the exact glyph cleanly alongside raw read-fonts verification.
            let sk_gid = ctx.sk_font.charmap().map(ch).ok_or_else(|| {
                TtfError::Verification(format!(
                    "skrifa charmap missing Sample Glyph U+{:04X}",
                    ch as u32
                ))
            })?;
            let mut pen = NoopPen::default();
            if let Some(sk_glyph) = ctx.sk_font.outline_glyphs().get(sk_gid) {
                sk_glyph
                    .draw(
                        DrawSettings::unhinted(Size::unscaled(), LocationRef::default()),
                        &mut pen,
                    )
                    .map_err(|e| {
                        TtfError::Verification(format!(
                            "skrifa draw failed for U+{:04X}: {e}",
                            ch as u32
                        ))
                    })?;
            }
            if pen.segments == 0 {
                return Err(TtfError::Verification(format!(
                    "skrifa drew zero segments for Sample Glyph U+{:04X}",
                    ch as u32
                )));
            }

            let orig_bm = rasterize_contours(orig.contours(), FillRule::NonZero, &opts)?;
            let ttf_bm = rasterize_contours(&decoded, FillRule::NonZero, &opts)?;
            let iou = orig_bm.iou(&ttf_bm, 128)?;
            stats.verified_samples += 1;
            stats.min_sample_iou = Some(stats.min_sample_iou.map_or(iou, |prev| prev.min(iou)));
            if iou < ctx.expectations.sample_iou_threshold {
                return Err(TtfError::Verification(format!(
                    "Sample Glyph U+{:04X} retention IoU {iou:.4} < threshold {:.4}",
                    ch as u32, ctx.expectations.sample_iou_threshold
                )));
            }
        }
    }

    Ok(stats)
}

fn verify_required_tables_and_checksums(font: &FontRef<'_>, bytes: &[u8]) -> TtfResult<()> {
    let dir = font.table_directory();
    let records = dir.table_records();
    let present: HashSet<[u8; 4]> = records.iter().map(|r| r.tag().into_bytes()).collect();
    for req in REQUIRED_TABLES {
        if !present.contains(req) {
            return Err(TtfError::Verification(format!(
                "missing required table '{}'",
                String::from_utf8_lossy(req)
            )));
        }
    }

    let head_tag = Tag::new(b"head");
    for rec in records {
        let start = rec.offset() as usize;
        let len = rec.length() as usize;
        let end = start
            .checked_add(len)
            .ok_or_else(|| TtfError::Verification(format!("table {} offset overflow", rec.tag())))?;
        if end > bytes.len() {
            return Err(TtfError::Verification(format!(
                "table {} extends past EOF ({end} > {})",
                rec.tag(),
                bytes.len()
            )));
        }
        let slice = &bytes[start..end];
        let computed = if rec.tag() == head_tag && slice.len() >= 12 {
            let mut copy = slice.to_vec();
            copy[8..12].copy_from_slice(&[0, 0, 0, 0]);
            compute_checksum(&copy)
        } else {
            compute_checksum(slice)
        };
        if computed != rec.checksum() {
            return Err(TtfError::Verification(format!(
                "checksum mismatch for table '{}': computed 0x{computed:08X}, header 0x{:08X}",
                rec.tag(),
                rec.checksum()
            )));
        }
    }

    let full_sum = compute_checksum(bytes);
    if full_sum != HEAD_CHECKSUM_MAGIC {
        return Err(TtfError::Verification(format!(
            "invalid head.checkSumAdjustment: full font checksum 0x{full_sum:08X} != 0x{HEAD_CHECKSUM_MAGIC:08X}"
        )));
    }
    Ok(())
}

fn verify_cmap(
    font: &FontRef<'_>,
    num_glyphs: u16,
    expectations: &ReadbackExpectations,
) -> TtfResult<(HashMap<char, u16>, HashMap<char, u16>)> {
    let cmap = font
        .cmap()
        .map_err(|e| TtfError::Verification(format!("invalid cmap table: {e}")))?;
    let cmap_bytes = cmap.offset_data().as_bytes();

    let mut f4_map: Option<HashMap<char, u16>> = None;
    let mut f12_map: Option<HashMap<char, u16>> = None;

    for rec in cmap.encoding_records() {
        let off = rec.subtable_offset().to_u32() as usize;
        if off + 4 > cmap_bytes.len() {
            return Err(TtfError::Verification("cmap subtable offset out of bounds".into()));
        }
        let sub = rec
            .subtable(cmap.offset_data())
            .map_err(|e| TtfError::Verification(format!("invalid cmap subtable: {e}")))?;
        match sub {
            CmapSubtable::Format4(f4) => {
                let len = usize::from(f4.length());
                if len < 16 || off + len > cmap_bytes.len() {
                    return Err(TtfError::Verification(format!(
                        "cmap Format 4 invalid length {len} at offset {off} (cmap len {})",
                        cmap_bytes.len()
                    )));
                }
                if f4.end_code().last().map(|v| v.get()) != Some(0xFFFF)
                    || f4.start_code().last().map(|v| v.get()) != Some(0xFFFF)
                {
                    return Err(TtfError::Verification(
                        "cmap Format 4 missing mandatory 0xFFFF terminating segment".into(),
                    ));
                }
                let mut m = HashMap::new();
                for (cp, gid) in f4.iter() {
                    let g = gid.to_u32();
                    if g >= u32::from(num_glyphs) {
                        return Err(TtfError::Verification(format!(
                            "cmap Format 4 gid {g} >= num_glyphs {num_glyphs} for U+{cp:04X}"
                        )));
                    }
                    if g != 0 {
                        if let Some(ch) = char::from_u32(cp) {
                            m.insert(ch, g as u16);
                        }
                    }
                }
                f4_map = Some(m);
            }
            CmapSubtable::Format12(f12) => {
                let len = f12.length() as usize;
                if len < 16 || off + len > cmap_bytes.len() {
                    return Err(TtfError::Verification(format!(
                        "cmap Format 12 invalid length {len} at offset {off} (cmap len {})",
                        cmap_bytes.len()
                    )));
                }
                let mut prev_end: Option<u32> = None;
                for grp in f12.groups() {
                    let s = grp.start_char_code();
                    let e = grp.end_char_code();
                    if s > e {
                        return Err(TtfError::Verification(format!(
                            "cmap Format 12 inverted group {s}..{e}"
                        )));
                    }
                    if let Some(pe) = prev_end {
                        if s <= pe {
                            return Err(TtfError::Verification(format!(
                                "cmap Format 12 overlapping/unsorted group starting at 0x{s:X} after 0x{pe:X}"
                            )));
                        }
                    }
                    prev_end = Some(e);
                }
                let mut m = HashMap::new();
                for (cp, gid) in f12.iter() {
                    let g = gid.to_u32();
                    if g >= u32::from(num_glyphs) {
                        return Err(TtfError::Verification(format!(
                            "cmap Format 12 gid {g} >= num_glyphs {num_glyphs} for U+{cp:04X}"
                        )));
                    }
                    if g != 0 {
                        if let Some(ch) = char::from_u32(cp) {
                            m.insert(ch, g as u16);
                        }
                    }
                }
                f12_map = Some(m);
            }
            _ => {}
        }
    }

    let f4 = f4_map.ok_or_else(|| TtfError::Verification("missing cmap Format 4 subtable".into()))?;
    let f12 = f12_map.ok_or_else(|| TtfError::Verification("missing cmap Format 12 subtable".into()))?;

    // Check BMP parity between Format 4 and Format 12.
    for (&ch, &g4) in &f4 {
        let g12 = f12.get(&ch).copied();
        if g12 != Some(g4) {
            return Err(TtfError::Verification(format!(
                "cmap Format 4/12 mismatch for U+{:04X}: f4={g4}, f12={g12:?}",
                ch as u32
            )));
        }
    }
    for (&ch, &g12) in &f12 {
        if (ch as u32) <= 0xFFFF && f4.get(&ch).copied() != Some(g12) {
            return Err(TtfError::Verification(format!(
                "cmap Format 12/4 BMP mismatch for U+{:04X}: f12={g12}, f4={:?}",
                ch as u32,
                f4.get(&ch)
            )));
        }
    }

    // Check zero .notdef dropouts for all expected codepoints.
    for &ch in &expectations.expected_codepoints {
        let g12 = f12.get(&ch).copied().unwrap_or(0);
        if g12 == 0 {
            return Err(TtfError::Verification(format!(
                "expected codepoint U+{:04X} maps to .notdef or is missing in Format 12",
                ch as u32
            )));
        }
        if (ch as u32) <= 0xFFFF && f4.get(&ch).copied().unwrap_or(0) != g12 {
            return Err(TtfError::Verification(format!(
                "expected BMP codepoint U+{:04X} missing/mismatched in Format 4",
                ch as u32
            )));
        }
    }

    // Check optional legacy PUA aliases share the exact same non-zero GlyphId.
    for &(pua, target) in &expectations.legacy_pua_aliases {
        let tg = f12.get(&target).copied().unwrap_or(0);
        let pg = f12.get(&pua).copied().unwrap_or(0);
        if tg == 0 || pg != tg {
            return Err(TtfError::Verification(format!(
                "legacy PUA alias U+{:04X} -> U+{:04X} mismatch: pua_gid={pg}, target_gid={tg}",
                pua as u32, target as u32
            )));
        }
    }

    Ok((f4, f12))
}

fn verify_simple_glyph_bounds(
    sg: &RfSimpleGlyph<'_>,
    gid: u16,
    head_bb: (i16, i16, i16, i16),
) -> TtfResult<(u16, u16)> {
    let n_contours = sg.number_of_contours();
    if n_contours < 0 {
        return Err(TtfError::Verification(format!(
            "negative contour count {n_contours} in gid {gid}"
        )));
    }
    let pts: Vec<_> = sg.points().collect();
    if n_contours > 0 && pts.is_empty() {
        return Err(TtfError::Verification(format!(
            "gid {gid} declares {n_contours} contours but has zero points"
        )));
    }
    if let Some(first) = pts.first() {
        let (mut x0, mut y0, mut x1, mut y1) = (first.x, first.y, first.x, first.y);
        for p in &pts[1..] {
            x0 = x0.min(p.x);
            y0 = y0.min(p.y);
            x1 = x1.max(p.x);
            y1 = y1.max(p.y);
        }
        if (x0, y0, x1, y1) != (sg.x_min(), sg.y_min(), sg.x_max(), sg.y_max()) {
            return Err(TtfError::Verification(format!(
                "gid {gid} bbox mismatch: header=({},{},{},{}), pts=({x0},{y0},{x1},{y1})",
                sg.x_min(),
                sg.y_min(),
                sg.x_max(),
                sg.y_max()
            )));
        }
        if x0 < head_bb.0 || y0 < head_bb.1 || x1 > head_bb.2 || y1 > head_bb.3 {
            return Err(TtfError::Verification(format!(
                "gid {gid} bbox ({x0},{y0},{x1},{y1}) exceeds head bbox {head_bb:?}"
            )));
        }
    }
    Ok((pts.len() as u16, n_contours as u16))
}

fn decode_rf_simple_glyph(sg: &RfSimpleGlyph<'_>, ch: char) -> TtfResult<Vec<CubicContour>> {
    let end_pts: Vec<usize> = sg
        .end_pts_of_contours()
        .iter()
        .map(|e| usize::from(e.get()))
        .collect();
    let all_pts: Vec<QuadPoint> = sg
        .points()
        .map(|p| QuadPoint {
            x: p.x,
            y: p.y,
            on_curve: p.on_curve,
        })
        .collect();
    let mut contours = Vec::with_capacity(end_pts.len());
    let mut start = 0usize;
    for end in end_pts {
        if end < start || end >= all_pts.len() {
            return Err(TtfError::Verification(format!(
                "corrupt contour end index {end} for U+{:04X}",
                ch as u32
            )));
        }
        let decoded = decode_quad_contour_to_cubic(&all_pts[start..=end])?;
        contours.extend(decoded);
        start = end + 1;
    }
    Ok(contours)
}

/// A contour whose minor bounding-box dimension is `< 1.0 UPM` cannot reliably
/// enclose positive area on the integer `i16` TrueType grid without collapsing.
pub(crate) fn is_sub_pixel_slit(contour: &CubicContour) -> bool {
    contour
        .bbox()
        .is_some_and(|bb| bb.width() < 1.0 || bb.height() < 1.0)
}

/// Rotation-invariant check for ultra-thin CW outer needles (`2 * |area| / chord_perimeter < 1.0 UPM`,
/// e.g. tilted ~11 deg 2-segment slivers like `U+7F62 c[4]`). Never matches CCW inner counters.
pub(crate) fn is_sub_pixel_outer_needle(contour: &CubicContour) -> bool {
    let signed_area = contour.signed_area();
    if signed_area >= 0.0 {
        return false;
    }
    let chord_perimeter: f64 = contour
        .segments
        .iter()
        .map(|s| s.p0.distance(s.p3))
        .sum();
    chord_perimeter > 1e-6 && (2.0 * signed_area.abs() / chord_perimeter) < 1.0
}

pub(crate) fn is_thin_outer_sliver(contour: &CubicContour) -> bool {
    contour.signed_area() < 0.0
        && (contour
            .bbox()
            .is_some_and(|bb| bb.width() <= 2.0 || bb.height() <= 2.0)
            || is_sub_pixel_outer_needle(contour))
}

fn is_significant_contour(contour: &CubicContour) -> bool {
    contour.signed_area().abs() >= DEFAULT_MIN_CONTOUR_AREA
        && !is_sub_pixel_slit(contour)
        && !is_sub_pixel_outer_needle(contour)
}

pub(crate) fn significant_contours(contours: &[CubicContour]) -> Vec<CubicContour> {
    contours
        .iter()
        .filter(|c| is_significant_contour(c))
        .cloned()
        .collect()
}

pub(crate) fn verify_counter_and_outer_retention(
    orig: &[CubicContour],
    decoded: &[CubicContour],
    ch: char,
) -> TtfResult<()> {
    let orig_has_sig = orig.iter().any(is_significant_contour);
    let min_area = if orig_has_sig {
        DEFAULT_MIN_CONTOUR_AREA
    } else {
        1e-6
    };
    let is_retained_counter = |c: &CubicContour| {
        c.signed_area() >= min_area && (!orig_has_sig || !is_sub_pixel_slit(c))
    };
    let orig_counters = orig.iter().filter(|c| is_retained_counter(c)).count();
    let decoded_counters = decoded.iter().filter(|c| is_retained_counter(c)).count();
    if decoded_counters < orig_counters {
        return Err(TtfError::Verification(format!(
            "counter contour loss for U+{:04X}: ttf={decoded_counters}, orig={orig_counters} (decoded_total={}, orig_total={})",
            ch as u32,
            decoded.len(),
            orig.len()
        )));
    }
    let orig_outers = orig.iter().filter(|c| c.signed_area() <= -min_area).count();
    let decoded_outers = decoded
        .iter()
        .filter(|c| c.signed_area() <= -min_area)
        .count();
    if orig_outers > 0 && decoded_outers == 0 {
        return Err(TtfError::Verification(format!(
            "outer contour loss for U+{:04X}: ttf=0, orig={orig_outers}",
            ch as u32
        )));
    }
    Ok(())
}

pub(crate) fn verify_winding_and_intersections(contours: &[CubicContour], ch: char) -> TtfResult<()> {
    let hits = try_find_self_intersections(contours)?;
    if !hits.is_empty() {
        return Err(TtfError::Verification(format!(
            "glyph U+{:04X} has {} self-intersection(s) after cu2qu/int16 quantization",
            ch as u32,
            hits.len()
        )));
    }
    // Verify outer CW (< 0) / inner CCW (> 0) nesting parity using bounding-point ray casting.
    for (i, ci) in contours.iter().enumerate() {
        let area = ci.signed_area();
        if area.abs() <= 1e-6 {
            return Err(TtfError::Verification(format!(
                "glyph U+{:04X} contour {i} collapsed to zero area after int16 quantization",
                ch as u32
            )));
        }
        let sample_count = 3.min(ci.segments.len());
        let mut depth_votes = Vec::with_capacity(sample_count);
        for s_idx in 0..sample_count {
            let seg = &ci.segments[(s_idx * ci.segments.len()) / sample_count];
            let p = seg.eval(0.5);
            let mut d = 0usize;
            for (j, cj) in contours.iter().enumerate() {
                if i == j {
                    continue;
                }
                if point_in_contour_approx(p.x, p.y + 1.37e-4, cj) {
                    d += 1;
                }
            }
            depth_votes.push(d);
        }
        depth_votes.sort_unstable();
        let depth = depth_votes[depth_votes.len() / 2];
        let expect_cw = depth.is_multiple_of(2);
        if (expect_cw && area > 0.0) || (!expect_cw && area < 0.0) {
            return Err(TtfError::Verification(format!(
                "glyph U+{:04X} contour {i} has wrong winding at nesting depth {depth} (area={area:.2})",
                ch as u32
            )));
        }
    }
    Ok(())
}

fn point_in_contour_approx(px: f64, py: f64, contour: &CubicContour) -> bool {
    let mut inside = false;
    for seg in &contour.segments {
        let c = seg.to_kurbo();
        let steps = 16;
        let mut prev = c.eval(0.0);
        for s in 1..=steps {
            let cur = c.eval(s as f64 / steps as f64);
            let cond = (prev.y > py) != (cur.y > py);
            if cond {
                let x_int = prev.x + (py - prev.y) * (cur.x - prev.x) / (cur.y - prev.y);
                if px < x_int {
                    inside = !inside;
                }
            }
            prev = cur;
        }
    }
    inside
}

pub(crate) fn contour_set_max_error(orig: &[CubicContour], decoded: &[CubicContour], tol: f64) -> f64 {
    let orig_curves: Vec<kurbo::CubicBez> = orig
        .iter()
        .flat_map(|c| c.segments.iter().map(|s| s.to_kurbo()))
        .collect();
    let dec_curves: Vec<kurbo::CubicBez> = decoded
        .iter()
        .flat_map(|c| c.segments.iter().map(|s| s.to_kurbo()))
        .collect();
    if orig_curves.is_empty() || dec_curves.is_empty() {
        return 0.0;
    }
    let directed = |from: &[kurbo::CubicBez], to: &[kurbo::CubicBez]| -> f64 {
        let mut worst = 0.0_f64;
        for &seg in from {
            let ub = segment_to_set_upper_bound(seg, to, tol);
            worst = worst.max(ub);
            if worst > tol {
                return worst;
            }
        }
        worst
    };
    directed(&dec_curves, &orig_curves).max(directed(&orig_curves, &dec_curves))
}

fn segment_to_set_upper_bound(seg: kurbo::CubicBez, targets: &[kurbo::CubicBez], tol: f64) -> f64 {
    let mut stack = vec![(seg, 0u32)];
    let mut worst = 0.0_f64;
    while let Some((cur, depth)) = stack.pop() {
        // 1. Check if `cur` is bounded within `tol` by a single target subsegment via convex hull.
        let mut best_hull = f64::INFINITY;
        for &target in targets {
            let u0 = target.nearest(cur.p0, 1e-7).t.clamp(0.0, 1.0);
            let u1 = target.nearest(cur.p3, 1e-7).t.clamp(0.0, 1.0);
            let sub_t = if u0 <= u1 {
                target.subsegment(u0..u1)
            } else {
                let r = target.subsegment(u1..u0);
                kurbo::CubicBez::new(r.p3, r.p2, r.p1, r.p0)
            };
            let h = cur
                .p0
                .distance(sub_t.p0)
                .max(cur.p1.distance(sub_t.p1))
                .max(cur.p2.distance(sub_t.p2))
                .max(cur.p3.distance(sub_t.p3));
            best_hull = best_hull.min(h);
            if best_hull <= tol {
                break;
            }
        }
        if best_hull <= tol {
            worst = worst.max(best_hull);
            continue;
        }

        // 2. Triangle-inequality hull bound around midpoint: sup <= dist(mid, targets) + max_i ||p_i - mid||.
        let mid = cur.eval(0.5);
        let d_mid = min_dist_to_set_exact(mid, targets);
        let radius = cur
            .p0
            .distance(mid)
            .max(cur.p1.distance(mid))
            .max(cur.p2.distance(mid))
            .max(cur.p3.distance(mid));
        let tri_ub = d_mid + radius;
        if tri_ub <= tol {
            worst = worst.max(tri_ub);
            continue;
        }
        if d_mid > tol {
            return d_mid;
        }
        if depth >= ERROR_SUBDIV_MAX_DEPTH {
            return best_hull.min(tri_ub);
        }
        let (left, right) = cur.subdivide();
        stack.push((left, depth + 1));
        stack.push((right, depth + 1));
    }
    worst
}

fn min_dist_to_set_exact(pt: kurbo::Point, targets: &[kurbo::CubicBez]) -> f64 {
    let mut best = f64::INFINITY;
    for target in targets {
        if best.is_finite() {
            let min_x = target.p0.x.min(target.p1.x).min(target.p2.x).min(target.p3.x) - best;
            let max_x = target.p0.x.max(target.p1.x).max(target.p2.x).max(target.p3.x) + best;
            let min_y = target.p0.y.min(target.p1.y).min(target.p2.y).min(target.p3.y) - best;
            let max_y = target.p0.y.max(target.p1.y).max(target.p2.y).max(target.p3.y) + best;
            if pt.x < min_x || pt.x > max_x || pt.y < min_y || pt.y > max_y {
                continue;
            }
        }
        let d = target.nearest(pt, 1e-9).distance_sq.sqrt();
        if d < best {
            best = d;
        }
    }
    best
}

#[derive(Default)]
struct NoopPen {
    segments: usize,
}

impl OutlinePen for NoopPen {
    fn move_to(&mut self, _x: f32, _y: f32) {}
    fn line_to(&mut self, _x: f32, _y: f32) {
        self.segments += 1;
    }
    fn quad_to(&mut self, _cx0: f32, _cy0: f32, _x: f32, _y: f32) {
        self.segments += 1;
    }
    fn curve_to(&mut self, _cx0: f32, _cy0: f32, _cx1: f32, _cy1: f32, _x: f32, _y: f32) {
        self.segments += 1;
    }
    fn close(&mut self) {}
}

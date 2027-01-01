use llmfont_core::{
    rasterize_contours, BBox, CanonicalGlyph, CubicContour, FillRule, GlyphProvenance, GrayBitmap,
    RawOutline, CANONICAL_ASCENDER, CANONICAL_DESCENDER, CANONICAL_UPEM, CONTOUR_CLOSURE_TOL,
    MIN_CONTOUR_AREA,
};
use llmfont_kage::{PlacementBox, StructuralSkeleton};
use llmfont_pathops::{find_self_intersections, missing_extrema_count};
use serde::{Deserialize, Serialize};

use crate::error::{QaError, QaResult};

const RASTER_SIZE: u32 = 64;
const RASTER_SUPERSAMPLE: u32 = 2;
const INK_THRESHOLD: u8 = 128;
const EM_CENTER_X: f64 = CANONICAL_UPEM * 0.5;
const EM_CENTER_Y: f64 = (CANONICAL_ASCENDER + CANONICAL_DESCENDER) * 0.5;
const EXTREMA_T_TOL: f64 = 1e-3;

/// Severity of a deterministic Quality Gate finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DefectSeverity {
    Info,
    Warning,
    Error,
    Critical,
}

/// Typed defect categories emitted by local geometric and `StructuralSkeleton` audits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DefectKind {
    EmptyOutline,
    InvalidGeometry,
    SelfIntersection,
    MissingExtrema,
    EmptyBBox,
    ExplodedBBox,
    InkRatioOutOfRange,
    AspectRatioMismatch,
    OpticalImbalance,
    MergedStrokes,
    BrokenStrokes,
    DetachedFragment,
    MissingComponent,
    ComponentCoverageLow,
    MissingStructuralBasis,
    ComplexityExceeded,
}

/// Single finding emitted by the deterministic Quality Gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlyphDefect {
    pub kind: DefectKind,
    pub severity: DefectSeverity,
    pub message: String,
    pub region: Option<String>,
}

impl GlyphDefect {
    fn new(
        kind: DefectKind,
        severity: DefectSeverity,
        message: impl Into<String>,
        region: Option<String>,
    ) -> Self {
        Self {
            kind,
            severity,
            message: message.into(),
            region,
        }
    }
}

/// Quantitative metrics captured during a single local audit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlyphAuditMetrics {
    pub contour_count: usize,
    pub segment_count: usize,
    pub outer_contour_count: usize,
    pub hole_contour_count: usize,
    pub self_intersection_count: usize,
    pub missing_extrema_count: usize,
    pub ink_ratio: f64,
    pub bbox: Option<BBox>,
    pub aspect_ratio: Option<f64>,
    pub centroid_offset_x: f64,
    pub centroid_offset_y: f64,
    pub expected_stroke_count: Option<usize>,
    pub min_component_coverage: Option<f64>,
    pub mean_component_coverage: Option<f64>,
}

/// Routing decision produced by the local deterministic Quality Gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GlyphAuditDisposition {
    /// Cleared purely locally — NEVER escalated to Astra.
    RoutineGlyph,
    /// Failed local checks with retry budget remaining — retry locally before Astra.
    LocalRetry,
    /// Exceeded conservative complexity bounds or exhausted local retries.
    HardGlyph,
}

/// Full result of auditing a candidate `CanonicalGlyph` or `RawOutline`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlyphAuditReport {
    pub codepoint: char,
    pub disposition: GlyphAuditDisposition,
    pub is_valid_non_empty: bool,
    pub passed_local_gate: bool,
    pub complexity_exceeded: bool,
    pub local_retries_used: u32,
    pub composite_score: f64,
    pub metrics: GlyphAuditMetrics,
    pub defects: Vec<GlyphDefect>,
}

impl GlyphAuditReport {
    /// True strictly when this glyph is an escalated `HardGlyph` eligible for Astra diagnosis.
    pub fn should_invoke_astra(&self) -> bool {
        self.disposition == GlyphAuditDisposition::HardGlyph
    }
}

/// Per-style empirical statistics derived from confirmed `SampleGlyph`s.
/// Regular styles remain strict; high-connectivity cursive styles (e.g., 行书)
/// relax stroke-merging contour-count checks without relaxing geometry or coverage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StyleStats {
    pub sample_count: usize,
    pub mean_ink_ratio: f64,
    pub std_ink_ratio: f64,
    pub mean_contour_to_stroke_ratio: f64,
    pub min_contour_to_stroke_ratio: f64,
    pub mean_centroid_offset_x: f64,
    pub mean_centroid_offset_y: f64,
    /// In `[0.0, 1.0]`; `0.0` = discrete regular style, higher = connected cursive brushwork.
    pub cursive_connectivity: f64,
}

impl Default for StyleStats {
    fn default() -> Self {
        Self {
            sample_count: 0,
            mean_ink_ratio: 0.25,
            std_ink_ratio: 0.12,
            mean_contour_to_stroke_ratio: 1.0,
            min_contour_to_stroke_ratio: 0.5,
            mean_centroid_offset_x: 0.0,
            mean_centroid_offset_y: 0.0,
            cursive_connectivity: 0.0,
        }
    }
}

impl StyleStats {
    /// Deterministically summarize style geometry and stroke-connectivity from confirmed samples.
    pub fn from_samples(samples: &[(&CanonicalGlyph, Option<&StructuralSkeleton>)]) -> Self {
        if samples.is_empty() {
            return Self::default();
        }
        let opts = llmfont_core::RasterOptions {
            width: RASTER_SIZE,
            height: RASTER_SIZE,
            view_box: BBox::canonical_em_box(),
            supersample: RASTER_SUPERSAMPLE,
        };
        let mut ink_ratios = Vec::with_capacity(samples.len());
        let mut cx_sum = 0.0f64;
        let mut cy_sum = 0.0f64;
        let mut contour_ratios = Vec::new();

        for &(glyph, skeleton) in samples {
            let (ink, cx, cy) = rasterize_contours(glyph.contours(), glyph.fill_rule(), &opts)
                .ok()
                .as_ref()
                .map(measure_bitmap_stats)
                .unwrap_or((0.0, 0.0, 0.0));
            ink_ratios.push(ink);
            cx_sum += cx;
            cy_sum += cy;

            if let Some(skel) = skeleton {
                let outer_count = glyph
                    .contours()
                    .iter()
                    .filter(|c| c.signed_area() < -MIN_CONTOUR_AREA)
                    .count();
                if skel.stroke_count >= 2 && outer_count > 0 {
                    contour_ratios.push(outer_count as f64 / skel.stroke_count as f64);
                }
            }
        }

        let n = samples.len() as f64;
        let mean_ink = ink_ratios.iter().sum::<f64>() / n;
        let var_ink = ink_ratios
            .iter()
            .map(|r| (r - mean_ink).powi(2))
            .sum::<f64>()
            / n;

        let (mean_ratio, min_ratio, connectivity) = if contour_ratios.is_empty() {
            (1.0, 0.5, 0.0)
        } else {
            let mr = contour_ratios.iter().sum::<f64>() / (contour_ratios.len() as f64);
            let min_r = contour_ratios.iter().copied().fold(f64::INFINITY, f64::min);
            let conn = (1.0 - (mr - 0.15) / 0.55).clamp(0.0, 1.0);
            (mr, min_r, conn)
        };

        Self {
            sample_count: samples.len(),
            mean_ink_ratio: mean_ink,
            std_ink_ratio: var_ink.sqrt(),
            mean_contour_to_stroke_ratio: mean_ratio,
            min_contour_to_stroke_ratio: min_ratio,
            mean_centroid_offset_x: cx_sum / n,
            mean_centroid_offset_y: cy_sum / n,
            cursive_connectivity: connectivity,
        }
    }
}

/// Configurable thresholds for the deterministic Quality Gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityGateConfig {
    pub min_bbox_extent: f64,
    pub max_bbox_overflow: f64,
    pub min_ink_ratio: f64,
    pub max_ink_ratio: f64,
    pub max_aspect_ratio_drift: f64,
    pub max_centroid_offset_x: f64,
    pub max_centroid_offset_y: f64,
    pub min_component_coverage: f64,
    pub min_fragment_area: f64,
    pub max_fragment_area_ratio: f64,
    pub detached_fragment_gap: f64,
    pub min_contour_to_stroke_ratio: f64,
    pub max_contour_to_stroke_ratio: f64,
    pub fail_on_missing_extrema: bool,
    pub max_routine_strokes: usize,
    pub max_routine_segments: usize,
    pub max_local_retries: u32,
}

impl Default for QualityGateConfig {
    fn default() -> Self {
        Self {
            min_bbox_extent: 40.0,
            max_bbox_overflow: 150.0,
            min_ink_ratio: 0.03,
            max_ink_ratio: 0.78,
            max_aspect_ratio_drift: 2.2,
            max_centroid_offset_x: 240.0,
            max_centroid_offset_y: 240.0,
            min_component_coverage: 0.04,
            min_fragment_area: 400.0,
            max_fragment_area_ratio: 0.015,
            detached_fragment_gap: 40.0,
            min_contour_to_stroke_ratio: 0.45,
            max_contour_to_stroke_ratio: 2.5,
            fail_on_missing_extrema: true,
            max_routine_strokes: 36,
            max_routine_segments: 512,
            max_local_retries: 2,
        }
    }
}

/// Audit a post-cleanup `CanonicalGlyph` against geometric and `StructuralSkeleton` rules.
pub fn audit_glyph(
    glyph: &CanonicalGlyph,
    skeleton: Option<&StructuralSkeleton>,
    style_stats: &StyleStats,
    config: &QualityGateConfig,
    local_retries_used: u32,
) -> GlyphAuditReport {
    audit_contours_impl(
        glyph.codepoint(),
        glyph.contours(),
        glyph.fill_rule(),
        skeleton,
        style_stats,
        config,
        local_retries_used,
    )
}

/// Warning-only disposition for confirmed **Sample Glyphs** (never regenerated or escalated).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SampleAuditDisposition {
    PreservedClean,
    PreservedWithWarnings,
}

/// Warning-only audit result for a confirmed `SampleGlyph`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SampleAuditReport {
    pub codepoint: char,
    pub disposition: SampleAuditDisposition,
    pub preserved: bool,
    pub metrics: GlyphAuditMetrics,
    pub warnings: Vec<GlyphDefect>,
}

/// Audit a confirmed `SampleGlyph` against geometric and `StructuralSkeleton` rules in
/// warning-only mode: divergences emit diagnostics without ever triggering regeneration,
/// replacement, or Astra escalation.
pub fn audit_sample_glyph_warning_only(
    glyph: &CanonicalGlyph,
    skeleton: Option<&StructuralSkeleton>,
    style_stats: &StyleStats,
    config: &QualityGateConfig,
) -> QaResult<SampleAuditReport> {
    if !matches!(glyph.provenance(), GlyphProvenance::SampleGlyph { .. }) {
        return Err(QaError::InvalidInput(format!(
            "audit_sample_glyph_warning_only requires SampleGlyph provenance for U+{:04X}",
            glyph.codepoint() as u32
        )));
    }
    let raw_report = audit_contours_impl(
        glyph.codepoint(),
        glyph.contours(),
        glyph.fill_rule(),
        skeleton,
        style_stats,
        config,
        0,
    );
    let warnings: Vec<GlyphDefect> = raw_report
        .defects
        .into_iter()
        .map(|mut d| {
            if d.severity > DefectSeverity::Warning {
                d.severity = DefectSeverity::Warning;
            }
            d
        })
        .collect();
    let disposition = if warnings.is_empty() {
        SampleAuditDisposition::PreservedClean
    } else {
        SampleAuditDisposition::PreservedWithWarnings
    };
    Ok(SampleAuditReport {
        codepoint: glyph.codepoint(),
        disposition,
        preserved: true,
        metrics: raw_report.metrics,
        warnings,
    })
}

/// Audit a pre-cleanup `RawOutline` (used for diagnostics and tests before `pathops`).
pub fn audit_outline(
    outline: &RawOutline,
    skeleton: Option<&StructuralSkeleton>,
    style_stats: &StyleStats,
    config: &QualityGateConfig,
    local_retries_used: u32,
) -> GlyphAuditReport {
    let codepoint = outline.codepoint.unwrap_or('\u{FFFD}');
    audit_contours_impl(
        codepoint,
        &outline.contours,
        outline.fill_rule,
        skeleton,
        style_stats,
        config,
        local_retries_used,
    )
}

fn audit_contours_impl(
    codepoint: char,
    contours: &[CubicContour],
    fill_rule: FillRule,
    skeleton: Option<&StructuralSkeleton>,
    style_stats: &StyleStats,
    config: &QualityGateConfig,
    local_retries_used: u32,
) -> GlyphAuditReport {
    let mut defects = Vec::new();
    let contour_count = contours.len();
    let segment_count: usize = contours.iter().map(|c| c.segments.len()).sum();

    let mut invalid_geometry = false;
    let mut outer_contour_count = 0usize;
    let mut hole_contour_count = 0usize;
    let mut total_outer_area = 0.0f64;

    if contours.is_empty() {
        invalid_geometry = true;
        defects.push(GlyphDefect::new(
            DefectKind::EmptyOutline,
            DefectSeverity::Critical,
            "outline contains zero contours",
            None,
        ));
    }

    for (idx, contour) in contours.iter().enumerate() {
        if contour.is_empty() {
            invalid_geometry = true;
            defects.push(GlyphDefect::new(
                DefectKind::InvalidGeometry,
                DefectSeverity::Critical,
                format!("contour {idx} has zero segments"),
                None,
            ));
            continue;
        }
        if !contour.is_finite() {
            invalid_geometry = true;
            defects.push(GlyphDefect::new(
                DefectKind::InvalidGeometry,
                DefectSeverity::Critical,
                format!("contour {idx} contains non-finite coordinates"),
                None,
            ));
            continue;
        }
        if !contour.is_closed(CONTOUR_CLOSURE_TOL) {
            invalid_geometry = true;
            defects.push(GlyphDefect::new(
                DefectKind::InvalidGeometry,
                DefectSeverity::Critical,
                format!("contour {idx} is not closed within {CONTOUR_CLOSURE_TOL} UPM"),
                None,
            ));
        }
        let area = contour.signed_area();
        if !area.is_finite() || area.abs() <= MIN_CONTOUR_AREA {
            invalid_geometry = true;
            defects.push(GlyphDefect::new(
                DefectKind::InvalidGeometry,
                DefectSeverity::Critical,
                format!("contour {idx} is degenerate (area={area:.4})"),
                None,
            ));
        } else if area < 0.0 {
            outer_contour_count += 1;
            total_outer_area += area.abs();
        } else {
            hole_contour_count += 1;
        }
    }

    let intersections = if !contours.is_empty() && contours.iter().all(|c| c.is_finite()) {
        find_self_intersections(contours)
    } else {
        Vec::new()
    };
    let self_intersection_count = intersections.len();
    if self_intersection_count > 0 {
        invalid_geometry = true;
        defects.push(GlyphDefect::new(
            DefectKind::SelfIntersection,
            DefectSeverity::Error,
            format!("detected {self_intersection_count} self-intersections/overlaps"),
            None,
        ));
    }

    let missing_extrema = if !contours.is_empty() && contours.iter().all(|c| c.is_finite()) {
        missing_extrema_count(contours, EXTREMA_T_TOL)
    } else {
        0
    };
    if missing_extrema > 0 {
        let severity = if config.fail_on_missing_extrema {
            DefectSeverity::Error
        } else {
            DefectSeverity::Warning
        };
        defects.push(GlyphDefect::new(
            DefectKind::MissingExtrema,
            severity,
            format!("{missing_extrema} cubic segments missing H/V extrema"),
            None,
        ));
    }

    let bbox = contours
        .iter()
        .filter_map(CubicContour::bbox)
        .reduce(BBox::union);
    let aspect_ratio = bbox.and_then(|b| {
        if b.height() > 1e-6 {
            Some(b.width() / b.height())
        } else {
            None
        }
    });

    if let Some(b) = bbox {
        if b.width() < config.min_bbox_extent && b.height() < config.min_bbox_extent {
            invalid_geometry = true;
            defects.push(GlyphDefect::new(
                DefectKind::EmptyBBox,
                DefectSeverity::Critical,
                format!("bbox collapsed to {:.1}x{:.1} UPM", b.width(), b.height()),
                None,
            ));
        }
        let ov = config.max_bbox_overflow;
        if b.min_x < -ov
            || b.max_x > CANONICAL_UPEM + ov
            || b.min_y < CANONICAL_DESCENDER - ov
            || b.max_y > CANONICAL_ASCENDER + ov
        {
            defects.push(GlyphDefect::new(
                DefectKind::ExplodedBBox,
                DefectSeverity::Error,
                format!(
                    "bbox [{:.1},{:.1}]..[{:.1},{:.1}] exceeds em-box overflow tolerance {ov:.1}",
                    b.min_x, b.min_y, b.max_x, b.max_y
                ),
                None,
            ));
        }
    } else if !contours.is_empty() {
        invalid_geometry = true;
    }

    // Deterministic raster pass for ink ratio, optical centroid, and placement-box coverage.
    let bitmap = if !contours.is_empty() && contours.iter().all(|c| c.is_finite()) {
        let opts = llmfont_core::RasterOptions {
            width: RASTER_SIZE,
            height: RASTER_SIZE,
            view_box: BBox::canonical_em_box(),
            supersample: RASTER_SUPERSAMPLE,
        };
        rasterize_contours(contours, fill_rule, &opts).ok()
    } else {
        None
    };

    let (ink_ratio, centroid_offset_x, centroid_offset_y) = bitmap
        .as_ref()
        .map(measure_bitmap_stats)
        .unwrap_or((0.0, 0.0, 0.0));

    let effective_min_ink = if style_stats.sample_count > 0 {
        config
            .min_ink_ratio
            .min((style_stats.mean_ink_ratio - 3.0 * style_stats.std_ink_ratio).max(0.015))
    } else {
        config.min_ink_ratio
    };
    let effective_max_ink = if style_stats.sample_count > 0 {
        config
            .max_ink_ratio
            .max((style_stats.mean_ink_ratio + 3.0 * style_stats.std_ink_ratio).min(0.88))
    } else {
        config.max_ink_ratio
    };

    if ink_ratio < effective_min_ink || ink_ratio > effective_max_ink {
        if ink_ratio <= 1e-6 {
            invalid_geometry = true;
        }
        defects.push(GlyphDefect::new(
            DefectKind::InkRatioOutOfRange,
            DefectSeverity::Error,
            format!(
                "ink ratio {ink_ratio:.4} outside [{effective_min_ink:.4}, {effective_max_ink:.4}]"
            ),
            None,
        ));
    }

    let expected_cx = if style_stats.sample_count > 0 {
        style_stats.mean_centroid_offset_x
    } else {
        0.0
    };
    let expected_cy = if style_stats.sample_count > 0 {
        style_stats.mean_centroid_offset_y
    } else {
        0.0
    };
    if (centroid_offset_x - expected_cx).abs() > config.max_centroid_offset_x
        || (centroid_offset_y - expected_cy).abs() > config.max_centroid_offset_y
    {
        defects.push(GlyphDefect::new(
            DefectKind::OpticalImbalance,
            DefectSeverity::Error,
            format!(
                "centroid offset ({centroid_offset_x:.1}, {centroid_offset_y:.1}) deviates from target ({expected_cx:.1}, {expected_cy:.1})"
            ),
            None,
        ));
    }

    // Detached micro-fragments relative to dominant outer contours.
    let detached_count = count_detached_fragments(contours, total_outer_area, config);
    if detached_count > 0 {
        defects.push(GlyphDefect::new(
            DefectKind::DetachedFragment,
            DefectSeverity::Error,
            format!("detected {detached_count} detached micro-fragment(s)"),
            None,
        ));
    }

    // StructuralSkeleton checks.
    let mut expected_stroke_count = None;
    let mut min_component_coverage = None;
    let mut mean_component_coverage = None;
    let mut complexity_exceeded = segment_count > config.max_routine_segments;

    if let Some(skel) = skeleton {
        expected_stroke_count = Some(skel.stroke_count);
        if skel.stroke_count > config.max_routine_strokes {
            complexity_exceeded = true;
        }
        if !skel.structural_basis_available {
            defects.push(GlyphDefect::new(
                DefectKind::MissingStructuralBasis,
                DefectSeverity::Error,
                "structural skeleton basis unavailable (missing pinned version or component)",
                None,
            ));
        } else {
            if let (Some(actual_ar), true) = (aspect_ratio, skel.aspect_ratio.is_finite() && skel.aspect_ratio > 0.05) {
                let ratio = (actual_ar / skel.aspect_ratio).max(skel.aspect_ratio / actual_ar);
                if ratio > config.max_aspect_ratio_drift {
                    defects.push(GlyphDefect::new(
                        DefectKind::AspectRatioMismatch,
                        DefectSeverity::Error,
                        format!(
                            "aspect ratio {actual_ar:.2} drifts {ratio:.2}x from skeleton {:.2}",
                            skel.aspect_ratio
                        ),
                        None,
                    ));
                }
            }

            if let Some(ref bmp) = bitmap {
                if !skel.placement_boxes.is_empty() {
                    let mut coverages = Vec::with_capacity(skel.placement_boxes.len());
                    for (comp_id, pbox) in &skel.placement_boxes {
                        let cov = placement_box_ink_coverage(bmp, *pbox);
                        coverages.push(cov);
                        if cov < config.min_component_coverage {
                            defects.push(GlyphDefect::new(
                                DefectKind::MissingComponent,
                                DefectSeverity::Error,
                                format!("component `{comp_id}` placement box has only {cov:.4} ink coverage"),
                                Some(comp_id.clone()),
                            ));
                        } else if cov < config.min_component_coverage * 1.8 {
                            defects.push(GlyphDefect::new(
                                DefectKind::ComponentCoverageLow,
                                DefectSeverity::Warning,
                                format!("component `{comp_id}` placement box coverage is low ({cov:.4})"),
                                Some(comp_id.clone()),
                            ));
                        }
                    }
                    let min_c = coverages.iter().copied().fold(f64::INFINITY, f64::min);
                    let mean_c = coverages.iter().sum::<f64>() / (coverages.len() as f64);
                    min_component_coverage = Some(min_c);
                    mean_component_coverage = Some(mean_c);
                }
            }

            // Stroke/contour ratio with style-aware cursive tolerance.
            if skel.stroke_count >= 2 && outer_contour_count > 0 {
                let ratio = outer_contour_count as f64 / skel.stroke_count as f64;
                let min_ratio = effective_min_contour_ratio(style_stats, config);
                let max_ratio = config.max_contour_to_stroke_ratio;
                let coverage_ok = min_component_coverage
                    .map(|c| c >= config.min_component_coverage)
                    .unwrap_or(true);
                let allow_cursive_merge =
                    style_stats.cursive_connectivity >= 0.45 && coverage_ok;

                if ratio < min_ratio && !allow_cursive_merge {
                    defects.push(GlyphDefect::new(
                        DefectKind::MergedStrokes,
                        DefectSeverity::Error,
                        format!(
                            "outer contour/stroke ratio {ratio:.2} ({outer_contour_count}/{}) below {min_ratio:.2}",
                            skel.stroke_count
                        ),
                        None,
                    ));
                } else if ratio > max_ratio {
                    defects.push(GlyphDefect::new(
                        DefectKind::BrokenStrokes,
                        DefectSeverity::Error,
                        format!(
                            "outer contour/stroke ratio {ratio:.2} ({outer_contour_count}/{}) exceeds {max_ratio:.2}",
                            skel.stroke_count
                        ),
                        None,
                    ));
                }
            }
        }
    } else {
        defects.push(GlyphDefect::new(
            DefectKind::MissingStructuralBasis,
            DefectSeverity::Error,
            "structural skeleton missing; cannot clear generated glyph as RoutineGlyph",
            None,
        ));
    }

    if complexity_exceeded {
        defects.push(GlyphDefect::new(
            DefectKind::ComplexityExceeded,
            DefectSeverity::Warning,
            format!(
                "glyph exceeds conservative routine bounds (strokes={:?}/{}, segments={segment_count}/{})",
                expected_stroke_count, config.max_routine_strokes, config.max_routine_segments
            ),
            None,
        ));
    }

    let is_valid_non_empty = !invalid_geometry && ink_ratio > 1e-6;
    let has_blocking_defect = defects
        .iter()
        .any(|d| matches!(d.severity, DefectSeverity::Error | DefectSeverity::Critical));
    let passed_local_gate = is_valid_non_empty && !has_blocking_defect;

    let disposition = if complexity_exceeded {
        GlyphAuditDisposition::HardGlyph
    } else if passed_local_gate {
        GlyphAuditDisposition::RoutineGlyph
    } else if local_retries_used < config.max_local_retries {
        GlyphAuditDisposition::LocalRetry
    } else {
        GlyphAuditDisposition::HardGlyph
    };

    let metrics = GlyphAuditMetrics {
        contour_count,
        segment_count,
        outer_contour_count,
        hole_contour_count,
        self_intersection_count,
        missing_extrema_count: missing_extrema,
        ink_ratio,
        bbox,
        aspect_ratio,
        centroid_offset_x,
        centroid_offset_y,
        expected_stroke_count,
        min_component_coverage,
        mean_component_coverage,
    };

    let composite_score = compute_composite_score(
        is_valid_non_empty,
        &metrics,
        &defects,
        skeleton,
        style_stats,
        config,
    );

    GlyphAuditReport {
        codepoint,
        disposition,
        is_valid_non_empty,
        passed_local_gate,
        complexity_exceeded,
        local_retries_used,
        composite_score,
        metrics,
        defects,
    }
}

fn effective_min_contour_ratio(style_stats: &StyleStats, config: &QualityGateConfig) -> f64 {
    if style_stats.sample_count > 0 && style_stats.cursive_connectivity > 0.0 {
        let floor = (style_stats.min_contour_to_stroke_ratio * 0.7).max(0.08);
        config
            .min_contour_to_stroke_ratio
            .min(floor)
    } else {
        config.min_contour_to_stroke_ratio
    }
}

fn measure_bitmap_stats(bmp: &GrayBitmap) -> (f64, f64, f64) {
    let total = (bmp.width as usize) * (bmp.height as usize);
    if total == 0 {
        return (0.0, 0.0, 0.0);
    }
    let mut ink = 0usize;
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    for y in 0..bmp.height {
        for x in 0..bmp.width {
            if bmp.get(x, y) >= INK_THRESHOLD {
                ink += 1;
                sum_x += (x as f64 + 0.5) / (bmp.width as f64) * CANONICAL_UPEM;
                // Raster row 0 corresponds to CANONICAL_ASCENDER (top).
                let y_frac = (y as f64 + 0.5) / (bmp.height as f64);
                sum_y += CANONICAL_ASCENDER - y_frac * CANONICAL_UPEM;
            }
        }
    }
    if ink == 0 {
        return (0.0, 0.0, 0.0);
    }
    let cx = sum_x / (ink as f64);
    let cy = sum_y / (ink as f64);
    (ink as f64 / total as f64, cx - EM_CENTER_X, cy - EM_CENTER_Y)
}

fn placement_box_ink_coverage(bmp: &GrayBitmap, pbox: PlacementBox) -> f64 {
    let x0 = ((pbox.x1 / 200.0).clamp(0.0, 1.0) * bmp.width as f64).floor() as u32;
    let x1 = ((pbox.x2 / 200.0).clamp(0.0, 1.0) * bmp.width as f64).ceil() as u32;
    let y0 = ((pbox.y1 / 200.0).clamp(0.0, 1.0) * bmp.height as f64).floor() as u32;
    let y1 = ((pbox.y2 / 200.0).clamp(0.0, 1.0) * bmp.height as f64).ceil() as u32;

    let x0 = x0.min(bmp.width.saturating_sub(1));
    let y0 = y0.min(bmp.height.saturating_sub(1));
    let x1 = x1.max(x0 + 1).min(bmp.width);
    let y1 = y1.max(y0 + 1).min(bmp.height);

    let mut total = 0usize;
    let mut ink = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            total += 1;
            if bmp.get(x, y) >= INK_THRESHOLD {
                ink += 1;
            }
        }
    }
    if total == 0 {
        0.0
    } else {
        ink as f64 / total as f64
    }
}

fn count_detached_fragments(
    contours: &[CubicContour],
    total_outer_area: f64,
    config: &QualityGateConfig,
) -> usize {
    if total_outer_area <= MIN_CONTOUR_AREA {
        return 0;
    }
    let outers: Vec<(f64, BBox)> = contours
        .iter()
        .filter_map(|c| {
            let area = c.signed_area();
            if area < -MIN_CONTOUR_AREA && c.is_finite() {
                c.bbox().map(|b| (area.abs(), b))
            } else {
                None
            }
        })
        .collect();
    if outers.len() <= 1 {
        return 0;
    }

    let is_small = |area: f64| {
        area < config.min_fragment_area && (area / total_outer_area) < config.max_fragment_area_ratio
    };
    let large_boxes: Vec<BBox> = outers
        .iter()
        .filter(|&&(area, _)| !is_small(area))
        .map(|&(_, b)| b)
        .collect();
    if large_boxes.is_empty() {
        return 0;
    }

    outers
        .iter()
        .filter(|&&(area, b)| {
            is_small(area)
                && large_boxes
                    .iter()
                    .all(|&lb| bbox_distance(b, lb) > config.detached_fragment_gap)
        })
        .count()
}

fn bbox_distance(a: BBox, b: BBox) -> f64 {
    let dx = (a.min_x - b.max_x).max(b.min_x - a.max_x).max(0.0);
    let dy = (a.min_y - b.max_y).max(b.min_y - a.max_y).max(0.0);
    dx.hypot(dy)
}

fn compute_composite_score(
    is_valid_non_empty: bool,
    metrics: &GlyphAuditMetrics,
    defects: &[GlyphDefect],
    skeleton: Option<&StructuralSkeleton>,
    style_stats: &StyleStats,
    config: &QualityGateConfig,
) -> f64 {
    if !is_valid_non_empty {
        return 0.0;
    }

    let target_ink = style_stats.mean_ink_ratio.clamp(0.08, 0.55);
    let ink_score = (1.0 - (metrics.ink_ratio - target_ink).abs() / 0.5).clamp(0.0, 1.0);

    let balance_dist = (metrics.centroid_offset_x - style_stats.mean_centroid_offset_x)
        .hypot(metrics.centroid_offset_y - style_stats.mean_centroid_offset_y);
    let balance_score = (1.0 - balance_dist / 500.0).clamp(0.0, 1.0);

    let coverage_score = metrics
        .mean_component_coverage
        .map(|c| (c / 0.25).clamp(0.0, 1.0))
        .unwrap_or(0.8);

    let aspect_score = match (metrics.aspect_ratio, skeleton) {
        (Some(ar), Some(skel)) if skel.aspect_ratio > 0.05 && skel.aspect_ratio.is_finite() => {
            let drift = (ar / skel.aspect_ratio).max(skel.aspect_ratio / ar);
            (1.0 - (drift - 1.0) / config.max_aspect_ratio_drift).clamp(0.0, 1.0)
        }
        _ => 0.85,
    };

    let penalty: f64 = defects
        .iter()
        .map(|d| match d.severity {
            DefectSeverity::Info => 0.0,
            DefectSeverity::Warning => 0.04,
            DefectSeverity::Error => 0.18,
            DefectSeverity::Critical => 0.45,
        })
        .sum();

    let raw = 0.25 * ink_score + 0.20 * balance_score + 0.35 * coverage_score + 0.20 * aspect_score;
    (raw - penalty).clamp(0.0, 1.0)
}

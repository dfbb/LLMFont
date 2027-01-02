//! Pure-Rust PathOps contour cleanup over `kurbo` (zero C++ Skia dependency).

pub mod error;
mod geometry;
mod planar;
mod refit;
mod validate;

pub use error::{CleanupDiagnostics, PathOpsError, PathOpsResult};
pub use geometry::{insert_extrema, missing_extrema_count};
pub use planar::{boolean_union, find_self_intersections, try_find_self_intersections};
pub use refit::refit_contours;
pub use validate::{
    audit_contour_geometry, normalize_winding, validate_contours, ContourGeometryReport,
};

use llmfont_core::{CanonicalGlyph, CubicContour, FillRule, GlyphProvenance, Point, RawOutline};

/// Default minimum absolute contour area (square UPM) matched to the `1000 UPM` integer `glyf` grid.
pub const DEFAULT_MIN_CONTOUR_AREA: f64 = 4.0;
/// Default minimum segment length (UPM) matched to TrueType `i16` quantization.
pub const DEFAULT_MIN_SEGMENT_LEN: f64 = 0.05;

/// Controls coordinate positioning and advance width emitted on cleaned glyphs.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MetricsPolicy {
    /// Horizontally center ink within a `1000.0` advance width (Han Characters).
    HanCentered1000,
    /// Preserve input coordinates verbatim and assign the caller-supplied `advance_width`.
    PreserveMetrics { advance_width: f64 },
}

/// Parameters controlling geometric cleanup and constrained cubic refitting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CleanupConfig {
    /// Maximum allowed geometric deviation (UPM) during cubic Bézier refitting.
    pub refit_tolerance: f64,
    /// Tangent turn threshold (radians) above which junctions are preserved as corners.
    pub corner_angle_rad: f64,
    /// Minimum absolute contour area (square UPM); smaller micro-fragments are removed.
    pub min_contour_area: f64,
    /// Minimum segment chord/extent length (UPM); shorter degenerate edges are removed.
    pub min_segment_len: f64,
    /// Enable error-bounded cubic refitting with mandatory post-refit verification & rollback.
    pub enable_refit: bool,
}

impl Default for CleanupConfig {
    fn default() -> Self {
        Self {
            refit_tolerance: 0.25,
            corner_angle_rad: 0.35,
            min_contour_area: DEFAULT_MIN_CONTOUR_AREA,
            min_segment_len: DEFAULT_MIN_SEGMENT_LEN,
            enable_refit: true,
        }
    }
}

/// Summary metadata returned alongside a cleaned `CanonicalGlyph`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CleanupReport {
    pub rolled_back_refit: bool,
    pub input_contours: usize,
    pub output_contours: usize,
    pub input_segments: usize,
    pub output_segments: usize,
}

/// Detected crossing or overlap between contour segments.
#[derive(Debug, Clone, PartialEq)]
pub struct SelfIntersection {
    pub contour_a: usize,
    pub seg_a: usize,
    pub contour_b: usize,
    pub seg_b: usize,
    pub point: Point,
    pub is_overlap: bool,
}

/// Clean a pre-cleanup `RawOutline` into a validated `CanonicalGlyph`.
pub fn cleanup_outline(
    outline: &RawOutline,
    provenance: GlyphProvenance,
    policy: MetricsPolicy,
    config: &CleanupConfig,
) -> PathOpsResult<CanonicalGlyph> {
    cleanup_outline_with_report(outline, provenance, policy, config).map(|(g, _)| g)
}

/// Clean a pre-cleanup `RawOutline` into a validated `CanonicalGlyph` and return a report.
pub fn cleanup_outline_with_report(
    outline: &RawOutline,
    provenance: GlyphProvenance,
    policy: MetricsPolicy,
    config: &CleanupConfig,
) -> PathOpsResult<(CanonicalGlyph, CleanupReport)> {
    validate_config(config)?;
    validate_policy(policy)?;
    let codepoint = outline.codepoint.ok_or(PathOpsError::MissingCodepoint)?;
    validate_finite(&outline.contours)?;
    if outline.contours.is_empty() {
        return Err(PathOpsError::EmptyOutline);
    }
    let (cleaned, rolled_back_refit) =
        cleanup_contours_inner(&outline.contours, outline.fill_rule, config)?;
    let (positioned, advance_width) = validate::apply_metrics_policy(&cleaned, policy)?;
    let input_segments = outline.contours.iter().map(|c| c.segments.len()).sum();
    let output_segments = positioned.iter().map(|c| c.segments.len()).sum();
    let output_contours = positioned.len();
    let glyph = CanonicalGlyph::try_new(codepoint, positioned, advance_width, provenance)?;
    Ok((
        glyph,
        CleanupReport {
            rolled_back_refit,
            input_contours: outline.contours.len(),
            output_contours,
            input_segments,
            output_segments,
        },
    ))
}

/// Standalone contour cleanup returning non-overlapping, CW-outer/CCW-inner cubic contours.
pub fn cleanup_contours(
    contours: &[CubicContour],
    fill_rule: FillRule,
    config: &CleanupConfig,
) -> PathOpsResult<Vec<CubicContour>> {
    validate_config(config)?;
    validate_finite(contours)?;
    if contours.is_empty() {
        return Err(PathOpsError::EmptyOutline);
    }
    cleanup_contours_inner(contours, fill_rule, config).map(|(c, _)| c)
}

fn cleanup_contours_inner(
    contours: &[CubicContour],
    fill_rule: FillRule,
    config: &CleanupConfig,
) -> PathOpsResult<(Vec<CubicContour>, bool)> {
    let unified = boolean_union(contours, fill_rule)?;
    let filtered: Vec<CubicContour> = unified
        .into_iter()
        .filter(|c| c.signed_area().abs() > config.min_contour_area)
        .collect();
    if filtered.is_empty() {
        return Err(PathOpsError::EmptyOutline);
    }
    let pre_refit = normalize_winding(&insert_extrema(&filtered))?;
    // Verify pre-refit baseline before attempting optional refit.
    validate_contours(&pre_refit, config.min_contour_area)?;

    if !config.enable_refit {
        return Ok((pre_refit, false));
    }

    let candidate = insert_extrema(&refit_contours(&pre_refit, config));
    if validate::post_refit_valid(&pre_refit, &candidate, config.min_contour_area) {
        Ok((candidate, false))
    } else {
        Ok((pre_refit, true))
    }
}

fn validate_config(config: &CleanupConfig) -> PathOpsResult<()> {
    if !config.refit_tolerance.is_finite() || config.refit_tolerance < 0.0 {
        return Err(PathOpsError::InvalidConfig(format!(
            "refit_tolerance must be finite and >= 0, got {}",
            config.refit_tolerance
        )));
    }
    if !config.corner_angle_rad.is_finite()
        || !(0.0..=std::f64::consts::PI).contains(&config.corner_angle_rad)
    {
        return Err(PathOpsError::InvalidConfig(format!(
            "corner_angle_rad must be in [0, PI], got {}",
            config.corner_angle_rad
        )));
    }
    if !config.min_contour_area.is_finite() || config.min_contour_area < 0.0 {
        return Err(PathOpsError::InvalidConfig(format!(
            "min_contour_area must be finite and >= 0, got {}",
            config.min_contour_area
        )));
    }
    if !config.min_segment_len.is_finite() || config.min_segment_len < 0.0 {
        return Err(PathOpsError::InvalidConfig(format!(
            "min_segment_len must be finite and >= 0, got {}",
            config.min_segment_len
        )));
    }
    Ok(())
}

fn validate_policy(policy: MetricsPolicy) -> PathOpsResult<()> {
    if let MetricsPolicy::PreserveMetrics { advance_width } = policy {
        if !advance_width.is_finite() || advance_width < 0.0 {
            return Err(PathOpsError::InvalidMetrics(format!(
                "advance_width must be finite and >= 0, got {advance_width}"
            )));
        }
    }
    Ok(())
}

fn validate_finite(contours: &[CubicContour]) -> PathOpsResult<()> {
    for (ci, contour) in contours.iter().enumerate() {
        for (si, seg) in contour.segments.iter().enumerate() {
            if !seg.is_finite() {
                return Err(PathOpsError::NonFinite {
                    contour_index: ci,
                    detail: format!("segment {si} contains NaN or Inf"),
                });
            }
        }
    }
    Ok(())
}

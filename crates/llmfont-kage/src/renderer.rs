use llmfont_core::{
    rasterize_glyph, CanonicalGlyph, CubicContour, CubicSegment, FillRule, Point, RasterOptions,
    RawOutline, Winding, CANONICAL_ASCENDER, HAN_ADVANCE_WIDTH, MIN_CONTOUR_AREA,
};
use serde::{Deserialize, Serialize};

use crate::error::{KageError, KageResult};
use crate::index::{GlyphStandard, GlyphWikiIndex};
use crate::kage_syntax::{KageStrokeKind, StrokePrimitive};
use crate::skeleton::{extract_skeleton_by_name, ExpansionLimits, StructuralSkeleton};

const KAGE_TO_UPM: f64 = 5.0; // 1000.0 / 200.0
const CURVE_STEPS: usize = 16;

/// Built-in KAGE outline synthesis style (strictly for **Content Reference**, never direct unstyled font inclusion).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum KageStyle {
    Mincho,
    Gothic,
}

/// Resolve, expand, and render a GlyphWiki entry into a `1000 UPM` Y-up `RawOutline`.
pub fn render_kage(
    index: &GlyphWikiIndex,
    name: &str,
    codepoint: Option<char>,
    standard: GlyphStandard,
    style: KageStyle,
    limits: ExpansionLimits,
) -> KageResult<RawOutline> {
    let skeleton = extract_skeleton_by_name(index, name, standard, limits)?;
    render_skeleton(&skeleton, codepoint, style)
}

/// Calligraphic brush parameters learned from **Sample Glyphs** for style-calibrated `BrushFallback`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrushProfile {
    /// Half-width for vertical/steep strokes in KAGE `200×200` space (`UPM / 5.0`).
    pub vertical_half_width: f64,
    /// Half-width for horizontal strokes in KAGE `200×200` space.
    pub horizontal_half_width: f64,
    /// Stroke-entry pressure multiplier (`>= 1.0`).
    pub head_pressure: f64,
    /// Stroke-exit pressure multiplier.
    pub tail_pressure: f64,
    /// Taper strength for sweeping `pie`/`na`/hook strokes in `[0.2, 0.95]`.
    pub taper_strength: f64,
    /// Estimated nib angle in radians from horizontal/vertical contrast.
    pub nib_angle_rad: f64,
    /// Mean foreground ink ratio across sample bboxes.
    pub ink_ratio: f64,
    /// Number of **Sample Glyphs** used to fit this profile.
    pub sample_count: usize,
}

impl BrushProfile {
    /// Fit brush width, contrast, pressure, and taper parameters from non-empty **Sample Glyphs**.
    pub fn fit_from_samples(samples: &[CanonicalGlyph]) -> KageResult<Self> {
        if samples.is_empty() {
            return Err(KageError::InvalidBrushProfile(
                "at least one Sample Glyph is required".to_string(),
            ));
        }

        const GRID: u32 = 128;
        const PX_TO_KAGE: f64 = 200.0 / GRID as f64;
        const THRESH: u8 = 128;
        let opts = RasterOptions::new(GRID, GRID);

        let mut v_widths: Vec<f64> = Vec::new();
        let mut h_widths: Vec<f64> = Vec::new();
        let mut all_widths: Vec<f64> = Vec::new();
        let mut ink_ratios: Vec<f64> = Vec::with_capacity(samples.len());

        for glyph in samples {
            let bmp = rasterize_glyph(glyph, &opts)
                .map_err(|e| KageError::InvalidBrushProfile(e.to_string()))?;
            let w = bmp.width as usize;
            let h = bmp.height as usize;

            let mut min_x = w;
            let mut max_x = 0usize;
            let mut min_y = h;
            let mut max_y = 0usize;
            let mut ink = 0usize;

            let mut row_run = vec![0u32; w * h];
            let mut col_run = vec![0u32; w * h];

            for y in 0..h {
                let mut x = 0;
                while x < w {
                    if bmp.pixels[y * w + x] >= THRESH {
                        let start = x;
                        while x < w && bmp.pixels[y * w + x] >= THRESH {
                            x += 1;
                        }
                        let len = (x - start) as u32;
                        min_x = min_x.min(start);
                        max_x = max_x.max(x - 1);
                        min_y = min_y.min(y);
                        max_y = max_y.max(y);
                        ink += len as usize;
                        for rx in start..x {
                            row_run[y * w + rx] = len;
                        }
                    } else {
                        x += 1;
                    }
                }
            }

            if ink == 0 {
                continue;
            }
            let bb_area = ((max_x - min_x + 1) * (max_y - min_y + 1)).max(1) as f64;
            ink_ratios.push(ink as f64 / bb_area);

            for x in 0..w {
                let mut y = 0;
                while y < h {
                    if bmp.pixels[y * w + x] >= THRESH {
                        let start = y;
                        while y < h && bmp.pixels[y * w + x] >= THRESH {
                            y += 1;
                        }
                        let len = (y - start) as u32;
                        for ry in start..y {
                            col_run[ry * w + x] = len;
                        }
                    } else {
                        y += 1;
                    }
                }
            }

            for i in 0..(w * h) {
                let hr = row_run[i];
                let vr = col_run[i];
                if hr == 0 || vr == 0 {
                    continue;
                }
                let hr_f = hr as f64 * PX_TO_KAGE;
                let vr_f = vr as f64 * PX_TO_KAGE;
                if hr_f * 1.3 < vr_f {
                    v_widths.push(hr_f);
                    all_widths.push(hr_f);
                } else if vr_f * 1.3 < hr_f {
                    h_widths.push(vr_f);
                    all_widths.push(vr_f);
                } else {
                    all_widths.push(hr_f.min(vr_f));
                }
            }
        }

        if all_widths.is_empty() {
            return Err(KageError::InvalidBrushProfile(
                "samples produced zero ink pixels".to_string(),
            ));
        }

        let med_all = quantile(&mut all_widths, 0.50);
        let p85 = quantile(&mut all_widths, 0.85);
        let p20 = quantile(&mut all_widths, 0.20);
        let v_med = if v_widths.is_empty() {
            med_all
        } else {
            quantile(&mut v_widths, 0.50)
        };
        let h_med = if h_widths.is_empty() {
            med_all * 0.75
        } else {
            quantile(&mut h_widths, 0.50)
        };

        let vertical_half_width = (v_med * 0.5).clamp(1.2, 16.0);
        let horizontal_half_width = (h_med * 0.5).clamp(1.0, 14.0);
        let head_pressure = (p85 / med_all.max(0.5)).clamp(1.05, 1.55);
        let tail_pressure = (0.85 + 0.15 * (p20 / med_all.max(0.5))).clamp(0.75, 1.15);
        let taper_strength = ((p85 - p20) / p85.max(0.5)).clamp(0.25, 0.90);
        let nib_angle_rad = (horizontal_half_width / vertical_half_width)
            .atan()
            .clamp(0.15, 1.40);
        let ink_ratio = ink_ratios.iter().sum::<f64>() / ink_ratios.len().max(1) as f64;

        Ok(Self {
            vertical_half_width,
            horizontal_half_width,
            head_pressure,
            tail_pressure,
            taper_strength,
            nib_angle_rad,
            ink_ratio,
            sample_count: samples.len(),
        })
    }
}

fn quantile(vals: &mut [f64], q: f64) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let idx = ((vals.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    vals[idx]
}

/// Render a **Structural Skeleton** using style-fitted brush-stroke modulation (`BrushFallback`).
/// Produces organic single-contour brush strokes with zero raw Mincho uroko/kakato pasting.
pub fn render_brush_fallback(
    skeleton: &StructuralSkeleton,
    profile: &BrushProfile,
    codepoint: Option<char>,
) -> KageResult<RawOutline> {
    const K_MAGE: f64 = 10.0;
    let mut contours = Vec::new();

    for s in &skeleton.strokes {
        let p = &s.primitive;
        let a2 = p.a2_base();
        let a3 = p.a3_base();
        let is_dot = a2 == 7 && a3 == 8;
        let is_na = (a2 == 7 || a2 == 27) && a3 == 0;
        let is_pie = a3 == 7;
        let is_hook = a3 == 4 || a3 == 5;

        for raw_seg in stroke_centerline_segments(p, K_MAGE) {
            let seg = if raw_seg.len() == 2 {
                resample_line(raw_seg[0], raw_seg[1], 10)
            } else {
                raw_seg
            };
            let len = seg.len().max(2);
            let hws: Vec<f64> = (0..len)
                .map(|i| {
                    let t = i as f64 / (len - 1) as f64;
                    let prev = if i > 0 { seg[i - 1] } else { seg[i] };
                    let next = if i + 1 < len { seg[i + 1] } else { seg[i] };
                    let d = unit_dir(prev, next, [1.0, 0.0]);
                    let theta = d[1].atan2(d[0]) - profile.nib_angle_rad;
                    let horiz = theta.cos().abs();
                    let base_hw = profile.horizontal_half_width * horiz
                        + profile.vertical_half_width * (1.0 - horiz);

                    // Smooth calligraphic entry press -> subtle waist -> exit press or sweep taper.
                    let env = if is_dot {
                        0.30 + 0.85 * t.powf(0.65)
                    } else if is_na {
                        let start = 1.0 - profile.taper_strength * 0.72;
                        start + (profile.head_pressure - start) * t.powf(0.65)
                    } else if is_pie {
                        let min_w = (1.0 - profile.taper_strength).max(0.18);
                        profile.head_pressure * (1.0 - t).powf(0.6).max(min_w / profile.head_pressure)
                    } else if is_hook && t > 0.72 {
                        let frac = (t - 0.72) / 0.28;
                        let tip = (1.0 - profile.taper_strength).max(0.22);
                        1.0 + (tip - 1.0) * frac
                    } else {
                        let head_bump = (profile.head_pressure - 1.0) * (-((t / 0.18).powi(2))).exp();
                        let tail_bump =
                            (profile.tail_pressure - 1.0) * (-(((1.0 - t) / 0.20).powi(2))).exp();
                        let waist = -0.08 * (std::f64::consts::PI * t).sin();
                        (1.0 + head_bump + tail_bump + waist).max(0.35)
                    };
                    (base_hw * env).max(0.6)
                })
                .collect();
            push_ribbon_contour(&mut contours, &seg, &hws);
        }
    }

    Ok(RawOutline::new(
        codepoint,
        contours,
        FillRule::NonZero,
        Some(HAN_ADVANCE_WIDTH),
    ))
}

fn resample_line(a: [f64; 2], b: [f64; 2], steps: usize) -> Vec<[f64; 2]> {
    (0..=steps)
        .map(|i| {
            let t = i as f64 / steps as f64;
            [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
        })
        .collect()
}

/// Render an already-expanded **Structural Skeleton** into a `1000 UPM` Y-up `RawOutline`.
pub fn render_skeleton(
    skeleton: &StructuralSkeleton,
    codepoint: Option<char>,
    style: KageStyle,
) -> KageResult<RawOutline> {
    let mut contours = Vec::new();
    for s in &skeleton.strokes {
        match style {
            KageStyle::Mincho => render_stroke_mincho(&s.primitive, &mut contours),
            KageStyle::Gothic => render_stroke_gothic(&s.primitive, &mut contours),
        }
    }
    Ok(RawOutline::new(
        codepoint,
        contours,
        FillRule::NonZero,
        Some(HAN_ADVANCE_WIDTH),
    ))
}

#[inline]
pub(crate) fn kage_to_upm(pt: [f64; 2]) -> Point {
    Point::new(pt[0] * KAGE_TO_UPM, CANONICAL_ASCENDER - pt[1] * KAGE_TO_UPM)
}

pub(crate) fn push_polygon_contour(out: &mut Vec<CubicContour>, pts_kage: &[[f64; 2]]) {
    let mut cleaned: Vec<Point> = Vec::with_capacity(pts_kage.len());
    for &p in pts_kage {
        if !p[0].is_finite() || !p[1].is_finite() {
            continue;
        }
        let upm = kage_to_upm(p);
        if cleaned
            .last()
            .is_some_and(|prev| prev.distance(upm) < 1e-3)
        {
            continue;
        }
        cleaned.push(upm);
    }
    if cleaned.len() >= 2 && cleaned[0].distance(*cleaned.last().unwrap()) < 1e-3 {
        cleaned.pop();
    }
    if cleaned.len() < 3 {
        return;
    }

    let mut segs = Vec::with_capacity(cleaned.len());
    for i in 0..cleaned.len() {
        let a = cleaned[i];
        let b = cleaned[(i + 1) % cleaned.len()];
        segs.push(CubicSegment::from_line(a, b));
    }

    let mut contour = CubicContour::new(segs);
    if contour.signed_area().abs() <= MIN_CONTOUR_AREA {
        return;
    }
    if contour.winding() == Some(Winding::CounterClockwise) {
        contour.reverse();
    }
    out.push(contour);
}

pub(crate) fn push_ribbon_contour(
    out: &mut Vec<CubicContour>,
    centerline: &[[f64; 2]],
    half_widths: &[f64],
) {
    if centerline.len() < 2 || centerline.len() != half_widths.len() {
        return;
    }
    let n = centerline.len();
    let mut left = Vec::with_capacity(n);
    let mut right = Vec::with_capacity(n);

    for i in 0..n {
        let prev = if i > 0 { centerline[i - 1] } else { centerline[i] };
        let next = if i + 1 < n { centerline[i + 1] } else { centerline[i] };
        let tx = next[0] - prev[0];
        let ty = next[1] - prev[1];
        let len = tx.hypot(ty);
        let (nx, ny) = if len < 1e-6 {
            (0.0, 1.0)
        } else {
            (-ty / len, tx / len)
        };
        let hw = half_widths[i].max(0.25);
        left.push([centerline[i][0] + nx * hw, centerline[i][1] + ny * hw]);
        right.push([centerline[i][0] - nx * hw, centerline[i][1] - ny * hw]);
    }

    let mut poly = left;
    right.reverse();
    poly.extend(right);
    push_polygon_contour(out, &poly);
}

pub(crate) fn sample_quad(p0: [f64; 2], p1: [f64; 2], p2: [f64; 2], steps: usize) -> Vec<[f64; 2]> {
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f64 / steps as f64;
        let s = 1.0 - t;
        pts.push([
            s * s * p0[0] + 2.0 * s * t * p1[0] + t * t * p2[0],
            s * s * p0[1] + 2.0 * s * t * p1[1] + t * t * p2[1],
        ]);
    }
    pts
}

pub(crate) fn sample_cubic(
    p0: [f64; 2],
    p1: [f64; 2],
    p2: [f64; 2],
    p3: [f64; 2],
    steps: usize,
) -> Vec<[f64; 2]> {
    let mut pts = Vec::with_capacity(steps + 1);
    for i in 0..=steps {
        let t = i as f64 / steps as f64;
        let s = 1.0 - t;
        pts.push([
            s * s * s * p0[0]
                + 3.0 * s * s * t * p1[0]
                + 3.0 * s * t * t * p2[0]
                + t * t * t * p3[0],
            s * s * s * p0[1]
                + 3.0 * s * s * t * p1[1]
                + 3.0 * s * t * t * p2[1]
                + t * t * t * p3[1],
        ]);
    }
    pts
}

pub(crate) fn unit_dir(from: [f64; 2], to: [f64; 2], fallback: [f64; 2]) -> [f64; 2] {
    let dx = to[0] - from[0];
    let dy = to[1] - from[1];
    let len = dx.hypot(dy);
    if len < 1e-6 {
        fallback
    } else {
        [dx / len, dy / len]
    }
}

pub(crate) fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    (b[0] - a[0]).hypot(b[1] - a[1])
}

/// Build the centerline points for a KAGE stroke primitive (with corner rounding and optional hooks).
pub(crate) fn stroke_centerline_segments(p: &StrokePrimitive, k_mage: f64) -> Vec<Vec<[f64; 2]>> {
    let a3 = p.a3_base();
    match p.kind() {
        KageStrokeKind::Line => {
            if a3 == 4 {
                let d = unit_dir(p.p2, p.p1, [0.0, -1.0]);
                let t1 = [p.p2[0] + d[0] * k_mage, p.p2[1] + d[1] * k_mage];
                let hook_end = [p.p2[0] - k_mage * 1.8, p.p2[1] - k_mage * 0.4];
                let mut pts = vec![p.p1, t1];
                pts.extend(sample_quad(t1, p.p2, hook_end, 8).into_iter().skip(1));
                vec![pts]
            } else {
                vec![vec![p.p1, p.p2]]
            }
        }
        KageStrokeKind::Curve => {
            let mut pts = sample_quad(p.p1, p.p2, p.p3, CURVE_STEPS);
            if a3 == 4 {
                let hook_end = [p.p3[0] - k_mage * 1.6, p.p3[1] - k_mage * 0.4];
                pts.extend(sample_quad(p.p3, [p.p3[0] - k_mage * 0.8, p.p3[1]], hook_end, 6).into_iter().skip(1));
            } else if a3 == 5 {
                let ctrl = [p.p3[0] + k_mage, p.p3[1]];
                let hook_end = [p.p3[0] + k_mage * 1.4, p.p3[1] - k_mage * 2.0];
                pts.extend(sample_quad(p.p3, ctrl, hook_end, 6).into_iter().skip(1));
            }
            vec![pts]
        }
        KageStrokeKind::Bend | KageStrokeKind::Otsu => {
            let radius = if p.kind() == KageStrokeKind::Otsu {
                k_mage * ((dist(p.p2, p.p3) / 120.0) * 6.0).clamp(1.0, 6.0)
            } else {
                k_mage
            };
            let d1 = unit_dir(p.p2, p.p1, [0.0, -1.0]);
            let d2 = unit_dir(p.p2, p.p3, [1.0, 0.0]);
            let r1 = radius.min(dist(p.p1, p.p2) * 0.45);
            let r2 = radius.min(dist(p.p2, p.p3) * 0.45);
            let t1 = [p.p2[0] + d1[0] * r1, p.p2[1] + d1[1] * r1];
            let t2 = [p.p2[0] + d2[0] * r2, p.p2[1] + d2[1] * r2];
            let mut pts = vec![p.p1, t1];
            pts.extend(sample_quad(t1, p.p2, t2, 10).into_iter().skip(1));
            pts.push(p.p3);
            if a3 == 5 {
                let hook_end = [p.p3[0] + k_mage * 0.5, p.p3[1] - k_mage * 2.0];
                pts.extend(
                    sample_quad(p.p3, [p.p3[0] + k_mage * 0.3, p.p3[1] - k_mage * 0.4], hook_end, 6)
                        .into_iter()
                        .skip(1),
                );
            }
            vec![pts]
        }
        KageStrokeKind::Bezier => {
            let mut pts = sample_cubic(p.p1, p.p2, p.p3, p.p4, CURVE_STEPS);
            if a3 == 4 {
                let hook_end = [p.p4[0] - k_mage * 1.6, p.p4[1] - k_mage * 0.4];
                pts.extend(
                    sample_quad(p.p4, [p.p4[0] - k_mage * 0.8, p.p4[1]], hook_end, 6)
                        .into_iter()
                        .skip(1),
                );
            } else if a3 == 5 {
                let hook_end = [p.p4[0] + k_mage * 0.5, p.p4[1] - k_mage * 2.0];
                pts.extend(
                    sample_quad(p.p4, [p.p4[0] + k_mage * 0.3, p.p4[1] - k_mage * 0.4], hook_end, 6)
                        .into_iter()
                        .skip(1),
                );
            }
            vec![pts]
        }
        KageStrokeKind::VerticalSlash => {
            let mut pts = vec![p.p1, p.p2];
            pts.extend(sample_quad(p.p2, p.p3, p.p4, CURVE_STEPS).into_iter().skip(1));
            vec![pts]
        }
        KageStrokeKind::CurveLine => {
            let mut pts = sample_quad(p.p1, p.p2, p.p3, CURVE_STEPS);
            pts.push(p.p4);
            vec![pts]
        }
        KageStrokeKind::Transform | KageStrokeKind::Component | KageStrokeKind::Other(_) => {
            Vec::new()
        }
    }
}

fn render_stroke_gothic(p: &StrokePrimitive, out: &mut Vec<CubicContour>) {
    const HALF_W: f64 = 5.5;
    const K_MAGE: f64 = 10.0;

    for seg in stroke_centerline_segments(p, K_MAGE) {
        let hws = vec![HALF_W; seg.len()];
        push_ribbon_contour(out, &seg, &hws);
    }
}

fn render_stroke_mincho(p: &StrokePrimitive, out: &mut Vec<CubicContour>) {
    const K_MIN_WIDTH_Y: f64 = 2.2;
    const K_MIN_WIDTH_T: f64 = 6.0;
    const K_MAGE: f64 = 10.0;
    const K_L2R_DFATTEN: f64 = 1.15;

    let a2 = p.a2_base();
    let a3 = p.a3_base();

    match p.kind() {
        KageStrokeKind::Line => {
            let dx = (p.p2[0] - p.p1[0]).abs();
            let dy = (p.p2[1] - p.p1[1]).abs();
            let is_horizontal = dx > dy && (p.p1[0] - p.p2[0]).abs() > 1e-6;
            if is_horizontal && a2 != 6 && a3 != 6 {
                // Classic thin horizontal bar with triangular uroko serif at right end when a3 == 0.
                let d = unit_dir(p.p1, p.p2, [1.0, 0.0]);
                let n = [-d[1], d[0]];
                push_ribbon_contour(out, &[p.p1, p.p2], &[K_MIN_WIDTH_Y, K_MIN_WIDTH_Y]);
                if a3 == 0 {
                    let uroko_len = 16.0_f64.min(dist(p.p1, p.p2) * 0.6);
                    let uroko_h = 10.0;
                    push_polygon_contour(
                        out,
                        &[
                            [p.p2[0] + n[0] * K_MIN_WIDTH_Y, p.p2[1] + n[1] * K_MIN_WIDTH_Y],
                            [p.p2[0] - d[0] * uroko_len, p.p2[1] - d[1] * uroko_len],
                            [
                                p.p2[0] - d[0] * (uroko_len * 0.45) - n[0] * uroko_h,
                                p.p2[1] - d[1] * (uroko_len * 0.45) - n[1] * uroko_h,
                            ],
                        ],
                    );
                }
            } else {
                // Thick vertical/steep stem with Mincho head serif and optional kakato heel / left hook.
                let d = unit_dir(p.p1, p.p2, [0.0, 1.0]);
                let n = [-d[1], d[0]];
                for seg in stroke_centerline_segments(p, K_MAGE) {
                    let mut hws = vec![K_MIN_WIDTH_T; seg.len()];
                    if a3 == 4 && seg.len() > 2 {
                        let tail_start = seg.len().saturating_sub(6);
                        for (i, hw) in hws.iter_mut().enumerate().skip(tail_start) {
                            let frac = (seg.len() - 1 - i) as f64 / (seg.len() - 1 - tail_start).max(1) as f64;
                            *hw = K_MIN_WIDTH_T * (0.2 + 0.8 * frac);
                        }
                    }
                    push_ribbon_contour(out, &seg, &hws);
                }
                if a2 == 0 || a2 == 22 || a2 == 27 {
                    push_polygon_contour(
                        out,
                        &[
                            [p.p1[0] - n[0] * K_MIN_WIDTH_T, p.p1[1] - n[1] * K_MIN_WIDTH_T],
                            [p.p1[0] + n[0] * K_MIN_WIDTH_T, p.p1[1] + n[1] * K_MIN_WIDTH_T],
                            [
                                p.p1[0] + n[0] * (K_MIN_WIDTH_T * 1.4) + d[0] * 5.0,
                                p.p1[1] + n[1] * (K_MIN_WIDTH_T * 1.4) + d[1] * 5.0,
                            ],
                            [
                                p.p1[0] - n[0] * K_MIN_WIDTH_T - d[0] * 4.0,
                                p.p1[1] - n[1] * K_MIN_WIDTH_T - d[1] * 4.0,
                            ],
                        ],
                    );
                }
                if a3 == 13 || a3 == 23 {
                    let heel = if a3 == 13 { 8.0 } else { 5.0 };
                    push_polygon_contour(
                        out,
                        &[
                            [p.p2[0] - n[0] * K_MIN_WIDTH_T, p.p2[1] - n[1] * K_MIN_WIDTH_T],
                            [p.p2[0] + n[0] * K_MIN_WIDTH_T, p.p2[1] + n[1] * K_MIN_WIDTH_T],
                            [
                                p.p2[0] + n[0] * K_MIN_WIDTH_T + d[0] * (heel + K_MIN_WIDTH_T),
                                p.p2[1] + n[1] * K_MIN_WIDTH_T + d[1] * (heel + K_MIN_WIDTH_T),
                            ],
                            [
                                p.p2[0] - n[0] * K_MIN_WIDTH_T + d[0] * heel,
                                p.p2[1] - n[1] * K_MIN_WIDTH_T + d[1] * heel,
                            ],
                        ],
                    );
                }
            }
        }
        KageStrokeKind::Curve
        | KageStrokeKind::Bezier
        | KageStrokeKind::VerticalSlash
        | KageStrokeKind::CurveLine => {
            let is_dot = a2 == 7 && a3 == 8;
            let is_na = (a2 == 7 || a2 == 27) && a3 == 0;
            let is_pie = a3 == 7;
            for seg in stroke_centerline_segments(p, K_MAGE) {
                let len = seg.len().max(2);
                let hws: Vec<f64> = (0..len)
                    .map(|i| {
                        let t = i as f64 / (len - 1) as f64;
                        let factor = if is_dot {
                            0.25 + 0.85 * t.powf(0.6)
                        } else if is_na {
                            (t.powf(0.55) * K_L2R_DFATTEN).max(0.18)
                        } else if is_pie {
                            (1.0 - t).powf(0.55).max(0.16)
                        } else if a3 == 4 || a3 == 5 {
                            if t > 0.75 {
                                (1.0 - (t - 0.75) / 0.25 * 0.75).max(0.2)
                            } else {
                                1.0
                            }
                        } else {
                            1.0
                        };
                        K_MIN_WIDTH_T * factor
                    })
                    .collect();
                push_ribbon_contour(out, &seg, &hws);
            }
        }
        KageStrokeKind::Bend | KageStrokeKind::Otsu => {
            for seg in stroke_centerline_segments(p, K_MAGE) {
                let len = seg.len().max(2);
                let hws: Vec<f64> = (0..len)
                    .map(|i| {
                        let t = i as f64 / (len - 1) as f64;
                        if a3 == 5 && t > 0.82 {
                            K_MIN_WIDTH_T * (1.0 - (t - 0.82) / 0.18 * 0.75).max(0.2)
                        } else {
                            K_MIN_WIDTH_T * (0.55 + 0.45 * (1.0 - t).clamp(0.0, 1.0))
                        }
                    })
                    .collect();
                push_ribbon_contour(out, &seg, &hws);
            }
        }
        KageStrokeKind::Transform | KageStrokeKind::Component | KageStrokeKind::Other(_) => {}
    }
}

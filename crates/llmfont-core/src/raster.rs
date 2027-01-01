use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};
use crate::glyph::{BBox, CanonicalGlyph, CubicContour, FillRule, RawOutline};

/// Deterministic grayscale/alpha coverage bitmap (`0` = empty, `255` = full ink).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrayBitmap {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

impl GrayBitmap {
    pub fn new(width: u32, height: u32) -> CoreResult<Self> {
        let len = (width as usize)
            .checked_mul(height as usize)
            .ok_or_else(|| CoreError::Raster("bitmap dimensions overflow".into()))?;
        Ok(Self {
            width,
            height,
            pixels: vec![0u8; len],
        })
    }

    pub fn get(&self, x: u32, y: u32) -> u8 {
        self.pixels[(y as usize) * (self.width as usize) + (x as usize)]
    }

    pub fn set(&mut self, x: u32, y: u32, val: u8) {
        self.pixels[(y as usize) * (self.width as usize) + (x as usize)] = val;
    }

    pub fn ink_count(&self, threshold: u8) -> usize {
        self.pixels.iter().filter(|&&p| p >= threshold).count()
    }

    /// Binary IoU at `threshold` (`1.0` when both bitmaps have zero ink pixels).
    pub fn iou(&self, other: &Self, threshold: u8) -> CoreResult<f64> {
        if self.width != other.width || self.height != other.height {
            return Err(CoreError::Raster(format!(
                "IoU dimension mismatch: {}x{} vs {}x{}",
                self.width, self.height, other.width, other.height
            )));
        }
        let mut inter = 0usize;
        let mut union = 0usize;
        for (&a, &b) in self.pixels.iter().zip(other.pixels.iter()) {
            let ai = a >= threshold;
            let bi = b >= threshold;
            if ai && bi {
                inter += 1;
            }
            if ai || bi {
                union += 1;
            }
        }
        if union == 0 {
            Ok(1.0)
        } else {
            Ok(inter as f64 / union as f64)
        }
    }
}

/// Deterministic scanline rasterization options.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RasterOptions {
    pub width: u32,
    pub height: u32,
    pub view_box: BBox,
    pub supersample: u32,
}

impl RasterOptions {
    pub fn new(width: u32, height: u32) -> Self {
        Self {
            width,
            height,
            view_box: BBox::canonical_em_box(),
            supersample: 4,
        }
    }
}

#[derive(Clone, Copy)]
struct Edge {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    y_min: f64,
    y_max: f64,
    dir: i32,
}

pub fn rasterize_outline(outline: &RawOutline, opts: &RasterOptions) -> CoreResult<GrayBitmap> {
    rasterize_contours(&outline.contours, outline.fill_rule, opts)
}

pub fn rasterize_glyph(glyph: &CanonicalGlyph, opts: &RasterOptions) -> CoreResult<GrayBitmap> {
    rasterize_contours(glyph.contours(), glyph.fill_rule(), opts)
}

pub fn rasterize_contours(
    contours: &[CubicContour],
    fill_rule: FillRule,
    opts: &RasterOptions,
) -> CoreResult<GrayBitmap> {
    if opts.width == 0 || opts.height == 0 {
        return Err(CoreError::Raster("width and height must be > 0".into()));
    }
    if opts.supersample == 0 || opts.supersample > 16 {
        return Err(CoreError::Raster(
            "supersample must be in 1..=16".into(),
        ));
    }
    if !opts.view_box.is_finite() || opts.view_box.width() <= 0.0 || opts.view_box.height() <= 0.0 {
        return Err(CoreError::Raster("view_box must be finite with positive size".into()));
    }

    let ss = opts.supersample;
    let sub_w = opts
        .width
        .checked_mul(ss)
        .ok_or_else(|| CoreError::Raster("supersampled width overflow".into()))?;
    let sub_h = opts
        .height
        .checked_mul(ss)
        .ok_or_else(|| CoreError::Raster("supersampled height overflow".into()))?;
    let mut bitmap = GrayBitmap::new(opts.width, opts.height)?;
    if contours.is_empty() {
        return Ok(bitmap);
    }

    let sx_scale = f64::from(sub_w) / opts.view_box.width();
    let sy_scale = f64::from(sub_h) / opts.view_box.height();
    let flat_tol_upm = (0.25 / sx_scale.max(sy_scale)).clamp(0.05, 1.0);

    let mut edges = Vec::new();
    for contour in contours {
        if !contour.is_finite() {
            return Err(CoreError::Raster(
                "contour contains non-finite coordinates".into(),
            ));
        }
        let pts = contour.flatten(flat_tol_upm);
        if pts.len() < 2 {
            continue;
        }
        // Ensure closure in edge list if endpoint differs slightly from start.
        let n = pts.len();
        for i in 0..n {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            let x0 = (a.x - opts.view_box.min_x) * sx_scale;
            let y0 = (opts.view_box.max_y - a.y) * sy_scale;
            let x1 = (b.x - opts.view_box.min_x) * sx_scale;
            let y1 = (opts.view_box.max_y - b.y) * sy_scale;
            if y0 == y1 {
                continue;
            }
            let (y_min, y_max, dir) = if y1 > y0 {
                (y0, y1, 1)
            } else {
                (y1, y0, -1)
            };
            edges.push(Edge {
                x0,
                y0,
                x1,
                y1,
                y_min,
                y_max,
                dir,
            });
        }
    }
    if edges.is_empty() {
        return Ok(bitmap);
    }

    // Bucket edges by starting sub-row is optional; direct scan is clean and fast for glyph sizes.
    let mut row_hits = vec![0u32; opts.width as usize];
    let mut crossings: Vec<(f64, i32)> = Vec::new();
    let ss_usize = ss as usize;
    let max_hits = ss * ss;

    for y in 0..opts.height {
        row_hits.fill(0);
        for sy_idx in 0..ss {
            let sy = f64::from(y * ss + sy_idx) + 0.5;
            crossings.clear();
            for e in &edges {
                if sy >= e.y_min && sy < e.y_max {
                    let t = (sy - e.y0) / (e.y1 - e.y0);
                    let x = e.x0 + t * (e.x1 - e.x0);
                    crossings.push((x, e.dir));
                }
            }
            if crossings.is_empty() {
                continue;
            }
            crossings.sort_by(|a, b| a.0.total_cmp(&b.0));

            let mut winding = 0i32;
            let mut inside = false;
            let mut span_start = 0.0f64;

            for &(x, dir) in &crossings {
                winding += dir;
                let now_inside = match fill_rule {
                    FillRule::NonZero => winding != 0,
                    FillRule::EvenOdd => (winding & 1) != 0,
                };
                if !inside && now_inside {
                    span_start = x;
                    inside = true;
                } else if inside && !now_inside {
                    accumulate_span(span_start, x, sub_w, ss_usize, &mut row_hits);
                    inside = false;
                }
            }
        }

        let row_offset = (y as usize) * (opts.width as usize);
        for (x, &hits) in row_hits.iter().enumerate() {
            if hits > 0 {
                let gray = ((hits * 255 + max_hits / 2) / max_hits).min(255) as u8;
                bitmap.pixels[row_offset + x] = gray;
            }
        }
    }

    Ok(bitmap)
}

fn accumulate_span(x_start: f64, x_end: f64, sub_w: u32, ss: usize, row_hits: &mut [u32]) {
    if x_end <= 0.0 || x_start >= f64::from(sub_w) || x_end <= x_start {
        return;
    }
    let start_f = (x_start - 0.5).ceil().max(0.0);
    let end_f = (x_end - 0.5).floor().min(f64::from(sub_w) - 1.0);
    if start_f > end_f {
        return;
    }
    let first = start_f as usize;
    let last = end_f as usize;
    for sub_x in first..=last {
        row_hits[sub_x / ss] += 1;
    }
}

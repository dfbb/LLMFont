use std::collections::VecDeque;
use std::path::Path;

use image::RgbaImage;
use llmfont_core::GrayBitmap;
use serde::{Deserialize, Serialize};

use crate::error::{ImgError, ImgResult};
use crate::loader::decode_sample_image;

/// Deterministic configuration for single-character ink preprocessing and normalization.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PreprocessConfig {
    pub output_size: u32,
    pub padding_ratio: f64,
    pub max_deskew_deg: f64,
    pub deskew_step_deg: f64,
    pub red_chroma_threshold: f64,
    pub median_radius: u32,
    pub gridline_coverage_threshold: f64,
}

impl Default for PreprocessConfig {
    fn default() -> Self {
        Self {
            output_size: 256,
            padding_ratio: 0.10,
            max_deskew_deg: 12.0,
            deskew_step_deg: 0.5,
            red_chroma_threshold: 0.20,
            median_radius: 1,
            gridline_coverage_threshold: 0.72,
        }
    }
}

impl PreprocessConfig {
    pub(crate) fn validate(&self) -> ImgResult<()> {
        if self.output_size < 16 || self.output_size > 2048 {
            return Err(ImgError::InvalidConfig(format!(
                "output_size must be in 16..=2048, got {}",
                self.output_size
            )));
        }
        if !(0.0..0.45).contains(&self.padding_ratio) || !self.padding_ratio.is_finite() {
            return Err(ImgError::InvalidConfig(format!(
                "padding_ratio must be in [0.0, 0.45), got {}",
                self.padding_ratio
            )));
        }
        if self.max_deskew_deg < 0.0 || !self.max_deskew_deg.is_finite() {
            return Err(ImgError::InvalidConfig(
                "max_deskew_deg must be finite and >= 0".into(),
            ));
        }
        if self.deskew_step_deg <= 0.0 || !self.deskew_step_deg.is_finite() {
            return Err(ImgError::InvalidConfig(
                "deskew_step_deg must be finite and > 0".into(),
            ));
        }
        if self.median_radius > 2 {
            return Err(ImgError::InvalidConfig(
                "median_radius must be in 0..=2".into(),
            ));
        }
        if !(0.3..=1.0).contains(&self.gridline_coverage_threshold)
            || !self.gridline_coverage_threshold.is_finite()
        {
            return Err(ImgError::InvalidConfig(
                "gridline_coverage_threshold must be in [0.3, 1.0]".into(),
            ));
        }
        Ok(())
    }
}

/// Itemized telemetry captured while cleaning and normalizing a Sample Image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PreprocessDiagnostics {
    pub source_width: u32,
    pub source_height: u32,
    /// Tight foreground bounding box `(min_x, min_y, max_x, max_y)` in pre-deskew source coords.
    pub crop_bbox: (u32, u32, u32, u32),
    pub deskew_angle_deg: f64,
    pub threshold: u8,
    pub polarity_inverted: bool,
    pub red_seal_pixels_removed: usize,
    pub gridline_pixels_removed: usize,
    pub neighbor_components_removed: usize,
    pub ambiguous_components_retained: usize,
    pub detached_components_preserved: usize,
    pub border_clipping_fraction: f64,
    pub ink_ratio: f64,
    pub source_sharpness: f64,
    pub source_contrast: f64,
    pub source_noise: f64,
    pub source_centering: f64,
    pub low_confidence: bool,
    pub warnings: Vec<String>,
}

/// Normalized square Sample Image mask (`0` = background, `255` = ink) and grayscale ink strength.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalizedSampleImage {
    pub width: u32,
    pub height: u32,
    /// Binary mask (`0` = empty background, `255` = foreground ink).
    pub mask: GrayBitmap,
    /// Normalized ink-strength grayscale bitmap (`0` = background, `255` = darkest ink).
    pub gray: GrayBitmap,
    pub diagnostics: PreprocessDiagnostics,
}

impl NormalizedSampleImage {
    pub fn ink_count(&self) -> usize {
        self.mask.ink_count(128)
    }

    pub fn is_usable(&self) -> bool {
        self.ink_count() > 0
    }
}

/// Decode a Sample Image file and run the full deterministic preprocessing pipeline.
pub fn preprocess_file(
    path: &Path,
    config: &PreprocessConfig,
) -> ImgResult<NormalizedSampleImage> {
    let loaded = decode_sample_image(path)?;
    preprocess_sample(&loaded.rgba, config)
}

/// Clean, segment, deskew, crop, and normalize an RGBA Sample Image into a padded square mask.
pub fn preprocess_sample(
    rgba: &RgbaImage,
    config: &PreprocessConfig,
) -> ImgResult<NormalizedSampleImage> {
    config.validate()?;
    let (w, h) = rgba.dimensions();
    if w == 0 || h == 0 {
        return Err(ImgError::EmptyForeground);
    }
    let total = (w as usize) * (h as usize);

    // 1. Alpha-composite onto white paper and suppress vermilion/red seal ink.
    let (mut lum, red_seal_pixels_removed) =
        extract_luminance_and_remove_red_seal(rgba, config.red_chroma_threshold);

    // 2. Detect and invert white-on-black stele rubbing polarity.
    let polarity_inverted = should_invert_polarity(&lum, w, h);
    if polarity_inverted {
        for v in &mut lum {
            *v = 255.0 - *v;
        }
    }

    // 3. Flatten uneven aged-paper illumination via separable morphological closing (max-filter).
    let bg_radius = (w.min(h) / 6).clamp(12, 40) as usize;
    let bg = separable_max_filter(&lum, w as usize, h as usize, bg_radius);
    let mut raw_ink = vec![0u8; total];
    for i in 0..total {
        let l_norm = if bg[i] > 40.0 {
            (lum[i] * 255.0 / bg[i]).clamp(0.0, 255.0)
        } else {
            lum[i]
        };
        raw_ink[i] = (255.0 - l_norm).round().clamp(0.0, 255.0) as u8;
    }

    // 4. Median denoising (removes salt-and-pepper speckles while preserving strokes).
    let denoised = if config.median_radius > 0 && w >= 5 && h >= 5 {
        median_filter(&raw_ink, w as usize, h as usize, config.median_radius as usize)
    } else {
        raw_ink.clone()
    };

    // 5. Otsu thresholding with low-contrast blank-image guard.
    let threshold = compute_ink_threshold(&denoised)?;
    let mut mask: Vec<bool> = denoised.iter().map(|&v| v >= threshold).collect();
    if !mask.iter().any(|&b| b) {
        return Err(ImgError::EmptyForeground);
    }

    // Measure source quality metrics prior to geometric cropping/resampling.
    let (source_sharpness, source_contrast, source_noise) =
        measure_source_quality(&raw_ink, &denoised, &mask, w as usize, h as usize, threshold);

    // 6. Remove straight outer border frames and thin full-span gridlines, preserving crossings.
    let gridline_pixels_removed =
        remove_gridlines_and_borders(&mut mask, w as usize, h as usize, config.gridline_coverage_threshold);
    if !mask.iter().any(|&b| b) {
        return Err(ImgError::EmptyForeground);
    }

    // 7. Connected-component neighbor-ink filtering while protecting detached dots/strokes.
    let mut warnings = Vec::new();
    let cc = filter_neighbor_components(&mut mask, w as usize, h as usize, &mut warnings);
    if !mask.iter().any(|&b| b) {
        return Err(ImgError::EmptyForeground);
    }

    let (source_centering, border_clipping_fraction) =
        measure_geometry_stats(&mask, w as usize, h as usize);
    let crop_bbox = tight_bbox(&mask, w as usize, h as usize).ok_or(ImgError::EmptyForeground)?;

    // Build normalized ink-strength grayscale aligned to the cleaned foreground mask.
    let gray_src = normalize_ink_strength(&denoised, &mask, threshold);

    // 8. Slight deskew using horizontal+vertical projection profile variance.
    let deskew_angle_deg =
        estimate_deskew_angle(&mask, w as usize, h as usize, config.max_deskew_deg, config.deskew_step_deg);
    let (rot_gray, rot_mask, rot_w, rot_h) = if deskew_angle_deg.abs() >= 0.75 {
        rotate_buffers(&gray_src, &mask, w as usize, h as usize, deskew_angle_deg)
    } else {
        (gray_src, mask, w as usize, h as usize)
    };

    // 9. Tight crop and aspect-preserving padded square normalization.
    let (norm_gray, norm_mask) =
        normalize_to_square(&rot_gray, &rot_mask, rot_w, rot_h, config.output_size, config.padding_ratio)?;
    let final_ink = norm_mask.ink_count(128);
    if final_ink == 0 {
        return Err(ImgError::EmptyForeground);
    }
    let ink_ratio = final_ink as f64 / ((config.output_size as usize) * (config.output_size as usize)) as f64;

    Ok(NormalizedSampleImage {
        width: config.output_size,
        height: config.output_size,
        mask: norm_mask,
        gray: norm_gray,
        diagnostics: PreprocessDiagnostics {
            source_width: w,
            source_height: h,
            crop_bbox,
            deskew_angle_deg,
            threshold,
            polarity_inverted,
            red_seal_pixels_removed,
            gridline_pixels_removed,
            neighbor_components_removed: cc.neighbor_removed,
            ambiguous_components_retained: cc.ambiguous_retained,
            detached_components_preserved: cc.detached_preserved,
            border_clipping_fraction,
            ink_ratio,
            source_sharpness,
            source_contrast,
            source_noise,
            source_centering,
            low_confidence: cc.low_confidence,
            warnings,
        },
    })
}

fn extract_luminance_and_remove_red_seal(
    rgba: &RgbaImage,
    red_chroma_threshold: f64,
) -> (Vec<f32>, usize) {
    let (w, h) = rgba.dimensions();
    let uw = w as usize;
    let uh = h as usize;
    let total = uw * uh;
    let mut rgb = vec![[255.0f32; 3]; total];
    let mut lum = vec![255.0f32; total];
    let mut is_seal = vec![false; total];
    let chroma_thr = red_chroma_threshold as f32;
    let dom_thr = chroma_thr.min(0.18);

    for y in 0..uh {
        for x in 0..uw {
            let p = rgba.get_pixel(x as u32, y as u32);
            let a = p[3] as f32 / 255.0;
            let r = p[0] as f32 * a + 255.0 * (1.0 - a);
            let g = p[1] as f32 * a + 255.0 * (1.0 - a);
            let b = p[2] as f32 * a + 255.0 * (1.0 - a);
            let i = y * uw + x;
            rgb[i] = [r, g, b];
            lum[i] = 0.299 * r + 0.587 * g + 0.114 * b;

            let rn = r / 255.0;
            let gn = g / 255.0;
            let bn = b / 255.0;
            let max_c = rn.max(gn).max(bn);
            let min_c = rn.min(gn).min(bn);
            let chroma = max_c - min_c;
            let sat = if max_c > 1e-6 { chroma / max_c } else { 0.0 };
            if chroma >= chroma_thr
                && sat >= 0.32
                && rn >= 0.30
                && (rn - gn.max(bn)) >= dom_thr
                && is_red_hue(rn, gn, bn, max_c, chroma)
            {
                is_seal[i] = true;
            }
        }
    }

    // Remove 1-px reddish anti-aliased fringe adjacent to confirmed seal pixels.
    let seal_seed = is_seal.clone();
    for y in 0..uh {
        for x in 0..uw {
            let i = y * uw + x;
            if is_seal[i] {
                continue;
            }
            let [r, g, b] = rgb[i];
            let rn = r / 255.0;
            let gn = g / 255.0;
            let bn = b / 255.0;
            if rn > gn.max(bn) + 0.06 && rn > 0.35 && has_neighbor_true(&seal_seed, uw, uh, x, y) {
                is_seal[i] = true;
            }
        }
    }

    let seal_count = is_seal.iter().filter(|&&s| s).count();
    if seal_count > 0 {
        let mut paper_samples: Vec<u8> = lum
            .iter()
            .zip(is_seal.iter())
            .filter_map(|(&l, &s)| (!s).then_some(l.round().clamp(0.0, 255.0) as u8))
            .collect();
        let fill_lum = if paper_samples.is_empty() {
            255.0
        } else {
            paper_samples.sort_unstable();
            let q75 = paper_samples[(paper_samples.len() * 3) / 4];
            q75 as f32
        };
        for (l, &s) in lum.iter_mut().zip(is_seal.iter()) {
            if s {
                *l = fill_lum;
            }
        }
    }

    (lum, seal_count)
}

fn is_red_hue(r: f32, g: f32, b: f32, max_c: f32, chroma: f32) -> bool {
    if chroma < 1e-6 || (max_c - r).abs() > 1e-5 {
        return false;
    }
    let mut hue = 60.0 * ((g - b) / chroma);
    if hue < 0.0 {
        hue += 360.0;
    }
    hue <= 28.0 || hue >= 330.0
}

fn has_neighbor_true(mask: &[bool], w: usize, h: usize, x: usize, y: usize) -> bool {
    let x0 = x.saturating_sub(1);
    let x1 = (x + 1).min(w - 1);
    let y0 = y.saturating_sub(1);
    let y1 = (y + 1).min(h - 1);
    for ny in y0..=y1 {
        for nx in x0..=x1 {
            if mask[ny * w + nx] {
                return true;
            }
        }
    }
    false
}

fn should_invert_polarity(lum: &[f32], w: u32, h: u32) -> bool {
    let uw = w as usize;
    let uh = h as usize;
    let band = (w.min(h) / 20).clamp(1, 4) as usize;
    let mut border = Vec::new();
    for y in 0..uh {
        for x in 0..uw {
            if x < band || x >= uw - band || y < band || y >= uh - band {
                border.push(lum[y * uw + x] as u8);
            }
        }
    }
    if border.is_empty() {
        return false;
    }
    border.sort_unstable();
    let border_median = border[border.len() / 2];
    if border_median >= 110 {
        return false;
    }

    let mut hist = [0u32; 256];
    for &l in lum {
        hist[l.round().clamp(0.0, 255.0) as usize] += 1;
    }
    let total = lum.len() as u32;
    let mut cum = 0u32;
    let mut global_median = 255u8;
    for (v, &c) in hist.iter().enumerate() {
        cum += c;
        if cum * 2 >= total {
            global_median = v as u8;
            break;
        }
    }
    if global_median >= 120 {
        return false;
    }
    let otsu = otsu_from_hist(&hist, lum.len());
    let dark_count: u32 = hist[..=otsu as usize].iter().sum();
    (dark_count as f64 / lum.len() as f64) > 0.55
}

fn separable_max_filter(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    let mut dq: VecDeque<usize> = VecDeque::with_capacity(radius * 2 + 2);

    // Horizontal pass.
    for y in 0..h {
        dq.clear();
        let row = y * w;
        for x in 0..w + radius {
            if x < w {
                let val = src[row + x];
                while let Some(&back) = dq.back() {
                    if src[row + back] <= val {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back(x);
            }
            if x >= radius {
                let out_x = x - radius;
                while let Some(&front) = dq.front() {
                    if front + radius < out_x {
                        dq.pop_front();
                    } else {
                        break;
                    }
                }
                tmp[row + out_x] = src[row + *dq.front().unwrap()];
            }
        }
    }

    // Vertical pass.
    for x in 0..w {
        dq.clear();
        for y in 0..h + radius {
            if y < h {
                let val = tmp[y * w + x];
                while let Some(&back) = dq.back() {
                    if tmp[back * w + x] <= val {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back(y);
            }
            if y >= radius {
                let out_y = y - radius;
                while let Some(&front) = dq.front() {
                    if front + radius < out_y {
                        dq.pop_front();
                    } else {
                        break;
                    }
                }
                dst[out_y * w + x] = tmp[*dq.front().unwrap() * w + x];
            }
        }
    }

    dst
}

fn median_filter(src: &[u8], w: usize, h: usize, radius: usize) -> Vec<u8> {
    let mut dst = src.to_vec();
    let max_k = (2 * radius + 1) * (2 * radius + 1);
    let mut win = Vec::with_capacity(max_k);
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius).min(w - 1);
            win.clear();
            for ny in y0..=y1 {
                let row = ny * w;
                for nx in x0..=x1 {
                    win.push(src[row + nx]);
                }
            }
            let mid = win.len() / 2;
            win.select_nth_unstable(mid);
            dst[y * w + x] = win[mid];
        }
    }
    dst
}

fn compute_ink_threshold(ink: &[u8]) -> ImgResult<u8> {
    let mut hist = [0u32; 256];
    let mut min_v = 255u8;
    let mut max_v = 0u8;
    for &v in ink {
        hist[v as usize] += 1;
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    if max_v.saturating_sub(min_v) < 24 {
        return Err(ImgError::EmptyForeground);
    }
    let otsu = otsu_from_hist(&hist, ink.len());
    Ok(otsu.clamp(28, 220))
}

fn otsu_from_hist(hist: &[u32; 256], total: usize) -> u8 {
    let total_f = total as f64;
    let mut sum_all = 0.0f64;
    for (i, &c) in hist.iter().enumerate() {
        sum_all += (i as f64) * (c as f64);
    }
    let mut sum_bg = 0.0f64;
    let mut w_bg = 0.0f64;
    let mut best_var = -1.0f64;
    let mut best_t = 128u8;
    for (t, &c) in hist.iter().enumerate() {
        w_bg += c as f64;
        if w_bg == 0.0 {
            continue;
        }
        let w_fg = total_f - w_bg;
        if w_fg == 0.0 {
            break;
        }
        sum_bg += (t as f64) * (c as f64);
        let m_bg = sum_bg / w_bg;
        let m_fg = (sum_all - sum_bg) / w_fg;
        let between = w_bg * w_fg * (m_bg - m_fg) * (m_bg - m_fg);
        if between > best_var {
            best_var = between;
            best_t = t as u8;
        }
    }
    best_t
}

fn measure_source_quality(
    raw_ink: &[u8],
    denoised: &[u8],
    mask: &[bool],
    w: usize,
    h: usize,
    threshold: u8,
) -> (f64, f64, f64) {
    let mut fg_sum = 0.0f64;
    let mut fg_cnt = 0usize;
    let mut bg_sum = 0.0f64;
    let mut bg_cnt = 0usize;
    let mut bg_sq = 0.0f64;
    let mut speckle_diff = 0.0f64;

    for i in 0..mask.len() {
        speckle_diff += (raw_ink[i] as f64 - denoised[i] as f64).abs();
        if mask[i] {
            fg_sum += denoised[i] as f64;
            fg_cnt += 1;
        } else {
            let v = raw_ink[i] as f64;
            bg_sum += v;
            bg_sq += v * v;
            bg_cnt += 1;
        }
    }

    let fg_mean = if fg_cnt > 0 { fg_sum / fg_cnt as f64 } else { 0.0 };
    let bg_mean = if bg_cnt > 0 { bg_sum / bg_cnt as f64 } else { 0.0 };
    let contrast = ((fg_mean - bg_mean) / 255.0).clamp(0.0, 1.0);

    let bg_var = if bg_cnt > 1 {
        (bg_sq / bg_cnt as f64 - bg_mean * bg_mean).max(0.0)
    } else {
        0.0
    };
    let mean_diff = speckle_diff / mask.len() as f64;
    let noise = ((bg_var.sqrt() / 45.0) * 0.6 + (mean_diff / 20.0) * 0.4).clamp(0.0, 1.0);

    // Edge gradient sharpness computed on foreground boundary transitions.
    let mut grad_sum = 0.0f64;
    let mut grad_cnt = 0usize;
    let edge_floor = (threshold as f64 * 0.35).max(12.0);
    for y in 1..h.saturating_sub(1) {
        for x in 1..w.saturating_sub(1) {
            let i = y * w + x;
            let on_boundary = mask[i]
                && (!mask[i - 1] || !mask[i + 1] || !mask[i - w] || !mask[i + w]);
            if !on_boundary {
                continue;
            }
            let gx = (raw_ink[i + 1] as f64 - raw_ink[i - 1] as f64) * 0.5;
            let gy = (raw_ink[i + w] as f64 - raw_ink[i - w] as f64) * 0.5;
            let mag = (gx * gx + gy * gy).sqrt();
            if mag >= edge_floor * 0.25 {
                grad_sum += mag;
                grad_cnt += 1;
            }
        }
    }
    let sharpness = if grad_cnt > 0 {
        ((grad_sum / grad_cnt as f64) / 110.0).clamp(0.0, 1.0)
    } else {
        0.0
    };

    (sharpness, contrast, noise)
}

fn remove_gridlines_and_borders(
    mask: &mut [bool],
    w: usize,
    h: usize,
    coverage_threshold: f64,
) -> usize {
    if w < 32 || h < 32 {
        return 0;
    }
    let orig = mask.to_vec();
    let min_dim = w.min(h);
    let edge_h = (h / 16).clamp(2, 6);
    let edge_w = (w / 16).clamp(2, 6);

    let mut row_cov = vec![0.0f64; h];
    for y in 0..h {
        let count = (0..w).filter(|&x| orig[y * w + x]).count();
        row_cov[y] = count as f64 / w as f64;
    }
    let mut col_cov = vec![0.0f64; w];
    for x in 0..w {
        let count = (0..h).filter(|&y| orig[y * w + x]).count();
        col_cov[x] = count as f64 / h as f64;
    }

    let h_bands = find_line_bands(&row_cov, h, edge_h, min_dim, coverage_threshold);
    let v_bands = find_line_bands(&col_cov, w, edge_w, min_dim, coverage_threshold);

    let mut in_h = vec![false; h];
    for &(y0, y1) in &h_bands {
        for flag in &mut in_h[y0..=y1] {
            *flag = true;
        }
    }
    let mut in_v = vec![false; w];
    for &(x0, x1) in &v_bands {
        for flag in &mut in_v[x0..=x1] {
            *flag = true;
        }
    }

    let mut removed = 0usize;
    for &(y0, y1) in &h_bands {
        for (x, &on_v) in in_v.iter().enumerate() {
            if !on_v && has_vertical_crossing(&orig, w, h, x, y0, y1) {
                continue;
            }
            for y in y0..=y1 {
                let i = y * w + x;
                if mask[i] {
                    mask[i] = false;
                    removed += 1;
                }
            }
        }
    }

    for &(x0, x1) in &v_bands {
        for (y, &on_h) in in_h.iter().enumerate() {
            if !on_h && has_horizontal_crossing(&orig, w, x0, x1, y) {
                continue;
            }
            for x in x0..=x1 {
                let i = y * w + x;
                if mask[i] {
                    mask[i] = false;
                    removed += 1;
                }
            }
        }
    }

    removed
}

fn find_line_bands(
    cov: &[f64],
    len: usize,
    edge_margin: usize,
    min_dim: usize,
    coverage_threshold: f64,
) -> Vec<(usize, usize)> {
    let mut bands = Vec::new();
    let mut i = 0;
    while i < len {
        if cov[i] < coverage_threshold {
            i += 1;
            continue;
        }
        let start = i;
        while i < len && cov[i] >= coverage_threshold {
            i += 1;
        }
        let end = i - 1;
        let thickness = end - start + 1;
        if len < thickness * 8 {
            continue;
        }
        let touches_edge = start <= edge_margin || end >= len.saturating_sub(edge_margin + 1);
        let max_t = if touches_edge {
            (min_dim / 14).clamp(6, 12)
        } else {
            (min_dim / 22).clamp(4, 8)
        };
        if thickness > max_t {
            continue;
        }
        if !touches_edge {
            let max_cov = cov[start..=end].iter().copied().fold(0.0f64, f64::max);
            if max_cov < coverage_threshold.max(0.85) {
                continue;
            }
        }
        bands.push((start, end));
    }
    bands
}

fn has_vertical_crossing(orig: &[bool], w: usize, h: usize, x: usize, y0: usize, y1: usize) -> bool {
    let above = (1..=2).any(|d| y0 >= d && orig[(y0 - d) * w + x]);
    let below = (1..=2).any(|d| y1 + d < h && orig[(y1 + d) * w + x]);
    above && below
}

fn has_horizontal_crossing(orig: &[bool], w: usize, x0: usize, x1: usize, y: usize) -> bool {
    let row = y * w;
    let left = (1..=2).any(|d| x0 >= d && orig[row + (x0 - d)]);
    let right = (1..=2).any(|d| x1 + d < w && orig[row + (x1 + d)]);
    left && right
}

struct ComponentStats {
    area: usize,
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
    sum_x: f64,
    sum_y: f64,
    touches_left: bool,
    touches_right: bool,
    touches_top: bool,
    touches_bottom: bool,
}

impl ComponentStats {
    fn touches_border(&self) -> bool {
        self.touches_left || self.touches_right || self.touches_top || self.touches_bottom
    }

    fn centroid(&self) -> (f64, f64) {
        (self.sum_x / self.area as f64, self.sum_y / self.area as f64)
    }

    fn is_edge_hugging(&self, w: usize, h: usize) -> bool {
        let (cx, cy) = self.centroid();
        let fw = w as f64;
        let fh = h as f64;
        let bw = (self.max_x - self.min_x + 1) as f64;
        let bh = (self.max_y - self.min_y + 1) as f64;
        (self.touches_left && (bw <= 0.18 * fw || cx <= 0.15 * fw))
            || (self.touches_right && (bw <= 0.18 * fw || cx >= 0.85 * fw))
            || (self.touches_top && (bh <= 0.18 * fh || cy <= 0.15 * fh))
            || (self.touches_bottom && (bh <= 0.18 * fh || cy >= 0.85 * fh))
    }
}

struct ComponentFilterResult {
    neighbor_removed: usize,
    ambiguous_retained: usize,
    detached_preserved: usize,
    low_confidence: bool,
}

fn filter_neighbor_components(
    mask: &mut [bool],
    w: usize,
    h: usize,
    warnings: &mut Vec<String>,
) -> ComponentFilterResult {
    let total = w * h;
    let mut labels = vec![0u32; total];
    let mut comps: Vec<ComponentStats> = Vec::new();
    let mut queue = VecDeque::new();

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if !mask[idx] || labels[idx] != 0 {
                continue;
            }
            let id = (comps.len() + 1) as u32;
            labels[idx] = id;
            queue.clear();
            queue.push_back((x, y));
            let mut st = ComponentStats {
                area: 0,
                min_x: x,
                min_y: y,
                max_x: x,
                max_y: y,
                sum_x: 0.0,
                sum_y: 0.0,
                touches_left: false,
                touches_right: false,
                touches_top: false,
                touches_bottom: false,
            };
            while let Some((px, py)) = queue.pop_front() {
                st.area += 1;
                st.min_x = st.min_x.min(px);
                st.min_y = st.min_y.min(py);
                st.max_x = st.max_x.max(px);
                st.max_y = st.max_y.max(py);
                st.sum_x += px as f64;
                st.sum_y += py as f64;
                st.touches_left |= px == 0;
                st.touches_right |= px + 1 == w;
                st.touches_top |= py == 0;
                st.touches_bottom |= py + 1 == h;

                let nx0 = px.saturating_sub(1);
                let nx1 = (px + 1).min(w - 1);
                let ny0 = py.saturating_sub(1);
                let ny1 = (py + 1).min(h - 1);
                for ny in ny0..=ny1 {
                    for nx in nx0..=nx1 {
                        let ni = ny * w + nx;
                        if mask[ni] && labels[ni] == 0 {
                            labels[ni] = id;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }
            comps.push(st);
        }
    }

    if comps.len() <= 1 {
        return ComponentFilterResult {
            neighbor_removed: 0,
            ambiguous_retained: 0,
            detached_preserved: 0,
            low_confidence: false,
        };
    }

    let center_x = w as f64 * 0.5;
    let center_y = h as f64 * 0.5;
    let half_diag = (center_x * center_x + center_y * center_y).sqrt().max(1.0);
    let seed_idx = comps
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| {
            let sa = centrality_area_score(a, center_x, center_y, half_diag);
            let sb = centrality_area_score(b, center_x, center_y, half_diag);
            sa.total_cmp(&sb)
        })
        .map(|(i, _)| i)
        .unwrap();

    let seed = &comps[seed_idx];
    let mut core_bbox = (seed.min_x, seed.min_y, seed.max_x, seed.max_y);
    let mut core_area = seed.area;
    let mut in_core = vec![false; comps.len()];
    in_core[seed_idx] = true;

    for (i, c) in comps.iter().enumerate() {
        if i == seed_idx {
            continue;
        }
        if c.area >= (seed.area / 10).max(16) && !(c.touches_border() && c.is_edge_hugging(w, h)) {
            in_core[i] = true;
            core_bbox.0 = core_bbox.0.min(c.min_x);
            core_bbox.1 = core_bbox.1.min(c.min_y);
            core_bbox.2 = core_bbox.2.max(c.max_x);
            core_bbox.3 = core_bbox.3.max(c.max_y);
            core_area += c.area;
        }
    }

    let min_dim = w.min(h) as f64;
    let clear_gap = (0.10 * min_dim).max(8.0);
    let ambig_gap = (0.04 * min_dim).max(3.0);

    let mut drop_comp = vec![false; comps.len()];
    let mut neighbor_removed = 0usize;
    let mut ambiguous_retained = 0usize;
    let mut detached_preserved = 0usize;
    let mut low_confidence = false;

    for (i, c) in comps.iter().enumerate() {
        if in_core[i] {
            if i != seed_idx {
                detached_preserved += 1;
            }
            continue;
        }
        let gap = bbox_gap((c.min_x, c.min_y, c.max_x, c.max_y), core_bbox);
        if !c.touches_border() {
            if c.area <= 2 && total >= 2500 && gap > 0.25 * min_dim {
                drop_comp[i] = true;
            } else {
                detached_preserved += 1;
            }
            continue;
        }
        let area_ratio = c.area as f64 / core_area.max(1) as f64;
        let hugging = c.is_edge_hugging(w, h);
        if gap >= clear_gap && hugging && area_ratio < 0.25 {
            drop_comp[i] = true;
            neighbor_removed += 1;
        } else if gap >= ambig_gap && hugging && area_ratio < 0.25 {
            ambiguous_retained += 1;
            low_confidence = true;
            warnings.push(format!(
                "ambiguous border-touching component retained (area={}, gap={gap:.1}px)",
                c.area
            ));
        } else {
            detached_preserved += 1;
        }
    }

    for (i, &label) in labels.iter().enumerate() {
        if label > 0 && drop_comp[(label - 1) as usize] {
            mask[i] = false;
        }
    }

    ComponentFilterResult {
        neighbor_removed,
        ambiguous_retained,
        detached_preserved,
        low_confidence,
    }
}

fn centrality_area_score(c: &ComponentStats, cx: f64, cy: f64, half_diag: f64) -> f64 {
    let (mx, my) = c.centroid();
    let dist = (((mx - cx).powi(2) + (my - cy).powi(2)).sqrt() / half_diag).min(1.0);
    c.area as f64 * (1.0 - 0.65 * dist)
}

fn bbox_gap(a: (usize, usize, usize, usize), b: (usize, usize, usize, usize)) -> f64 {
    let dx = if a.2 < b.0 {
        (b.0 - a.2) as f64
    } else if b.2 < a.0 {
        (a.0 - b.2) as f64
    } else {
        0.0
    };
    let dy = if a.3 < b.1 {
        (b.1 - a.3) as f64
    } else if b.3 < a.1 {
        (a.1 - b.3) as f64
    } else {
        0.0
    };
    (dx * dx + dy * dy).sqrt()
}

fn measure_geometry_stats(mask: &[bool], w: usize, h: usize) -> (f64, f64) {
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    let mut total_ink = 0usize;
    let mut border_ink = 0usize;
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] {
                total_ink += 1;
                sum_x += x as f64;
                sum_y += y as f64;
                if x == 0 || y == 0 || x + 1 == w || y + 1 == h {
                    border_ink += 1;
                }
            }
        }
    }
    if total_ink == 0 {
        return (0.0, 0.0);
    }
    let cx = sum_x / total_ink as f64;
    let cy = sum_y / total_ink as f64;
    let half_w = (w as f64 * 0.5).max(1.0);
    let half_h = (h as f64 * 0.5).max(1.0);
    let half_diag = (half_w * half_w + half_h * half_h).sqrt();
    let dist = (((cx - half_w).powi(2) + (cy - half_h).powi(2)).sqrt() / half_diag).min(1.0);
    let centering = (1.0 - dist).clamp(0.0, 1.0);
    let clipping = (border_ink as f64 / total_ink as f64).clamp(0.0, 1.0);
    (centering, clipping)
}

fn tight_bbox(mask: &[bool], w: usize, h: usize) -> Option<(u32, u32, u32, u32)> {
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut found = false;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if mask[row + x] {
                found = true;
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
            }
        }
    }
    found.then_some((min_x as u32, min_y as u32, max_x as u32, max_y as u32))
}

fn normalize_ink_strength(denoised: &[u8], mask: &[bool], threshold: u8) -> Vec<u8> {
    let mut fg_vals: Vec<u8> = denoised
        .iter()
        .zip(mask.iter())
        .filter_map(|(&v, &m)| m.then_some(v))
        .collect();
    if fg_vals.is_empty() {
        return vec![0u8; denoised.len()];
    }
    fg_vals.sort_unstable();
    let hi = fg_vals[(fg_vals.len() * 98) / 100].max(threshold.saturating_add(16));
    let lo = (threshold as f32 * 0.4).floor();
    let span = (hi as f32 - lo).max(1.0);

    denoised
        .iter()
        .zip(mask.iter())
        .map(|(&v, &m)| {
            if !m {
                0
            } else {
                (((v as f32 - lo) / span) * 255.0).round().clamp(128.0, 255.0) as u8
            }
        })
        .collect()
}

fn estimate_deskew_angle(
    mask: &[bool],
    w: usize,
    h: usize,
    max_deg: f64,
    step_deg: f64,
) -> f64 {
    if max_deg <= 0.0 {
        return 0.0;
    }
    let mut pts = Vec::new();
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    for y in 0..h {
        for x in 0..w {
            if mask[y * w + x] {
                pts.push((x as f64, y as f64));
                sx += x as f64;
                sy += y as f64;
            }
        }
    }
    if pts.len() < 16 {
        return 0.0;
    }
    let cx = sx / pts.len() as f64;
    let cy = sy / pts.len() as f64;
    let stride = (pts.len() / 8000).max(1);
    let sampled: Vec<(f64, f64)> = pts
        .into_iter()
        .step_by(stride)
        .map(|(x, y)| (x - cx, y - cy))
        .collect();

    let max_r = (w as f64 * w as f64 + h as f64 * h as f64).sqrt().ceil() as usize;
    let bins = max_r + 4;
    let offset = (bins / 2) as f64;
    let mut row_hist = vec![0u32; bins];
    let mut col_hist = vec![0u32; bins];

    let zero_score = projection_variance(&sampled, 0.0, offset, &mut row_hist, &mut col_hist);
    let mut best_score = zero_score;
    let mut best_angle = 0.0f64;
    let steps = (max_deg / step_deg).floor() as i32;
    for k in -steps..=steps {
        if k == 0 {
            continue;
        }
        let angle = k as f64 * step_deg;
        let score = projection_variance(&sampled, angle, offset, &mut row_hist, &mut col_hist);
        if score > best_score {
            best_score = score;
            best_angle = angle;
        }
    }

    if best_angle.abs() < 0.75 || best_score < zero_score * 1.04 {
        0.0
    } else {
        best_angle
    }
}

fn projection_variance(
    pts: &[(f64, f64)],
    angle_deg: f64,
    offset: f64,
    row_hist: &mut [u32],
    col_hist: &mut [u32],
) -> f64 {
    row_hist.fill(0);
    col_hist.fill(0);
    let rad = angle_deg.to_radians();
    let (cos_a, sin_a) = (rad.cos(), rad.sin());
    let max_i = row_hist.len() - 1;
    for &(dx, dy) in pts {
        let rx = dx * cos_a + dy * sin_a;
        let ry = -dx * sin_a + dy * cos_a;
        let xi = (rx + offset).round().clamp(0.0, max_i as f64) as usize;
        let yi = (ry + offset).round().clamp(0.0, max_i as f64) as usize;
        col_hist[xi] += 1;
        row_hist[yi] += 1;
    }
    let sum_sq = |hist: &[u32]| -> f64 { hist.iter().map(|&c| (c as f64) * (c as f64)).sum() };
    sum_sq(row_hist) + sum_sq(col_hist)
}

fn rotate_buffers(
    gray: &[u8],
    mask: &[bool],
    w: usize,
    h: usize,
    angle_deg: f64,
) -> (Vec<u8>, Vec<bool>, usize, usize) {
    let rad = angle_deg.to_radians();
    let (cos_a, sin_a) = (rad.cos(), rad.sin());
    let diag = ((w as f64).hypot(h as f64)).ceil() as usize + 2;
    let out_w = diag.max(w);
    let out_h = diag.max(h);
    let src_cx = (w as f64 - 1.0) * 0.5;
    let src_cy = (h as f64 - 1.0) * 0.5;
    let dst_cx = (out_w as f64 - 1.0) * 0.5;
    let dst_cy = (out_h as f64 - 1.0) * 0.5;

    let mut out_gray = vec![0u8; out_w * out_h];
    let mut out_mask = vec![false; out_w * out_h];
    for dy in 0..out_h {
        for dx in 0..out_w {
            let rx = dx as f64 - dst_cx;
            let ry = dy as f64 - dst_cy;
            // Inverse of (rx = sx*cos + sy*sin, ry = -sx*sin + sy*cos).
            let sx = rx * cos_a - ry * sin_a + src_cx;
            let sy = rx * sin_a + ry * cos_a + src_cy;
            let gv = sample_bilinear(gray, w, h, sx, sy);
            let mv = sample_bilinear_mask(mask, w, h, sx, sy);
            let i = dy * out_w + dx;
            out_gray[i] = gv.round().clamp(0.0, 255.0) as u8;
            out_mask[i] = mv >= 0.5;
        }
    }
    (out_gray, out_mask, out_w, out_h)
}

fn normalize_to_square(
    gray: &[u8],
    mask: &[bool],
    w: usize,
    h: usize,
    output_size: u32,
    padding_ratio: f64,
) -> ImgResult<(GrayBitmap, GrayBitmap)> {
    let (min_x, min_y, max_x, max_y) = tight_bbox(mask, w, h).ok_or(ImgError::EmptyForeground)?;
    let crop_w = (max_x - min_x + 1) as f64;
    let crop_h = (max_y - min_y + 1) as f64;
    let out_s = output_size as f64;
    let inner = (out_s * (1.0 - 2.0 * padding_ratio)).max(1.0);
    let scale = inner / crop_w.max(crop_h);
    let dst_w = crop_w * scale;
    let dst_h = crop_h * scale;
    let off_x = (out_s - dst_w) * 0.5;
    let off_y = (out_s - dst_h) * 0.5;

    let mut out_gray = GrayBitmap::new(output_size, output_size)
        .map_err(|e| ImgError::InvalidConfig(e.to_string()))?;
    let mut out_mask = GrayBitmap::new(output_size, output_size)
        .map_err(|e| ImgError::InvalidConfig(e.to_string()))?;

    for y in 0..output_size {
        let fy0 = (y as f64 - off_y) / scale + min_y as f64;
        let fy1 = (y as f64 + 1.0 - off_y) / scale + min_y as f64;
        for x in 0..output_size {
            let fx0 = (x as f64 - off_x) / scale + min_x as f64;
            let fx1 = (x as f64 + 1.0 - off_x) / scale + min_x as f64;
            if fx1 <= min_x as f64
                || fx0 > max_x as f64 + 1.0
                || fy1 <= min_y as f64
                || fy0 > max_y as f64 + 1.0
            {
                continue;
            }
            let (g_val, m_val) = if scale < 1.0 {
                sample_area(
                    gray,
                    mask,
                    w,
                    h,
                    fx0.max(min_x as f64),
                    fy0.max(min_y as f64),
                    fx1.min(max_x as f64 + 1.0),
                    fy1.min(max_y as f64 + 1.0),
                )
            } else {
                let cx = ((x as f64 + 0.5) - off_x) / scale + min_x as f64 - 0.5;
                let cy = ((y as f64 + 0.5) - off_y) / scale + min_y as f64 - 0.5;
                if cx < min_x as f64 - 0.5
                    || cx > max_x as f64 + 0.5
                    || cy < min_y as f64 - 0.5
                    || cy > max_y as f64 + 0.5
                {
                    (0.0, 0.0)
                } else {
                    (
                        sample_bilinear(gray, w, h, cx, cy),
                        sample_bilinear_mask(mask, w, h, cx, cy),
                    )
                }
            };
            let g_u8 = g_val.round().clamp(0.0, 255.0) as u8;
            out_gray.set(x, y, g_u8);
            out_mask.set(x, y, if m_val >= 0.5 { 255 } else { 0 });
        }
    }

    Ok((out_gray, out_mask))
}

fn sample_bilinear(buf: &[u8], w: usize, h: usize, x: f64, y: f64) -> f64 {
    if x < -0.5 || y < -0.5 || x > (w as f64) - 0.5 || y > (h as f64) - 0.5 {
        return 0.0;
    }
    let x0 = x.floor();
    let y0 = y.floor();
    let tx = x - x0;
    let ty = y - y0;
    let get = |xi: isize, yi: isize| -> f64 {
        if xi < 0 || yi < 0 || xi >= w as isize || yi >= h as isize {
            0.0
        } else {
            buf[yi as usize * w + xi as usize] as f64
        }
    };
    let ix = x0 as isize;
    let iy = y0 as isize;
    let top = get(ix, iy) * (1.0 - tx) + get(ix + 1, iy) * tx;
    let bot = get(ix, iy + 1) * (1.0 - tx) + get(ix + 1, iy + 1) * tx;
    top * (1.0 - ty) + bot * ty
}

fn sample_bilinear_mask(buf: &[bool], w: usize, h: usize, x: f64, y: f64) -> f64 {
    if x < -0.5 || y < -0.5 || x > (w as f64) - 0.5 || y > (h as f64) - 0.5 {
        return 0.0;
    }
    let x0 = x.floor();
    let y0 = y.floor();
    let tx = x - x0;
    let ty = y - y0;
    let get = |xi: isize, yi: isize| -> f64 {
        if xi < 0 || yi < 0 || xi >= w as isize || yi >= h as isize {
            0.0
        } else if buf[yi as usize * w + xi as usize] {
            1.0
        } else {
            0.0
        }
    };
    let ix = x0 as isize;
    let iy = y0 as isize;
    let top = get(ix, iy) * (1.0 - tx) + get(ix + 1, iy) * tx;
    let bot = get(ix, iy + 1) * (1.0 - tx) + get(ix + 1, iy + 1) * tx;
    top * (1.0 - ty) + bot * ty
}

#[allow(clippy::too_many_arguments)]
fn sample_area(
    gray: &[u8],
    mask: &[bool],
    w: usize,
    h: usize,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
) -> (f64, f64) {
    let ix0 = x0.floor().max(0.0) as usize;
    let iy0 = y0.floor().max(0.0) as usize;
    let ix1 = x1.ceil().min(w as f64) as usize;
    let iy1 = y1.ceil().min(h as f64) as usize;
    let mut g_sum = 0.0f64;
    let mut m_sum = 0.0f64;
    let mut area = 0.0f64;
    for sy in iy0..iy1 {
        let wy = (y1.min((sy + 1) as f64) - y0.max(sy as f64)).max(0.0);
        if wy == 0.0 {
            continue;
        }
        for sx in ix0..ix1 {
            let wx = (x1.min((sx + 1) as f64) - x0.max(sx as f64)).max(0.0);
            if wx == 0.0 {
                continue;
            }
            let wt = wx * wy;
            let i = sy * w + sx;
            g_sum += gray[i] as f64 * wt;
            if mask[i] {
                m_sum += wt;
            }
            area += wt;
        }
    }
    if area <= 0.0 {
        (0.0, 0.0)
    } else {
        (g_sum / area, m_sum / area)
    }
}

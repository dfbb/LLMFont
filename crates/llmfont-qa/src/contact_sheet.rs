use image::codecs::png::{CompressionType, FilterType, PngEncoder};
use image::{ColorType, ImageEncoder, Rgb, RgbImage};
use llmfont_core::{rasterize_glyph, BBox, CanonicalGlyph, RasterOptions};

use crate::error::{QaError, QaResult};

const BG_COLOR: Rgb<u8> = Rgb([245, 245, 242]);
const CELL_BG: Rgb<u8> = Rgb([255, 255, 255]);
const INK_COLOR: Rgb<u8> = Rgb([18, 18, 18]);
const TEXT_COLOR: Rgb<u8> = Rgb([32, 36, 40]);
const CAND_BORDER: Rgb<u8> = Rgb([45, 50, 58]);
const CONTENT_BORDER: Rgb<u8> = Rgb([72, 118, 170]);
const STYLE_BORDER: Rgb<u8> = Rgb([182, 128, 52]);
const EMPTY_BORDER: Rgb<u8> = Rgb([205, 205, 200]);

/// Single row on a **Contact Sheet** pairing one candidate glyph with its references.
#[derive(Debug, Clone)]
pub struct ContactSheetEntry {
    pub codepoint: char,
    pub candidate: CanonicalGlyph,
    pub content_refs: Vec<CanonicalGlyph>,
    pub style_refs: Vec<CanonicalGlyph>,
    pub label: Option<String>,
}

/// Layout and safety bounds for deterministic **Contact Sheet** PNG rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ContactSheetOptions {
    pub cell_size: u32,
    pub padding: u32,
    pub label_width: u32,
    pub header_height: u32,
    pub max_entries: usize,
    pub max_content_refs: usize,
    pub max_style_refs: usize,
}

impl Default for ContactSheetOptions {
    fn default() -> Self {
        Self {
            cell_size: 96,
            padding: 8,
            label_width: 104,
            header_height: 24,
            max_entries: 32,
            max_content_refs: 4,
            max_style_refs: 4,
        }
    }
}

/// Rendered deterministic PNG **Contact Sheet** and grid geometry metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContactSheetImage {
    pub width: u32,
    pub height: u32,
    pub rows: usize,
    pub content_cols: usize,
    pub style_cols: usize,
    pub png_bytes: Vec<u8>,
}

/// Render a deterministic RGB PNG **Contact Sheet** pairing each candidate `CanonicalGlyph`
/// with its **Content References** and **Style References** plus codepoint labels.
pub fn render_contact_sheet(
    entries: &[ContactSheetEntry],
    options: &ContactSheetOptions,
) -> QaResult<ContactSheetImage> {
    if entries.is_empty() {
        return Err(QaError::InvalidInput(
            "contact sheet requires at least one entry".into(),
        ));
    }
    if entries.len() > options.max_entries {
        return Err(QaError::InvalidInput(format!(
            "contact sheet entry count {} exceeds max_entries {}",
            entries.len(),
            options.max_entries
        )));
    }
    if options.cell_size < 8 || options.label_width < 24 || options.header_height < 12 {
        return Err(QaError::InvalidInput(
            "contact sheet dimensions too small (cell_size >= 8, label_width >= 24, header_height >= 12)".into(),
        ));
    }

    let content_cols = entries
        .iter()
        .map(|e| e.content_refs.len())
        .max()
        .unwrap_or(0)
        .min(options.max_content_refs);
    let style_cols = entries
        .iter()
        .map(|e| e.style_refs.len())
        .max()
        .unwrap_or(0)
        .min(options.max_style_refs);
    let total_cols = 1 + content_cols + style_cols;

    let pad = options.padding;
    let cell = options.cell_size;
    let stride = cell
        .checked_add(pad)
        .ok_or_else(|| QaError::InvalidInput("contact sheet cell stride overflow".into()))?;
    let width = pad
        .saturating_add(options.label_width)
        .saturating_add(pad)
        .checked_add((total_cols as u32).saturating_mul(stride))
        .ok_or_else(|| QaError::InvalidInput("contact sheet width overflow".into()))?;
    let height = pad
        .saturating_add(options.header_height)
        .saturating_add(pad)
        .checked_add((entries.len() as u32).saturating_mul(stride))
        .ok_or_else(|| QaError::InvalidInput("contact sheet height overflow".into()))?;

    let mut img = RgbImage::from_pixel(width, height, BG_COLOR);

    let grid_x0 = pad + options.label_width + pad;
    let header_y = pad + options.header_height.saturating_sub(10) / 2;

    // Header labels.
    draw_text(&mut img, pad + 4, header_y, "CODEPOINT", TEXT_COLOR);
    draw_text(&mut img, grid_x0 + 4, header_y, "CAND", CAND_BORDER);
    for c in 0..content_cols {
        let cx = grid_x0 + ((1 + c) as u32) * stride;
        let label = format!("C{}", c + 1);
        draw_text(&mut img, cx + 4, header_y, &label, CONTENT_BORDER);
    }
    for s in 0..style_cols {
        let sx = grid_x0 + ((1 + content_cols + s) as u32) * stride;
        let label = format!("S{}", s + 1);
        draw_text(&mut img, sx + 4, header_y, &label, STYLE_BORDER);
    }

    let inner = cell.saturating_sub(4).max(4);
    let raster_opts = RasterOptions {
        width: inner,
        height: inner,
        view_box: BBox::canonical_em_box(),
        supersample: 2,
    };

    for (row_idx, entry) in entries.iter().enumerate() {
        let y0 = pad + options.header_height + pad + (row_idx as u32) * stride;

        // Label strip: codepoint + optional short tag.
        let cp_label = format!("U+{:04X}", entry.codepoint as u32);
        let text_y = y0 + cell / 3;
        draw_text(&mut img, pad + 4, text_y, &cp_label, TEXT_COLOR);
        if let Some(ref tag) = entry.label {
            let trimmed = tag.trim();
            if !trimmed.is_empty() && trimmed != cp_label {
                draw_text(&mut img, pad + 4, text_y + 12, trimmed, TEXT_COLOR);
            }
        }

        // Candidate cell.
        draw_glyph_cell(&mut img, grid_x0, y0, cell, CAND_BORDER, Some(&entry.candidate), &raster_opts)?;

        // Content reference cells.
        for c in 0..content_cols {
            let cx = grid_x0 + ((1 + c) as u32) * stride;
            let glyph = entry.content_refs.get(c);
            let border = if glyph.is_some() { CONTENT_BORDER } else { EMPTY_BORDER };
            draw_glyph_cell(&mut img, cx, y0, cell, border, glyph, &raster_opts)?;
        }

        // Style reference cells.
        for s in 0..style_cols {
            let sx = grid_x0 + ((1 + content_cols + s) as u32) * stride;
            let glyph = entry.style_refs.get(s);
            let border = if glyph.is_some() { STYLE_BORDER } else { EMPTY_BORDER };
            draw_glyph_cell(&mut img, sx, y0, cell, border, glyph, &raster_opts)?;
        }
    }

    let mut png_bytes = Vec::new();
    let encoder = PngEncoder::new_with_quality(
        &mut png_bytes,
        CompressionType::Default,
        FilterType::NoFilter,
    );
    encoder.write_image(img.as_raw(), width, height, ColorType::Rgb8.into())?;

    Ok(ContactSheetImage {
        width,
        height,
        rows: entries.len(),
        content_cols,
        style_cols,
        png_bytes,
    })
}

fn draw_glyph_cell(
    img: &mut RgbImage,
    x0: u32,
    y0: u32,
    size: u32,
    border: Rgb<u8>,
    glyph: Option<&CanonicalGlyph>,
    raster_opts: &RasterOptions,
) -> QaResult<()> {
    for dy in 0..size {
        for dx in 0..size {
            let is_border = dx == 0 || dy == 0 || dx + 1 == size || dy + 1 == size;
            img.put_pixel(x0 + dx, y0 + dy, if is_border { border } else { CELL_BG });
        }
    }
    if let Some(g) = glyph {
        let bmp = rasterize_glyph(g, raster_opts)?;
        let off_x = (size.saturating_sub(bmp.width)) / 2;
        let off_y = (size.saturating_sub(bmp.height)) / 2;
        for py in 0..bmp.height {
            for px in 0..bmp.width {
                let alpha = bmp.get(px, py) as u16;
                if alpha == 0 {
                    continue;
                }
                let inv = 255 - alpha;
                let r = ((CELL_BG[0] as u16 * inv + INK_COLOR[0] as u16 * alpha) / 255) as u8;
                let gr = ((CELL_BG[1] as u16 * inv + INK_COLOR[1] as u16 * alpha) / 255) as u8;
                let b = ((CELL_BG[2] as u16 * inv + INK_COLOR[2] as u16 * alpha) / 255) as u8;
                img.put_pixel(x0 + off_x + px, y0 + off_y + py, Rgb([r, gr, b]));
            }
        }
    }
    Ok(())
}

fn draw_text(img: &mut RgbImage, mut x: u32, y: u32, text: &str, color: Rgb<u8>) {
    let w = img.width();
    let h = img.height();
    for ch in text.chars() {
        let rows = glyph_5x7(ch.to_ascii_uppercase());
        for (ry, bits) in rows.iter().enumerate() {
            let py = y + ry as u32;
            if py >= h {
                continue;
            }
            for rx in 0..5u32 {
                let px = x + rx;
                if px < w && ((bits >> (4 - rx)) & 1) == 1 {
                    img.put_pixel(px, py, color);
                }
            }
        }
        x = x.saturating_add(6);
        if x >= w {
            break;
        }
    }
}

/// Minimal deterministic 5×7 ASCII bitmap font (no external font files).
fn glyph_5x7(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00110, 0b01000, 0b10000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => [0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01110, 0b10001, 0b10000, 0b10000, 0b10000, 0b10001, 0b01110],
        'D' => [0b11100, 0b10010, 0b10001, 0b10001, 0b10001, 0b10010, 0b11100],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01110, 0b10001, 0b10000, 0b10111, 0b10001, 0b10001, 0b01110],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b01110, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b11011, 0b10001],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '+' => [0b00000, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0b00000],
        '-' => [0b00000, 0b00000, 0b00000, 0b11111, 0b00000, 0b00000, 0b00000],
        '_' => [0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b11111],
        ':' => [0b00000, 0b00100, 0b00100, 0b00000, 0b00100, 0b00100, 0b00000],
        ' ' => [0b00000; 7],
        _ => [0b11111, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11111],
    }
}

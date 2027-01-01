use std::fs;
use std::path::Path;

use read_fonts::TableProvider;
use serde::{Deserialize, Serialize};
use skrifa::instance::{LocationRef, Size};
use skrifa::outline::{DrawSettings, OutlinePen};
use skrifa::{FontRef, GlyphId, MetadataProvider};

use crate::error::{CoreError, CoreResult};
use crate::glyph::{
    CubicContour, CubicSegment, FillRule, Point, RawOutline, CANONICAL_UPEM,
};

/// Basic header/metric summary of a read-only TTF/OTF font face.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FontFaceInfo {
    pub upem: u16,
    pub ascender: i16,
    pub descender: i16,
    pub glyph_count: u16,
}

/// Read-only TTF/OTF outline loader backed by `read-fonts` and `skrifa`.
/// Normalizes extracted outlines and advance widths to `1000 UPM` Y-up `RawOutline`s
/// without depending on `llmfont-ttf`.
#[derive(Debug, Clone)]
pub struct ReadOnlyFont {
    bytes: Vec<u8>,
    face_index: u32,
}

impl ReadOnlyFont {
    pub fn from_path(path: impl AsRef<Path>) -> CoreResult<Self> {
        let bytes = fs::read(path)?;
        Self::from_bytes(bytes)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> CoreResult<Self> {
        Self::from_bytes_with_index(bytes, 0)
    }

    pub fn from_bytes_with_index(bytes: Vec<u8>, face_index: u32) -> CoreResult<Self> {
        let font = FontRef::from_index(&bytes, face_index)
            .map_err(|e| CoreError::FontLoad(format!("invalid font data: {e}")))?;
        let head = font
            .head()
            .map_err(|e| CoreError::FontLoad(format!("missing/invalid head table: {e}")))?;
        if head.units_per_em() == 0 {
            return Err(CoreError::FontLoad("units_per_em must be non-zero".into()));
        }
        // Validate required cmap / maxp tables up front.
        font.maxp()
            .map_err(|e| CoreError::FontLoad(format!("missing/invalid maxp table: {e}")))?;
        font.cmap()
            .map_err(|e| CoreError::FontLoad(format!("missing/invalid cmap table: {e}")))?;
        Ok(Self { bytes, face_index })
    }

    fn font_ref(&self) -> CoreResult<FontRef<'_>> {
        FontRef::from_index(&self.bytes, self.face_index)
            .map_err(|e| CoreError::FontLoad(format!("failed to re-parse font: {e}")))
    }

    pub fn info(&self) -> CoreResult<FontFaceInfo> {
        let font = self.font_ref()?;
        let head = font
            .head()
            .map_err(|e| CoreError::FontLoad(format!("head error: {e}")))?;
        let maxp = font
            .maxp()
            .map_err(|e| CoreError::FontLoad(format!("maxp error: {e}")))?;
        let (ascender, descender) = match font.hhea() {
            Ok(hhea) => (hhea.ascender().to_i16(), hhea.descender().to_i16()),
            Err(_) => (0, 0),
        };
        Ok(FontFaceInfo {
            upem: head.units_per_em(),
            ascender,
            descender,
            glyph_count: maxp.num_glyphs(),
        })
    }

    pub fn has_char(&self, ch: char) -> bool {
        self.font_ref()
            .ok()
            .and_then(|f| f.charmap().map(ch))
            .is_some()
    }

    /// Return sorted unique Unicode scalar values mapped by the font's best `cmap`.
    pub fn cmap_codepoints(&self) -> CoreResult<Vec<char>> {
        let font = self.font_ref()?;
        let mut cps: Vec<char> = font
            .charmap()
            .mappings()
            .filter_map(|(cp, gid)| (gid.to_u32() != 0).then(|| char::from_u32(cp)).flatten())
            .collect();
        cps.sort_unstable();
        cps.dedup();
        Ok(cps)
    }

    /// Extract a character's outline normalized to `1000 UPM` Y-up `RawOutline`.
    /// Returns `Ok(None)` when `ch` is not present in the font's `cmap`.
    pub fn read_outline(&self, ch: char) -> CoreResult<Option<RawOutline>> {
        let font = self.font_ref()?;
        let Some(gid) = font.charmap().map(ch) else {
            return Ok(None);
        };
        if gid.to_u32() == 0 {
            return Ok(None);
        }
        let outline = self.extract_glyph(&font, gid, Some(ch))?;
        Ok(Some(outline))
    }

    /// Extract an outline by raw glyph ID normalized to `1000 UPM` Y-up `RawOutline`.
    pub fn read_glyph_outline(&self, glyph_id: u16) -> CoreResult<RawOutline> {
        let font = self.font_ref()?;
        self.extract_glyph(&font, GlyphId::new(u32::from(glyph_id)), None)
    }

    fn extract_glyph(
        &self,
        font: &FontRef<'_>,
        gid: GlyphId,
        codepoint: Option<char>,
    ) -> CoreResult<RawOutline> {
        let upem = font
            .head()
            .map_err(|e| CoreError::FontLoad(format!("head error: {e}")))?
            .units_per_em();
        if upem == 0 {
            return Err(CoreError::FontLoad("units_per_em must be non-zero".into()));
        }
        let scale = CANONICAL_UPEM / f64::from(upem);

        let advance_width = font
            .glyph_metrics(Size::unscaled(), LocationRef::default())
            .advance_width(gid)
            .map(|w| f64::from(w) * scale);

        let outlines = font.outline_glyphs();
        let mut pen = ScalingCubicPen::new(scale);
        if let Some(glyph) = outlines.get(gid) {
            glyph
                .draw(
                    DrawSettings::unhinted(Size::unscaled(), LocationRef::default()),
                    &mut pen,
                )
                .map_err(|e| {
                    CoreError::FontLoad(format!(
                        "failed to draw glyph {}: {e}",
                        gid.to_u32()
                    ))
                })?;
        }
        let contours = pen.finish()?;
        Ok(RawOutline::new(
            codepoint,
            contours,
            FillRule::NonZero,
            advance_width,
        ))
    }
}

struct ScalingCubicPen {
    scale: f64,
    contours: Vec<CubicContour>,
    current: Vec<CubicSegment>,
    start: Point,
    cursor: Point,
}

impl ScalingCubicPen {
    fn new(scale: f64) -> Self {
        Self {
            scale,
            contours: Vec::new(),
            current: Vec::new(),
            start: Point::new(0.0, 0.0),
            cursor: Point::new(0.0, 0.0),
        }
    }

    fn pt(&self, x: f32, y: f32) -> Point {
        Point::new(f64::from(x) * self.scale, f64::from(y) * self.scale)
    }

    fn flush_current(&mut self) {
        if !self.current.is_empty() {
            if self.cursor.distance(self.start) > 1e-6 {
                self.current
                    .push(CubicSegment::from_line(self.cursor, self.start));
            }
            self.contours
                .push(CubicContour::new(std::mem::take(&mut self.current)));
            self.cursor = self.start;
        }
    }

    fn finish(mut self) -> CoreResult<Vec<CubicContour>> {
        self.flush_current();
        if self.contours.iter().any(|c| !c.is_finite()) {
            return Err(CoreError::FontLoad(
                "extracted font outline contains non-finite coordinates".into(),
            ));
        }
        Ok(self.contours)
    }
}

impl OutlinePen for ScalingCubicPen {
    fn move_to(&mut self, x: f32, y: f32) {
        self.flush_current();
        let p = self.pt(x, y);
        self.start = p;
        self.cursor = p;
    }

    fn line_to(&mut self, x: f32, y: f32) {
        let p = self.pt(x, y);
        self.current.push(CubicSegment::from_line(self.cursor, p));
        self.cursor = p;
    }

    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        let c = self.pt(cx0, cy0);
        let p = self.pt(x, y);
        self.current
            .push(CubicSegment::from_quad(self.cursor, c, p));
        self.cursor = p;
    }

    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        let c1 = self.pt(cx0, cy0);
        let c2 = self.pt(cx1, cy1);
        let p = self.pt(x, y);
        self.current
            .push(CubicSegment::new(self.cursor, c1, c2, p));
        self.cursor = p;
    }

    fn close(&mut self) {
        self.flush_current();
    }
}

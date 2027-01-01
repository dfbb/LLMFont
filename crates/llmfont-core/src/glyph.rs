use kurbo::{BezPath, CubicBez, PathEl, Point as KPoint, QuadBez, Rect, Shape};
use serde::{Deserialize, Serialize};

use crate::charset::TargetCharset;
use crate::error::{CoreError, CoreResult};

pub const CANONICAL_UPEM: f64 = 1000.0;
pub const CANONICAL_ASCENDER: f64 = 880.0;
pub const CANONICAL_DESCENDER: f64 = -120.0;
pub const HAN_ADVANCE_WIDTH: f64 = 1000.0;

/// Closure tolerance in UPM units when checking closed cubic contours.
pub const CONTOUR_CLOSURE_TOL: f64 = 1e-3;
/// Minimum absolute signed area (square UPM) to reject degenerate contours.
pub const MIN_CONTOUR_AREA: f64 = 1e-6;
/// Tolerance for Han advance width equality against `1000.0`.
pub const ADVANCE_TOL: f64 = 1e-6;

/// 2D point in font coordinate space (UPM, Y-up for canonical outlines).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

impl Point {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    pub fn is_finite(self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    pub fn distance(self, other: Self) -> f64 {
        (self.x - other.x).hypot(self.y - other.y)
    }

    pub fn to_kurbo(self) -> KPoint {
        KPoint::new(self.x, self.y)
    }
}

impl From<KPoint> for Point {
    fn from(p: KPoint) -> Self {
        Self::new(p.x, p.y)
    }
}

/// Axis-aligned bounding box in font coordinate space.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BBox {
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
}

impl BBox {
    pub const fn new(min_x: f64, min_y: f64, max_x: f64, max_y: f64) -> Self {
        Self {
            min_x,
            min_y,
            max_x,
            max_y,
        }
    }

    /// Canonical `1000 UPM` em-box (`[0, -120]..[1000, 880]`).
    pub const fn canonical_em_box() -> Self {
        Self::new(0.0, CANONICAL_DESCENDER, CANONICAL_UPEM, CANONICAL_ASCENDER)
    }

    pub fn width(self) -> f64 {
        self.max_x - self.min_x
    }

    pub fn height(self) -> f64 {
        self.max_y - self.min_y
    }

    pub fn is_finite(self) -> bool {
        self.min_x.is_finite()
            && self.min_y.is_finite()
            && self.max_x.is_finite()
            && self.max_y.is_finite()
    }

    pub fn union(self, other: Self) -> Self {
        Self::new(
            self.min_x.min(other.min_x),
            self.min_y.min(other.min_y),
            self.max_x.max(other.max_x),
            self.max_y.max(other.max_y),
        )
    }

    pub fn from_kurbo(r: Rect) -> Self {
        Self::new(r.x0, r.y0, r.x1, r.y1)
    }
}

/// Font vertical metrics container (`1000 UPM`, `ascender = 880`, `descender = -120`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct GlyphMetrics {
    pub upem: f64,
    pub ascender: f64,
    pub descender: f64,
}

impl GlyphMetrics {
    pub const fn canonical() -> Self {
        Self {
            upem: CANONICAL_UPEM,
            ascender: CANONICAL_ASCENDER,
            descender: CANONICAL_DESCENDER,
        }
    }

    pub fn is_canonical(&self) -> bool {
        (self.upem - CANONICAL_UPEM).abs() <= ADVANCE_TOL
            && (self.ascender - CANONICAL_ASCENDER).abs() <= ADVANCE_TOL
            && (self.descender - CANONICAL_DESCENDER).abs() <= ADVANCE_TOL
    }
}

impl Default for GlyphMetrics {
    fn default() -> Self {
        Self::canonical()
    }
}

/// Winding orientation in Y-up coordinate space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Winding {
    Clockwise,
    CounterClockwise,
}

/// Fill rule semantics for compound contours.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum FillRule {
    #[default]
    NonZero,
    EvenOdd,
}

/// Single cubic Bézier segment with start `p0`, controls `p1`/`p2`, and end `p3`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CubicSegment {
    pub p0: Point,
    pub p1: Point,
    pub p2: Point,
    pub p3: Point,
}

impl CubicSegment {
    pub const fn new(p0: Point, p1: Point, p2: Point, p3: Point) -> Self {
        Self { p0, p1, p2, p3 }
    }

    /// Exact degree-elevation of a line segment `p0 -> p3` to a cubic Bézier.
    pub fn from_line(p0: Point, p3: Point) -> Self {
        let p1 = Point::new(p0.x + (p3.x - p0.x) / 3.0, p0.y + (p3.y - p0.y) / 3.0);
        let p2 = Point::new(
            p0.x + 2.0 * (p3.x - p0.x) / 3.0,
            p0.y + 2.0 * (p3.y - p0.y) / 3.0,
        );
        Self::new(p0, p1, p2, p3)
    }

    /// Exact degree-elevation of a quadratic Bézier `p0 -> c -> p2` to a cubic Bézier.
    pub fn from_quad(p0: Point, c: Point, p2: Point) -> Self {
        let p1 = Point::new(p0.x + (2.0 / 3.0) * (c.x - p0.x), p0.y + (2.0 / 3.0) * (c.y - p0.y));
        let p2_ctrl = Point::new(
            p2.x + (2.0 / 3.0) * (c.x - p2.x),
            p2.y + (2.0 / 3.0) * (c.y - p2.y),
        );
        Self::new(p0, p1, p2_ctrl, p2)
    }

    pub fn is_finite(self) -> bool {
        self.p0.is_finite() && self.p1.is_finite() && self.p2.is_finite() && self.p3.is_finite()
    }

    pub fn to_kurbo(self) -> CubicBez {
        CubicBez::new(
            self.p0.to_kurbo(),
            self.p1.to_kurbo(),
            self.p2.to_kurbo(),
            self.p3.to_kurbo(),
        )
    }

    pub fn eval(self, t: f64) -> Point {
        let mt = 1.0 - t;
        let mt2 = mt * mt;
        let t2 = t * t;
        let x = mt2 * mt * self.p0.x
            + 3.0 * mt2 * t * self.p1.x
            + 3.0 * mt * t2 * self.p2.x
            + t2 * t * self.p3.x;
        let y = mt2 * mt * self.p0.y
            + 3.0 * mt2 * t * self.p1.y
            + 3.0 * mt * t2 * self.p2.y
            + t2 * t * self.p3.y;
        Point::new(x, y)
    }

    pub fn reversed(self) -> Self {
        Self::new(self.p3, self.p2, self.p1, self.p0)
    }

    /// Deterministically flatten this cubic segment to polyline endpoints (excluding `p0`, including `p3`).
    pub(crate) fn flatten_into(self, tol: f64, out: &mut Vec<Point>) {
        flatten_cubic_recursive(self, tol, 0, out);
    }
}

fn flatten_cubic_recursive(seg: CubicSegment, tol: f64, depth: u32, out: &mut Vec<Point>) {
    const MAX_DEPTH: u32 = 12;
    if depth >= MAX_DEPTH || cubic_flatness_sq(seg) <= tol * tol {
        out.push(seg.p3);
        return;
    }
    let (left, right) = subdivide_cubic(seg);
    flatten_cubic_recursive(left, tol, depth + 1, out);
    flatten_cubic_recursive(right, tol, depth + 1, out);
}

fn cubic_flatness_sq(seg: CubicSegment) -> f64 {
    let dx1 = 3.0 * seg.p1.x - 2.0 * seg.p0.x - seg.p3.x;
    let dy1 = 3.0 * seg.p1.y - 2.0 * seg.p0.y - seg.p3.y;
    let dx2 = 3.0 * seg.p2.x - seg.p0.x - 2.0 * seg.p3.x;
    let dy2 = 3.0 * seg.p2.y - seg.p0.y - 2.0 * seg.p3.y;
    (dx1 * dx1 + dy1 * dy1).max(dx2 * dx2 + dy2 * dy2) / 16.0
}

fn subdivide_cubic(s: CubicSegment) -> (CubicSegment, CubicSegment) {
    let mid = |a: Point, b: Point| Point::new(0.5 * (a.x + b.x), 0.5 * (a.y + b.y));
    let p01 = mid(s.p0, s.p1);
    let p12 = mid(s.p1, s.p2);
    let p23 = mid(s.p2, s.p3);
    let p012 = mid(p01, p12);
    let p123 = mid(p12, p23);
    let p0123 = mid(p012, p123);
    (
        CubicSegment::new(s.p0, p01, p012, p0123),
        CubicSegment::new(p0123, p123, p23, s.p3),
    )
}

/// Sequence of cubic Bézier segments forming one contour.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CubicContour {
    pub segments: Vec<CubicSegment>,
}

impl CubicContour {
    pub fn new(segments: Vec<CubicSegment>) -> Self {
        Self { segments }
    }

    pub fn is_empty(&self) -> bool {
        self.segments.is_empty()
    }

    pub fn is_finite(&self) -> bool {
        self.segments.iter().all(|s| s.is_finite())
    }

    /// True if non-empty and every segment end joins the next segment start within `tol`.
    pub fn is_closed(&self, tol: f64) -> bool {
        if self.segments.is_empty() || !self.is_finite() {
            return false;
        }
        let n = self.segments.len();
        for i in 0..n {
            let cur = self.segments[i].p3;
            let next = self.segments[(i + 1) % n].p0;
            if cur.distance(next) > tol {
                return false;
            }
        }
        true
    }

    /// Exact signed area via `kurbo::BezPath::area()` in Y-up Cartesian space:
    /// CCW > 0, CW < 0.
    pub fn signed_area(&self) -> f64 {
        if self.segments.is_empty() {
            return 0.0;
        }
        self.to_bez_path().area()
    }

    pub fn winding(&self) -> Option<Winding> {
        let area = self.signed_area();
        if !area.is_finite() || area.abs() <= MIN_CONTOUR_AREA {
            None
        } else if area < 0.0 {
            Some(Winding::Clockwise)
        } else {
            Some(Winding::CounterClockwise)
        }
    }

    pub fn reverse(&mut self) {
        self.segments.reverse();
        for seg in &mut self.segments {
            *seg = seg.reversed();
        }
    }

    pub fn bbox(&self) -> Option<BBox> {
        if self.segments.is_empty() || !self.is_finite() {
            return None;
        }
        Some(BBox::from_kurbo(self.to_bez_path().bounding_box()))
    }

    pub fn to_bez_path(&self) -> BezPath {
        let mut path = BezPath::new();
        if let Some(first) = self.segments.first() {
            path.move_to(first.p0.to_kurbo());
            for seg in &self.segments {
                path.curve_to(seg.p1.to_kurbo(), seg.p2.to_kurbo(), seg.p3.to_kurbo());
            }
            path.close_path();
        }
        path
    }

    /// Convert any `kurbo::BezPath` into cubic contours, elevating lines and quadratics exactly.
    pub fn from_bez_path(path: &BezPath) -> CoreResult<Vec<Self>> {
        let mut contours = Vec::new();
        let mut current: Vec<CubicSegment> = Vec::new();
        let mut start = Point::new(0.0, 0.0);
        let mut cursor = Point::new(0.0, 0.0);

        for el in path.elements() {
            match *el {
                PathEl::MoveTo(p) => {
                    if !current.is_empty() {
                        contours.push(Self::new(std::mem::take(&mut current)));
                    }
                    let pt = Point::from(p);
                    start = pt;
                    cursor = pt;
                }
                PathEl::LineTo(p) => {
                    let pt = Point::from(p);
                    current.push(CubicSegment::from_line(cursor, pt));
                    cursor = pt;
                }
                PathEl::QuadTo(c, p) => {
                    let q = QuadBez::new(cursor.to_kurbo(), c, p);
                    let cb = q.raise();
                    current.push(CubicSegment::new(
                        Point::from(cb.p0),
                        Point::from(cb.p1),
                        Point::from(cb.p2),
                        Point::from(cb.p3),
                    ));
                    cursor = Point::from(p);
                }
                PathEl::CurveTo(c1, c2, p) => {
                    let pt = Point::from(p);
                    current.push(CubicSegment::new(cursor, Point::from(c1), Point::from(c2), pt));
                    cursor = pt;
                }
                PathEl::ClosePath => {
                    if !current.is_empty() {
                        if cursor.distance(start) > 1e-6 {
                            current.push(CubicSegment::from_line(cursor, start));
                        }
                        contours.push(Self::new(std::mem::take(&mut current)));
                        cursor = start;
                    }
                }
            }
        }
        if !current.is_empty() {
            contours.push(Self::new(current));
        }
        Ok(contours)
    }

    pub(crate) fn flatten(&self, tol: f64) -> Vec<Point> {
        let Some(first) = self.segments.first() else {
            return Vec::new();
        };
        let mut pts = Vec::with_capacity(self.segments.len() * 4 + 1);
        pts.push(first.p0);
        for seg in &self.segments {
            seg.flatten_into(tol, &mut pts);
        }
        pts
    }
}

/// Pre-cleanup outline interchange type shared across Tier 0/1/2 crates.
/// Does NOT assert post-pathops invariants (winding, non-self-intersection, extrema).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawOutline {
    pub codepoint: Option<char>,
    pub contours: Vec<CubicContour>,
    pub fill_rule: FillRule,
    pub advance_width: Option<f64>,
    pub metrics: GlyphMetrics,
}

impl RawOutline {
    pub fn new(
        codepoint: Option<char>,
        contours: Vec<CubicContour>,
        fill_rule: FillRule,
        advance_width: Option<f64>,
    ) -> Self {
        Self {
            codepoint,
            contours,
            fill_rule,
            advance_width,
            metrics: GlyphMetrics::canonical(),
        }
    }

    pub fn is_finite(&self) -> bool {
        self.advance_width.is_none_or(f64::is_finite)
            && self.contours.iter().all(CubicContour::is_finite)
    }

    pub fn has_contours(&self) -> bool {
        !self.contours.is_empty()
    }

    pub fn bbox(&self) -> Option<BBox> {
        self.contours
            .iter()
            .filter_map(CubicContour::bbox)
            .reduce(BBox::union)
    }

    pub fn to_bez_path(&self) -> BezPath {
        let mut out = BezPath::new();
        for c in &self.contours {
            out.extend(c.to_bez_path());
        }
        out
    }
}

/// Provenance recorded on every `CanonicalGlyph`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum GlyphProvenance {
    SampleGlyph {
        source_id: String,
        rank: u32,
    },
    Generated {
        model: String,
        refs: Vec<String>,
        repair_round: u8,
    },
    ComponentAssembled {
        parts: Vec<String>,
    },
    BrushFallback,
    NotoFallback,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
struct CanonicalGlyphWire {
    codepoint: char,
    contours: Vec<CubicContour>,
    advance_width: f64,
    metrics: GlyphMetrics,
    fill_rule: FillRule,
    provenance: GlyphProvenance,
}

/// Validated canonical glyph (`1000 UPM` Y-up, `880/-120`, closed cubic Béziers,
/// Non-Zero fill, CW outer / CCW inner winding, finite coordinates).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(try_from = "CanonicalGlyphWire", into = "CanonicalGlyphWire")]
pub struct CanonicalGlyph {
    codepoint: char,
    contours: Vec<CubicContour>,
    advance_width: f64,
    metrics: GlyphMetrics,
    fill_rule: FillRule,
    provenance: GlyphProvenance,
}

impl CanonicalGlyph {
    /// Construct and validate a `CanonicalGlyph` against the default standard Target Charset.
    pub fn try_new(
        codepoint: char,
        contours: Vec<CubicContour>,
        advance_width: f64,
        provenance: GlyphProvenance,
    ) -> CoreResult<Self> {
        Self::try_new_for_charset(
            codepoint,
            contours,
            advance_width,
            provenance,
            TargetCharset::standard_cached(),
        )
    }

    /// Construct and validate a `CanonicalGlyph` against an explicit Target Charset.
    pub fn try_new_for_charset(
        codepoint: char,
        contours: Vec<CubicContour>,
        advance_width: f64,
        provenance: GlyphProvenance,
        charset: &TargetCharset,
    ) -> CoreResult<Self> {
        let glyph = Self {
            codepoint,
            contours,
            advance_width,
            metrics: GlyphMetrics::canonical(),
            fill_rule: FillRule::NonZero,
            provenance,
        };
        glyph.validate_for_charset(charset)?;
        Ok(glyph)
    }

    pub fn validate(&self) -> CoreResult<()> {
        self.validate_for_charset(TargetCharset::standard_cached())
    }

    pub fn validate_for_charset(&self, charset: &TargetCharset) -> CoreResult<()> {
        if !self.metrics.is_canonical() {
            return Err(CoreError::InvalidGlyph(format!(
                "non-canonical metrics: {:?}",
                self.metrics
            )));
        }
        if self.fill_rule != FillRule::NonZero {
            return Err(CoreError::InvalidGlyph(
                "CanonicalGlyph requires FillRule::NonZero".into(),
            ));
        }
        if !self.advance_width.is_finite() || self.advance_width < 0.0 {
            return Err(CoreError::InvalidGlyph(format!(
                "invalid advance_width: {}",
                self.advance_width
            )));
        }

        let is_han = charset.is_han(self.codepoint);
        if is_han {
            if (self.advance_width - HAN_ADVANCE_WIDTH).abs() > ADVANCE_TOL {
                return Err(CoreError::InvalidGlyph(format!(
                    "Han character U+{:04X} must have advance_width=1000, got {}",
                    self.codepoint as u32, self.advance_width
                )));
            }
            if self.contours.is_empty() {
                return Err(CoreError::InvalidGlyph(format!(
                    "Han character U+{:04X} must have non-empty contours",
                    self.codepoint as u32
                )));
            }
        } else if self.contours.is_empty() {
            let is_space = charset.is_space(self.codepoint)
                || self.codepoint == ' '
                || self.codepoint == '\u{3000}';
            if !is_space {
                return Err(CoreError::InvalidGlyph(format!(
                    "non-space symbol U+{:04X} cannot have empty contours",
                    self.codepoint as u32
                )));
            }
            if self.advance_width <= 0.0 {
                return Err(CoreError::InvalidGlyph(format!(
                    "space symbol U+{:04X} must have positive advance_width, got {}",
                    self.codepoint as u32, self.advance_width
                )));
            }
            return Ok(());
        }

        for (idx, contour) in self.contours.iter().enumerate() {
            if contour.is_empty() {
                return Err(CoreError::InvalidGlyph(format!("contour {idx} is empty")));
            }
            if !contour.is_finite() {
                return Err(CoreError::InvalidGlyph(format!(
                    "contour {idx} contains non-finite coordinates"
                )));
            }
            if !contour.is_closed(CONTOUR_CLOSURE_TOL) {
                return Err(CoreError::InvalidGlyph(format!(
                    "contour {idx} is not closed within {CONTOUR_CLOSURE_TOL} UPM"
                )));
            }
            let area = contour.signed_area();
            if !area.is_finite() || area.abs() <= MIN_CONTOUR_AREA {
                return Err(CoreError::InvalidGlyph(format!(
                    "contour {idx} is degenerate (area={area})"
                )));
            }
        }

        validate_contour_winding(&self.contours)
    }

    pub fn codepoint(&self) -> char {
        self.codepoint
    }

    pub fn contours(&self) -> &[CubicContour] {
        &self.contours
    }

    pub fn advance_width(&self) -> f64 {
        self.advance_width
    }

    pub fn metrics(&self) -> GlyphMetrics {
        self.metrics
    }

    pub fn fill_rule(&self) -> FillRule {
        self.fill_rule
    }

    pub fn provenance(&self) -> &GlyphProvenance {
        &self.provenance
    }

    pub fn contour_count(&self) -> usize {
        self.contours.len()
    }

    pub fn segment_count(&self) -> usize {
        self.contours.iter().map(|c| c.segments.len()).sum()
    }

    pub fn bbox(&self) -> Option<BBox> {
        self.contours
            .iter()
            .filter_map(CubicContour::bbox)
            .reduce(BBox::union)
    }

    pub fn to_bez_path(&self) -> BezPath {
        let mut out = BezPath::new();
        for c in &self.contours {
            out.extend(c.to_bez_path());
        }
        out
    }

    pub fn to_raw_outline(&self) -> RawOutline {
        RawOutline {
            codepoint: Some(self.codepoint),
            contours: self.contours.clone(),
            fill_rule: self.fill_rule,
            advance_width: Some(self.advance_width),
            metrics: self.metrics,
        }
    }
}

impl TryFrom<CanonicalGlyphWire> for CanonicalGlyph {
    type Error = CoreError;

    fn try_from(wire: CanonicalGlyphWire) -> CoreResult<Self> {
        let glyph = Self {
            codepoint: wire.codepoint,
            contours: wire.contours,
            advance_width: wire.advance_width,
            metrics: wire.metrics,
            fill_rule: wire.fill_rule,
            provenance: wire.provenance,
        };
        glyph.validate()?;
        Ok(glyph)
    }
}

impl From<CanonicalGlyph> for CanonicalGlyphWire {
    fn from(g: CanonicalGlyph) -> Self {
        Self {
            codepoint: g.codepoint,
            contours: g.contours,
            advance_width: g.advance_width,
            metrics: g.metrics,
            fill_rule: g.fill_rule,
            provenance: g.provenance,
        }
    }
}

fn validate_contour_winding(contours: &[CubicContour]) -> CoreResult<()> {
    let polylines: Vec<Vec<Point>> = contours.iter().map(|c| c.flatten(0.25)).collect();
    let bboxes: Vec<Option<BBox>> = contours.iter().map(CubicContour::bbox).collect();

    for i in 0..contours.len() {
        let sample = sample_point(&polylines[i]).ok_or_else(|| {
            CoreError::InvalidGlyph(format!("contour {i} has no sampleable segment"))
        })?;
        let mut depth = 0usize;
        for j in 0..contours.len() {
            if i == j {
                continue;
            }
            if let Some(bb) = bboxes[j] {
                if sample.x < bb.min_x
                    || sample.x > bb.max_x
                    || sample.y < bb.min_y
                    || sample.y > bb.max_y
                {
                    continue;
                }
            }
            if point_in_polygon_even_odd(sample, &polylines[j]) {
                depth += 1;
            }
        }
        let expected = if depth.is_multiple_of(2) {
            Winding::Clockwise
        } else {
            Winding::CounterClockwise
        };
        let actual = contours[i]
            .winding()
            .ok_or_else(|| CoreError::InvalidGlyph(format!("contour {i} has zero winding")))?;
        if actual != expected {
            return Err(CoreError::InvalidGlyph(format!(
                "contour {i} has wrong winding at nesting depth {depth}: expected {expected:?}, got {actual:?}"
            )));
        }
    }
    Ok(())
}

fn sample_point(poly: &[Point]) -> Option<Point> {
    if poly.len() < 2 {
        return None;
    }
    let mut best = None;
    let mut best_len_sq = -1.0;
    for w in poly.windows(2) {
        let dx = w[1].x - w[0].x;
        let dy = w[1].y - w[0].y;
        let len_sq = dx * dx + dy * dy;
        if len_sq > best_len_sq {
            best_len_sq = len_sq;
            best = Some(Point::new(0.5 * (w[0].x + w[1].x), 0.5 * (w[0].y + w[1].y)));
        }
    }
    best
}

fn point_in_polygon_even_odd(p: Point, poly: &[Point]) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 2 {
        return false;
    }
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if (a.y <= p.y && b.y > p.y) || (b.y <= p.y && a.y > p.y) {
            let t = (p.y - a.y) / (b.y - a.y);
            let x_cross = a.x + t * (b.x - a.x);
            if x_cross > p.x {
                inside = !inside;
            }
        }
    }
    inside
}

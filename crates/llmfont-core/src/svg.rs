use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use kurbo::{Affine, Point as KPoint, Shape};
use serde::{Deserialize, Serialize};

use crate::error::{CoreError, CoreResult};
use crate::glyph::{
    BBox, CubicContour, CubicSegment, FillRule, Point, RawOutline, CANONICAL_ASCENDER,
    CANONICAL_UPEM, MIN_CONTOUR_AREA,
};

const SVG_CLOSURE_TOL: f64 = 1e-3;
const SVG_MAX_DEPTH: usize = 64;
const BEZIER_KAPPA: f64 = 0.552_284_749_830_793_6; // 4 * (sqrt(2) - 1) / 3

/// Controls strictness of SVG outline parsing while keeping security invariants enforced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SvgParseMode {
    /// Strict single-layer filled-path subset for curated assets like `kangxi-1716`.
    #[default]
    StrictAsset,
    /// Generative-model SVG import (e.g. StarVector-8B): infers `viewBox` from `width`/`height`,
    /// allows overlapping `<path>` bboxes (resolved downstream via `boolean_union`), accepts common
    /// StarVector attributes, and converts basic shape primitives into closed contours.
    Generative,
}

#[derive(Debug, Clone, Copy)]
struct ViewBox {
    min_x: f64,
    min_y: f64,
    width: f64,
    height: f64,
}

impl ViewBox {
    fn map_point(self, p: KPoint) -> CoreResult<Point> {
        let x = (p.x - self.min_x) * CANONICAL_UPEM / self.width;
        let y = CANONICAL_ASCENDER - (p.y - self.min_y) * CANONICAL_UPEM / self.height;
        let out = Point::new(x, y);
        if !out.is_finite() {
            return Err(CoreError::SvgParse(
                "transformed SVG coordinate is non-finite".into(),
            ));
        }
        Ok(out)
    }
}

/// Alias-aware local `kangxi-1716` SVG dataset index (`sources/svg/u{cp:05X}.svg` + `font-config.json`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct KangxiSvgIndex {
    svg_dir: PathBuf,
    aliases: BTreeMap<char, char>,
}

#[derive(Debug, Deserialize)]
struct KangxiFontConfig {
    #[serde(default)]
    aliases: BTreeMap<String, String>,
}

impl KangxiSvgIndex {
    /// Load `font-config.json` aliases and point to `<root>/sources/svg`.
    pub fn from_dataset_root(root: impl AsRef<Path>) -> CoreResult<Self> {
        let root = root.as_ref();
        let cfg_path = root.join("font-config.json");
        let cfg_text = fs::read_to_string(&cfg_path)?;
        let cfg: KangxiFontConfig = serde_json::from_str(&cfg_text)?;
        let mut aliases = BTreeMap::new();
        for (src_hex, dst_hex) in cfg.aliases {
            let src = parse_hex_char(&src_hex)?;
            let dst = parse_hex_char(&dst_hex)?;
            aliases.insert(src, dst);
        }
        Ok(Self {
            svg_dir: root.join("sources").join("svg"),
            aliases,
        })
    }

    pub fn from_parts(svg_dir: impl AsRef<Path>, aliases: BTreeMap<char, char>) -> Self {
        Self {
            svg_dir: svg_dir.as_ref().to_path_buf(),
            aliases,
        }
    }

    /// Resolve a codepoint through `font-config.json` aliases with cycle protection.
    pub fn resolve_codepoint(&self, ch: char) -> char {
        let mut cur = ch;
        let mut seen = BTreeSet::new();
        seen.insert(cur);
        while let Some(&next) = self.aliases.get(&cur) {
            if !seen.insert(next) {
                break;
            }
            cur = next;
        }
        cur
    }

    /// Return `<svg_dir>/u{resolved:05X}.svg`.
    pub fn svg_path(&self, ch: char) -> PathBuf {
        let resolved = self.resolve_codepoint(ch);
        self.svg_dir.join(format!("u{:05X}.svg", resolved as u32))
    }

    /// Read and strictly parse the local SVG for `ch`, tagging `RawOutline.codepoint = Some(ch)`.
    pub fn load_svg(&self, ch: char) -> CoreResult<RawOutline> {
        let path = self.svg_path(ch);
        let text = fs::read_to_string(&path).map_err(|e| {
            CoreError::SvgLookup(format!(
                "failed to read SVG for U+{:04X} at {}: {e}",
                ch as u32,
                path.display()
            ))
        })?;
        parse_svg(&text, Some(ch))
    }
}

fn parse_hex_char(s: &str) -> CoreResult<char> {
    let trimmed = s.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .or_else(|| trimmed.strip_prefix("U+"))
        .or_else(|| trimmed.strip_prefix("u+"))
        .unwrap_or(trimmed);
    let cp = u32::from_str_radix(hex, 16)
        .map_err(|e| CoreError::SvgLookup(format!("invalid alias hex '{s}': {e}")))?;
    char::from_u32(cp)
        .ok_or_else(|| CoreError::SvgLookup(format!("alias codepoint out of range: '{s}'")))
}

/// Strictly parse a closed-path filled SVG subset into a `1000 UPM` Y-up `RawOutline`
/// using the pinned mapping `x_upm = (x - min_x) * 1000 / width`,
/// `y_upm = 880 - (y - min_y) * 1000 / height`.
pub fn parse_svg(svg: &str, codepoint: Option<char>) -> CoreResult<RawOutline> {
    parse_svg_with_mode(svg, codepoint, SvgParseMode::StrictAsset)
}

/// Parse a generative-model SVG (such as StarVector-8B output) into a `1000 UPM` Y-up `RawOutline`,
/// retaining all XML/URI security checks while supporting `width`/`height` viewBox inference,
/// overlapping independent `<path>` elements, common attributes, and basic shape primitives.
pub fn parse_generative_svg(svg: &str, codepoint: Option<char>) -> CoreResult<RawOutline> {
    parse_svg_with_mode(svg, codepoint, SvgParseMode::Generative)
}

/// Parse an SVG document into a `1000 UPM` Y-up `RawOutline` under the requested [`SvgParseMode`].
pub fn parse_svg_with_mode(
    svg: &str,
    codepoint: Option<char>,
    mode: SvgParseMode,
) -> CoreResult<RawOutline> {
    let mut parser = XmlSubsetParser::new(svg);
    parser.skip_ws();
    while parser.starts_with("<?") || parser.starts_with("<!--") {
        if parser.starts_with("<?") {
            let content = parser.consume_until("<?", "?>")?;
            let target = content.split_whitespace().next().unwrap_or("");
            if target != "xml" {
                return Err(CoreError::SvgParse(format!(
                    "unsupported processing instruction: <?{target}>"
                )));
            }
        } else {
            parser.consume_until("<!--", "-->")?;
        }
        parser.skip_ws();
    }
    if parser.starts_with("<!") {
        return Err(CoreError::SvgParse(
            "DOCTYPE, ENTITY, and CDATA declarations are forbidden".into(),
        ));
    }

    let (tag, attrs, self_closing) = parser.parse_open_tag()?;
    if tag != "svg" {
        return Err(CoreError::SvgParse(format!(
            "expected root <svg> element, got <{tag}>"
        )));
    }
    validate_attrs(&tag, &attrs, mode)?;
    let view_box = resolve_view_box(&attrs, mode)?;
    let style_props = if mode == SvgParseMode::Generative {
        attrs.get("style").map(|s| parse_style_props(s)).unwrap_or_default()
    } else {
        StyleProps::default()
    };
    let root_fill_rule = match style_props.fill_rule.as_deref().or_else(|| attrs.get("fill-rule").map(String::as_str)) {
        Some(v) => Some(parse_fill_rule(v)?),
        None => None,
    };
    let root_fill = style_props.fill.or_else(|| attrs.get("fill").cloned());
    if mode == SvgParseMode::StrictAsset {
        if let Some(f) = root_fill.as_deref() {
            validate_fill_value(f)?;
        }
    }
    let root_stroke = style_props.stroke.or_else(|| attrs.get("stroke").cloned());
    let root_transform = match attrs.get("transform") {
        Some(v) => parse_transform(v)?,
        None => Affine::IDENTITY,
    };

    let mut state = CollectState {
        mode,
        view_box,
        contours: Vec::new(),
        path_bboxes: Vec::new(),
        fill_rule: None,
    };

    let root_inherited = InheritedSvgState {
        transform: root_transform,
        fill_rule: root_fill_rule,
        fill: root_fill.as_deref(),
        stroke: root_stroke.as_deref(),
    };

    if !self_closing {
        parser.parse_children("svg", root_inherited, &mut state, 1)?;
    }

    parser.skip_ws();
    while parser.starts_with("<!--") {
        parser.consume_until("<!--", "-->")?;
        parser.skip_ws();
    }
    if !parser.is_eof() {
        return Err(CoreError::SvgParse(
            "unexpected trailing content after </svg>".into(),
        ));
    }

    let fill_rule = match mode {
        SvgParseMode::Generative => FillRule::NonZero,
        SvgParseMode::StrictAsset => state.fill_rule.or(root_fill_rule).unwrap_or(FillRule::NonZero),
    };
    Ok(RawOutline::new(codepoint, state.contours, fill_rule, None))
}

#[derive(Clone, Copy)]
struct InheritedSvgState<'a> {
    transform: Affine,
    fill_rule: Option<FillRule>,
    fill: Option<&'a str>,
    stroke: Option<&'a str>,
}

struct CollectState {
    mode: SvgParseMode,
    view_box: ViewBox,
    contours: Vec<CubicContour>,
    path_bboxes: Vec<BBox>,
    fill_rule: Option<FillRule>,
}

#[derive(Default)]
struct StyleProps {
    fill: Option<String>,
    fill_rule: Option<String>,
    stroke: Option<String>,
}

fn bboxes_overlap(a: BBox, b: BBox) -> bool {
    a.min_x < b.max_x && b.min_x < a.max_x && a.min_y < b.max_y && b.min_y < a.max_y
}

fn normalize_path_winding_for_nonzero(
    contours: Vec<CubicContour>,
    fill_rule: FillRule,
) -> Vec<CubicContour> {
    struct ContourInfo {
        contour: CubicContour,
        area: f64,
        bez: kurbo::BezPath,
        bbox: BBox,
        bbox_area: f64,
        sample_pt: KPoint,
    }

    let infos: Vec<ContourInfo> = contours
        .into_iter()
        .filter_map(|contour| {
            let area = contour.signed_area();
            if !area.is_finite() || area.abs() <= MIN_CONTOUR_AREA {
                return None;
            }
            let bbox = contour.bbox()?;
            let seg = contour
                .segments
                .iter()
                .find(|s| s.p0.distance(s.p3) > 1e-6)
                .or_else(|| contour.segments.first())?;
            let sample_pt = seg.eval(0.5).to_kurbo();
            let bez = contour.to_bez_path();
            Some(ContourInfo {
                contour,
                area,
                bez,
                bbox,
                bbox_area: bbox.width().max(0.0) * bbox.height().max(0.0),
                sample_pt,
            })
        })
        .collect();

    let mut out = Vec::with_capacity(infos.len());
    for (i, info) in infos.iter().enumerate() {
        let mut even_odd_depth = 0usize;
        let mut other_winding = 0i32;
        for (j, other) in infos.iter().enumerate() {
            if i == j || other.bbox_area <= info.bbox_area {
                continue;
            }
            let p = info.sample_pt;
            if p.x < other.bbox.min_x - 1e-9
                || p.x > other.bbox.max_x + 1e-9
                || p.y < other.bbox.min_y - 1e-9
                || p.y > other.bbox.max_y + 1e-9
            {
                continue;
            }
            let w = other.bez.winding(p);
            match fill_rule {
                FillRule::EvenOdd => {
                    if (w & 1) != 0 {
                        even_odd_depth += 1;
                    }
                }
                FillRule::NonZero => {
                    other_winding += w;
                }
            }
        }
        let is_hole = match fill_rule {
            FillRule::EvenOdd => (even_odd_depth % 2) == 1,
            FillRule::NonZero => {
                other_winding != 0
                    && ((info.area > 0.0 && other_winding < 0)
                        || (info.area < 0.0 && other_winding > 0))
            }
        };
        let mut c = info.contour.clone();
        if (is_hole && info.area < 0.0) || (!is_hole && info.area > 0.0) {
            c.reverse();
        }
        out.push(c);
    }
    out
}

struct XmlSubsetParser<'a> {
    src: &'a str,
    pos: usize,
}

impl<'a> XmlSubsetParser<'a> {
    fn new(src: &'a str) -> Self {
        Self { src, pos: 0 }
    }

    fn rest(&self) -> &'a str {
        &self.src[self.pos..]
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.src.len()
    }

    fn starts_with(&self, pat: &str) -> bool {
        self.rest().starts_with(pat)
    }

    fn skip_ws(&mut self) {
        while let Some(ch) = self.rest().chars().next() {
            if ch.is_ascii_whitespace() {
                self.pos += ch.len_utf8();
            } else {
                break;
            }
        }
    }

    fn consume_until(&mut self, open: &str, close: &str) -> CoreResult<&'a str> {
        if !self.starts_with(open) {
            return Err(CoreError::SvgParse(format!("expected {open}")));
        }
        let start = self.pos + open.len();
        let rel = self.src[start..]
            .find(close)
            .ok_or_else(|| CoreError::SvgParse(format!("truncated document: missing {close}")))?;
        let content = &self.src[start..start + rel];
        self.pos = start + rel + close.len();
        Ok(content)
    }

    fn parse_name(&mut self) -> CoreResult<String> {
        let start = self.pos;
        for (idx, ch) in self.rest().char_indices() {
            if idx == 0 {
                if !(ch.is_ascii_alphabetic() || ch == '_') {
                    break;
                }
            } else if !(ch.is_ascii_alphanumeric() || matches!(ch, '_' | '-' | ':' | '.')) {
                break;
            }
            self.pos = start + idx + ch.len_utf8();
        }
        if self.pos == start {
            return Err(CoreError::SvgParse(format!(
                "expected XML name at byte {}",
                self.pos
            )));
        }
        Ok(self.src[start..self.pos].to_string())
    }

    fn parse_quoted_value(&mut self) -> CoreResult<String> {
        let quote = self
            .rest()
            .chars()
            .next()
            .filter(|c| *c == '"' || *c == '\'')
            .ok_or_else(|| CoreError::SvgParse("expected quoted attribute value".into()))?;
        self.pos += 1;
        let start = self.pos;
        let rel = self.src[start..]
            .find(quote)
            .ok_or_else(|| CoreError::SvgParse("truncated attribute value".into()))?;
        let raw = &self.src[start..start + rel];
        self.pos = start + rel + 1;
        unescape_basic_xml(raw)
    }

    fn parse_open_tag(&mut self) -> CoreResult<(String, HashMap<String, String>, bool)> {
        if !self.starts_with("<") || self.starts_with("</") || self.starts_with("<!") || self.starts_with("<?") {
            return Err(CoreError::SvgParse(format!(
                "expected element open tag at byte {}",
                self.pos
            )));
        }
        self.pos += 1;
        let tag = self.parse_name()?;
        let mut attrs = HashMap::new();
        loop {
            self.skip_ws();
            if self.is_eof() {
                return Err(CoreError::SvgParse(format!(
                    "truncated document inside <{tag}>"
                )));
            }
            if self.starts_with("/>") {
                self.pos += 2;
                return Ok((tag, attrs, true));
            }
            if self.starts_with(">") {
                self.pos += 1;
                return Ok((tag, attrs, false));
            }
            let key = self.parse_name()?;
            self.skip_ws();
            if !self.starts_with("=") {
                return Err(CoreError::SvgParse(format!(
                    "expected '=' after attribute '{key}' in <{tag}>"
                )));
            }
            self.pos += 1;
            self.skip_ws();
            let val = self.parse_quoted_value()?;
            if attrs.insert(key.clone(), val).is_some() {
                return Err(CoreError::SvgParse(format!(
                    "duplicate attribute '{key}' in <{tag}>"
                )));
            }
        }
    }

    fn parse_close_tag(&mut self, expected: &str) -> CoreResult<()> {
        if !self.starts_with("</") {
            return Err(CoreError::SvgParse(format!(
                "expected closing tag </{expected}>"
            )));
        }
        self.pos += 2;
        let name = self.parse_name()?;
        self.skip_ws();
        if !self.starts_with(">") {
            return Err(CoreError::SvgParse(format!(
                "truncated closing tag </{name}>"
            )));
        }
        self.pos += 1;
        if name != expected {
            return Err(CoreError::SvgParse(format!(
                "mismatched closing tag: expected </{expected}>, got </{name}>"
            )));
        }
        Ok(())
    }

    fn parse_children(
        &mut self,
        parent_tag: &str,
        parent: InheritedSvgState<'_>,
        state: &mut CollectState,
        depth: usize,
    ) -> CoreResult<()> {
        if depth > SVG_MAX_DEPTH {
            return Err(CoreError::SvgParse("SVG nesting depth exceeded".into()));
        }
        loop {
            self.skip_ws();
            if self.is_eof() {
                return Err(CoreError::SvgParse(format!(
                    "truncated document: missing </{parent_tag}>"
                )));
            }
            if self.starts_with("</") {
                return self.parse_close_tag(parent_tag);
            }
            if self.starts_with("<!--") {
                self.consume_until("<!--", "-->")?;
                continue;
            }
            if self.starts_with("<!") || self.starts_with("<?") {
                return Err(CoreError::SvgParse(
                    "unsupported XML declaration or construct inside SVG".into(),
                ));
            }
            if !self.starts_with("<") {
                return Err(CoreError::SvgParse(
                    "unexpected character data inside SVG element".into(),
                ));
            }

            let (tag, attrs, self_closing) = self.parse_open_tag()?;
            validate_attrs(&tag, &attrs, state.mode)?;
            let local_tf = match attrs.get("transform") {
                Some(v) => parse_transform(v)?,
                None => Affine::IDENTITY,
            };
            let combined_tf = parent.transform * local_tf;
            let style_props = if state.mode == SvgParseMode::Generative {
                attrs.get("style").map(|s| parse_style_props(s)).unwrap_or_default()
            } else {
                StyleProps::default()
            };
            let local_rule = match style_props
                .fill_rule
                .as_deref()
                .or_else(|| attrs.get("fill-rule").map(String::as_str))
            {
                Some(v) => Some(parse_fill_rule(v)?),
                None => parent.fill_rule,
            };
            let local_fill_owned = style_props.fill.or_else(|| attrs.get("fill").cloned());
            let local_fill = match local_fill_owned.as_deref() {
                Some(v) => {
                    if state.mode == SvgParseMode::StrictAsset {
                        validate_fill_value(v)?;
                    }
                    Some(v)
                }
                None => parent.fill,
            };
            let local_stroke_owned = style_props.stroke.or_else(|| attrs.get("stroke").cloned());
            let local_stroke = local_stroke_owned.as_deref().or(parent.stroke);

            match tag.as_str() {
                "g" => {
                    if !self_closing {
                        let child_inherited = InheritedSvgState {
                            transform: combined_tf,
                            fill_rule: local_rule,
                            fill: local_fill,
                            stroke: local_stroke,
                        };
                        self.parse_children("g", child_inherited, state, depth + 1)?;
                    }
                }
                "path" | "rect" | "circle" | "ellipse" | "polygon" | "polyline" => {
                    if tag != "path" && state.mode == SvgParseMode::StrictAsset {
                        return Err(CoreError::SvgParse(format!(
                            "unsupported SVG element <{tag}>"
                        )));
                    }
                    let rule = local_rule.unwrap_or(FillRule::NonZero);
                    let fill_is_none = local_fill
                        .is_some_and(|f| f.trim().eq_ignore_ascii_case("none"));
                    let stroke_is_visible = local_stroke
                        .is_some_and(|s| !s.trim().is_empty() && !s.trim().eq_ignore_ascii_case("none"));
                    if fill_is_none {
                        if stroke_is_visible {
                            return Err(CoreError::SvgParse(
                                "stroked-only SVG element without fill is unsupported".into(),
                            ));
                        }
                        if !self_closing {
                            self.skip_ws();
                            self.parse_close_tag(&tag)?;
                        }
                        continue;
                    }

                    let mut parsed = match tag.as_str() {
                        "path" => {
                            let d = attrs.get("d").ok_or_else(|| {
                                CoreError::SvgParse("<path> is missing required 'd' attribute".into())
                            })?;
                            parse_path_data(d, combined_tf, state.view_box)?
                        }
                        "rect" => parse_rect(&attrs, combined_tf, state.view_box)?,
                        "circle" => parse_circle(&attrs, combined_tf, state.view_box)?,
                        "ellipse" => parse_ellipse(&attrs, combined_tf, state.view_box)?,
                        "polygon" | "polyline" => {
                            parse_poly_element(&tag, &attrs, combined_tf, state.view_box)?
                        }
                        _ => unreachable!(),
                    };

                    if !parsed.is_empty() {
                        match state.mode {
                            SvgParseMode::StrictAsset => {
                                match state.fill_rule {
                                    Some(existing) if existing != rule => {
                                        return Err(CoreError::SvgParse(
                                            "mixed fill-rule values across paths in one SVG are unsupported"
                                                .into(),
                                        ));
                                    }
                                    None => state.fill_rule = Some(rule),
                                    _ => {}
                                }
                                if let Some(bb) =
                                    parsed.iter().filter_map(CubicContour::bbox).reduce(BBox::union)
                                {
                                    if state.path_bboxes.iter().any(|&prev| bboxes_overlap(prev, bb))
                                    {
                                        return Err(CoreError::SvgParse(
                                            "overlapping independent <path> elements cannot be merged into a single RawOutline without losing per-path fill semantics"
                                                .into(),
                                        ));
                                    }
                                    state.path_bboxes.push(bb);
                                }
                            }
                            SvgParseMode::Generative => {
                                parsed = normalize_path_winding_for_nonzero(parsed, rule);
                                state.fill_rule = Some(FillRule::NonZero);
                            }
                        }
                        state.contours.append(&mut parsed);
                    }
                    if !self_closing {
                        self.skip_ws();
                        self.parse_close_tag(&tag)?;
                    }
                }
                other => {
                    return Err(CoreError::SvgParse(format!(
                        "unsupported SVG element <{other}>"
                    )));
                }
            }
        }
    }
}

fn unescape_basic_xml(s: &str) -> CoreResult<String> {
    if !s.contains('&') {
        return Ok(s.to_string());
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(idx) = rest.find('&') {
        out.push_str(&rest[..idx]);
        let after = &rest[idx + 1..];
        let semi = after
            .find(';')
            .ok_or_else(|| CoreError::SvgParse("unterminated XML entity".into()))?;
        let ent = &after[..semi];
        match ent {
            "amp" => out.push('&'),
            "lt" => out.push('<'),
            "gt" => out.push('>'),
            "quot" => out.push('"'),
            "apos" => out.push('\''),
            _ => {
                return Err(CoreError::SvgParse(format!(
                    "unsupported XML entity &{ent};"
                )));
            }
        }
        rest = &after[semi + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

fn validate_attrs(
    tag: &str,
    attrs: &HashMap<String, String>,
    mode: SvgParseMode,
) -> CoreResult<()> {
    for (key, val) in attrs {
        if tag == "svg" && key == "xmlns" {
            if val.trim() != "http://www.w3.org/2000/svg" {
                return Err(CoreError::SvgParse(format!(
                    "unsupported SVG xmlns '{val}'"
                )));
            }
            continue;
        }
        if mode == SvgParseMode::Generative && tag == "svg" {
            if key == "xmlns:xlink" {
                if val.trim() != "http://www.w3.org/1999/xlink" {
                    return Err(CoreError::SvgParse(format!(
                        "unsupported SVG xmlns:xlink '{val}'"
                    )));
                }
                continue;
            }
            if key == "xmlns:svg" {
                if val.trim() != "http://www.w3.org/2000/svg" {
                    return Err(CoreError::SvgParse(format!(
                        "unsupported SVG xmlns:svg '{val}'"
                    )));
                }
                continue;
            }
        }
        let lower = val.to_ascii_lowercase();
        if lower.contains("url(")
            || lower.contains("http://")
            || lower.contains("https://")
            || lower.contains("file://")
            || lower.contains("data:")
        {
            return Err(CoreError::SvgParse(format!(
                "external resource or URI reference forbidden in {tag}@{key}"
            )));
        }
        if key == "href" || key == "xlink:href" {
            return Err(CoreError::SvgParse(format!(
                "reference attribute '{key}' is forbidden"
            )));
        }
        let allowed = match mode {
            SvgParseMode::StrictAsset => match tag {
                "svg" => matches!(
                    key.as_str(),
                    "xmlns" | "viewBox" | "width" | "height" | "fill" | "fill-rule" | "transform" | "id" | "version" | "stroke"
                ),
                "g" => matches!(key.as_str(), "fill" | "fill-rule" | "transform" | "id" | "stroke"),
                "path" => matches!(
                    key.as_str(),
                    "d" | "fill" | "fill-rule" | "transform" | "id" | "stroke"
                ),
                _ => false,
            },
            SvgParseMode::Generative => {
                let is_common = matches!(
                    key.as_str(),
                    "fill"
                        | "fill-rule"
                        | "fill-opacity"
                        | "opacity"
                        | "stroke"
                        | "stroke-width"
                        | "stroke-linecap"
                        | "stroke-linejoin"
                        | "stroke-miterlimit"
                        | "stroke-opacity"
                        | "transform"
                        | "style"
                        | "class"
                        | "id"
                ) || key.starts_with("data-");
                let is_tag_specific = match tag {
                    "svg" => matches!(
                        key.as_str(),
                        "xmlns"
                            | "xmlns:xlink"
                            | "xmlns:svg"
                            | "viewBox"
                            | "width"
                            | "height"
                            | "x"
                            | "y"
                            | "version"
                            | "preserveAspectRatio"
                            | "xml:space"
                            | "enable-background"
                            | "overflow"
                    ),
                    "g" => true,
                    "path" => key == "d",
                    "rect" => matches!(key.as_str(), "x" | "y" | "width" | "height" | "rx" | "ry"),
                    "circle" => matches!(key.as_str(), "cx" | "cy" | "r"),
                    "ellipse" => matches!(key.as_str(), "cx" | "cy" | "rx" | "ry"),
                    "polygon" | "polyline" => key == "points",
                    _ => false,
                };
                is_common || is_tag_specific
            }
        };
        if !allowed {
            return Err(CoreError::SvgParse(format!(
                "unsupported attribute '{key}' on <{tag}>"
            )));
        }
        if mode == SvgParseMode::StrictAsset
            && key == "stroke"
            && !val.trim().eq_ignore_ascii_case("none")
        {
            return Err(CoreError::SvgParse(format!(
                "stroked SVG paths are unsupported (stroke='{val}')"
            )));
        }
    }
    Ok(())
}

fn parse_style_props(style: &str) -> StyleProps {
    let mut props = StyleProps::default();
    for decl in style.split(';') {
        let Some((k, v)) = decl.split_once(':') else {
            continue;
        };
        let key = k.trim();
        let val = v.trim();
        if val.is_empty() {
            continue;
        }
        match key {
            "fill" => props.fill = Some(val.to_string()),
            "fill-rule" => props.fill_rule = Some(val.to_string()),
            "stroke" => props.stroke = Some(val.to_string()),
            _ => {}
        }
    }
    props
}

fn resolve_view_box(attrs: &HashMap<String, String>, mode: SvgParseMode) -> CoreResult<ViewBox> {
    if let Some(vb_str) = attrs.get("viewBox") {
        return parse_view_box(vb_str);
    }
    if mode == SvgParseMode::Generative {
        if let (Some(w_str), Some(h_str)) = (attrs.get("width"), attrs.get("height")) {
            let width = parse_positive_length(w_str, "width")?;
            let height = parse_positive_length(h_str, "height")?;
            return Ok(ViewBox {
                min_x: 0.0,
                min_y: 0.0,
                width,
                height,
            });
        }
    }
    Err(CoreError::SvgParse("missing required viewBox attribute".into()))
}

fn parse_positive_length(s: &str, name: &str) -> CoreResult<f64> {
    let trimmed = s.trim();
    let numeric = trimmed.strip_suffix("px").unwrap_or(trimmed).trim();
    let val: f64 = numeric
        .parse()
        .map_err(|e| CoreError::SvgParse(format!("invalid SVG {name} '{s}': {e}")))?;
    if !val.is_finite() || val <= 0.0 {
        return Err(CoreError::SvgParse(format!(
            "SVG {name} must be finite and positive, got '{s}'"
        )));
    }
    Ok(val)
}

fn map_seg(
    vb: ViewBox,
    affine: Affine,
    p0: KPoint,
    p1: KPoint,
    p2: KPoint,
    p3: KPoint,
) -> CoreResult<CubicSegment> {
    Ok(CubicSegment::new(
        vb.map_point(affine * p0)?,
        vb.map_point(affine * p1)?,
        vb.map_point(affine * p2)?,
        vb.map_point(affine * p3)?,
    ))
}

fn parse_attr_f64_opt(
    attrs: &HashMap<String, String>,
    name: &str,
    default: f64,
) -> CoreResult<f64> {
    match attrs.get(name) {
        Some(v) => {
            let trimmed = v.trim();
            let numeric = trimmed.strip_suffix("px").unwrap_or(trimmed).trim();
            let val: f64 = numeric.parse().map_err(|e| {
                CoreError::SvgParse(format!("invalid numeric attribute {name}='{v}': {e}"))
            })?;
            if !val.is_finite() {
                return Err(CoreError::SvgParse(format!(
                    "non-finite numeric attribute {name}='{v}'"
                )));
            }
            Ok(val)
        }
        None => Ok(default),
    }
}

fn parse_attr_f64_req(attrs: &HashMap<String, String>, name: &str) -> CoreResult<f64> {
    if !attrs.contains_key(name) {
        return Err(CoreError::SvgParse(format!(
            "missing required attribute '{name}'"
        )));
    }
    parse_attr_f64_opt(attrs, name, 0.0)
}

fn parse_rect(
    attrs: &HashMap<String, String>,
    affine: Affine,
    vb: ViewBox,
) -> CoreResult<Vec<CubicContour>> {
    let x = parse_attr_f64_opt(attrs, "x", 0.0)?;
    let y = parse_attr_f64_opt(attrs, "y", 0.0)?;
    let w = parse_attr_f64_req(attrs, "width")?;
    let h = parse_attr_f64_req(attrs, "height")?;
    if w < 0.0 || h < 0.0 {
        return Err(CoreError::SvgParse(
            "<rect> width and height must be non-negative".into(),
        ));
    }
    if w == 0.0 || h == 0.0 {
        return Ok(Vec::new());
    }
    let rx_opt = attrs.get("rx").map(|_| parse_attr_f64_req(attrs, "rx")).transpose()?;
    let ry_opt = attrs.get("ry").map(|_| parse_attr_f64_req(attrs, "ry")).transpose()?;
    let (mut rx, mut ry) = match (rx_opt, ry_opt) {
        (Some(rx), Some(ry)) => (rx, ry),
        (Some(rx), None) => (rx, rx),
        (None, Some(ry)) => (ry, ry),
        (None, None) => (0.0, 0.0),
    };
    if rx < 0.0 || ry < 0.0 {
        return Err(CoreError::SvgParse(
            "<rect> rx and ry must be non-negative".into(),
        ));
    }
    rx = rx.min(w * 0.5);
    ry = ry.min(h * 0.5);

    let line = |a: KPoint, b: KPoint| -> CoreResult<CubicSegment> {
        let seg = CubicSegment::from_line(Point::from(a), Point::from(b));
        map_seg(vb, affine, seg.p0.to_kurbo(), seg.p1.to_kurbo(), seg.p2.to_kurbo(), seg.p3.to_kurbo())
    };

    let segs = if rx == 0.0 || ry == 0.0 {
        let p0 = KPoint::new(x, y);
        let p1 = KPoint::new(x + w, y);
        let p2 = KPoint::new(x + w, y + h);
        let p3 = KPoint::new(x, y + h);
        vec![line(p0, p1)?, line(p1, p2)?, line(p2, p3)?, line(p3, p0)?]
    } else {
        let kx = rx * BEZIER_KAPPA;
        let ky = ry * BEZIER_KAPPA;
        vec![
            line(KPoint::new(x + rx, y), KPoint::new(x + w - rx, y))?,
            map_seg(
                vb,
                affine,
                KPoint::new(x + w - rx, y),
                KPoint::new(x + w - rx + kx, y),
                KPoint::new(x + w, y + ry - ky),
                KPoint::new(x + w, y + ry),
            )?,
            line(KPoint::new(x + w, y + ry), KPoint::new(x + w, y + h - ry))?,
            map_seg(
                vb,
                affine,
                KPoint::new(x + w, y + h - ry),
                KPoint::new(x + w, y + h - ry + ky),
                KPoint::new(x + w - rx + kx, y + h),
                KPoint::new(x + w - rx, y + h),
            )?,
            line(KPoint::new(x + w - rx, y + h), KPoint::new(x + rx, y + h))?,
            map_seg(
                vb,
                affine,
                KPoint::new(x + rx, y + h),
                KPoint::new(x + rx - kx, y + h),
                KPoint::new(x, y + h - ry + ky),
                KPoint::new(x, y + h - ry),
            )?,
            line(KPoint::new(x, y + h - ry), KPoint::new(x, y + ry))?,
            map_seg(
                vb,
                affine,
                KPoint::new(x, y + ry),
                KPoint::new(x, y + ry - ky),
                KPoint::new(x + rx - kx, y),
                KPoint::new(x + rx, y),
            )?,
        ]
    };
    Ok(vec![CubicContour::new(segs)])
}

fn ellipse_contour(
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    affine: Affine,
    vb: ViewBox,
) -> CoreResult<Vec<CubicContour>> {
    if rx == 0.0 || ry == 0.0 {
        return Ok(Vec::new());
    }
    let kx = rx * BEZIER_KAPPA;
    let ky = ry * BEZIER_KAPPA;
    let top = KPoint::new(cx, cy - ry);
    let right = KPoint::new(cx + rx, cy);
    let bottom = KPoint::new(cx, cy + ry);
    let left = KPoint::new(cx - rx, cy);
    let segs = vec![
        map_seg(vb, affine, top, KPoint::new(cx + kx, cy - ry), KPoint::new(cx + rx, cy - ky), right)?,
        map_seg(vb, affine, right, KPoint::new(cx + rx, cy + ky), KPoint::new(cx + kx, cy + ry), bottom)?,
        map_seg(vb, affine, bottom, KPoint::new(cx - kx, cy + ry), KPoint::new(cx - rx, cy + ky), left)?,
        map_seg(vb, affine, left, KPoint::new(cx - rx, cy - ky), KPoint::new(cx - kx, cy - ry), top)?,
    ];
    Ok(vec![CubicContour::new(segs)])
}

fn parse_circle(
    attrs: &HashMap<String, String>,
    affine: Affine,
    vb: ViewBox,
) -> CoreResult<Vec<CubicContour>> {
    let cx = parse_attr_f64_opt(attrs, "cx", 0.0)?;
    let cy = parse_attr_f64_opt(attrs, "cy", 0.0)?;
    let r = parse_attr_f64_req(attrs, "r")?;
    if r < 0.0 {
        return Err(CoreError::SvgParse("<circle> radius must be non-negative".into()));
    }
    ellipse_contour(cx, cy, r, r, affine, vb)
}

fn parse_ellipse(
    attrs: &HashMap<String, String>,
    affine: Affine,
    vb: ViewBox,
) -> CoreResult<Vec<CubicContour>> {
    let cx = parse_attr_f64_opt(attrs, "cx", 0.0)?;
    let cy = parse_attr_f64_opt(attrs, "cy", 0.0)?;
    let rx = parse_attr_f64_req(attrs, "rx")?;
    let ry = parse_attr_f64_req(attrs, "ry")?;
    if rx < 0.0 || ry < 0.0 {
        return Err(CoreError::SvgParse(
            "<ellipse> rx and ry must be non-negative".into(),
        ));
    }
    ellipse_contour(cx, cy, rx, ry, affine, vb)
}

fn parse_poly_element(
    tag: &str,
    attrs: &HashMap<String, String>,
    affine: Affine,
    vb: ViewBox,
) -> CoreResult<Vec<CubicContour>> {
    let pts_str = attrs.get("points").ok_or_else(|| {
        CoreError::SvgParse(format!("<{tag}> is missing required 'points' attribute"))
    })?;
    let mut sc = NumScanner::new(pts_str);
    let mut pts = Vec::new();
    while let Some(x) = sc.next_number()? {
        let y = sc.next_number()?.ok_or_else(|| {
            CoreError::SvgParse(format!("<{tag}> has odd number of coordinates in 'points'"))
        })?;
        pts.push(KPoint::new(x, y));
    }
    if pts.len() < 3 {
        return Ok(Vec::new());
    }
    let mut segs = Vec::with_capacity(pts.len());
    for win in pts.windows(2) {
        if win[0].distance(win[1]) > 1e-6 {
            let line = CubicSegment::from_line(Point::from(win[0]), Point::from(win[1]));
            segs.push(map_seg(
                vb,
                affine,
                line.p0.to_kurbo(),
                line.p1.to_kurbo(),
                line.p2.to_kurbo(),
                line.p3.to_kurbo(),
            )?);
        }
    }
    let last = pts[pts.len() - 1];
    let first = pts[0];
    if last.distance(first) > 1e-6 {
        let line = CubicSegment::from_line(Point::from(last), Point::from(first));
        segs.push(map_seg(
            vb,
            affine,
            line.p0.to_kurbo(),
            line.p1.to_kurbo(),
            line.p2.to_kurbo(),
            line.p3.to_kurbo(),
        )?);
    }
    if segs.is_empty() {
        return Ok(Vec::new());
    }
    Ok(vec![CubicContour::new(segs)])
}

fn validate_fill_value(val: &str) -> CoreResult<()> {
    let trimmed = val.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
        return Err(CoreError::SvgParse(format!(
            "unsupported fill value '{val}' (expected solid filled path)"
        )));
    }
    Ok(())
}

fn parse_fill_rule(val: &str) -> CoreResult<FillRule> {
    match val.trim() {
        "nonzero" => Ok(FillRule::NonZero),
        "evenodd" => Ok(FillRule::EvenOdd),
        other => Err(CoreError::SvgParse(format!(
            "unsupported fill-rule '{other}'"
        ))),
    }
}

fn parse_view_box(s: &str) -> CoreResult<ViewBox> {
    let mut cur = NumScanner::new(s);
    let mut vals = Vec::with_capacity(4);
    while let Some(v) = cur.next_number()? {
        vals.push(v);
    }
    if vals.len() != 4 {
        return Err(CoreError::SvgParse(format!(
            "viewBox must have exactly 4 numbers, got {}",
            vals.len()
        )));
    }
    if vals[2] <= 0.0 || vals[3] <= 0.0 {
        return Err(CoreError::SvgParse(
            "viewBox width and height must be positive".into(),
        ));
    }
    Ok(ViewBox {
        min_x: vals[0],
        min_y: vals[1],
        width: vals[2],
        height: vals[3],
    })
}

fn parse_transform(s: &str) -> CoreResult<Affine> {
    let mut rest = s.trim();
    let mut acc = Affine::IDENTITY;
    while !rest.is_empty() {
        let paren = rest
            .find('(')
            .ok_or_else(|| CoreError::SvgParse(format!("invalid transform '{s}'")))?;
        let func = rest[..paren].trim();
        let after_open = &rest[paren + 1..];
        let close = after_open
            .find(')')
            .ok_or_else(|| CoreError::SvgParse(format!("unclosed transform '{func}'")))?;
        let args_str = &after_open[..close];
        let mut sc = NumScanner::new(args_str);
        let mut args = Vec::new();
        while let Some(n) = sc.next_number()? {
            args.push(n);
        }

        let op = match func {
            "matrix" if args.len() == 6 => {
                Affine::new([args[0], args[1], args[2], args[3], args[4], args[5]])
            }
            "translate" if args.len() == 1 => Affine::translate((args[0], 0.0)),
            "translate" if args.len() == 2 => Affine::translate((args[0], args[1])),
            "scale" if args.len() == 1 => Affine::scale(args[0]),
            "scale" if args.len() == 2 => Affine::scale_non_uniform(args[0], args[1]),
            "rotate" if args.len() == 1 => Affine::rotate(args[0].to_radians()),
            "rotate" if args.len() == 3 => {
                let c = (args[1], args[2]);
                Affine::translate(c)
                    * Affine::rotate(args[0].to_radians())
                    * Affine::translate((-c.0, -c.1))
            }
            "skewX" if args.len() == 1 => Affine::skew(args[0].to_radians().tan(), 0.0),
            "skewY" if args.len() == 1 => Affine::skew(0.0, args[0].to_radians().tan()),
            _ => {
                return Err(CoreError::SvgParse(format!(
                    "unsupported transform '{func}' with {} arguments",
                    args.len()
                )));
            }
        };
        acc *= op;
        rest = after_open[close + 1..].trim_start_matches(|c: char| c.is_ascii_whitespace() || c == ',');
    }
    Ok(acc)
}

struct NumScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> NumScanner<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_sep(&mut self) {
        while self.pos < self.bytes.len()
            && matches!(self.bytes[self.pos], b' ' | b'\t' | b'\r' | b'\n' | b',')
        {
            self.pos += 1;
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn is_number_start(&mut self) -> bool {
        self.skip_sep();
        matches!(self.peek(), Some(b'0'..=b'9' | b'+' | b'-' | b'.'))
    }

    fn next_number(&mut self) -> CoreResult<Option<f64>> {
        self.skip_sep();
        let start = self.pos;
        if self.pos >= self.bytes.len() {
            return Ok(None);
        }
        if matches!(self.peek(), Some(b'+' | b'-')) {
            self.pos += 1;
        }
        let mut saw_digit = false;
        while matches!(self.peek(), Some(b'0'..=b'9')) {
            saw_digit = true;
            self.pos += 1;
        }
        if matches!(self.peek(), Some(b'.')) {
            self.pos += 1;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                saw_digit = true;
                self.pos += 1;
            }
        }
        if !saw_digit {
            return Err(CoreError::SvgParse(format!(
                "invalid number token at byte {start}"
            )));
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(CoreError::SvgParse(format!(
                    "invalid exponent in number at byte {start}"
                )));
            }
        }
        let slice = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| CoreError::SvgParse("non-UTF8 number token".into()))?;
        let val: f64 = slice
            .parse()
            .map_err(|e| CoreError::SvgParse(format!("failed to parse number '{slice}': {e}")))?;
        if !val.is_finite() {
            return Err(CoreError::SvgParse(format!(
                "non-finite number '{slice}' in SVG"
            )));
        }
        Ok(Some(val))
    }

    fn require_number(&mut self) -> CoreResult<f64> {
        self.next_number()?
            .ok_or_else(|| CoreError::SvgParse("unexpected end of SVG path numbers".into()))
    }
}

fn parse_path_data(d: &str, affine: Affine, vb: ViewBox) -> CoreResult<Vec<CubicContour>> {
    let mut sc = NumScanner::new(d);
    let mut contours = Vec::new();
    let mut current: Vec<CubicSegment> = Vec::new();
    let mut start = KPoint::ZERO;
    let mut cursor = KPoint::ZERO;
    let mut in_subpath = false;
    let mut prev_cmd: Option<u8> = None;
    let mut last_cubic_ctrl: Option<KPoint> = None;
    let mut last_quad_ctrl: Option<KPoint> = None;
    let mut cmd: u8 = 0;

    let map_seg = |p0: KPoint, p1: KPoint, p2: KPoint, p3: KPoint| -> CoreResult<CubicSegment> {
        Ok(CubicSegment::new(
            vb.map_point(affine * p0)?,
            vb.map_point(affine * p1)?,
            vb.map_point(affine * p2)?,
            vb.map_point(affine * p3)?,
        ))
    };

    let finalize_subpath =
        |contours: &mut Vec<CubicContour>,
         current: &mut Vec<CubicSegment>,
         cursor: KPoint,
         start: KPoint,
         explicit_close: bool|
         -> CoreResult<()> {
            let dist = cursor.distance(start);
            if !explicit_close && dist > SVG_CLOSURE_TOL {
                return Err(CoreError::SvgParse(format!(
                    "unclosed SVG subpath (gap={dist:.4})"
                )));
            }
            if dist > 1e-6 {
                let line = CubicSegment::from_line(
                    Point::new(cursor.x, cursor.y),
                    Point::new(start.x, start.y),
                );
                current.push(map_seg(
                    line.p0.to_kurbo(),
                    line.p1.to_kurbo(),
                    line.p2.to_kurbo(),
                    line.p3.to_kurbo(),
                )?);
            }
            if current.is_empty() {
                return Err(CoreError::SvgParse("empty SVG subpath".into()));
            }
            contours.push(CubicContour::new(std::mem::take(current)));
            Ok(())
        };

    loop {
        sc.skip_sep();
        match sc.peek() {
            None => break,
            Some(b @ (b'A'..=b'Z' | b'a'..=b'z')) => {
                cmd = b;
                sc.pos += 1;
            }
            Some(_) if cmd != 0 => {
                // Implicit repeated command; after M/m implicit pairs become L/l.
                if cmd == b'M' {
                    cmd = b'L';
                } else if cmd == b'm' {
                    cmd = b'l';
                }
            }
            Some(other) => {
                return Err(CoreError::SvgParse(format!(
                    "unexpected character '{}' in SVG path data",
                    other as char
                )));
            }
        }

        match cmd {
            b'M' | b'm' => {
                if in_subpath {
                    finalize_subpath(&mut contours, &mut current, cursor, start, false)?;
                }
                let x = sc.require_number()?;
                let y = sc.require_number()?;
                let p = if cmd == b'm' && prev_cmd.is_some() {
                    KPoint::new(cursor.x + x, cursor.y + y)
                } else {
                    KPoint::new(x, y)
                };
                start = p;
                cursor = p;
                in_subpath = true;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                prev_cmd = Some(cmd);
                // Any subsequent coordinate pairs before next command are implicit lineto.
                if sc.is_number_start() {
                    cmd = if cmd == b'm' { b'l' } else { b'L' };
                }
            }
            b'L' | b'l' => {
                ensure_subpath(in_subpath)?;
                let x = sc.require_number()?;
                let y = sc.require_number()?;
                let p = if cmd == b'l' {
                    KPoint::new(cursor.x + x, cursor.y + y)
                } else {
                    KPoint::new(x, y)
                };
                let line = CubicSegment::from_line(Point::from(cursor), Point::from(p));
                current.push(map_seg(
                    line.p0.to_kurbo(),
                    line.p1.to_kurbo(),
                    line.p2.to_kurbo(),
                    line.p3.to_kurbo(),
                )?);
                cursor = p;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                prev_cmd = Some(cmd);
            }
            b'H' | b'h' => {
                ensure_subpath(in_subpath)?;
                let x = sc.require_number()?;
                let p = if cmd == b'h' {
                    KPoint::new(cursor.x + x, cursor.y)
                } else {
                    KPoint::new(x, cursor.y)
                };
                let line = CubicSegment::from_line(Point::from(cursor), Point::from(p));
                current.push(map_seg(
                    line.p0.to_kurbo(),
                    line.p1.to_kurbo(),
                    line.p2.to_kurbo(),
                    line.p3.to_kurbo(),
                )?);
                cursor = p;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                prev_cmd = Some(cmd);
            }
            b'V' | b'v' => {
                ensure_subpath(in_subpath)?;
                let y = sc.require_number()?;
                let p = if cmd == b'v' {
                    KPoint::new(cursor.x, cursor.y + y)
                } else {
                    KPoint::new(cursor.x, y)
                };
                let line = CubicSegment::from_line(Point::from(cursor), Point::from(p));
                current.push(map_seg(
                    line.p0.to_kurbo(),
                    line.p1.to_kurbo(),
                    line.p2.to_kurbo(),
                    line.p3.to_kurbo(),
                )?);
                cursor = p;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                prev_cmd = Some(cmd);
            }
            b'C' | b'c' => {
                ensure_subpath(in_subpath)?;
                let (x1, y1, x2, y2, x, y) = (
                    sc.require_number()?,
                    sc.require_number()?,
                    sc.require_number()?,
                    sc.require_number()?,
                    sc.require_number()?,
                    sc.require_number()?,
                );
                let (c1, c2, p) = if cmd == b'c' {
                    (
                        KPoint::new(cursor.x + x1, cursor.y + y1),
                        KPoint::new(cursor.x + x2, cursor.y + y2),
                        KPoint::new(cursor.x + x, cursor.y + y),
                    )
                } else {
                    (KPoint::new(x1, y1), KPoint::new(x2, y2), KPoint::new(x, y))
                };
                current.push(map_seg(cursor, c1, c2, p)?);
                last_cubic_ctrl = Some(c2);
                last_quad_ctrl = None;
                cursor = p;
                prev_cmd = Some(cmd);
            }
            b'S' | b's' => {
                ensure_subpath(in_subpath)?;
                let c1 = match (prev_cmd, last_cubic_ctrl) {
                    (Some(b'C' | b'c' | b'S' | b's'), Some(lc)) => {
                        KPoint::new(2.0 * cursor.x - lc.x, 2.0 * cursor.y - lc.y)
                    }
                    _ => cursor,
                };
                let (x2, y2, x, y) = (
                    sc.require_number()?,
                    sc.require_number()?,
                    sc.require_number()?,
                    sc.require_number()?,
                );
                let (c2, p) = if cmd == b's' {
                    (
                        KPoint::new(cursor.x + x2, cursor.y + y2),
                        KPoint::new(cursor.x + x, cursor.y + y),
                    )
                } else {
                    (KPoint::new(x2, y2), KPoint::new(x, y))
                };
                current.push(map_seg(cursor, c1, c2, p)?);
                last_cubic_ctrl = Some(c2);
                last_quad_ctrl = None;
                cursor = p;
                prev_cmd = Some(cmd);
            }
            b'Q' | b'q' => {
                ensure_subpath(in_subpath)?;
                let (x1, y1, x, y) = (
                    sc.require_number()?,
                    sc.require_number()?,
                    sc.require_number()?,
                    sc.require_number()?,
                );
                let (c, p) = if cmd == b'q' {
                    (
                        KPoint::new(cursor.x + x1, cursor.y + y1),
                        KPoint::new(cursor.x + x, cursor.y + y),
                    )
                } else {
                    (KPoint::new(x1, y1), KPoint::new(x, y))
                };
                let raised = CubicSegment::from_quad(Point::from(cursor), Point::from(c), Point::from(p));
                current.push(map_seg(
                    raised.p0.to_kurbo(),
                    raised.p1.to_kurbo(),
                    raised.p2.to_kurbo(),
                    raised.p3.to_kurbo(),
                )?);
                last_quad_ctrl = Some(c);
                last_cubic_ctrl = None;
                cursor = p;
                prev_cmd = Some(cmd);
            }
            b'T' | b't' => {
                ensure_subpath(in_subpath)?;
                let c = match (prev_cmd, last_quad_ctrl) {
                    (Some(b'Q' | b'q' | b'T' | b't'), Some(lq)) => {
                        KPoint::new(2.0 * cursor.x - lq.x, 2.0 * cursor.y - lq.y)
                    }
                    _ => cursor,
                };
                let (x, y) = (sc.require_number()?, sc.require_number()?);
                let p = if cmd == b't' {
                    KPoint::new(cursor.x + x, cursor.y + y)
                } else {
                    KPoint::new(x, y)
                };
                let raised = CubicSegment::from_quad(Point::from(cursor), Point::from(c), Point::from(p));
                current.push(map_seg(
                    raised.p0.to_kurbo(),
                    raised.p1.to_kurbo(),
                    raised.p2.to_kurbo(),
                    raised.p3.to_kurbo(),
                )?);
                last_quad_ctrl = Some(c);
                last_cubic_ctrl = None;
                cursor = p;
                prev_cmd = Some(cmd);
            }
            b'Z' | b'z' => {
                ensure_subpath(in_subpath)?;
                finalize_subpath(&mut contours, &mut current, cursor, start, true)?;
                cursor = start;
                in_subpath = false;
                last_cubic_ctrl = None;
                last_quad_ctrl = None;
                prev_cmd = Some(cmd);
                cmd = 0;
            }
            other => {
                return Err(CoreError::SvgParse(format!(
                    "unsupported SVG path command '{}'",
                    other as char
                )));
            }
        }
    }

    if in_subpath {
        finalize_subpath(&mut contours, &mut current, cursor, start, false)?;
    }
    Ok(contours)
}

fn ensure_subpath(in_subpath: bool) -> CoreResult<()> {
    if !in_subpath {
        return Err(CoreError::SvgParse(
            "SVG path drawing command before moveto".into(),
        ));
    }
    Ok(())
}

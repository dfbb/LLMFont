//! Tier 0 foundation crate for LLMFont: Canonical Glyph geometry, pre-cleanup `RawOutline`,
//! versioned GBK / GB 18030-2022 Target Charset, read-only TTF/OTF & strict SVG loaders, and
//! deterministic pure-Rust 2D rasterization.

pub mod charset;
pub mod error;
pub mod font_loader;
pub mod glyph;
pub mod raster;
pub mod repair;
pub mod svg;
pub mod topology;

pub use charset::{
    CharsetBlock, CharsetEntry, CharsetRole, LegacyPuaMapping, TargetCharset,
    TargetCharsetManifest, ASCII_FALLBACK_COUNT, BASE_FALLBACK_COUNT, GBK1_FALLBACK_COUNT,
    GBK2_HAN_COUNT, GBK3_HAN_COUNT, GBK4_HAN_COUNT, GBK5_FALLBACK_COUNT, LEGACY_PUA_MAPPINGS,
    TARGET_CHARSET_VERSION, TOTAL_HAN_COUNT,
};
pub use error::{CoreError, CoreResult};
pub use font_loader::{FontFaceInfo, ReadOnlyFont};
pub use glyph::{
    BBox, CanonicalGlyph, CubicContour, CubicSegment, FillRule, GlyphMetrics, GlyphProvenance,
    Point, RawOutline, Winding, ADVANCE_TOL, CANONICAL_ASCENDER, CANONICAL_DESCENDER,
    CANONICAL_UPEM, CONTOUR_CLOSURE_TOL, HAN_ADVANCE_WIDTH, MIN_CONTOUR_AREA,
};
pub use raster::{rasterize_contours, rasterize_glyph, rasterize_outline, GrayBitmap, RasterOptions};
pub use repair::RepairDirective;
pub use svg::{parse_generative_svg, parse_svg, parse_svg_with_mode, KangxiSvgIndex, SvgParseMode};
pub use topology::{
    contour_nesting_depths, contour_sample_point, nesting_winding_ok, normalize_contour_winding,
    normalize_contours_for_fill_rule,
};

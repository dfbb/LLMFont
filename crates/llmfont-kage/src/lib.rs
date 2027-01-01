//! GlyphWiki regional-variant GBK index, pinned `@<N>` version resolver,
//! pure-Rust KAGE renderer, `BrushProfile` fitting, and **Structural Skeleton**.

pub mod error;
pub mod index;
pub mod kage_syntax;
pub mod renderer;
pub mod skeleton;

pub use error::{KageError, KageResult};
pub use index::{GlyphStandard, GlyphWikiIndex, IndexDiagnostics, ResolvedVariant};
pub use kage_syntax::{
    codepoint_to_glyph_name, has_pinned_version, is_bare_unicode_name, parse_kage_records,
    region_of_name, split_pinned_version, whole_char_alias_target, ComponentRef, KageRecord,
    KageStrokeKind, StrokePrimitive, TransformRecord, VariantRegion,
};
pub use renderer::{render_brush_fallback, render_kage, render_skeleton, BrushProfile, KageStyle};
pub use skeleton::{
    estimate_connected_components, extract_skeleton, extract_skeleton_by_name, skeleton_similarity,
    stroke_centerline, ComponentNode, ExpandedStroke, ExpansionLimits, LayoutKind, PlacementBox,
    StructuralSkeleton, STROKE_CONNECT_TOL,
};

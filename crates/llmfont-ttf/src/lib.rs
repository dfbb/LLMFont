//! Noto fallback adaptation, pure-Rust `cu2qu`, TrueType compilation, and binary read-back verification.

pub mod compiler;
pub mod cu2qu;
pub mod error;
pub mod noto;
pub mod quantized_outline;
pub mod verify;

pub use compiler::{
    compile_and_write_ttf, compile_ttf, compile_ttf_subset, deliver_ttf_bytes, deliver_ttf_to_file,
    CompileOptions, CompiledFont, DeliveryOptions, FontMetadata, PostTableFormat,
};
pub use cu2qu::{convert_glyph_to_quad, cubic_to_quad_contour, Cu2QuConfig};
pub use error::{TtfError, TtfResult};
pub use noto::{
    FallbackGlyphSource, NotoBundle, NotoFontSlot, NotoPinManifest, StylePairing,
    TargetStyleMetrics,
};
pub use quantized_outline::{
    decode_quad_contour_to_cubic, QuadContour, QuadGlyph, QuadPoint, QuantizedOutlinePolicy,
    READBACK_CU2QU_SLACK,
};
pub use verify::{verify_ttf_bytes, verify_ttf_file, ReadbackExpectations, ReadbackReport};

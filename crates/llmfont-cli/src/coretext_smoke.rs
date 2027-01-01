use serde::{Deserialize, Serialize};

use crate::error::{CliError, CliResult};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CoreTextSmokeReport {
    pub postscript_name: String,
    pub verified_codepoints: Vec<String>,
    pub glyph_ids: Vec<u16>,
    pub per_glyph_ink_pixels: Vec<usize>,
    pub ink_pixels_total: usize,
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
pub fn verify_coretext_smoke(_font_bytes: &[u8], _chars: &[char]) -> CliResult<CoreTextSmokeReport> {
    Err(CliError::Input(
        "CoreText smoke test is only supported on macOS aarch64 (run on mac-host)".into(),
    ))
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub fn verify_coretext_smoke(font_bytes: &[u8], chars: &[char]) -> CliResult<CoreTextSmokeReport> {
    use std::ffi::{c_char, c_void};
    use std::ptr;

    type CFIndex = isize;
    type CGFloat = f64;
    type CGGlyph = u16;
    type UniChar = u16;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGPoint {
        x: CGFloat,
        y: CGFloat,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGSize {
        width: CGFloat,
        height: CGFloat,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct CGRect {
        origin: CGPoint,
        size: CGSize,
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFDataCreate(allocator: *const c_void, bytes: *const u8, length: CFIndex) -> *const c_void;
        fn CFRelease(cf: *const c_void);
        fn CFStringGetCString(
            the_string: *const c_void,
            buffer: *mut c_char,
            buffer_size: CFIndex,
            encoding: u32,
        ) -> bool;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGDataProviderCreateWithCFData(data: *const c_void) -> *const c_void;
        fn CGDataProviderRelease(provider: *const c_void);
        fn CGFontCreateWithDataProvider(provider: *const c_void) -> *const c_void;
        fn CGFontRelease(font: *const c_void);
        fn CGColorSpaceCreateDeviceGray() -> *const c_void;
        fn CGColorSpaceRelease(space: *const c_void);
        fn CGBitmapContextCreate(
            data: *mut c_void,
            width: usize,
            height: usize,
            bits_per_component: usize,
            bytes_per_row: usize,
            space: *const c_void,
            bitmap_info: u32,
        ) -> *const c_void;
        fn CGContextRelease(c: *const c_void);
        fn CGContextSetGrayFillColor(c: *const c_void, gray: CGFloat, alpha: CGFloat);
        fn CGContextFillRect(c: *const c_void, rect: CGRect);
    }

    #[link(name = "CoreText", kind = "framework")]
    extern "C" {
        fn CTFontCreateWithGraphicsFont(
            graphics_font: *const c_void,
            size: CGFloat,
            matrix: *const c_void,
            attributes: *const c_void,
        ) -> *const c_void;
        fn CTFontCopyPostScriptName(font: *const c_void) -> *const c_void;
        fn CTFontGetGlyphsForCharacters(
            font: *const c_void,
            characters: *const UniChar,
            glyphs: *mut CGGlyph,
            count: CFIndex,
        ) -> bool;
        fn CTFontDrawGlyphs(
            font: *const c_void,
            glyphs: *const CGGlyph,
            positions: *const CGPoint,
            count: usize,
            context: *const c_void,
        );
    }

    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

    if font_bytes.is_empty() || chars.is_empty() {
        return Err(CliError::Input(
            "CoreText smoke test requires non-empty font bytes and characters".into(),
        ));
    }

    unsafe {
        let cf_data = CFDataCreate(ptr::null(), font_bytes.as_ptr(), font_bytes.len() as CFIndex);
        if cf_data.is_null() {
            return Err(CliError::Input("CFDataCreate returned null".into()));
        }
        let provider = CGDataProviderCreateWithCFData(cf_data);
        CFRelease(cf_data);
        if provider.is_null() {
            return Err(CliError::Input("CGDataProviderCreateWithCFData failed".into()));
        }
        let cg_font = CGFontCreateWithDataProvider(provider);
        CGDataProviderRelease(provider);
        if cg_font.is_null() {
            return Err(CliError::Input("CGFontCreateWithDataProvider failed (invalid TTF?)".into()));
        }
        let ct_font = CTFontCreateWithGraphicsFont(cg_font, 48.0, ptr::null(), ptr::null());
        CGFontRelease(cg_font);
        if ct_font.is_null() {
            return Err(CliError::Input("CTFontCreateWithGraphicsFont failed".into()));
        }

        let ps_cf = CTFontCopyPostScriptName(ct_font);
        let mut ps_buf = vec![0i8; 256];
        let postscript_name = if !ps_cf.is_null() {
            let ok = CFStringGetCString(
                ps_cf,
                ps_buf.as_mut_ptr(),
                ps_buf.len() as CFIndex,
                K_CF_STRING_ENCODING_UTF8,
            );
            CFRelease(ps_cf);
            if ok {
                std::ffi::CStr::from_ptr(ps_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            } else {
                String::new()
            }
        } else {
            String::new()
        };

        let mut verified_codepoints = Vec::with_capacity(chars.len());
        let mut glyph_ids = Vec::with_capacity(chars.len());
        let mut render_targets: Vec<(char, CGGlyph)> = Vec::new();

        for &ch in chars {
            let mut u16_buf = [0u16; 2];
            let encoded = ch.encode_utf16(&mut u16_buf);
            let mut g_buf = [0u16; 2];
            let found = CTFontGetGlyphsForCharacters(
                ct_font,
                encoded.as_ptr(),
                g_buf.as_mut_ptr(),
                encoded.len() as CFIndex,
            );
            let gid = g_buf[0];
            if !found || gid == 0 {
                CFRelease(ct_font);
                return Err(CliError::Input(format!(
                    "CoreText direct glyph lookup missed U+{:04X} (would require system fallback)",
                    ch as u32
                )));
            }
            verified_codepoints.push(format!("U+{:04X}", ch as u32));
            glyph_ids.push(gid);
            if !ch.is_whitespace() {
                render_targets.push((ch, gid));
            }
        }

        let side = 64usize;
        let mut ink_pixels_total = 0usize;
        let mut per_glyph_ink_pixels = Vec::with_capacity(render_targets.len());
        let mut blank_chars = Vec::new();
        let space = CGColorSpaceCreateDeviceGray();
        if !space.is_null() {
            let mut pixels = vec![255u8; side * side];
            let ctx = CGBitmapContextCreate(
                pixels.as_mut_ptr().cast::<c_void>(),
                side,
                side,
                8,
                side,
                space,
                0,
            );
            if !ctx.is_null() {
                let fill_rect = CGRect {
                    origin: CGPoint { x: 0.0, y: 0.0 },
                    size: CGSize {
                        width: side as CGFloat,
                        height: side as CGFloat,
                    },
                };
                for (ch, gid) in render_targets {
                    pixels.fill(255);
                    CGContextSetGrayFillColor(ctx, 1.0, 1.0);
                    CGContextFillRect(ctx, fill_rect);
                    CGContextSetGrayFillColor(ctx, 0.0, 1.0);
                    let pos = CGPoint { x: 8.0, y: 12.0 };
                    CTFontDrawGlyphs(ct_font, &gid, &pos, 1, ctx);
                    let ink = pixels.iter().filter(|&&p| p < 200).count();
                    if ink == 0 {
                        blank_chars.push(format!("U+{:04X}", ch as u32));
                    }
                    per_glyph_ink_pixels.push(ink);
                    ink_pixels_total += ink;
                }
                CGContextRelease(ctx);
            }
            CGColorSpaceRelease(space);
        }
        CFRelease(ct_font);

        if !blank_chars.is_empty() || ink_pixels_total == 0 {
            return Err(CliError::Input(format!(
                "CoreText rendered blank non-space glyphs: {}",
                blank_chars.join(", ")
            )));
        }

        Ok(CoreTextSmokeReport {
            postscript_name,
            verified_codepoints,
            glyph_ids,
            per_glyph_ink_pixels,
            ink_pixels_total,
        })
    }
}

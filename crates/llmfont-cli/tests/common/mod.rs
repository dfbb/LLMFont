#![allow(dead_code)]

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use llmfont_cli::{NotoPinManifest, NotoPinPackage};
use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, Point, TargetCharset,
};
use llmfont_ttf::{compile_ttf_subset, CompileOptions, NotoFontSlot};
use sha2::{Digest, Sha256};

pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

#[allow(clippy::too_many_arguments)]
pub fn rect_glyph_bounds(
    ch: char,
    charset: &TargetCharset,
    prov: GlyphProvenance,
    adv: f64,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
) -> CanonicalGlyph {
    if charset.is_space(ch) {
        return CanonicalGlyph::try_new_for_charset(ch, Vec::new(), adv, prov, charset).unwrap();
    }
    let segs = vec![
        CubicSegment::from_line(Point::new(x0, y0), Point::new(x0, y1)),
        CubicSegment::from_line(Point::new(x0, y1), Point::new(x1, y1)),
        CubicSegment::from_line(Point::new(x1, y1), Point::new(x1, y0)),
        CubicSegment::from_line(Point::new(x1, y0), Point::new(x0, y0)),
    ];
    CanonicalGlyph::try_new_for_charset(ch, vec![CubicContour::new(segs)], adv, prov, charset)
        .unwrap()
}

pub fn rect_glyph_for_charset(ch: char, charset: &TargetCharset, adv: f64) -> CanonicalGlyph {
    rect_glyph_bounds(
        ch,
        charset,
        GlyphProvenance::NotoFallback,
        adv,
        100.0,
        50.0,
        400.0,
        650.0,
    )
}

pub fn build_synthetic_ttf(chars: &[char], charset: &TargetCharset) -> Vec<u8> {
    let glyphs: Vec<CanonicalGlyph> = chars
        .iter()
        .map(|&ch| {
            let adv = if ch.is_ascii() { 500.0 } else { 1000.0 };
            rect_glyph_for_charset(ch, charset, adv)
        })
        .collect();
    let opts = CompileOptions {
        include_legacy_pua_aliases: false,
        verify_readback: false,
        ..CompileOptions::default()
    };
    compile_ttf_subset(&glyphs, charset, &opts).unwrap().bytes
}

pub fn create_staged_noto_dir(
    dir: &Path,
    charset: &TargetCharset,
    drop_symbol: Option<char>,
    include_urls: bool,
) -> NotoPinManifest {
    fs::create_dir_all(dir).unwrap();
    let mut cjk = Vec::new();
    let mut latin = Vec::new();
    let mut symbols = Vec::new();
    for &ch in charset.fallback_chars() {
        if drop_symbol == Some(ch) {
            continue;
        }
        let cp = ch as u32;
        if cp <= 0x04FF || ch == ' ' {
            latin.push(ch);
        } else if (0x2460..=0x25FF).contains(&cp) || ch == '\u{20AC}' {
            symbols.push(ch);
        } else {
            cjk.push(ch);
        }
    }

    let specs = [
        (NotoFontSlot::SerifSc, "NotoSerifSC-Regular.ttf", &cjk),
        (NotoFontSlot::SansSc, "NotoSansSC-Regular.ttf", &cjk),
        (NotoFontSlot::Serif, "NotoSerif-Regular.ttf", &latin),
        (NotoFontSlot::Sans, "NotoSans-Regular.ttf", &latin),
        (NotoFontSlot::Symbols, "NotoSansSymbols-Regular.ttf", &symbols),
    ];

    fs::write(dir.join("OFL.txt"), b"SIL Open Font License 1.1 (OFL-1.1)\n").unwrap();

    let mut packages = BTreeMap::new();
    for (slot, filename, chars) in specs {
        let bytes = build_synthetic_ttf(chars, charset);
        fs::write(dir.join(filename), &bytes).unwrap();
        packages.insert(
            slot.manifest_key().to_string(),
            NotoPinPackage {
                version: "2.004".into(),
                license: "OFL-1.1".into(),
                sha256: sha256_hex(&bytes),
                url: include_urls.then(|| format!("https://example.invalid/fonts/{filename}")),
                ofl_notice: Some("OFL.txt".into()),
            },
        );
    }

    let manifest = NotoPinManifest {
        slots: llmfont_ttf::NotoPinManifest {
            serif_sc: Some("NotoSerifSC-Regular.ttf".into()),
            sans_sc: Some("NotoSansSC-Regular.ttf".into()),
            serif: Some("NotoSerif-Regular.ttf".into()),
            sans: Some("NotoSans-Regular.ttf".into()),
            symbols: Some("NotoSansSymbols-Regular.ttf".into()),
            math: None,
        },
        packages,
    };
    fs::write(
        dir.join("noto-manifest.json"),
        serde_json::to_vec_pretty(&manifest).unwrap(),
    )
    .unwrap();
    manifest
}

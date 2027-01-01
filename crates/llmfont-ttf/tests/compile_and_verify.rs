use llmfont_core::{
    CanonicalGlyph, CubicContour, CubicSegment, GlyphProvenance, Point, TargetCharset,
    CANONICAL_UPEM, LEGACY_PUA_MAPPINGS,
};
use llmfont_ttf::{
    compile_and_write_ttf, compile_ttf_subset, verify_ttf_file, CompileOptions, FontMetadata,
    PostTableFormat, ReadbackExpectations,
};
use read_fonts::tables::cmap::CmapSubtable;
use read_fonts::{FontRef, TableProvider};

fn rect_cw(x0: f64, y0: f64, x1: f64, y1: f64) -> CubicContour {
    CubicContour::new(vec![
        CubicSegment::from_line(Point::new(x0, y0), Point::new(x0, y1)),
        CubicSegment::from_line(Point::new(x0, y1), Point::new(x1, y1)),
        CubicSegment::from_line(Point::new(x1, y1), Point::new(x1, y0)),
        CubicSegment::from_line(Point::new(x1, y0), Point::new(x0, y0)),
    ])
}

fn rect_ccw(x0: f64, y0: f64, x1: f64, y1: f64) -> CubicContour {
    let mut c = rect_cw(x0, y0, x1, y1);
    c.reverse();
    c
}

fn circle_cw(cx: f64, cy: f64, r: f64) -> CubicContour {
    let k = 0.552_284_749_8_f64;
    let p0 = Point::new(cx, cy + r);
    let p1 = Point::new(cx + r, cy);
    let p2 = Point::new(cx, cy - r);
    let p3 = Point::new(cx - r, cy);
    CubicContour::new(vec![
        CubicSegment::new(
            p0,
            Point::new(cx + r * k, cy + r),
            Point::new(cx + r, cy + r * k),
            p1,
        ),
        CubicSegment::new(
            p1,
            Point::new(cx + r, cy - r * k),
            Point::new(cx + r * k, cy - r),
            p2,
        ),
        CubicSegment::new(
            p2,
            Point::new(cx - r * k, cy - r),
            Point::new(cx - r, cy - r * k),
            p3,
        ),
        CubicSegment::new(
            p3,
            Point::new(cx - r, cy + r * k),
            Point::new(cx - r * k, cy + r),
            p0,
        ),
    ])
}

fn sample_subset_glyphs() -> Vec<CanonicalGlyph> {
    let mut glyphs = vec![
        CanonicalGlyph::try_new(' ', vec![], 260.0, GlyphProvenance::NotoFallback).unwrap(),
        CanonicalGlyph::try_new('\u{3000}', vec![], 1000.0, GlyphProvenance::NotoFallback)
            .unwrap(),
        CanonicalGlyph::try_new(
            'A',
            vec![rect_cw(100.0, 0.0, 450.0, 700.0)],
            550.0,
            GlyphProvenance::NotoFallback,
        )
        .unwrap(),
        CanonicalGlyph::try_new(
            'α',
            vec![circle_cw(300.0, 260.0, 220.0)],
            600.0,
            GlyphProvenance::NotoFallback,
        )
        .unwrap(),
        // Sample Glyph with an outer contour and inner CCW hole ('口').
        CanonicalGlyph::try_new(
            '口',
            vec![
                rect_cw(150.0, 80.0, 850.0, 720.0),
                rect_ccw(280.0, 210.0, 720.0, 590.0),
            ],
            CANONICAL_UPEM,
            GlyphProvenance::SampleGlyph {
                source_id: "sample-kou".into(),
                rank: 0,
            },
        )
        .unwrap(),
        // Generated curved Han glyph.
        CanonicalGlyph::try_new(
            '〇',
            vec![circle_cw(500.0, 380.0, 320.0)],
            CANONICAL_UPEM,
            GlyphProvenance::Generated {
                model: "flowvecfont-ref-xl".into(),
                refs: vec!["r1".into()],
                repair_round: 0,
            },
        )
        .unwrap(),
    ];
    // Include all 6 Plane-2 GB 18030-2022 Han characters plus one BMP remapped Han char (U+9FB4).
    for m in LEGACY_PUA_MAPPINGS.iter().filter(|m| (m.gb18030_2022 as u32) >= 0x20000 || m.gb18030_2022 == '\u{9FB4}') {
        glyphs.push(
            CanonicalGlyph::try_new(
                m.gb18030_2022,
                vec![rect_cw(120.0, 40.0, 880.0, 760.0)],
                CANONICAL_UPEM,
                GlyphProvenance::BrushFallback,
            )
            .unwrap(),
        );
    }
    glyphs
}

#[test]
fn compiles_and_verifies_ttf_with_format4_format12_plane2_pua_name_and_sample_iou() {
    let cs = TargetCharset::standard().unwrap();
    let glyphs = sample_subset_glyphs();
    let opts = CompileOptions {
        metadata: FontMetadata {
            family_en: "LLMFont Kai".into(),
            family_zh: Some("墨韵楷书".into()),
            style_en: "Regular".into(),
            style_zh: Some("常规体".into()),
            version: "2.100".into(),
            version_number: 2.1,
            ..FontMetadata::default()
        },
        include_legacy_pua_aliases: true,
        ..CompileOptions::default()
    };

    let out_path = std::env::temp_dir().join(format!("llmfont-compile-s3-{}.ttf", std::process::id()));
    let _ = std::fs::remove_file(&out_path);
    let compiled = compile_and_write_ttf(&out_path, &glyphs, &cs, &opts).expect("compile & write");
    assert_eq!(compiled.report.upem, 1000);
    assert!(compiled.report.checksum_valid);
    assert!(compiled.report.min_sample_iou.unwrap() >= 0.99);
    assert_eq!(compiled.report.verified_samples, 1);

    // Re-read raw binary from disk and inspect tables independently via read-fonts.
    let bytes = std::fs::read(&out_path).unwrap();
    let font = FontRef::new(&bytes).unwrap();
    let name = font.name().unwrap();
    let mut found_en_family = false;
    let mut found_zh_family = false;
    let mut found_ofl = false;
    for rec in name.name_record() {
        let s = rec.string(name.string_data()).unwrap().to_string();
        if rec.name_id().to_u16() == 1 && rec.language_id() == 0x0409 && s == "LLMFont Kai" {
            found_en_family = true;
        }
        if rec.name_id().to_u16() == 1 && rec.language_id() == 0x0804 && s == "墨韵楷书" {
            found_zh_family = true;
        }
        if rec.name_id().to_u16() == 13 && s.contains("OFL") {
            found_ofl = true;
        }
    }
    assert!(found_en_family && found_zh_family && found_ofl);

    // Check Plane-2 codepoints and legacy PUA aliases share the exact same non-zero GlyphId.
    let cmap = font.cmap().unwrap();
    let mut f4 = None;
    let mut f12 = None;
    for rec in cmap.encoding_records() {
        match rec.subtable(cmap.offset_data()).unwrap() {
            CmapSubtable::Format4(sub) => f4 = Some(sub),
            CmapSubtable::Format12(sub) => f12 = Some(sub),
            _ => {}
        }
    }
    let f4 = f4.expect("Format 4 subtable");
    let f12 = f12.expect("Format 12 subtable");
    assert_eq!(*f4.end_code().last().unwrap(), 0xFFFF);
    assert_eq!(*f4.start_code().last().unwrap(), 0xFFFF);

    for m in LEGACY_PUA_MAPPINGS
        .iter()
        .filter(|m| (m.gb18030_2022 as u32) >= 0x20000 || m.gb18030_2022 == '\u{9FB4}')
    {
        let target_gid = f12.map_codepoint(m.gb18030_2022).expect("target mapped");
        let pua_gid = f12.map_codepoint(m.legacy_pua).expect("PUA alias mapped");
        assert_ne!(target_gid.to_u32(), 0);
        assert_eq!(target_gid, pua_gid, "PUA alias mismatch for {:?}", m);
        assert_eq!(f4.map_codepoint(m.legacy_pua), Some(pua_gid));
    }

    // Re-verify explicitly via public verify_ttf_file seam.
    let exp = ReadbackExpectations {
        expected_codepoints: glyphs.iter().map(|g| g.codepoint()).collect(),
        legacy_pua_aliases: LEGACY_PUA_MAPPINGS
            .iter()
            .filter(|m| (m.gb18030_2022 as u32) >= 0x20000 || m.gb18030_2022 == '\u{9FB4}')
            .map(|m| (m.legacy_pua, m.gb18030_2022))
            .collect(),
        space_codepoints: vec![' ', '\u{3000}'],
        non_space_codepoints: glyphs
            .iter()
            .map(|g| g.codepoint())
            .filter(|&c| c != ' ' && c != '\u{3000}')
            .collect(),
        original_glyphs: glyphs,
        ..ReadbackExpectations::default()
    };
    let report = verify_ttf_file(&out_path, &exp).expect("verify from disk");
    assert_eq!(report.loca_format, 0, "small font uses short loca format");
    let _ = std::fs::remove_file(&out_path);
}

#[test]
fn supports_post_version_2_and_version_3() {
    let cs = TargetCharset::standard().unwrap();
    let glyphs = sample_subset_glyphs();

    let opts_v2 = CompileOptions {
        post_format: PostTableFormat::Version2,
        ..CompileOptions::default()
    };
    let c2 = compile_ttf_subset(&glyphs, &cs, &opts_v2).expect("post v2");
    let f2 = FontRef::new(&c2.bytes).unwrap();
    assert_eq!(
        f2.post().unwrap().version(),
        font_types::Version16Dot16::VERSION_2_0
    );
    assert_eq!(
        f2.post().unwrap().num_glyphs(),
        Some(c2.num_glyphs)
    );

    let opts_v3 = CompileOptions {
        post_format: PostTableFormat::Version3,
        ..CompileOptions::default()
    };
    let c3 = compile_ttf_subset(&glyphs, &cs, &opts_v3).expect("post v3");
    let f3 = FontRef::new(&c3.bytes).unwrap();
    assert_eq!(f3.post().unwrap().version(), font_types::Version16Dot16::VERSION_3_0);
}

#[test]
fn readback_rejects_checksum_adjustment_loca_cmap_and_sample_tampering() {
    use llmfont_ttf::{compile_ttf, verify_ttf_bytes, TtfError};
    use read_fonts::tables::compute_checksum;

    let cs = TargetCharset::standard().unwrap();
    let glyphs = sample_subset_glyphs();
    let opts = CompileOptions::default();
    let compiled = compile_ttf_subset(&glyphs, &cs, &opts).expect("baseline");

    let base_exp = ReadbackExpectations {
        expected_codepoints: glyphs.iter().map(|g| g.codepoint()).collect(),
        legacy_pua_aliases: LEGACY_PUA_MAPPINGS
            .iter()
            .filter(|m| (m.gb18030_2022 as u32) >= 0x20000 || m.gb18030_2022 == '\u{9FB4}')
            .map(|m| (m.legacy_pua, m.gb18030_2022))
            .collect(),
        space_codepoints: vec![' ', '\u{3000}'],
        non_space_codepoints: glyphs
            .iter()
            .map(|g| g.codepoint())
            .filter(|&c| c != ' ' && c != '\u{3000}')
            .collect(),
        original_glyphs: glyphs.clone(),
        ..ReadbackExpectations::default()
    };

    // 1. Corrupt a byte inside the `glyf` table -> table checksum failure.
    let mut bad_glyf = compiled.bytes.clone();
    let font = FontRef::new(&bad_glyf).unwrap();
    let glyf_rec = font
        .table_directory()
        .table_records()
        .iter()
        .find(|r| r.tag().into_bytes() == *b"glyf")
        .unwrap();
    let g_off = glyf_rec.offset() as usize;
    bad_glyf[g_off] ^= 0xFF;
    let err = verify_ttf_bytes(&bad_glyf, &base_exp).unwrap_err();
    assert!(matches!(err, TtfError::Verification(ref m) if m.contains("checksum")), "{err:?}");

    // 2. Flip `head.checkSumAdjustment` -> full-font checksum failure.
    let mut bad_adj = compiled.bytes.clone();
    let head_rec = FontRef::new(&bad_adj)
        .unwrap()
        .table_directory()
        .table_records()
        .iter()
        .find(|r| r.tag().into_bytes() == *b"head")
        .unwrap();
    let h_off = head_rec.offset() as usize;
    bad_adj[h_off + 8] ^= 0x01;
    let err = verify_ttf_bytes(&bad_adj, &base_exp).unwrap_err();
    assert!(matches!(err, TtfError::Verification(ref m) if m.contains("checkSumAdjustment")), "{err:?}");

    // 3. Corrupt `loca` non-monotonically AND fix checksums so only the `loca` check fires.
    let mut bad_loca = compiled.bytes.clone();
    let (loca_off, loca_len, head_off, rec_idx_loca) = {
        let f = FontRef::new(&bad_loca).unwrap();
        let recs = f.table_directory().table_records();
        let (li, lr) = recs
            .iter()
            .enumerate()
            .find(|(_, r)| r.tag().into_bytes() == *b"loca")
            .unwrap();
        let hr = recs
            .iter()
            .find(|r| r.tag().into_bytes() == *b"head")
            .unwrap();
        (lr.offset() as usize, lr.length() as usize, hr.offset() as usize, li)
    };
    // Make entry 1 > entry 2 (short loca uses u16 big-endian offsets).
    bad_loca[loca_off + 2..loca_off + 4].copy_from_slice(&0x00FFu16.to_be_bytes());
    let new_loca_sum = compute_checksum(&bad_loca[loca_off..loca_off + loca_len]);
    let rec_pos = 12 + rec_idx_loca * 16 + 4;
    bad_loca[rec_pos..rec_pos + 4].copy_from_slice(&new_loca_sum.to_be_bytes());
    bad_loca[head_off + 8..head_off + 12].copy_from_slice(&[0, 0, 0, 0]);
    let full = compute_checksum(&bad_loca);
    let adj = 0xB1B0_AFBAu32.wrapping_sub(full);
    bad_loca[head_off + 8..head_off + 12].copy_from_slice(&adj.to_be_bytes());
    let err = verify_ttf_bytes(&bad_loca, &base_exp).unwrap_err();
    assert!(matches!(err, TtfError::Verification(ref m) if m.contains("loca")), "{err:?}");

    // 4. Under-covered Target Charset (missing '永') fails read-back.
    let mut missing_exp = base_exp.clone();
    missing_exp.expected_codepoints.push('永');
    let err = verify_ttf_bytes(&compiled.bytes, &missing_exp).unwrap_err();
    assert!(matches!(err, TtfError::Verification(ref m) if m.contains(".notdef")), "{err:?}");

    // 5. Missing legacy PUA alias fails read-back.
    let no_pua_opts = CompileOptions {
        include_legacy_pua_aliases: false,
        ..CompileOptions::default()
    };
    let no_pua = compile_ttf_subset(&glyphs, &cs, &no_pua_opts).expect("compile without PUA");
    let err = verify_ttf_bytes(&no_pua.bytes, &base_exp).unwrap_err();
    assert!(matches!(err, TtfError::Verification(ref m) if m.contains("PUA")), "{err:?}");

    // 6. Replaced Sample Glyph fails retention IoU check!
    let mut tampered_exp = base_exp.clone();
    tampered_exp.original_glyphs = tampered_exp
        .original_glyphs
        .into_iter()
        .map(|g| {
            if g.codepoint() == '口' {
                CanonicalGlyph::try_new(
                    '口',
                    vec![
                        rect_cw(150.0, 80.0, 850.0, 720.0),
                        rect_ccw(400.0, 320.0, 600.0, 480.0), // shifted/smaller hole -> low IoU!
                    ],
                    CANONICAL_UPEM,
                    GlyphProvenance::SampleGlyph {
                        source_id: "sample-kou".into(),
                        rank: 0,
                    },
                )
                .unwrap()
            } else {
                g
            }
        })
        .collect();
    let err = verify_ttf_bytes(&compiled.bytes, &tampered_exp).unwrap_err();
    assert!(matches!(err, TtfError::Verification(ref m) if m.contains("cu2qu error")), "{err:?}");
    tampered_exp.max_cu2qu_error = 200.0;
    let err = verify_ttf_bytes(&compiled.bytes, &tampered_exp).unwrap_err();
    assert!(matches!(err, TtfError::Verification(ref m) if m.contains("IoU")), "{err:?}");

    // 7. Full `compile_ttf` refuses incomplete Target Charset.
    let err = compile_ttf(&glyphs, &cs, &opts).unwrap_err();
    assert!(matches!(err, TtfError::MissingCodepoint { .. }), "{err:?}");

    // 8. Duplicate codepoint rejected cleanly.
    let mut dup = glyphs.clone();
    dup.push(glyphs[0].clone());
    assert!(matches!(
        compile_ttf_subset(&dup, &cs, &opts),
        Err(TtfError::DuplicateCodepoint { .. })
    ));
}

#[test]
fn failed_readback_never_overwrites_existing_valid_ttf() {
    let cs = TargetCharset::standard().unwrap();
    let glyphs = sample_subset_glyphs();
    let dir = std::env::temp_dir().join(format!("llmfont-s07-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let out_path = dir.join("font.ttf");

    let good = compile_and_write_ttf(&out_path, &glyphs, &cs, &CompileOptions::default())
        .expect("write baseline valid ttf");
    let before = std::fs::read(&out_path).unwrap();
    assert_eq!(before, good.bytes);

    // Force a read-back failure with a curved Sample Glyph under an impossible IoU threshold.
    let mut bad_glyphs = glyphs.clone();
    let k = 0.552_284_749_8_f64;
    let r = 300.0;
    let cx = 500.0;
    let cy = 400.0;
    let circle = CubicContour::new(vec![
        CubicSegment::new(
            Point::new(cx, cy + r),
            Point::new(cx + r * k, cy + r),
            Point::new(cx + r, cy + r * k),
            Point::new(cx + r, cy),
        ),
        CubicSegment::new(
            Point::new(cx + r, cy),
            Point::new(cx + r, cy - r * k),
            Point::new(cx + r * k, cy - r),
            Point::new(cx, cy - r),
        ),
        CubicSegment::new(
            Point::new(cx, cy - r),
            Point::new(cx - r * k, cy - r),
            Point::new(cx - r, cy - r * k),
            Point::new(cx - r, cy),
        ),
        CubicSegment::new(
            Point::new(cx - r, cy),
            Point::new(cx - r, cy + r * k),
            Point::new(cx - r * k, cy + r),
            Point::new(cx, cy + r),
        ),
    ]);
    bad_glyphs.retain(|g| g.codepoint() != '口');
    bad_glyphs.push(
        CanonicalGlyph::try_new(
            '口',
            vec![circle],
            CANONICAL_UPEM,
            GlyphProvenance::SampleGlyph {
                source_id: "sample-kou-curve".into(),
                rank: 0,
            },
        )
        .unwrap(),
    );
    let bad_opts = CompileOptions {
        cu2qu_max_error: 2.0,
        sample_iou_threshold: 0.999999,
        sample_raster_size: 256,
        ..CompileOptions::default()
    };
    let err = compile_and_write_ttf(&out_path, &bad_glyphs, &cs, &bad_opts).unwrap_err();
    assert!(matches!(err, llmfont_ttf::TtfError::Verification(_)), "{err:?}");

    let after = std::fs::read(&out_path).unwrap();
    assert_eq!(after, before, "existing valid TTF must remain intact on failed read-back");
    let entries: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().to_string())
        .collect();
    assert_eq!(entries, vec!["font.ttf"], "no temp file may remain: {entries:?}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn readback_enforces_exact_han_advance_lsb_micro_holes_han_noto_ban_sample_set_and_fallback_sources() {
    use llmfont_ttf::{verify_ttf_bytes, FallbackGlyphSource, NotoFontSlot, TtfError};
    use read_fonts::tables::compute_checksum;

    let cs = TargetCharset::standard().unwrap();
    let glyphs = sample_subset_glyphs();
    let fallback_sources = vec![FallbackGlyphSource {
        codepoint: 'A',
        slot: NotoFontSlot::Serif,
        family_name: "Noto Serif".into(),
        advance_width: 650.0,
        scale: 1.0,
        baseline_shift: 0.0,
    }];
    let opts = CompileOptions {
        fallback_sources: fallback_sources.clone(),
        confirmed_sample_codepoints: Some(vec!['口']),
        ..CompileOptions::default()
    };
    let compiled = compile_ttf_subset(&glyphs, &cs, &opts).expect("compile with metadata");
    assert_eq!(compiled.fallback_sources, fallback_sources);

    let base_exp = ReadbackExpectations {
        expected_codepoints: glyphs.iter().map(|g| g.codepoint()).collect(),
        legacy_pua_aliases: LEGACY_PUA_MAPPINGS
            .iter()
            .filter(|m| (m.gb18030_2022 as u32) >= 0x20000 || m.gb18030_2022 == '\u{9FB4}')
            .map(|m| (m.legacy_pua, m.gb18030_2022))
            .collect(),
        space_codepoints: vec![' ', '\u{3000}'],
        non_space_codepoints: glyphs
            .iter()
            .map(|g| g.codepoint())
            .filter(|&c| c != ' ' && c != '\u{3000}')
            .collect(),
        original_glyphs: glyphs.clone(),
        expected_sample_codepoints: Some(vec!['口']),
        ..ReadbackExpectations::default()
    };

    let fix_table_checksum = |bytes: &mut Vec<u8>, tag: &[u8; 4]| {
        let (off, len, head_off, rec_idx) = {
            let f = FontRef::new(bytes).unwrap();
            let recs = f.table_directory().table_records();
            let (idx, r) = recs
                .iter()
                .enumerate()
                .find(|(_, r)| r.tag().into_bytes() == *tag)
                .unwrap();
            let hr = recs
                .iter()
                .find(|r| r.tag().into_bytes() == *b"head")
                .unwrap();
            (r.offset() as usize, r.length() as usize, hr.offset() as usize, idx)
        };
        let sum = compute_checksum(&bytes[off..off + len]);
        let rec_pos = 12 + rec_idx * 16 + 4;
        bytes[rec_pos..rec_pos + 4].copy_from_slice(&sum.to_be_bytes());
        bytes[head_off + 8..head_off + 12].copy_from_slice(&[0, 0, 0, 0]);
        let full = compute_checksum(bytes);
        let adj = 0xB1B0_AFBAu32.wrapping_sub(full);
        bytes[head_off + 8..head_off + 12].copy_from_slice(&adj.to_be_bytes());
    };

    // P-22a: Han advance off by 1 unit (1000 -> 999) must fail read-back!
    let kou_gid = *compiled.glyph_id_map.get(&'口').unwrap() as usize;
    let hmtx_off = FontRef::new(&compiled.bytes)
        .unwrap()
        .table_directory()
        .table_records()
        .iter()
        .find(|r| r.tag().into_bytes() == *b"hmtx")
        .unwrap()
        .offset() as usize;
    let mut bad_adv = compiled.bytes.clone();
    bad_adv[hmtx_off + kou_gid * 4..hmtx_off + kou_gid * 4 + 2]
        .copy_from_slice(&999u16.to_be_bytes());
    fix_table_checksum(&mut bad_adv, b"hmtx");
    let err = verify_ttf_bytes(&bad_adv, &base_exp).unwrap_err();
    assert!(matches!(err, TtfError::Verification(ref m) if m.contains("advance")), "{err:?}");

    // P-22b: Wrong LSB on non-empty glyph must fail read-back!
    let mut bad_lsb = compiled.bytes.clone();
    let orig_lsb = i16::from_be_bytes([
        bad_lsb[hmtx_off + kou_gid * 4 + 2],
        bad_lsb[hmtx_off + kou_gid * 4 + 3],
    ]);
    bad_lsb[hmtx_off + kou_gid * 4 + 2..hmtx_off + kou_gid * 4 + 4]
        .copy_from_slice(&(orig_lsb + 1).to_be_bytes());
    fix_table_checksum(&mut bad_lsb, b"hmtx");
    let err = verify_ttf_bytes(&bad_lsb, &base_exp).unwrap_err();
    assert!(matches!(err, TtfError::Verification(ref m) if m.contains("LSB")), "{err:?}");

    // P-20: Missing micro-hole (< 1 sq UPM) in decoded TTF must fail read-back!
    let mut hole_exp = base_exp.clone();
    hole_exp.original_glyphs = hole_exp
        .original_glyphs
        .into_iter()
        .map(|g| {
            if g.codepoint() == '口' {
                let mut cs_vec = g.contours().to_vec();
                cs_vec.push(rect_ccw(200.0, 200.0, 200.5, 200.5));
                CanonicalGlyph::try_new('口', cs_vec, CANONICAL_UPEM, g.provenance().clone())
                    .unwrap()
            } else {
                g
            }
        })
        .collect();
    let err = verify_ttf_bytes(&compiled.bytes, &hole_exp).unwrap_err();
    assert!(matches!(err, TtfError::Verification(ref m) if m.contains("contour")), "{err:?}");

    // P-23a: Han Character with NotoFallback provenance rejected at compile entrypoint!
    let mut bad_han = glyphs.clone();
    bad_han.retain(|g| g.codepoint() != '口');
    bad_han.push(
        CanonicalGlyph::try_new(
            '口',
            vec![rect_cw(150.0, 80.0, 850.0, 720.0)],
            CANONICAL_UPEM,
            GlyphProvenance::NotoFallback,
        )
        .unwrap(),
    );
    let err = compile_ttf_subset(&bad_han, &cs, &CompileOptions::default()).unwrap_err();
    assert!(matches!(err, TtfError::HanNotoForbidden { codepoint: '口' }), "{err:?}");

    // P-23b: Sample Glyph downgraded to Generated fails expected_sample_codepoints check!
    let mut downgraded_exp = base_exp.clone();
    downgraded_exp.original_glyphs = downgraded_exp
        .original_glyphs
        .into_iter()
        .map(|g| {
            if g.codepoint() == '口' {
                CanonicalGlyph::try_new(
                    '口',
                    g.contours().to_vec(),
                    CANONICAL_UPEM,
                    GlyphProvenance::Generated {
                        model: "forged".into(),
                        refs: Vec::new(),
                        repair_round: 0,
                    },
                )
                .unwrap()
            } else {
                g
            }
        })
        .collect();
    let err = verify_ttf_bytes(&compiled.bytes, &downgraded_exp).unwrap_err();
    assert!(matches!(err, TtfError::Verification(ref m) if m.contains("Sample Glyph")), "{err:?}");
}

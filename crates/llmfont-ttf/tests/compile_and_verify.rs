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

    // P-20: Missing significant hole (>= 4.0 sq UPM) in decoded TTF must fail read-back!
    let mut hole_exp = base_exp.clone();
    hole_exp.original_glyphs = hole_exp
        .original_glyphs
        .into_iter()
        .map(|g| {
            if g.codepoint() == '口' {
                let mut cs_vec = g.contours().to_vec();
                cs_vec.push(rect_ccw(200.0, 200.0, 202.5, 202.5));
                CanonicalGlyph::try_new('口', cs_vec, CANONICAL_UPEM, g.provenance().clone())
                    .unwrap()
            } else {
                g
            }
        })
        .collect();
    let err = verify_ttf_bytes(&compiled.bytes, &hole_exp).unwrap_err();
    assert!(matches!(err, TtfError::Verification(ref m) if m.contains("contour")), "{err:?}");

    // Legacy cached glyph carrying a sub-4.0 UPM^2 sliver still verifies cleanly when cu2qu filters it.
    let mut sliver_exp = base_exp.clone();
    sliver_exp.original_glyphs = sliver_exp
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
    verify_ttf_bytes(&compiled.bytes, &sliver_exp)
        .expect("sub-4.0 UPM^2 legacy sliver filtered consistently by verify_readback");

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

#[test]
fn compiled_ttf_writes_deterministic_nonzero_head_timestamps_and_passes_pinched_glyph_readback() {
    let cs = TargetCharset::standard().unwrap();
    let pinched = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(100.0, 100.51), Point::new(100.0, 140.0)),
        CubicSegment::new(
            Point::new(100.0, 140.0),
            Point::new(166.67, 87.6),
            Point::new(233.33, 87.6),
            Point::new(300.0, 140.0),
        ),
        CubicSegment::from_line(Point::new(300.0, 140.0), Point::new(300.0, 100.51)),
        CubicSegment::from_line(Point::new(300.0, 100.51), Point::new(100.0, 100.51)),
    ]);
    let glyphs = vec![
        CanonicalGlyph::try_new('上', vec![pinched], CANONICAL_UPEM, GlyphProvenance::BrushFallback)
            .unwrap(),
        CanonicalGlyph::try_new(' ', vec![], 250.0, GlyphProvenance::NotoFallback).unwrap(),
    ];
    let compiled = compile_ttf_subset(&glyphs, &cs, &CompileOptions::default())
        .expect("pinched glyph compiles and passes strict verify_readback");
    let font = FontRef::new(&compiled.bytes).unwrap();
    let head = font.head().unwrap();
    assert_eq!(head.created().as_secs(), 3_850_070_400);
    assert_eq!(head.modified().as_secs(), 3_850_070_400);
}

#[test]
fn verify_allows_outer_contour_split_and_thin_outer_sliver_drop_within_error_bound_while_protecting_counters() {
    let cs = TargetCharset::standard().unwrap();

    // Bug #13 case A (U+6886 梆): 6 primary CW strokes + 1 ultra-thin CW outer sliver
    // of area -4.635 UPM^2 (0.3 x 15.45) overlapping/hugging the edge of stroke 0.
    // On i16 rounding the sliver collapses; dropping it shifts geometry by <= 0.3 UPM.
    let mut bang_contours = vec![
        rect_cw(100.0, 100.0, 180.0, 700.0),
        rect_cw(240.0, 100.0, 320.0, 700.0),
        rect_cw(380.0, 100.0, 460.0, 700.0),
        rect_cw(520.0, 100.0, 600.0, 700.0),
        rect_cw(660.0, 100.0, 740.0, 700.0),
        rect_cw(800.0, 100.0, 880.0, 700.0),
        rect_cw(180.0, 200.0, 180.3, 215.45),
    ];
    assert!(bang_contours[6].signed_area() <= -4.0);
    // Keep disjoint by nudging sliver 0.1 UPM outside stroke 0.
    bang_contours[6] = rect_cw(180.1, 200.0, 180.4, 215.45);
    let bang_glyph =
        CanonicalGlyph::try_new('梆', bang_contours, CANONICAL_UPEM, GlyphProvenance::BrushFallback)
            .unwrap();
    let bang_compiled = compile_ttf_subset(
        &[
            bang_glyph,
            CanonicalGlyph::try_new(' ', vec![], 250.0, GlyphProvenance::NotoFallback).unwrap(),
        ],
        &cs,
        &CompileOptions::default(),
    )
    .expect("U+6886 narrow outer sliver (-4.635 UPM^2) must compile & verify within error bound");
    assert!(bang_compiled.report.max_cu2qu_error <= 2.5);

    // Bug #13 case B (U+6708 月): 5-contour orig vs 6-contour valid repaired TTF where a
    // 1.0 UPM thin waist bridging two CW lobes splits into two disjoint CW contours (new cap
    // edges are 1.0 UPM tall -> Hausdorff error <= 1.0 UPM <= 2.5 UPM, zero counter loss).
    let yue_ttf_contours = vec![
        rect_cw(100.0, 100.0, 300.0, 700.0),
        rect_cw(301.0, 100.0, 500.0, 700.0),
        rect_cw(550.0, 100.0, 700.0, 700.0),
        rect_cw(750.0, 100.0, 850.0, 400.0),
        rect_cw(750.0, 450.0, 850.0, 700.0),
        rect_cw(150.0, 710.0, 850.0, 760.0),
    ];
    let yue_ttf_glyph = CanonicalGlyph::try_new(
        '月',
        yue_ttf_contours,
        CANONICAL_UPEM,
        GlyphProvenance::BrushFallback,
    )
    .unwrap();
    let yue_compiled = compile_ttf_subset(
        &[
            yue_ttf_glyph,
            CanonicalGlyph::try_new(' ', vec![], 250.0, GlyphProvenance::NotoFallback).unwrap(),
        ],
        &cs,
        &CompileOptions::default(),
    )
    .unwrap();
    // Single CW dumbbell connecting (100..300) and (301..500) via a 1.0 UPM waist at y=400..401.
    let dumbbell = CubicContour::new(vec![
        CubicSegment::from_line(Point::new(100.0, 100.0), Point::new(100.0, 700.0)),
        CubicSegment::from_line(Point::new(100.0, 700.0), Point::new(300.0, 700.0)),
        CubicSegment::from_line(Point::new(300.0, 700.0), Point::new(300.0, 401.0)),
        CubicSegment::from_line(Point::new(300.0, 401.0), Point::new(301.0, 401.0)),
        CubicSegment::from_line(Point::new(301.0, 401.0), Point::new(301.0, 700.0)),
        CubicSegment::from_line(Point::new(301.0, 700.0), Point::new(500.0, 700.0)),
        CubicSegment::from_line(Point::new(500.0, 700.0), Point::new(500.0, 100.0)),
        CubicSegment::from_line(Point::new(500.0, 100.0), Point::new(301.0, 100.0)),
        CubicSegment::from_line(Point::new(301.0, 100.0), Point::new(301.0, 400.0)),
        CubicSegment::from_line(Point::new(301.0, 400.0), Point::new(300.0, 400.0)),
        CubicSegment::from_line(Point::new(300.0, 400.0), Point::new(300.0, 100.0)),
        CubicSegment::from_line(Point::new(300.0, 100.0), Point::new(100.0, 100.0)),
    ]);
    let yue_orig_merged = CanonicalGlyph::try_new(
        '月',
        vec![
            dumbbell,
            rect_cw(550.0, 100.0, 700.0, 700.0),
            rect_cw(750.0, 100.0, 850.0, 400.0),
            rect_cw(750.0, 450.0, 850.0, 700.0),
            rect_cw(150.0, 710.0, 850.0, 760.0),
        ],
        CANONICAL_UPEM,
        GlyphProvenance::BrushFallback,
    )
    .unwrap();
    let yue_exp = ReadbackExpectations {
        expected_codepoints: vec!['月', ' '],
        space_codepoints: vec![' '],
        non_space_codepoints: vec!['月'],
        original_glyphs: vec![
            yue_orig_merged,
            CanonicalGlyph::try_new(' ', vec![], 250.0, GlyphProvenance::NotoFallback).unwrap(),
        ],
        ..ReadbackExpectations::default()
    };
    llmfont_ttf::verify_ttf_bytes(&yue_compiled.bytes, &yue_exp)
        .expect("U+6708 outer split 5->6 within error bound and zero counter loss must pass");
}

#[test]
fn exempts_sub_pixel_ccw_slit_while_enforcing_real_counter_and_error_bounds() {
    let cs = TargetCharset::standard().unwrap();

    // Mirror real U+56CA (囊): large CW outer + real CCW counter + 53.74 x 0.72 sub-pixel CCW slit
    // (area ~38.7 >= 4.0, minor dim 0.72 < 1.0 UPM, >80 UPM inside solid ink).
    let outer = rect_cw(50.0, 0.0, 950.0, 820.0);
    let real_hole = rect_ccw(425.0, 500.0, 565.0, 650.0);
    let sub_pixel_slit = rect_ccw(317.95, 451.60, 371.69, 452.32);
    assert!(sub_pixel_slit.signed_area() >= 4.0);
    assert!(sub_pixel_slit.bbox().unwrap().height() < 1.0);

    let glyph = CanonicalGlyph::try_new(
        '囊',
        vec![outer, real_hole, sub_pixel_slit],
        CANONICAL_UPEM,
        GlyphProvenance::BrushFallback,
    )
    .unwrap();
    let compiled = compile_ttf_subset(
        &[
            glyph,
            CanonicalGlyph::try_new(' ', vec![], 250.0, GlyphProvenance::NotoFallback).unwrap(),
        ],
        &cs,
        &CompileOptions::default(),
    )
    .expect("sub-pixel CCW slit (< 1.0 UPM height) must not block compilation/readback");
    assert!(compiled.report.max_cu2qu_error <= 2.5);
}

#[test]
fn exempts_tilted_sub_pixel_cw_outer_needle_within_error_bound_while_rejecting_ccw_diagonal() {
    let cs = TargetCharset::standard().unwrap();

    // Mirror real U+7F62 (罢) c[4]: tilted ~11 deg 2-segment CW outer needle
    // (area ~ -7.66, axis-aligned bbox 3.43 x 17.07, 2*|area|/perim ~ 0.44 < 1.0 UPM)
    // alongside primary CW contour.
    let primary = rect_cw(118.0, 318.0, 143.0, 360.0);
    // Two opposing cubic arcs between (118.45, 339.30) and (115.02, 356.37) bowing ~0.33 UPM apart.
    let tilted_needle = CubicContour::new(vec![
        CubicSegment::new(
            Point::new(118.45, 339.30),
            Point::new(117.10, 345.00),
            Point::new(115.95, 350.70),
            Point::new(115.02, 356.37),
        ),
        CubicSegment::new(
            Point::new(115.02, 356.37),
            Point::new(116.58, 350.70),
            Point::new(117.73, 345.00),
            Point::new(118.45, 339.30),
        ),
    ]);
    let area = tilted_needle.signed_area();
    assert!(area < -4.0, "expected CW area < -4.0, got {area}");
    let bb = tilted_needle.bbox().unwrap();
    assert!(bb.width() > 2.0 && bb.height() > 2.0, "bbox={bb:?}");

    let glyph = CanonicalGlyph::try_new(
        '罢',
        vec![primary, tilted_needle],
        CANONICAL_UPEM,
        GlyphProvenance::BrushFallback,
    )
    .unwrap();
    let compiled = compile_ttf_subset(
        &[
            glyph,
            CanonicalGlyph::try_new(' ', vec![], 250.0, GlyphProvenance::NotoFallback).unwrap(),
        ],
        &cs,
        &CompileOptions::default(),
    )
    .expect("tilted sub-pixel CW outer needle must compile & verify cleanly");
    assert!(compiled.report.max_cu2qu_error <= 2.5);

    // Same tilted geometry reversed as a CCW inner counter inside a large outer box
    // (bbox 3.43 x 17.07, >= 1.0 UPM in both axes, area > 4.0) MUST still be rejected.
    let mut ccw_diag = CubicContour::new(vec![
        CubicSegment::new(
            Point::new(118.45, 339.30),
            Point::new(117.10, 345.00),
            Point::new(115.95, 350.70),
            Point::new(115.02, 356.37),
        ),
        CubicSegment::new(
            Point::new(115.02, 356.37),
            Point::new(116.58, 350.70),
            Point::new(117.73, 345.00),
            Point::new(118.45, 339.30),
        ),
    ]);
    ccw_diag.reverse();
    let enclosing = CanonicalGlyph::try_new(
        '口',
        vec![rect_cw(50.0, 200.0, 300.0, 500.0), ccw_diag],
        CANONICAL_UPEM,
        GlyphProvenance::BrushFallback,
    )
    .unwrap();
    assert!(
        compile_ttf_subset(
            &[
                enclosing,
                CanonicalGlyph::try_new(' ', vec![], 250.0, GlyphProvenance::NotoFallback).unwrap(),
            ],
            &cs,
            &CompileOptions::default(),
        )
        .is_err(),
        "CCW diagonal inner counter must NOT be exempted"
    );
}

#[test]
fn readback_with_proven_quads_verifies_exact_glyf_points_missing_entries_and_sample_iou() {
    use std::collections::HashMap;
    use llmfont_ttf::{convert_glyph_to_quad, verify_ttf_bytes, QuadGlyph, TtfError};

    let cs = TargetCharset::standard().unwrap();
    let glyphs = sample_subset_glyphs();
    let opts = CompileOptions::default();
    let compiled = compile_ttf_subset(&glyphs, &cs, &opts).expect("compile baseline");

    let mut proven: HashMap<char, QuadGlyph> = HashMap::new();
    let mut expected_max_err = 0.0_f64;
    for g in &glyphs {
        if !g.contours().is_empty() {
            let qg = convert_glyph_to_quad(g, opts.cu2qu_max_error).expect("convert proven quad");
            expected_max_err = expected_max_err.max(qg.max_error);
            proven.insert(g.codepoint(), qg);
        }
    }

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
        proven_quads: Some(proven.clone()),
        ..ReadbackExpectations::default()
    };

    // 1. Untampered TTF passes and reports the proven max_cu2qu_error accurately.
    let report = verify_ttf_bytes(&compiled.bytes, &base_exp).expect("proven readback passes");
    assert!(report.checksum_valid);
    assert_eq!(report.verified_samples, 1);
    assert!(report.min_sample_iou.unwrap() >= 0.99);
    assert!((report.max_cu2qu_error - expected_max_err).abs() < 1e-9);

    // 2. Shift '口' inner counter by +1 UPM: valid checksums, winding, <= 2.5 error, > 0.99 IoU,
    // so external verification passes — but exact point-for-point proven_quads MUST reject it.
    let shifted_glyphs: Vec<CanonicalGlyph> = glyphs
        .iter()
        .map(|g| {
            if g.codepoint() == '口' {
                CanonicalGlyph::try_new(
                    '口',
                    vec![
                        rect_cw(150.0, 80.0, 850.0, 720.0),
                        rect_ccw(281.0, 210.0, 721.0, 590.0),
                    ],
                    CANONICAL_UPEM,
                    GlyphProvenance::SampleGlyph {
                        source_id: "sample-kou".into(),
                        rank: 0,
                    },
                )
                .unwrap()
            } else {
                g.clone()
            }
        })
        .collect();
    let shifted_ttf = compile_ttf_subset(&shifted_glyphs, &cs, &opts).expect("compile shifted");
    let external_exp = ReadbackExpectations {
        proven_quads: None,
        ..base_exp.clone()
    };
    verify_ttf_bytes(&shifted_ttf.bytes, &external_exp)
        .expect("1-UPM shift stays within external Hausdorff/IoU policy");
    let err = verify_ttf_bytes(&shifted_ttf.bytes, &base_exp).unwrap_err();
    assert!(
        matches!(err, TtfError::Verification(ref m) if m.contains("point") || m.contains("contour")),
        "expected point mismatch error, got: {err:?}"
    );

    // 3. Missing entry in proven_quads must fail loudly rather than skipping verification.
    let mut missing_proven = proven.clone();
    missing_proven.remove(&'A');
    let missing_exp = ReadbackExpectations {
        proven_quads: Some(missing_proven),
        ..base_exp.clone()
    };
    let err = verify_ttf_bytes(&compiled.bytes, &missing_exp).unwrap_err();
    assert!(
        matches!(err, TtfError::Verification(ref m) if m.contains("proven")),
        "expected missing proven QuadGlyph error, got: {err:?}"
    );

    // 4. Proven max_error exceeding expectations.max_cu2qu_error must fail.
    let mut bad_err_proven = proven;
    bad_err_proven.get_mut(&'A').unwrap().max_error = 9.0;
    let bad_err_exp = ReadbackExpectations {
        proven_quads: Some(bad_err_proven),
        ..base_exp.clone()
    };
    let err = verify_ttf_bytes(&compiled.bytes, &bad_err_exp).unwrap_err();
    assert!(
        matches!(err, TtfError::Verification(ref m) if m.contains("cu2qu error")),
        "expected cu2qu error bound failure, got: {err:?}"
    );

    // 5. Sample Glyph IoU check still fires even when proven_quads matches the binary glyf.
    let mut bad_sample_exp = base_exp;
    bad_sample_exp.original_glyphs = bad_sample_exp
        .original_glyphs
        .into_iter()
        .map(|g| {
            if g.codepoint() == '口' {
                CanonicalGlyph::try_new(
                    '口',
                    vec![
                        rect_cw(150.0, 80.0, 850.0, 720.0),
                        rect_ccw(400.0, 320.0, 600.0, 480.0),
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
    let err = verify_ttf_bytes(&compiled.bytes, &bad_sample_exp).unwrap_err();
    assert!(
        matches!(err, TtfError::Verification(ref m) if m.contains("IoU")),
        "expected Sample Glyph IoU failure under proven_quads, got: {err:?}"
    );
}

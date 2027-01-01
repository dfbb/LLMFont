use std::collections::BTreeMap;
use std::path::Path;

use llmfont_mlx::CheckpointArchive;

const REF_XL_CKPT: &str =
    "/Users/dfbb/Sites/apps/LLMFont/models/flowvecfont/flowvecfont-ref-xl/model.ckpt";

#[test]
fn real_ref_xl_ckpt_matches_architecture_and_pad_zero_invariant() {
    let ckpt_path = Path::new(REF_XL_CKPT);
    let mut archive = CheckpointArchive::open(ckpt_path).expect("open ref-xl model.ckpt");

    println!("root_prefix = {:?}", archive.root_prefix());
    println!("byte_order = {:?}", archive.byte_order());
    println!("hyper_parameters = {:#?}", archive.hyper_parameters());
    println!("ignored_metadata_keys = {:?}", archive.ignored_metadata_keys());

    let names: Vec<String> = archive
        .tensor_names()
        .into_iter()
        .map(ToOwned::to_owned)
        .collect();
    println!("total_tensors = {}", names.len());

    // Print representative keys (all non-layer keys, plus layer 0 and layer 1 keys).
    let mut shapes_summary: BTreeMap<String, String> = BTreeMap::new();
    for name in &names {
        let meta = archive.tensor_meta(name).unwrap();
        let show = !name.contains(".layers.") && !name.contains(".blocks.")
            || name.contains(".layers.0.")
            || name.contains(".layers.1.")
            || name.contains(".blocks.0.")
            || name.contains(".blocks.27.");
        if show {
            shapes_summary.insert(
                name.clone(),
                format!("{} {:?}", meta.dtype.name(), meta.shape),
            );
        }
    }
    for (k, v) in &shapes_summary {
        println!("  {k}: {v}");
    }

    // Verify no STR/XL character_embedding exists.
    assert!(
        !names.iter().any(|n| n.contains("character_embedding")),
        "FlowVecFont-REF/XL must not contain character_embedding"
    );

    // Verify ElementType.PAD == 0 via zero-norm row in type_embedding.weight.
    let type_emb_name = "vae.encoder.embed.type_embedding.weight";
    let shape = archive
        .tensor_meta(type_emb_name)
        .expect("type_embedding.weight present")
        .shape
        .clone();
    assert_eq!(shape.len(), 2);
    assert_eq!(shape[0], 7, "ElementType must have 7 variants");
    let emb = archive
        .read_tensor_f32(type_emb_name)
        .expect("read type_embedding.weight");
    let dim = shape[1];
    let mut norms = Vec::with_capacity(7);
    for row in 0..7 {
        let slice = &emb[row * dim..(row + 1) * dim];
        let norm: f32 = slice.iter().map(|x| x * x).sum::<f32>().sqrt();
        norms.push(norm);
        println!("  type_embedding[{row}] L2 norm = {norm:.8}");
    }
    assert_eq!(norms[0], 0.0, "ElementType::PAD must be index 0 with zero-norm row");
    for (idx, &norm) in norms.iter().enumerate().skip(1) {
        assert!(norm > 0.0, "non-PAD ElementType row {idx} should be non-zero");
    }
}

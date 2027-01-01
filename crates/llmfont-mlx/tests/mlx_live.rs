#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

use half::{bf16, f16};
use llmfont_mlx::{
    clear_cache, eval_all, memory_stats, metal_is_available, mlx_version, release_stage_and_clear,
    reset_peak_memory, set_cache_limit, set_memory_limit, synchronize_default, value_and_grad, vjp,
    AdamW, AdamWConfig, AdamWStateSnapshot, Array, DType, Device, DeviceType, MlxError, Stream,
};

fn assert_close_slice(actual: &[f32], expected: &[f32], tol: f32, label: &str) {
    assert_eq!(
        actual.len(),
        expected.len(),
        "{label}: length mismatch {} vs {}",
        actual.len(),
        expected.len()
    );
    for (i, (a, e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert!(
            (a - e).abs() <= tol,
            "{label}[{i}]: actual={a}, expected={e}, diff={} > tol={tol}",
            (a - e).abs()
        );
    }
}

#[test]
fn mlx_c_version_and_metal_available() {
    let ver = mlx_version().unwrap();
    assert!(!ver.is_empty(), "mlx_version returned empty string");
    assert!(metal_is_available().unwrap(), "expected Metal GPU available");
    assert!(Device::count(DeviceType::Gpu).unwrap() >= 1);

    let gpu = Device::gpu(0).unwrap();
    assert_eq!(gpu.device_type().unwrap(), DeviceType::Gpu);
    assert_eq!(gpu.index().unwrap(), 0);
    assert!(gpu.is_available().unwrap());

    let stream = Stream::default_gpu().unwrap();
    assert_eq!(stream.device().unwrap().device_type().unwrap(), DeviceType::Gpu);
    stream.synchronize().unwrap();
    synchronize_default().unwrap();
}

#[test]
fn array_lifecycle_dtypes_and_host_transfer_round_trip() {
    let f32_src = vec![1.25f32, -2.5, 3.75, 0.0, 4.5, -6.0];
    let a = Array::from_f32(&f32_src, &[2, 3]).unwrap();
    assert_eq!(a.shape(), vec![2, 3]);
    assert_eq!(a.ndim(), 2);
    assert_eq!(a.size(), 6);
    assert_eq!(a.itemsize(), 4);
    assert_eq!(a.nbytes(), 24);
    assert_eq!(a.dtype(), DType::Float32);
    assert_close_slice(&a.to_vec_f32().unwrap(), &f32_src, 1e-6, "f32");

    // Non-contiguous transpose must return logical row-major elements.
    let at = a.transpose().unwrap();
    assert_eq!(at.shape(), vec![3, 2]);
    assert_close_slice(
        &at.to_vec_f32().unwrap(),
        &[1.25, 0.0, -2.5, 4.5, 3.75, -6.0],
        1e-6,
        "transposed f32",
    );

    let bf16_src: Vec<bf16> = [1.0f32, -2.0, 3.5, 0.5]
        .into_iter()
        .map(bf16::from_f32)
        .collect();
    let ab = Array::from_bf16(&bf16_src, &[2, 2]).unwrap();
    assert_eq!(ab.dtype(), DType::BFloat16);
    assert_eq!(ab.to_vec_bf16().unwrap(), bf16_src);
    assert_close_slice(
        &ab.astype(DType::Float32).unwrap().to_vec_f32().unwrap(),
        &[1.0, -2.0, 3.5, 0.5],
        1e-6,
        "bf16->f32",
    );

    let f16_src: Vec<f16> = [1.0f32, -2.25, 0.125, 4.0]
        .into_iter()
        .map(f16::from_f32)
        .collect();
    let ah = Array::from_f16(&f16_src, &[4]).unwrap();
    assert_eq!(ah.dtype(), DType::Float16);
    assert_eq!(ah.to_vec_f16().unwrap(), f16_src);

    let i32_src = vec![-10i32, 0, 42, 100];
    assert_eq!(
        Array::from_i32(&i32_src, &[2, 2]).unwrap().to_vec_i32().unwrap(),
        i32_src
    );
    let u32_src = vec![0u32, 7, 49156, u32::MAX / 2];
    assert_eq!(
        Array::from_u32(&u32_src, &[4]).unwrap().to_vec_u32().unwrap(),
        u32_src
    );
    let i64_src = vec![-1000i64, 1000];
    assert_eq!(
        Array::from_i64(&i64_src, &[2]).unwrap().to_vec_i64().unwrap(),
        i64_src
    );
    let u8_src = vec![0u8, 127, 255];
    assert_eq!(
        Array::from_u8(&u8_src, &[3]).unwrap().to_vec_u8().unwrap(),
        u8_src
    );
    let bool_src = vec![true, false, true, true];
    assert_eq!(
        Array::from_bool(&bool_src, &[2, 2])
            .unwrap()
            .to_vec_bool()
            .unwrap(),
        bool_src
    );

    // Raw bytes transfer for safetensors integration (Ticket 06).
    let raw: Vec<u8> = [3.0f32, -4.0].iter().flat_map(|v| v.to_le_bytes()).collect();
    let ar = Array::from_raw_bytes(&raw, &[2], DType::Float32).unwrap();
    assert_close_slice(&ar.to_vec_f32().unwrap(), &[3.0, -4.0], 1e-6, "raw_bytes");

    assert!((Array::scalar_f32(2.5).unwrap().item_f32().unwrap() - 2.5).abs() < 1e-6);
    assert_eq!(Array::scalar_i32(-9).unwrap().item_i32().unwrap(), -9);
    assert!(Array::scalar_bool(true).unwrap().item_bool().unwrap());

    // Repeated creation/eval/drop loop exercises RAII cleanup.
    for i in 0..200 {
        let tmp = Array::full_f32(&[32, 32], i as f32, DType::Float32).unwrap();
        tmp.eval().unwrap();
    }
}

#[test]
fn shape_indexing_concat_stack_take_where_ops() {
    let x = Array::arange(0.0, 6.0, 1.0, DType::Float32)
        .unwrap()
        .reshape(&[2, 3])
        .unwrap();
    assert_close_slice(
        &x.slice(&[0, 1], &[2, 3], None).unwrap().to_vec_f32().unwrap(),
        &[1.0, 2.0, 4.0, 5.0],
        1e-6,
        "slice",
    );

    let upd = Array::from_f32(&[9.0, 8.0], &[1, 2]).unwrap();
    assert_close_slice(
        &x.slice_update(&upd, &[1, 0], &[2, 2], None)
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        &[0.0, 1.0, 2.0, 9.0, 8.0, 5.0],
        1e-6,
        "slice_update",
    );

    let c = Array::concatenate(&[x.clone(), x.clone()], 0).unwrap();
    assert_eq!(c.shape(), vec![4, 3]);
    let st = Array::stack(&[x.clone(), x.clone()], 0).unwrap();
    assert_eq!(st.shape(), vec![2, 2, 3]);
    let parts = c.split(2, 0).unwrap();
    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].shape(), vec![2, 3]);

    let emb_w = Array::from_f32(&[10.0, 11.0, 20.0, 21.0, 30.0, 31.0], &[3, 2]).unwrap();
    let idx = Array::from_i32(&[2, 0, 2], &[3]).unwrap();
    assert_close_slice(
        &emb_w.embedding(&idx).unwrap().to_vec_f32().unwrap(),
        &[30.0, 31.0, 10.0, 11.0, 30.0, 31.0],
        1e-6,
        "embedding",
    );

    let cond = Array::from_bool(&[true, false, true], &[3]).unwrap();
    let y = Array::from_f32(&[1.0, 2.0, 3.0], &[3]).unwrap();
    let z = Array::from_f32(&[10.0, 20.0, 30.0], &[3]).unwrap();
    assert_close_slice(
        &Array::where_cond(&cond, &y, &z).unwrap().to_vec_f32().unwrap(),
        &[1.0, 20.0, 3.0],
        1e-6,
        "where",
    );

    let ones = Array::ones(&[2, 2], DType::Float32).unwrap();
    assert_close_slice(
        &ones.tril(0).unwrap().to_vec_f32().unwrap(),
        &[1.0, 0.0, 1.0, 1.0],
        1e-6,
        "tril",
    );
    assert_close_slice(
        &ones.triu(1).unwrap().to_vec_f32().unwrap(),
        &[0.0, 1.0, 0.0, 0.0],
        1e-6,
        "triu",
    );

    let key = Array::random_key(1234).unwrap();
    let (k1, k2) = Array::random_split(&key).unwrap();
    let rn = Array::random_normal(&[4, 8], DType::Float32, 0.0, 1.0, Some(&k1)).unwrap();
    let ru = Array::random_uniform(&[4, 8], -1.0, 1.0, DType::Float32, Some(&k2)).unwrap();
    assert_eq!(rn.shape(), vec![4, 8]);
    assert!(rn.to_vec_f32().unwrap().iter().all(|v| v.is_finite()));
    assert!(ru.to_vec_f32().unwrap().iter().all(|v| (-1.0..=1.0).contains(v)));

    let b = Array::from_f32(&[1.0, 2.0], &[1, 2])
        .unwrap()
        .broadcast_to(&[3, 2])
        .unwrap();
    assert_close_slice(
        &b.to_vec_f32().unwrap(),
        &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0],
        1e-6,
        "broadcast_to",
    );
    assert_eq!(x.expand_dims(0).unwrap().squeeze_axis(0).unwrap().shape(), vec![2, 3]);
    assert_eq!(x.flatten(0, 1).unwrap().shape(), vec![6]);
    assert_eq!(x.transpose_axes(&[1, 0]).unwrap().shape(), vec![3, 2]);
    assert_eq!(x.swapaxes(0, 1).unwrap().shape(), vec![3, 2]);
    assert_eq!(x.tile(&[1, 2]).unwrap().shape(), vec![2, 6]);
    assert_eq!(x.repeat(2, 0).unwrap().shape(), vec![4, 3]);
}

#[test]
fn math_activations_losses_and_reductions_match_fixed_references() {
    let x = Array::from_f32(&[-2.0, 0.0, 1.0, 2.0], &[4]).unwrap();
    assert_close_slice(&x.relu().unwrap().to_vec_f32().unwrap(), &[0.0, 0.0, 1.0, 2.0], 1e-6, "relu");
    assert_close_slice(
        &x.silu().unwrap().to_vec_f32().unwrap(),
        &[-0.238_405_84, 0.0, 0.731_058_6, 1.761_594_2],
        1e-5,
        "silu",
    );
    assert_close_slice(
        &x.gelu().unwrap().to_vec_f32().unwrap(),
        &[-0.045_500_26, 0.0, 0.841_344_7, 1.954_499_7],
        1e-4,
        "gelu",
    );
    assert_close_slice(
        &x.sigmoid().unwrap().to_vec_f32().unwrap(),
        &[0.119_202_92, 0.5, 0.731_058_6, 0.880_797],
        1e-5,
        "sigmoid",
    );
    assert_close_slice(
        &Array::from_f32(&[0.0, 1.0, 2.0], &[3])
            .unwrap()
            .softmax(-1, true)
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        &[0.090_030_57, 0.244_728_48, 0.665_240_94],
        1e-5,
        "softmax",
    );

    let logits = Array::from_f32(&[0.0, 1.0, 2.0, 2.0, 0.0, 0.0], &[2, 3]).unwrap();
    let targets = Array::from_i32(&[2, 0], &[2]).unwrap();
    assert_close_slice(
        &Array::cross_entropy(&logits, &targets)
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        &[0.407_605_95, 0.239_544_77],
        1e-5,
        "cross_entropy",
    );

    let p = Array::from_f32(&[1.0, 2.0, 3.0], &[3]).unwrap();
    let t = Array::from_f32(&[1.0, 4.0, 2.0], &[3]).unwrap();
    assert!((Array::mse_loss(&p, &t).unwrap().item_f32().unwrap() - (5.0 / 3.0)).abs() < 1e-5);

    assert!((x.sum(false).unwrap().item_f32().unwrap() - 1.0).abs() < 1e-6);
    assert!((x.mean(false).unwrap().item_f32().unwrap() - 0.25).abs() < 1e-6);
    assert!((x.max(false).unwrap().item_f32().unwrap() - 2.0).abs() < 1e-6);
    assert!((x.min(false).unwrap().item_f32().unwrap() - (-2.0)).abs() < 1e-6);
    assert_eq!(x.argmax(false).unwrap().item_i32().unwrap(), 3);
    assert_eq!(x.argmin(false).unwrap().item_i32().unwrap(), 0);
    assert!((x.var(false, 0).unwrap().item_f32().unwrap() - 2.1875).abs() < 1e-5);
    assert!((p.prod(false).unwrap().item_f32().unwrap() - 6.0).abs() < 1e-5);
}

#[test]
fn matmul_linear_addmm_conv2d_pooling_and_norms_match_fixed_references() {
    let a = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
    let b = Array::from_f32(&[5.0, 6.0, 7.0, 8.0], &[2, 2]).unwrap();
    assert_close_slice(
        &a.matmul(&b).unwrap().to_vec_f32().unwrap(),
        &[19.0, 22.0, 43.0, 50.0],
        1e-5,
        "matmul",
    );

    let bias = Array::from_f32(&[1.0, -1.0], &[2]).unwrap();
    // linear(a, b, bias) = a @ b^T + bias = [[17, 23], [39, 53]] + [1, -1]
    assert_close_slice(
        &a.linear(&b, Some(&bias)).unwrap().to_vec_f32().unwrap(),
        &[18.0, 22.0, 40.0, 52.0],
        1e-5,
        "linear",
    );

    let c = Array::ones(&[2, 2], DType::Float32).unwrap();
    assert_close_slice(
        &Array::addmm(&c, &a, &b, 1.0, 2.0).unwrap().to_vec_f32().unwrap(),
        &[21.0, 24.0, 45.0, 52.0],
        1e-5,
        "addmm",
    );

    // NHWC conv2d: 1x3x3x1 with 1x2x2x1 kernel = [[1, 0], [0, -1]]
    let img = Array::from_f32(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0], &[1, 3, 3, 1]).unwrap();
    let w = Array::from_f32(&[1.0, 0.0, 0.0, -1.0], &[1, 2, 2, 1]).unwrap();
    assert_close_slice(
        &img.conv2d(&w, (1, 1), (0, 0), (1, 1), 1)
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        &[-4.0, -4.0, -4.0, -4.0],
        1e-5,
        "conv2d",
    );

    assert_close_slice(
        &img.avg_pool2d((2, 2), (1, 1), (0, 0))
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        &[3.0, 4.0, 6.0, 7.0],
        1e-5,
        "avg_pool2d",
    );
    assert_close_slice(
        &img.max_pool2d((2, 2), (1, 1), (0, 0))
            .unwrap()
            .to_vec_f32()
            .unwrap(),
        &[5.0, 6.0, 8.0, 9.0],
        1e-5,
        "max_pool2d",
    );

    let gn_in = Array::from_f32(&[1.0, 3.0, 2.0, 4.0, 3.0, 5.0, 4.0, 6.0], &[1, 2, 2, 2]).unwrap();
    // Each channel forms its own group (num_groups=2): mean=2.5, std=sqrt(1.25)=1.118034
    let gn = gn_in.group_norm(2, None, None, 1e-6).unwrap().to_vec_f32().unwrap();
    assert_close_slice(&gn[..2], &[-1.341_640_7, -1.341_640_7], 1e-4, "group_norm[0..2]");
    assert_close_slice(&gn[6..], &[1.341_640_7, 1.341_640_7], 1e-4, "group_norm[6..8]");

    let v = Array::from_f32(&[1.0, 2.0, 3.0, 4.0], &[1, 4]).unwrap();
    assert_close_slice(
        &v.layer_norm(None, None, 1e-6).unwrap().to_vec_f32().unwrap(),
        &[-1.341_640_7, -0.447_213_6, 0.447_213_6, 1.341_640_7],
        1e-4,
        "layer_norm",
    );
    // rms = sqrt((1 + 4 + 9 + 16)/4) = sqrt(7.5) = 2.7386128
    assert_close_slice(
        &v.rms_norm(None, 1e-6).unwrap().to_vec_f32().unwrap(),
        &[0.365_148_4, 0.730_296_8, 1.095_445_2, 1.460_593_5],
        1e-4,
        "rms_norm",
    );
}

#[test]
fn rope_matches_analytical_rotation_with_configurable_theta() {
    // Shape [B=1, H=1, T=1, D=4] with offset=2 and configurable theta=50000.0
    let x = Array::from_f32(&[1.0, 0.0, 0.0, 1.0], &[1, 1, 1, 4]).unwrap();
    let theta = 50_000.0f32;
    let pos = 2.0f32;
    let inv0 = 1.0f32;
    let inv1 = theta.powf(-0.5);
    let (s0, c0) = (pos * inv0).sin_cos();
    let (s1, c1) = (pos * inv1).sin_cos();

    // Traditional RoPE pairs adjacent elements (0,1) and (2,3).
    let trad = x.rope(4, true, Some(theta), 1.0, 2).unwrap().to_vec_f32().unwrap();
    assert_close_slice(&trad, &[c0, s0, -s1, c1], 1e-5, "rope traditional");

    // Non-traditional RoPE pairs (0,2) and (1,3).
    let nontrad = x.rope(4, false, Some(theta), 1.0, 2).unwrap().to_vec_f32().unwrap();
    assert_close_slice(&nontrad, &[c0, -s1, s0, c1], 1e-5, "rope non-traditional");
}

#[test]
fn fast_sdpa_matches_manual_attention_causal_and_windowed() {
    let key = Array::random_key(7).unwrap();
    let (k1, k2) = Array::random_split(&key).unwrap();
    let (k2, k3) = Array::random_split(&k2).unwrap();
    // [B=1, H=2, T=4, D=8]
    let q = Array::random_normal(&[1, 2, 4, 8], DType::Float32, 0.0, 1.0, Some(&k1)).unwrap();
    let k = Array::random_normal(&[1, 2, 4, 8], DType::Float32, 0.0, 1.0, Some(&k2)).unwrap();
    let v = Array::random_normal(&[1, 2, 4, 8], DType::Float32, 0.0, 1.0, Some(&k3)).unwrap();
    let scale = (8.0f32).powf(-0.5);

    let scores = q
        .matmul(&k.swapaxes(-1, -2).unwrap())
        .unwrap()
        .mul(&Array::scalar_f32(scale).unwrap())
        .unwrap();
    let full_ref = scores.softmax(-1, true).unwrap().matmul(&v).unwrap();
    let full_fast = Array::scaled_dot_product_attention(&q, &k, &v, scale, -1, "", None, None, false)
        .unwrap();
    assert_close_slice(
        &full_fast.to_vec_f32().unwrap(),
        &full_ref.to_vec_f32().unwrap(),
        1e-4,
        "sdpa full",
    );

    let mask_keep = Array::ones(&[4, 4], DType::Bool).unwrap().tril(0).unwrap();
    let neg_inf = Array::full_f32(&[4, 4], -1e9, DType::Float32).unwrap();
    let zeros = Array::zeros(&[4, 4], DType::Float32).unwrap();
    let causal_add = Array::where_cond(&mask_keep, &zeros, &neg_inf).unwrap();
    let causal_ref = scores
        .add(&causal_add)
        .unwrap()
        .softmax(-1, true)
        .unwrap()
        .matmul(&v)
        .unwrap();
    let causal_fast =
        Array::scaled_dot_product_attention(&q, &k, &v, scale, -1, "causal", None, None, false)
            .unwrap();
    assert_close_slice(
        &causal_fast.to_vec_f32().unwrap(),
        &causal_ref.to_vec_f32().unwrap(),
        1e-4,
        "sdpa causal",
    );

    let win_fast =
        Array::scaled_dot_product_attention(&q, &k, &v, scale, 2, "causal", None, None, false)
            .unwrap();
    assert_eq!(win_fast.shape(), vec![1, 2, 4, 8]);
    assert!(win_fast.to_vec_f32().unwrap().iter().all(|v| v.is_finite()));
}

#[test]
fn value_and_grad_and_vjp_match_analytical_gradients() {
    let w = Array::from_f32(&[1.0, -2.0], &[2]).unwrap();
    let x = Array::from_f32(&[3.0, 4.0], &[2]).unwrap();
    // f(w) = sum((w * x)^2) => df/dw_i = 2 * w_i * x_i^2 = [18, -64]
    let (loss, grads) = value_and_grad(&[w.clone()], &[0], |args| {
        args[0].mul(&x)?.square()?.sum(false)
    })
    .unwrap();
    assert!((loss.item_f32().unwrap() - 73.0).abs() < 1e-4);
    assert_close_slice(&grads[0].to_vec_f32().unwrap(), &[18.0, -64.0], 1e-4, "grad");

    // VJP of y = 3 * w with cotangent [2, 5] => [6, 15]
    let cot = Array::from_f32(&[2.0, 5.0], &[2]).unwrap();
    let (outs, vjps) = vjp(&[w], &[cot], |args| {
        Ok(vec![args[0].mul(&Array::scalar_f32(3.0)?)?])
    })
    .unwrap();
    assert_close_slice(&outs[0].to_vec_f32().unwrap(), &[3.0, -6.0], 1e-5, "vjp out");
    assert_close_slice(&vjps[0].to_vec_f32().unwrap(), &[6.0, 15.0], 1e-5, "vjp grad");

    // Closure errors surface cleanly.
    let err = value_and_grad(&[x], &[0], |_| {
        Err(MlxError::InvalidArgument("boom".into()))
    })
    .unwrap_err();
    assert!(matches!(err, MlxError::InvalidArgument(_)));
}

#[test]
fn adamw_converges_on_mlp_and_tiny_transformer_block_with_snapshot_resume() {
    // Part 1: 2-layer MLP fitting linear-nonlinear mapping + snapshot resume parity.
    let x = Array::from_f32(&[1.0, 0.0, 0.0, 1.0, 1.0, 1.0, -1.0, 1.0], &[4, 2]).unwrap();
    let y = Array::from_f32(&[1.0, -1.0, 0.0, -2.0], &[4, 1]).unwrap();
    let k = Array::random_key(99).unwrap();
    let (k1, k2) = Array::random_split(&k).unwrap();
    let mut params = vec![
        Array::random_normal(&[8, 2], DType::Float32, 0.0, 0.3, Some(&k1)).unwrap(),
        Array::zeros(&[8], DType::Float32).unwrap(),
        Array::random_normal(&[1, 8], DType::Float32, 0.0, 0.3, Some(&k2)).unwrap(),
        Array::zeros(&[1], DType::Float32).unwrap(),
    ];
    let cfg = AdamWConfig {
        learning_rate: 0.05,
        weight_decay: 0.0,
        ..AdamWConfig::default()
    };
    let mut opt = AdamW::new(cfg).unwrap();
    let mut initial_loss = 0.0f32;
    let mut final_loss = 0.0f32;
    for step in 0..80 {
        let (loss, grads) = value_and_grad(&params, &[0, 1, 2, 3], |p| {
            let h = x.linear(&p[0], Some(&p[1]))?.relu()?;
            let pred = h.linear(&p[2], Some(&p[3]))?;
            Array::mse_loss(&pred, &y)
        })
        .unwrap();
        let l = loss.item_f32().unwrap();
        if step == 0 {
            initial_loss = l;
        }
        final_loss = l;
        params = opt.step(&params, &grads).unwrap();

        if step == 39 {
            let snap: AdamWStateSnapshot =
                serde_json::from_str(&serde_json::to_string(&opt.snapshot().unwrap()).unwrap())
                    .unwrap();
            opt = AdamW::from_snapshot(cfg, &snap).unwrap();
            assert_eq!(opt.step_count(), 40);
        }
    }
    assert!(
        final_loss < initial_loss * 0.05,
        "MLP did not converge: initial={initial_loss}, final={final_loss}"
    );
    assert_eq!(opt.step_count(), 80);

    // Part 2: Tiny single-head attention + RMSNorm + residual projection block convergence.
    let xt = Array::random_normal(&[2, 4, 8], DType::Float32, 0.0, 1.0, Some(&k1)).unwrap();
    let yt = Array::zeros(&[2, 4, 8], DType::Float32).unwrap();
    let mut t_params = vec![
        Array::random_normal(&[8, 8], DType::Float32, 0.0, 0.2, Some(&k1)).unwrap(),
        Array::random_normal(&[8, 8], DType::Float32, 0.0, 0.2, Some(&k2)).unwrap(),
        Array::random_normal(&[8, 8], DType::Float32, 0.0, 0.2, Some(&k1)).unwrap(),
        Array::ones(&[8], DType::Float32).unwrap(),
    ];
    let mut t_opt = AdamW::new(AdamWConfig {
        learning_rate: 0.03,
        ..AdamWConfig::default()
    })
    .unwrap();
    let mut t0 = 0.0f32;
    let mut t_end = 0.0f32;
    for step in 0..80 {
        let (loss, grads) = value_and_grad(&t_params, &[0, 1, 2, 3], |p| {
            let norm = xt.rms_norm(Some(&p[3]), 1e-5)?;
            let q = norm.linear(&p[0], None)?.reshape(&[2, 4, 1, 8])?.swapaxes(1, 2)?;
            let kk = norm.linear(&p[1], None)?.reshape(&[2, 4, 1, 8])?.swapaxes(1, 2)?;
            let vv = norm.linear(&p[2], None)?.reshape(&[2, 4, 1, 8])?.swapaxes(1, 2)?;
            let attn = Array::scaled_dot_product_attention(
                &q,
                &kk,
                &vv,
                (8.0f32).powf(-0.5),
                -1,
                "",
                None,
                None,
                false,
            )?
            .swapaxes(1, 2)?
            .reshape(&[2, 4, 8])?;
            Array::mse_loss(&xt.add(&attn)?, &yt)
        })
        .unwrap();
        let l = loss.item_f32().unwrap();
        if step == 0 {
            t0 = l;
        }
        t_end = l;
        t_params = t_opt.step(&t_params, &grads).unwrap();
    }
    assert!(
        t_end < t0 * 0.5,
        "transformer block did not converge: initial={t0}, final={t_end}"
    );
}

#[test]
fn metal_memory_stats_limits_and_clear_cache_reclaim_buffers() {
    reset_peak_memory().unwrap();
    let orig = memory_stats().unwrap();
    let prev_mem = set_memory_limit(orig.limit_bytes).unwrap();
    let prev_cache = set_cache_limit(1024 * 1024 * 1024).unwrap();

    // Allocate & evaluate a 64 MiB tensor, then release it and verify cache drops after clear.
    let big = Array::ones(&[4096, 4096], DType::Float32).unwrap();
    eval_all(&[big.clone()]).unwrap();
    let peak_after = memory_stats().unwrap().peak_bytes;
    assert!(peak_after >= 64 * 1024 * 1024, "peak_bytes={peak_after}");
    release_stage_and_clear(vec![big]).unwrap();
    clear_cache().unwrap();
    let after_clear = memory_stats().unwrap();
    assert!(
        after_clear.cache_bytes < 64 * 1024 * 1024,
        "expected cached 64 MiB buffer reclaimed, got cache_bytes={}",
        after_clear.cache_bytes
    );

    // 200 AdamW steps must keep active memory bounded (no lazy graph accumulation leak).
    let mut w = vec![Array::ones(&[128, 128], DType::Float32).unwrap()];
    let mut opt = AdamW::new(AdamWConfig::default()).unwrap();
    let baseline = memory_stats().unwrap().active_bytes;
    for _ in 0..200 {
        let (_loss, grads) = value_and_grad(&w, &[0], |p| p[0].square()?.mean(false)).unwrap();
        w = opt.step(&w, &grads).unwrap();
    }
    let after_steps = memory_stats().unwrap().active_bytes;
    assert!(
        after_steps < baseline + 16 * 1024 * 1024,
        "active memory grew too much: baseline={baseline}, after={after_steps}"
    );

    let _ = set_memory_limit(prev_mem).unwrap();
    let _ = set_cache_limit(prev_cache).unwrap();
}

#[test]
fn real_checkpoint_and_sharded_safetensors_load_into_mlx_arrays() {
    use llmfont_mlx::{CheckpointArchive, SafetensorsAsset};

    let fvf_path = std::path::Path::new(
        "/Users/dfbb/Sites/apps/LLMFont/models/flowvecfont/flowvecfont-ref-xl/model.ckpt",
    );
    if fvf_path.exists() {
        let mut arch = CheckpointArchive::open(fvf_path).unwrap();
        let arr = arch.load_array("vae.encoder.latent_token").unwrap();
        assert_eq!(arr.dtype(), DType::Float32);
        let vals = arr.to_vec_f32().unwrap();
        assert!(!vals.is_empty());
        assert!(vals.iter().all(|v| v.is_finite()));
    }

    let sv_dir = std::path::Path::new(
        "/Users/dfbb/Sites/apps/LLMFont/models/starvector/starvector-8b-im2svg",
    );
    if sv_dir.exists() {
        let asset = SafetensorsAsset::open(sv_dir).unwrap();
        let norm_name = "model.svg_transformer.transformer.model.layers.0.input_layernorm.weight";
        let norm = asset.load_array(norm_name).unwrap();
        assert_eq!(norm.dtype(), DType::BFloat16);
        assert_eq!(norm.shape(), vec![4_608]);
        let norm_f32 = norm.astype(DType::Float32).unwrap().to_vec_f32().unwrap();
        assert!(norm_f32.iter().all(|v| v.is_finite()));

        let emb_name = "model.svg_transformer.transformer.model.embed_tokens.weight";
        let emb_meta = asset.tensor_meta(emb_name).unwrap();
        assert_eq!(emb_meta.shape, vec![49_157, 4_608]);
        assert_eq!(emb_meta.dtype, DType::BFloat16);
        let row = asset
            .read_tensor_slice_bytes(emb_name, 49_153 * 4_608 * 2, 4_608 * 2)
            .unwrap();
        let row_arr = Array::from_raw_bytes(&row, &[4_608], DType::BFloat16).unwrap();
        let row_f32 = row_arr.astype(DType::Float32).unwrap().to_vec_f32().unwrap();
        assert!(row_f32.iter().all(|v| v.is_finite()));
    }
}

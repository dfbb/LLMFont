use llmfont_mlx::{
    is_memory_pressure_error, DType, MemoryBackoffConfig, MemoryPoolConfig,
    MemoryPressureController, MlxError,
};

#[test]
fn dtype_sizes_and_predicates_match_mlx_contract() {
    assert_eq!(DType::Bool.size_bytes(), 1);
    assert_eq!(DType::Uint8.size_bytes(), 1);
    assert_eq!(DType::Int8.size_bytes(), 1);
    assert_eq!(DType::Uint16.size_bytes(), 2);
    assert_eq!(DType::Int16.size_bytes(), 2);
    assert_eq!(DType::Float16.size_bytes(), 2);
    assert_eq!(DType::BFloat16.size_bytes(), 2);
    assert_eq!(DType::Uint32.size_bytes(), 4);
    assert_eq!(DType::Int32.size_bytes(), 4);
    assert_eq!(DType::Float32.size_bytes(), 4);
    assert_eq!(DType::Uint64.size_bytes(), 8);
    assert_eq!(DType::Int64.size_bytes(), 8);
    assert_eq!(DType::Float64.size_bytes(), 8);
    assert_eq!(DType::Complex64.size_bytes(), 8);

    assert!(DType::Float32.is_float());
    assert!(DType::Float16.is_float());
    assert!(DType::BFloat16.is_float());
    assert!(!DType::Int32.is_float());
    assert!(DType::Int32.is_int());
    assert!(DType::Uint32.is_int());
    assert!(!DType::Bool.is_int());

    let encoded = serde_json::to_string(&DType::BFloat16).unwrap();
    let decoded: DType = serde_json::from_str(&encoded).unwrap();
    assert_eq!(decoded, DType::BFloat16);
}

#[test]
fn memory_pressure_error_detection_recognizes_oom_variants() {
    assert!(is_memory_pressure_error(&MlxError::OutOfMemory {
        message: "buffer limit reached".into(),
    }));
    assert!(is_memory_pressure_error(&MlxError::Runtime {
        code: 1,
        message: "Metal allocation failed: out of memory".into(),
    }));
    assert!(is_memory_pressure_error(&MlxError::Runtime {
        code: 1,
        message: "[eval] exceeded memory limit".into(),
    }));
    assert!(!is_memory_pressure_error(&MlxError::InvalidArgument(
        "bad axis".into(),
    )));
    assert!(!is_memory_pressure_error(&MlxError::UnsupportedPlatform(
        "linux",
    )));
}

#[test]
fn memory_pressure_controller_flushes_cache_backs_off_and_stops_at_min_batch() {
    assert!(MemoryPressureController::new(MemoryBackoffConfig {
        initial_batch_size: 0,
        min_batch_size: 1,
        backoff_factor: 0.5,
    })
    .is_err());
    assert!(MemoryPressureController::new(MemoryBackoffConfig {
        initial_batch_size: 4,
        min_batch_size: 8,
        backoff_factor: 0.5,
    })
    .is_err());
    assert!(MemoryPressureController::new(MemoryBackoffConfig {
        initial_batch_size: 8,
        min_batch_size: 1,
        backoff_factor: 1.0,
    })
    .is_err());

    let mut ctrl = MemoryPressureController::new(MemoryBackoffConfig {
        initial_batch_size: 8,
        min_batch_size: 2,
        backoff_factor: 0.5,
    })
    .unwrap();

    let mut seen_batches = Vec::new();
    let mut flushes = 0usize;
    let out = ctrl
        .run_with_backoff_using(
            || {
                flushes += 1;
                Ok(())
            },
            |bs| {
                seen_batches.push(bs);
                if bs > 2 {
                    Err(MlxError::OutOfMemory {
                        message: "metal buffer limit".into(),
                    })
                } else {
                    Ok(bs * 10)
                }
            },
        )
        .unwrap();
    assert_eq!(out, 20);
    assert_eq!(seen_batches, vec![8, 4, 2]);
    assert_eq!(flushes, 2);
    assert_eq!(ctrl.current_batch_size(), 2);
    assert_eq!(ctrl.cache_flushes(), 2);

    // Exhaustion at min_batch_size surfaces a recoverable MemoryPressureExhausted error.
    let err = ctrl
        .run_with_backoff_using(
            || {
                flushes += 1;
                Ok(())
            },
            |_| {
                Err::<(), _>(MlxError::Runtime {
                    code: 1,
                    message: "out of memory".into(),
                })
            },
        )
        .unwrap_err();
    assert!(matches!(
        err,
        MlxError::MemoryPressureExhausted {
            min_batch_size: 2,
            attempts: 1,
            ..
        }
    ));
    assert_eq!(flushes, 3);

    // Non-pressure errors propagate immediately without flushing or shrinking batch size.
    ctrl.reset();
    assert_eq!(ctrl.current_batch_size(), 8);
    let err = ctrl
        .run_with_backoff_using(
            || {
                flushes += 1;
                Ok(())
            },
            |_| Err::<(), _>(MlxError::InvalidArgument("bad shape".into())),
        )
        .unwrap_err();
    assert!(matches!(err, MlxError::InvalidArgument(_)));
    assert_eq!(flushes, 3);
    assert_eq!(ctrl.current_batch_size(), 8);

    // Pool config serde check.
    let cfg = MemoryPoolConfig {
        memory_limit_bytes: Some(64 * 1024 * 1024 * 1024),
        cache_limit_bytes: Some(8 * 1024 * 1024 * 1024),
        wired_limit_bytes: None,
    };
    let json = serde_json::to_string(&cfg).unwrap();
    assert_eq!(serde_json::from_str::<MemoryPoolConfig>(&json).unwrap(), cfg);
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
#[test]
fn non_apple_platform_returns_unsupported_platform_for_runtime_device_and_memory() {
    use llmfont_mlx::{
        clear_cache, memory_stats, metal_is_available, mlx_version, reset_peak_memory,
        set_cache_limit, set_memory_limit, set_wired_limit, Array, Device, Stream,
    };

    assert!(matches!(memory_stats(), Err(MlxError::UnsupportedPlatform(_))));
    assert!(matches!(clear_cache(), Err(MlxError::UnsupportedPlatform(_))));
    assert!(matches!(
        reset_peak_memory(),
        Err(MlxError::UnsupportedPlatform(_))
    ));
    assert!(matches!(
        set_memory_limit(1024),
        Err(MlxError::UnsupportedPlatform(_))
    ));
    assert!(matches!(
        set_cache_limit(1024),
        Err(MlxError::UnsupportedPlatform(_))
    ));
    assert!(matches!(
        set_wired_limit(1024),
        Err(MlxError::UnsupportedPlatform(_))
    ));
    assert!(matches!(mlx_version(), Err(MlxError::UnsupportedPlatform(_))));
    assert!(matches!(
        metal_is_available(),
        Err(MlxError::UnsupportedPlatform(_))
    ));
    assert!(matches!(
        Device::gpu(0),
        Err(MlxError::UnsupportedPlatform(_))
    ));
    assert!(matches!(
        Stream::default_gpu(),
        Err(MlxError::UnsupportedPlatform(_))
    ));
    assert!(matches!(
        Array::from_f32(&[1.0, 2.0], &[2]),
        Err(MlxError::UnsupportedPlatform(_))
    ));
    // Input validation still fires before platform dispatch.
    assert!(matches!(
        Array::from_f32(&[1.0, 2.0], &[3]),
        Err(MlxError::InvalidArgument(_))
    ));
    assert!(matches!(
        Array::from_raw_bytes(&[0u8; 3], &[2], DType::Float32),
        Err(MlxError::InvalidArgument(_))
    ));
}

#[test]
fn adamw_config_validation_and_state_snapshot_round_trip() {
    use llmfont_mlx::{AdamW, AdamWConfig, AdamWParamSnapshot, AdamWStateSnapshot};

    let cfg = AdamWConfig::default();
    assert!(cfg.validate().is_ok());

    let bad_lr = AdamWConfig {
        learning_rate: -1e-3,
        ..cfg
    };
    assert!(matches!(bad_lr.validate(), Err(MlxError::InvalidArgument(_))));
    let bad_beta = AdamWConfig { beta1: 1.0, ..cfg };
    assert!(matches!(
        bad_beta.validate(),
        Err(MlxError::InvalidArgument(_))
    ));
    let bad_eps = AdamWConfig { eps: 0.0, ..cfg };
    assert!(matches!(
        bad_eps.validate(),
        Err(MlxError::InvalidArgument(_))
    ));
    let bad_wd = AdamWConfig {
        weight_decay: -0.1,
        ..cfg
    };
    assert!(matches!(bad_wd.validate(), Err(MlxError::InvalidArgument(_))));

    let snapshot = AdamWStateSnapshot {
        step: 7,
        params: vec![AdamWParamSnapshot {
            shape: vec![2, 2],
            m: vec![0.1, -0.2, 0.3, -0.4],
            v: vec![0.01, 0.04, 0.09, 0.16],
        }],
    };
    let json = serde_json::to_string(&snapshot).unwrap();
    let decoded: AdamWStateSnapshot = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, snapshot);
    decoded.validate().unwrap();

    let bad_snapshot = AdamWStateSnapshot {
        step: 1,
        params: vec![AdamWParamSnapshot {
            shape: vec![2, 2],
            m: vec![0.1, 0.2],
            v: vec![0.1, 0.2, 0.3, 0.4],
        }],
    };
    assert!(matches!(
        bad_snapshot.validate(),
        Err(MlxError::InvalidArgument(_))
    ));

    let opt = AdamW::new(cfg).unwrap();
    assert_eq!(opt.step_count(), 0);
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
#[test]
fn non_apple_platform_returns_unsupported_platform_for_autograd() {
    use llmfont_mlx::{value_and_grad, vjp, Array};

    let err = value_and_grad(&[], &[], |_args: &[Array]| {
        Err(MlxError::InvalidArgument("unreachable".into()))
    })
    .unwrap_err();
    assert!(matches!(err, MlxError::InvalidArgument(_)));

    let err = vjp(&[], &[], |_args: &[Array]| Ok(Vec::new())).unwrap_err();
    assert!(matches!(err, MlxError::UnsupportedPlatform(_)));
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
#[test]
fn non_apple_platform_exposes_full_op_surface_and_validates_arguments() {
    use llmfont_mlx::{Array, DType};

    assert!(matches!(
        Array::ones(&[2, 3], DType::Float32),
        Err(MlxError::UnsupportedPlatform(_))
    ));
    assert!(matches!(
        Array::full_f32(&[2, 3], 1.5, DType::Float32),
        Err(MlxError::UnsupportedPlatform(_))
    ));
    assert!(matches!(
        Array::arange(0.0, 4.0, 1.0, DType::Int32),
        Err(MlxError::UnsupportedPlatform(_))
    ));
    assert!(matches!(
        Array::arange(0.0, 4.0, 0.0, DType::Float32),
        Err(MlxError::InvalidArgument(_))
    ));
    assert!(matches!(
        Array::random_key(42),
        Err(MlxError::UnsupportedPlatform(_))
    ));
    assert!(matches!(
        Array::random_normal(&[2, 4], DType::Float32, 0.0, 1.0, None),
        Err(MlxError::UnsupportedPlatform(_))
    ));
    assert!(matches!(
        Array::random_uniform(&[2, 4], -1.0, 1.0, DType::Float32, None),
        Err(MlxError::UnsupportedPlatform(_))
    ));
    assert!(matches!(
        Array::concatenate(&[], 0),
        Err(MlxError::InvalidArgument(_))
    ));
    assert!(matches!(
        Array::stack(&[], 0),
        Err(MlxError::InvalidArgument(_))
    ));
}

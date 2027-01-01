//! Tensor creation, elementwise, shape, neural-network, and reduction ops on `Array`.

use std::ffi::CString;

use crate::{Array, MlxError, MlxResult};

fn validate_arange_step(step: f64) -> MlxResult<()> {
    if !step.is_finite() || step == 0.0 {
        return Err(MlxError::InvalidArgument(format!(
            "arange step must be finite and non-zero, got {step}"
        )));
    }
    Ok(())
}

fn validate_non_empty(arrays: &[Array], op: &str) -> MlxResult<()> {
    if arrays.is_empty() {
        return Err(MlxError::InvalidArgument(format!(
            "{op} requires at least one input array"
        )));
    }
    Ok(())
}

fn validate_slice_args(
    start: &[i32],
    stop: &[i32],
    strides: Option<&[i32]>,
) -> MlxResult<Vec<i32>> {
    if start.len() != stop.len() {
        return Err(MlxError::InvalidArgument(format!(
            "slice start len ({}) != stop len ({})",
            start.len(),
            stop.len()
        )));
    }
    let st = match strides {
        Some(s) if s.len() != start.len() => {
            return Err(MlxError::InvalidArgument(format!(
                "slice strides len ({}) != start len ({})",
                s.len(),
                start.len()
            )));
        }
        Some(s) => s.to_vec(),
        None => vec![1; start.len()],
    };
    Ok(st)
}

fn validate_c_str(s: &str, name: &str) -> MlxResult<CString> {
    CString::new(s)
        .map_err(|_| MlxError::InvalidArgument(format!("{name} contains interior NUL byte")))
}

fn validate_pool_params(
    kernel: (i32, i32),
    stride: (i32, i32),
    padding: (i32, i32),
) -> MlxResult<()> {
    if kernel.0 <= 0 || kernel.1 <= 0 {
        return Err(MlxError::InvalidArgument(format!(
            "pool2d kernel must be positive, got {kernel:?}"
        )));
    }
    if stride.0 <= 0 || stride.1 <= 0 {
        return Err(MlxError::InvalidArgument(format!(
            "pool2d stride must be positive, got {stride:?}"
        )));
    }
    if padding.0 < 0 || padding.1 < 0 {
        return Err(MlxError::InvalidArgument(format!(
            "pool2d padding must be >= 0, got {padding:?}"
        )));
    }
    Ok(())
}

fn validate_sdpa_window(window_size: i32) -> MlxResult<()> {
    if window_size == 0 || window_size < -1 {
        return Err(MlxError::InvalidArgument(format!(
            "SDPA window_size must be -1 (full) or > 0, got {window_size}"
        )));
    }
    Ok(())
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod imp {
    use std::f32::consts::{FRAC_1_SQRT_2, PI};
    use std::ffi::c_int;

    use super::{
        validate_arange_step, validate_c_str, validate_non_empty, validate_pool_params,
        validate_sdpa_window, validate_slice_args,
    };
    use crate::array::{make_vector_array, shape_to_i32, unpack_vector_array};
    use crate::device::{current_default_stream, raw_stream};
    use crate::ffi;
    use crate::{Array, DType, MlxError, MlxResult};

    fn finish(out: ffi::mlx_array, rc: c_int, name: &str) -> MlxResult<Array> {
        if let Err(err) = ffi::check(rc, name) {
            if !out.ctx.is_null() {
                unsafe {
                    let _ = ffi::mlx_array_free(out);
                }
            }
            return Err(err);
        }
        Array::from_raw(out)
    }

    fn unary(
        a: &Array,
        name: &str,
        op: unsafe extern "C" fn(*mut ffi::mlx_array, ffi::mlx_array, ffi::mlx_stream) -> c_int,
    ) -> MlxResult<Array> {
        ffi::ensure_error_handler();
        ffi::clear_last_error();
        let s = current_default_stream()?;
        let mut out = unsafe { ffi::mlx_array_new() };
        let rc = unsafe { op(&mut out, a.raw(), raw_stream(&s)) };
        finish(out, rc, name)
    }

    fn binary(
        a: &Array,
        b: &Array,
        name: &str,
        op: unsafe extern "C" fn(
            *mut ffi::mlx_array,
            ffi::mlx_array,
            ffi::mlx_array,
            ffi::mlx_stream,
        ) -> c_int,
    ) -> MlxResult<Array> {
        ffi::ensure_error_handler();
        ffi::clear_last_error();
        let s = current_default_stream()?;
        let mut out = unsafe { ffi::mlx_array_new() };
        let rc = unsafe { op(&mut out, a.raw(), b.raw(), raw_stream(&s)) };
        finish(out, rc, name)
    }

    fn reduce_all(
        a: &Array,
        keepdims: bool,
        name: &str,
        op: unsafe extern "C" fn(
            *mut ffi::mlx_array,
            ffi::mlx_array,
            bool,
            ffi::mlx_stream,
        ) -> c_int,
    ) -> MlxResult<Array> {
        ffi::ensure_error_handler();
        ffi::clear_last_error();
        let s = current_default_stream()?;
        let mut out = unsafe { ffi::mlx_array_new() };
        let rc = unsafe { op(&mut out, a.raw(), keepdims, raw_stream(&s)) };
        finish(out, rc, name)
    }

    fn reduce_axis(
        a: &Array,
        axis: i32,
        keepdims: bool,
        name: &str,
        op: unsafe extern "C" fn(
            *mut ffi::mlx_array,
            ffi::mlx_array,
            c_int,
            bool,
            ffi::mlx_stream,
        ) -> c_int,
    ) -> MlxResult<Array> {
        ffi::ensure_error_handler();
        ffi::clear_last_error();
        let s = current_default_stream()?;
        let mut out = unsafe { ffi::mlx_array_new() };
        let rc = unsafe { op(&mut out, a.raw(), axis, keepdims, raw_stream(&s)) };
        finish(out, rc, name)
    }

    fn reduce_axes(
        a: &Array,
        axes: &[i32],
        keepdims: bool,
        name: &str,
        op: unsafe extern "C" fn(
            *mut ffi::mlx_array,
            ffi::mlx_array,
            *const c_int,
            usize,
            bool,
            ffi::mlx_stream,
        ) -> c_int,
    ) -> MlxResult<Array> {
        ffi::ensure_error_handler();
        ffi::clear_last_error();
        let s = current_default_stream()?;
        let mut out = unsafe { ffi::mlx_array_new() };
        let rc =
            unsafe { op(&mut out, a.raw(), axes.as_ptr(), axes.len(), keepdims, raw_stream(&s)) };
        finish(out, rc, name)
    }

    fn scalar_like(x: &Array, val: f32) -> MlxResult<Array> {
        let s = Array::scalar_f32(val)?;
        if x.dtype() == DType::Float32 || !x.dtype().is_float() {
            Ok(s)
        } else {
            s.astype(x.dtype())
        }
    }

    fn opt_raw(arr: Option<&Array>) -> ffi::mlx_array {
        arr.map(Array::raw).unwrap_or(ffi::NULL_ARRAY)
    }

    fn pool2d(
        input: &Array,
        kernel: (i32, i32),
        stride: (i32, i32),
        padding: (i32, i32),
        is_max: bool,
    ) -> MlxResult<Array> {
        validate_pool_params(kernel, stride, padding)?;
        let shape = input.shape();
        if shape.len() != 4 {
            return Err(MlxError::InvalidArgument(format!(
                "pool2d expects NHWC 4D tensor, got shape {shape:?}"
            )));
        }
        let (n, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
        let (kh, kw) = (kernel.0 as usize, kernel.1 as usize);
        let (sh, sw) = (stride.0 as usize, stride.1 as usize);
        let (ph, pw) = (padding.0 as usize, padding.1 as usize);
        let hp = h + 2 * ph;
        let wp = w + 2 * pw;
        if hp < kh || wp < kw {
            return Err(MlxError::InvalidArgument(format!(
                "pool2d kernel {kernel:?} exceeds padded spatial dims ({hp}, {wp})"
            )));
        }
        let out_h = (hp - kh) / sh + 1;
        let out_w = (wp - kw) / sw + 1;

        let x = if ph > 0 || pw > 0 {
            let pad_val = if is_max {
                scalar_like(input, f32::NEG_INFINITY)?
            } else {
                scalar_like(input, 0.0)?
            };
            input.pad(&[1, 2], &[padding.0, padding.1], &[padding.0, padding.1], &pad_val, "constant")?
        } else {
            input.clone()
        };

        let mut acc: Option<Array> = None;
        for i in 0..kh {
            let stop_h = (i + (out_h - 1) * sh + 1) as i32;
            for j in 0..kw {
                let stop_w = (j + (out_w - 1) * sw + 1) as i32;
                let patch = x.slice(
                    &[0, i as i32, j as i32, 0],
                    &[n as i32, stop_h, stop_w, c as i32],
                    Some(&[1, sh as i32, sw as i32, 1]),
                )?;
                acc = Some(match acc {
                    None => patch,
                    Some(prev) if is_max => prev.maximum(&patch)?,
                    Some(prev) => prev.add(&patch)?,
                });
            }
        }
        let out = acc.ok_or_else(|| MlxError::InvalidArgument("empty pool2d kernel".into()))?;
        if is_max {
            Ok(out)
        } else {
            let denom = scalar_like(input, (kh * kw) as f32)?;
            out.div(&denom)
        }
    }

    impl Array {
        // ---- Creation & Random ----

        pub fn zeros(shape: &[usize], dtype: DType) -> MlxResult<Self> {
            let dims = shape_to_i32(shape)?;
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_zeros(&mut out, dims.as_ptr(), dims.len(), ffi::dtype_to_c(dtype), raw_stream(&s))
            };
            finish(out, rc, "mlx_zeros")
        }

        pub fn ones(shape: &[usize], dtype: DType) -> MlxResult<Self> {
            let dims = shape_to_i32(shape)?;
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_ones(&mut out, dims.as_ptr(), dims.len(), ffi::dtype_to_c(dtype), raw_stream(&s))
            };
            finish(out, rc, "mlx_ones")
        }

        pub fn full(shape: &[usize], value: &Array, dtype: DType) -> MlxResult<Self> {
            let dims = shape_to_i32(shape)?;
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_full(
                    &mut out,
                    dims.as_ptr(),
                    dims.len(),
                    value.raw(),
                    ffi::dtype_to_c(dtype),
                    raw_stream(&s),
                )
            };
            finish(out, rc, "mlx_full")
        }

        pub fn full_f32(shape: &[usize], value: f32, dtype: DType) -> MlxResult<Self> {
            let v = Array::scalar_f32(value)?;
            Self::full(shape, &v, dtype)
        }

        pub fn arange(start: f64, stop: f64, step: f64, dtype: DType) -> MlxResult<Self> {
            validate_arange_step(step)?;
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_arange(&mut out, start, stop, step, ffi::dtype_to_c(dtype), raw_stream(&s))
            };
            finish(out, rc, "mlx_arange")
        }

        pub fn tril(&self, k: i32) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe { ffi::mlx_tril(&mut out, self.raw(), k, raw_stream(&s)) };
            finish(out, rc, "mlx_tril")
        }

        pub fn triu(&self, k: i32) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe { ffi::mlx_triu(&mut out, self.raw(), k, raw_stream(&s)) };
            finish(out, rc, "mlx_triu")
        }

        pub fn random_key(seed: u64) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe { ffi::mlx_random_key(&mut out, seed) };
            finish(out, rc, "mlx_random_key")
        }

        pub fn random_split(key: &Array) -> MlxResult<(Self, Self)> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut a = unsafe { ffi::mlx_array_new() };
            let mut b = unsafe { ffi::mlx_array_new() };
            let rc = unsafe { ffi::mlx_random_split(&mut a, &mut b, key.raw(), raw_stream(&s)) };
            if let Err(err) = ffi::check(rc, "mlx_random_split") {
                if !a.ctx.is_null() {
                    unsafe { let _ = ffi::mlx_array_free(a); }
                }
                if !b.ctx.is_null() {
                    unsafe { let _ = ffi::mlx_array_free(b); }
                }
                return Err(err);
            }
            Ok((Array::from_raw(a)?, Array::from_raw(b)?))
        }

        pub fn random_normal(
            shape: &[usize],
            dtype: DType,
            loc: f32,
            scale: f32,
            key: Option<&Array>,
        ) -> MlxResult<Self> {
            let dims = shape_to_i32(shape)?;
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_random_normal(
                    &mut out,
                    dims.as_ptr(),
                    dims.len(),
                    ffi::dtype_to_c(dtype),
                    loc,
                    scale,
                    opt_raw(key),
                    raw_stream(&s),
                )
            };
            finish(out, rc, "mlx_random_normal")
        }

        pub fn random_uniform(
            shape: &[usize],
            low: f32,
            high: f32,
            dtype: DType,
            key: Option<&Array>,
        ) -> MlxResult<Self> {
            let dims = shape_to_i32(shape)?;
            let lo = Array::scalar_f32(low)?;
            let hi = Array::scalar_f32(high)?;
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_random_uniform(
                    &mut out,
                    lo.raw(),
                    hi.raw(),
                    dims.as_ptr(),
                    dims.len(),
                    ffi::dtype_to_c(dtype),
                    opt_raw(key),
                    raw_stream(&s),
                )
            };
            finish(out, rc, "mlx_random_uniform")
        }

        // ---- Casting, Lifecycle & Layout ----

        pub fn astype(&self, dtype: DType) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_astype(&mut out, self.raw(), ffi::dtype_to_c(dtype), raw_stream(&s))
            };
            finish(out, rc, "mlx_astype")
        }

        pub fn contiguous(&self) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe { ffi::mlx_contiguous(&mut out, self.raw(), false, raw_stream(&s)) };
            finish(out, rc, "mlx_contiguous")
        }

        pub fn copy(&self) -> MlxResult<Self> {
            unary(self, "mlx_copy", ffi::mlx_copy)
        }

        pub fn stop_gradient(&self) -> MlxResult<Self> {
            unary(self, "mlx_stop_gradient", ffi::mlx_stop_gradient)
        }

        // ---- Shape, Indexing & Manipulation ----

        pub fn reshape(&self, shape: &[usize]) -> MlxResult<Self> {
            let dims = shape_to_i32(shape)?;
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_reshape(&mut out, self.raw(), dims.as_ptr(), dims.len(), raw_stream(&s))
            };
            finish(out, rc, "mlx_reshape")
        }

        pub fn transpose(&self) -> MlxResult<Self> {
            unary(self, "mlx_transpose", ffi::mlx_transpose)
        }

        pub fn transpose_axes(&self, axes: &[i32]) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_transpose_axes(
                    &mut out,
                    self.raw(),
                    axes.as_ptr(),
                    axes.len(),
                    raw_stream(&s),
                )
            };
            finish(out, rc, "mlx_transpose_axes")
        }

        pub fn swapaxes(&self, axis1: i32, axis2: i32) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe { ffi::mlx_swapaxes(&mut out, self.raw(), axis1, axis2, raw_stream(&s)) };
            finish(out, rc, "mlx_swapaxes")
        }

        pub fn expand_dims(&self, axis: i32) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe { ffi::mlx_expand_dims(&mut out, self.raw(), axis, raw_stream(&s)) };
            finish(out, rc, "mlx_expand_dims")
        }

        pub fn squeeze(&self) -> MlxResult<Self> {
            unary(self, "mlx_squeeze", ffi::mlx_squeeze)
        }

        pub fn squeeze_axis(&self, axis: i32) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe { ffi::mlx_squeeze_axis(&mut out, self.raw(), axis, raw_stream(&s)) };
            finish(out, rc, "mlx_squeeze_axis")
        }

        pub fn flatten(&self, start_axis: i32, end_axis: i32) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_flatten(&mut out, self.raw(), start_axis, end_axis, raw_stream(&s))
            };
            finish(out, rc, "mlx_flatten")
        }

        pub fn slice(
            &self,
            start: &[i32],
            stop: &[i32],
            strides: Option<&[i32]>,
        ) -> MlxResult<Self> {
            let st = validate_slice_args(start, stop, strides)?;
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_slice(
                    &mut out,
                    self.raw(),
                    start.as_ptr(),
                    start.len(),
                    stop.as_ptr(),
                    stop.len(),
                    st.as_ptr(),
                    st.len(),
                    raw_stream(&s),
                )
            };
            finish(out, rc, "mlx_slice")
        }

        pub fn slice_update(
            &self,
            update: &Array,
            start: &[i32],
            stop: &[i32],
            strides: Option<&[i32]>,
        ) -> MlxResult<Self> {
            let st = validate_slice_args(start, stop, strides)?;
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_slice_update(
                    &mut out,
                    self.raw(),
                    update.raw(),
                    start.as_ptr(),
                    start.len(),
                    stop.as_ptr(),
                    stop.len(),
                    st.as_ptr(),
                    st.len(),
                    raw_stream(&s),
                )
            };
            finish(out, rc, "mlx_slice_update")
        }

        pub fn concatenate(arrays: &[Array], axis: i32) -> MlxResult<Self> {
            validate_non_empty(arrays, "concatenate")?;
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let vec = make_vector_array(arrays);
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe { ffi::mlx_concatenate_axis(&mut out, vec, axis, raw_stream(&s)) };
            unsafe {
                let _ = ffi::mlx_vector_array_free(vec);
            }
            finish(out, rc, "mlx_concatenate_axis")
        }

        pub fn stack(arrays: &[Array], axis: i32) -> MlxResult<Self> {
            validate_non_empty(arrays, "stack")?;
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let vec = make_vector_array(arrays);
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe { ffi::mlx_stack_axis(&mut out, vec, axis, raw_stream(&s)) };
            unsafe {
                let _ = ffi::mlx_vector_array_free(vec);
            }
            finish(out, rc, "mlx_stack_axis")
        }

        pub fn split(&self, num_splits: i32, axis: i32) -> MlxResult<Vec<Self>> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut vec = unsafe { ffi::mlx_vector_array_new() };
            let rc = unsafe { ffi::mlx_split(&mut vec, self.raw(), num_splits, axis, raw_stream(&s)) };
            let res = (|| {
                ffi::check(rc, "mlx_split")?;
                unpack_vector_array(vec)
            })();
            unsafe {
                let _ = ffi::mlx_vector_array_free(vec);
            }
            res
        }

        pub fn broadcast_to(&self, shape: &[usize]) -> MlxResult<Self> {
            let dims = shape_to_i32(shape)?;
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_broadcast_to(&mut out, self.raw(), dims.as_ptr(), dims.len(), raw_stream(&s))
            };
            finish(out, rc, "mlx_broadcast_to")
        }

        pub fn tile(&self, reps: &[i32]) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_tile(&mut out, self.raw(), reps.as_ptr(), reps.len(), raw_stream(&s))
            };
            finish(out, rc, "mlx_tile")
        }

        pub fn repeat(&self, repeats: i32, axis: i32) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc =
                unsafe { ffi::mlx_repeat_axis(&mut out, self.raw(), repeats, axis, raw_stream(&s)) };
            finish(out, rc, "mlx_repeat_axis")
        }

        pub fn pad(
            &self,
            axes: &[i32],
            low_pad: &[i32],
            high_pad: &[i32],
            pad_value: &Array,
            mode: &str,
        ) -> MlxResult<Self> {
            if axes.len() != low_pad.len() || axes.len() != high_pad.len() {
                return Err(MlxError::InvalidArgument(
                    "pad axes, low_pad, and high_pad must have equal length".into(),
                ));
            }
            let c_mode = validate_c_str(mode, "pad mode")?;
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_pad(
                    &mut out,
                    self.raw(),
                    axes.as_ptr(),
                    axes.len(),
                    low_pad.as_ptr(),
                    low_pad.len(),
                    high_pad.as_ptr(),
                    high_pad.len(),
                    pad_value.raw(),
                    c_mode.as_ptr(),
                    raw_stream(&s),
                )
            };
            finish(out, rc, "mlx_pad")
        }

        pub fn take(&self, indices: &Array, axis: i32) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_take_axis(&mut out, self.raw(), indices.raw(), axis, raw_stream(&s))
            };
            finish(out, rc, "mlx_take_axis")
        }

        pub fn embedding(&self, indices: &Array) -> MlxResult<Self> {
            self.take(indices, 0)
        }

        pub fn take_along_axis(&self, indices: &Array, axis: i32) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_take_along_axis(&mut out, self.raw(), indices.raw(), axis, raw_stream(&s))
            };
            finish(out, rc, "mlx_take_along_axis")
        }

        pub fn where_cond(condition: &Array, x: &Array, y: &Array) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_where(&mut out, condition.raw(), x.raw(), y.raw(), raw_stream(&s))
            };
            finish(out, rc, "mlx_where")
        }

        // ---- Elementwise Math & Comparisons ----

        pub fn add(&self, other: &Array) -> MlxResult<Self> {
            binary(self, other, "mlx_add", ffi::mlx_add)
        }
        pub fn sub(&self, other: &Array) -> MlxResult<Self> {
            binary(self, other, "mlx_subtract", ffi::mlx_subtract)
        }
        pub fn mul(&self, other: &Array) -> MlxResult<Self> {
            binary(self, other, "mlx_multiply", ffi::mlx_multiply)
        }
        pub fn div(&self, other: &Array) -> MlxResult<Self> {
            binary(self, other, "mlx_divide", ffi::mlx_divide)
        }
        pub fn neg(&self) -> MlxResult<Self> {
            unary(self, "mlx_negative", ffi::mlx_negative)
        }
        pub fn abs(&self) -> MlxResult<Self> {
            unary(self, "mlx_abs", ffi::mlx_abs)
        }
        pub fn exp(&self) -> MlxResult<Self> {
            unary(self, "mlx_exp", ffi::mlx_exp)
        }
        pub fn log(&self) -> MlxResult<Self> {
            unary(self, "mlx_log", ffi::mlx_log)
        }
        pub fn sqrt(&self) -> MlxResult<Self> {
            unary(self, "mlx_sqrt", ffi::mlx_sqrt)
        }
        pub fn rsqrt(&self) -> MlxResult<Self> {
            unary(self, "mlx_rsqrt", ffi::mlx_rsqrt)
        }
        pub fn square(&self) -> MlxResult<Self> {
            unary(self, "mlx_square", ffi::mlx_square)
        }
        pub fn pow(&self, exp: &Array) -> MlxResult<Self> {
            binary(self, exp, "mlx_power", ffi::mlx_power)
        }
        pub fn sin(&self) -> MlxResult<Self> {
            unary(self, "mlx_sin", ffi::mlx_sin)
        }
        pub fn cos(&self) -> MlxResult<Self> {
            unary(self, "mlx_cos", ffi::mlx_cos)
        }
        pub fn tanh(&self) -> MlxResult<Self> {
            unary(self, "mlx_tanh", ffi::mlx_tanh)
        }
        pub fn sigmoid(&self) -> MlxResult<Self> {
            unary(self, "mlx_sigmoid", ffi::mlx_sigmoid)
        }
        pub fn erf(&self) -> MlxResult<Self> {
            unary(self, "mlx_erf", ffi::mlx_erf)
        }
        pub fn maximum(&self, other: &Array) -> MlxResult<Self> {
            binary(self, other, "mlx_maximum", ffi::mlx_maximum)
        }
        pub fn minimum(&self, other: &Array) -> MlxResult<Self> {
            binary(self, other, "mlx_minimum", ffi::mlx_minimum)
        }
        pub fn clip(&self, min: Option<&Array>, max: Option<&Array>) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_clip(&mut out, self.raw(), opt_raw(min), opt_raw(max), raw_stream(&s))
            };
            finish(out, rc, "mlx_clip")
        }
        pub fn equal(&self, other: &Array) -> MlxResult<Self> {
            binary(self, other, "mlx_equal", ffi::mlx_equal)
        }
        pub fn not_equal(&self, other: &Array) -> MlxResult<Self> {
            binary(self, other, "mlx_not_equal", ffi::mlx_not_equal)
        }
        pub fn less(&self, other: &Array) -> MlxResult<Self> {
            binary(self, other, "mlx_less", ffi::mlx_less)
        }
        pub fn less_equal(&self, other: &Array) -> MlxResult<Self> {
            binary(self, other, "mlx_less_equal", ffi::mlx_less_equal)
        }
        pub fn greater(&self, other: &Array) -> MlxResult<Self> {
            binary(self, other, "mlx_greater", ffi::mlx_greater)
        }
        pub fn greater_equal(&self, other: &Array) -> MlxResult<Self> {
            binary(self, other, "mlx_greater_equal", ffi::mlx_greater_equal)
        }
        pub fn isnan(&self) -> MlxResult<Self> {
            unary(self, "mlx_isnan", ffi::mlx_isnan)
        }
        pub fn isinf(&self) -> MlxResult<Self> {
            unary(self, "mlx_isinf", ffi::mlx_isinf)
        }
        pub fn logical_and(&self, other: &Array) -> MlxResult<Self> {
            binary(self, other, "mlx_logical_and", ffi::mlx_logical_and)
        }
        pub fn logical_or(&self, other: &Array) -> MlxResult<Self> {
            binary(self, other, "mlx_logical_or", ffi::mlx_logical_or)
        }
        pub fn logical_not(&self) -> MlxResult<Self> {
            unary(self, "mlx_logical_not", ffi::mlx_logical_not)
        }

        // ---- Activations & Losses ----

        pub fn relu(&self) -> MlxResult<Self> {
            let zero = scalar_like(self, 0.0)?;
            self.maximum(&zero)
        }

        pub fn silu(&self) -> MlxResult<Self> {
            self.mul(&self.sigmoid()?)
        }

        pub fn gelu(&self) -> MlxResult<Self> {
            let half = scalar_like(self, 0.5)?;
            let one = scalar_like(self, 1.0)?;
            let inv_sqrt2 = scalar_like(self, FRAC_1_SQRT_2)?;
            let erf = self.mul(&inv_sqrt2)?.erf()?;
            self.mul(&half)?.mul(&one.add(&erf)?)
        }

        pub fn gelu_tanh(&self) -> MlxResult<Self> {
            let half = scalar_like(self, 0.5)?;
            let one = scalar_like(self, 1.0)?;
            let c = scalar_like(self, 0.044_715)?;
            let scale = scalar_like(self, (2.0 / PI).sqrt())?;
            let x3 = self.mul(self)?.mul(self)?;
            let inner = self.add(&c.mul(&x3)?)?.mul(&scale)?;
            self.mul(&half)?.mul(&one.add(&inner.tanh()?)?)
        }

        pub fn softmax(&self, axis: i32, precise: bool) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_softmax_axis(&mut out, self.raw(), axis, precise, raw_stream(&s))
            };
            finish(out, rc, "mlx_softmax_axis")
        }

        pub fn log_softmax(&self, axis: i32) -> MlxResult<Self> {
            let lse = self.logsumexp_axis(axis, true)?;
            self.sub(&lse)
        }

        /// Per-token cross-entropy loss for integer class indices of shape `logits.shape()[..ndim-1]`.
        pub fn cross_entropy(logits: &Array, targets: &Array) -> MlxResult<Self> {
            let log_probs = logits.log_softmax(-1)?;
            let idx = targets.expand_dims(-1)?;
            log_probs.take_along_axis(&idx, -1)?.squeeze_axis(-1)?.neg()
        }

        pub fn mse_loss(pred: &Array, target: &Array) -> MlxResult<Self> {
            pred.sub(target)?.square()?.mean(false)
        }

        // ---- Linear, Matmul, Conv, Pool, Norm, RoPE & Fast SDPA ----

        pub fn matmul(&self, other: &Array) -> MlxResult<Self> {
            binary(self, other, "mlx_matmul", ffi::mlx_matmul)
        }

        pub fn addmm(c: &Array, a: &Array, b: &Array, alpha: f32, beta: f32) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_addmm(&mut out, c.raw(), a.raw(), b.raw(), alpha, beta, raw_stream(&s))
            };
            finish(out, rc, "mlx_addmm")
        }

        /// Linear projection `x @ weight^T (+ bias)` for weight shaped `[..., out_features, in_features]`.
        pub fn linear(&self, weight: &Array, bias: Option<&Array>) -> MlxResult<Self> {
            let wt = weight.swapaxes(-1, -2)?;
            let y = self.matmul(&wt)?;
            match bias {
                Some(b) => y.add(b),
                None => Ok(y),
            }
        }

        /// 2D convolution in MLX NHWC layout: input `[N, H, W, C_in]`, weight `[C_out, kH, kW, C_in/groups]`.
        pub fn conv2d(
            &self,
            weight: &Array,
            stride: (i32, i32),
            padding: (i32, i32),
            dilation: (i32, i32),
            groups: i32,
        ) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_conv2d(
                    &mut out,
                    self.raw(),
                    weight.raw(),
                    stride.0,
                    stride.1,
                    padding.0,
                    padding.1,
                    dilation.0,
                    dilation.1,
                    groups,
                    raw_stream(&s),
                )
            };
            finish(out, rc, "mlx_conv2d")
        }

        #[allow(clippy::too_many_arguments)]
        pub fn conv_transpose2d(
            &self,
            weight: &Array,
            stride: (i32, i32),
            padding: (i32, i32),
            dilation: (i32, i32),
            output_padding: (i32, i32),
            groups: i32,
        ) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_conv_transpose2d(
                    &mut out,
                    self.raw(),
                    weight.raw(),
                    stride.0,
                    stride.1,
                    padding.0,
                    padding.1,
                    dilation.0,
                    dilation.1,
                    output_padding.0,
                    output_padding.1,
                    groups,
                    raw_stream(&s),
                )
            };
            finish(out, rc, "mlx_conv_transpose2d")
        }

        /// NHWC 2D average pooling (zero-padded divisor = `kH * kW`).
        pub fn avg_pool2d(
            &self,
            kernel: (i32, i32),
            stride: (i32, i32),
            padding: (i32, i32),
        ) -> MlxResult<Self> {
            pool2d(self, kernel, stride, padding, false)
        }

        /// NHWC 2D max pooling.
        pub fn max_pool2d(
            &self,
            kernel: (i32, i32),
            stride: (i32, i32),
            padding: (i32, i32),
        ) -> MlxResult<Self> {
            pool2d(self, kernel, stride, padding, true)
        }

        /// NHWC GroupNorm over `[N, H, W, C]` with optional channel-wise affine `weight` and `bias`.
        pub fn group_norm(
            &self,
            num_groups: usize,
            weight: Option<&Array>,
            bias: Option<&Array>,
            eps: f32,
        ) -> MlxResult<Self> {
            let shape = self.shape();
            if shape.len() != 4 {
                return Err(MlxError::InvalidArgument(format!(
                    "group_norm expects NHWC 4D tensor, got shape {shape:?}"
                )));
            }
            let (n, h, w, c) = (shape[0], shape[1], shape[2], shape[3]);
            if num_groups == 0 || c % num_groups != 0 {
                return Err(MlxError::InvalidArgument(format!(
                    "group_norm channels ({c}) must be divisible by num_groups ({num_groups})"
                )));
            }
            let grouped = self.reshape(&[n, h * w, num_groups, c / num_groups])?;
            let mean = grouped.mean_axes(&[1, 3], true)?;
            let diff = grouped.sub(&mean)?;
            let var = diff.square()?.mean_axes(&[1, 3], true)?;
            let eps_arr = scalar_like(self, eps)?;
            let norm = diff.mul(&var.add(&eps_arr)?.rsqrt()?)?.reshape(&shape)?;
            let scaled = match weight {
                Some(g) => norm.mul(&g.reshape(&[1, 1, 1, c])?)?,
                None => norm,
            };
            match bias {
                Some(b) => scaled.add(&b.reshape(&[1, 1, 1, c])?),
                None => Ok(scaled),
            }
        }

        pub fn layer_norm(
            &self,
            weight: Option<&Array>,
            bias: Option<&Array>,
            eps: f32,
        ) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_fast_layer_norm(
                    &mut out,
                    self.raw(),
                    opt_raw(weight),
                    opt_raw(bias),
                    eps,
                    raw_stream(&s),
                )
            };
            finish(out, rc, "mlx_fast_layer_norm")
        }

        pub fn rms_norm(&self, weight: Option<&Array>, eps: f32) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_fast_rms_norm(&mut out, self.raw(), opt_raw(weight), eps, raw_stream(&s))
            };
            finish(out, rc, "mlx_fast_rms_norm")
        }

        pub fn rope(
            &self,
            dims: i32,
            traditional: bool,
            base: Option<f32>,
            scale: f32,
            offset: i32,
        ) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let opt_base = ffi::mlx_optional_float {
                value: base.unwrap_or(0.0),
                has_value: base.is_some(),
            };
            let rc = unsafe {
                ffi::mlx_fast_rope(
                    &mut out,
                    self.raw(),
                    dims,
                    traditional,
                    opt_base,
                    scale,
                    offset,
                    ffi::NULL_ARRAY,
                    raw_stream(&s),
                )
            };
            finish(out, rc, "mlx_fast_rope")
        }

        pub fn rope_with_freqs(
            &self,
            dims: i32,
            traditional: bool,
            scale: f32,
            offset: i32,
            freqs: &Array,
        ) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let opt_base = ffi::mlx_optional_float {
                value: 0.0,
                has_value: false,
            };
            let rc = unsafe {
                ffi::mlx_fast_rope(
                    &mut out,
                    self.raw(),
                    dims,
                    traditional,
                    opt_base,
                    scale,
                    offset,
                    freqs.raw(),
                    raw_stream(&s),
                )
            };
            finish(out, rc, "mlx_fast_rope")
        }

        /// Fast fused scaled dot-product attention (`mlx_fast_scaled_dot_product_attention`).
        /// Pass `window_size = -1` for full attention or `> 0` for sliding-window attention;
        /// pass `mask_mode = ""` (no mask or explicit additive/bool `mask`) or `"causal"`.
        #[allow(clippy::too_many_arguments)]
        pub fn scaled_dot_product_attention(
            queries: &Array,
            keys: &Array,
            values: &Array,
            scale: f32,
            window_size: i32,
            mask_mode: &str,
            mask: Option<&Array>,
            sinks: Option<&Array>,
            force_fused: bool,
        ) -> MlxResult<Self> {
            validate_sdpa_window(window_size)?;
            let c_mode = validate_c_str(mask_mode, "SDPA mask_mode")?;
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_fast_scaled_dot_product_attention(
                    &mut out,
                    queries.raw(),
                    keys.raw(),
                    values.raw(),
                    scale,
                    window_size,
                    c_mode.as_ptr(),
                    opt_raw(mask),
                    opt_raw(sinks),
                    force_fused,
                    raw_stream(&s),
                )
            };
            finish(out, rc, "mlx_fast_scaled_dot_product_attention")
        }

        // ---- Reductions ----

        pub fn sum(&self, keepdims: bool) -> MlxResult<Self> {
            reduce_all(self, keepdims, "mlx_sum", ffi::mlx_sum)
        }
        pub fn sum_axis(&self, axis: i32, keepdims: bool) -> MlxResult<Self> {
            reduce_axis(self, axis, keepdims, "mlx_sum_axis", ffi::mlx_sum_axis)
        }
        pub fn sum_axes(&self, axes: &[i32], keepdims: bool) -> MlxResult<Self> {
            reduce_axes(self, axes, keepdims, "mlx_sum_axes", ffi::mlx_sum_axes)
        }
        pub fn mean(&self, keepdims: bool) -> MlxResult<Self> {
            reduce_all(self, keepdims, "mlx_mean", ffi::mlx_mean)
        }
        pub fn mean_axis(&self, axis: i32, keepdims: bool) -> MlxResult<Self> {
            reduce_axis(self, axis, keepdims, "mlx_mean_axis", ffi::mlx_mean_axis)
        }
        pub fn mean_axes(&self, axes: &[i32], keepdims: bool) -> MlxResult<Self> {
            reduce_axes(self, axes, keepdims, "mlx_mean_axes", ffi::mlx_mean_axes)
        }
        pub fn max(&self, keepdims: bool) -> MlxResult<Self> {
            reduce_all(self, keepdims, "mlx_max", ffi::mlx_max)
        }
        pub fn max_axis(&self, axis: i32, keepdims: bool) -> MlxResult<Self> {
            reduce_axis(self, axis, keepdims, "mlx_max_axis", ffi::mlx_max_axis)
        }
        pub fn max_axes(&self, axes: &[i32], keepdims: bool) -> MlxResult<Self> {
            reduce_axes(self, axes, keepdims, "mlx_max_axes", ffi::mlx_max_axes)
        }
        pub fn min(&self, keepdims: bool) -> MlxResult<Self> {
            reduce_all(self, keepdims, "mlx_min", ffi::mlx_min)
        }
        pub fn min_axis(&self, axis: i32, keepdims: bool) -> MlxResult<Self> {
            reduce_axis(self, axis, keepdims, "mlx_min_axis", ffi::mlx_min_axis)
        }
        pub fn min_axes(&self, axes: &[i32], keepdims: bool) -> MlxResult<Self> {
            reduce_axes(self, axes, keepdims, "mlx_min_axes", ffi::mlx_min_axes)
        }
        pub fn argmax(&self, keepdims: bool) -> MlxResult<Self> {
            reduce_all(self, keepdims, "mlx_argmax", ffi::mlx_argmax)
        }
        pub fn argmax_axis(&self, axis: i32, keepdims: bool) -> MlxResult<Self> {
            reduce_axis(self, axis, keepdims, "mlx_argmax_axis", ffi::mlx_argmax_axis)
        }
        pub fn argmin(&self, keepdims: bool) -> MlxResult<Self> {
            reduce_all(self, keepdims, "mlx_argmin", ffi::mlx_argmin)
        }
        pub fn argmin_axis(&self, axis: i32, keepdims: bool) -> MlxResult<Self> {
            reduce_axis(self, axis, keepdims, "mlx_argmin_axis", ffi::mlx_argmin_axis)
        }
        pub fn logsumexp(&self, keepdims: bool) -> MlxResult<Self> {
            reduce_all(self, keepdims, "mlx_logsumexp", ffi::mlx_logsumexp)
        }
        pub fn logsumexp_axis(&self, axis: i32, keepdims: bool) -> MlxResult<Self> {
            reduce_axis(self, axis, keepdims, "mlx_logsumexp_axis", ffi::mlx_logsumexp_axis)
        }
        pub fn prod(&self, keepdims: bool) -> MlxResult<Self> {
            reduce_all(self, keepdims, "mlx_prod", ffi::mlx_prod)
        }
        pub fn prod_axis(&self, axis: i32, keepdims: bool) -> MlxResult<Self> {
            reduce_axis(self, axis, keepdims, "mlx_prod_axis", ffi::mlx_prod_axis)
        }
        pub fn var(&self, keepdims: bool, ddof: i32) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe { ffi::mlx_var(&mut out, self.raw(), keepdims, ddof, raw_stream(&s)) };
            finish(out, rc, "mlx_var")
        }
        pub fn var_axis(&self, axis: i32, keepdims: bool, ddof: i32) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_var_axis(&mut out, self.raw(), axis, keepdims, ddof, raw_stream(&s))
            };
            finish(out, rc, "mlx_var_axis")
        }
        pub fn var_axes(&self, axes: &[i32], keepdims: bool, ddof: i32) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe {
                ffi::mlx_var_axes(
                    &mut out,
                    self.raw(),
                    axes.as_ptr(),
                    axes.len(),
                    keepdims,
                    ddof,
                    raw_stream(&s),
                )
            };
            finish(out, rc, "mlx_var_axes")
        }
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
mod imp {
    use super::{
        validate_arange_step, validate_c_str, validate_non_empty, validate_pool_params,
        validate_sdpa_window, validate_slice_args,
    };
    use crate::array::shape_to_i32;
    use crate::{Array, DType, MlxError, MlxResult};

    fn unsupported() -> MlxError {
        MlxError::UnsupportedPlatform(std::env::consts::OS)
    }

    impl Array {
        pub fn zeros(shape: &[usize], _dtype: DType) -> MlxResult<Self> {
            let _ = shape_to_i32(shape)?;
            Err(unsupported())
        }
        pub fn ones(shape: &[usize], _dtype: DType) -> MlxResult<Self> {
            let _ = shape_to_i32(shape)?;
            Err(unsupported())
        }
        pub fn full(shape: &[usize], _value: &Array, _dtype: DType) -> MlxResult<Self> {
            let _ = shape_to_i32(shape)?;
            Err(unsupported())
        }
        pub fn full_f32(shape: &[usize], _value: f32, _dtype: DType) -> MlxResult<Self> {
            let _ = shape_to_i32(shape)?;
            Err(unsupported())
        }
        pub fn arange(_start: f64, _stop: f64, step: f64, _dtype: DType) -> MlxResult<Self> {
            validate_arange_step(step)?;
            Err(unsupported())
        }
        pub fn tril(&self, _k: i32) -> MlxResult<Self> { Err(unsupported()) }
        pub fn triu(&self, _k: i32) -> MlxResult<Self> { Err(unsupported()) }
        pub fn random_key(_seed: u64) -> MlxResult<Self> { Err(unsupported()) }
        pub fn random_split(_key: &Array) -> MlxResult<(Self, Self)> { Err(unsupported()) }
        pub fn random_normal(
            shape: &[usize],
            _dtype: DType,
            _loc: f32,
            _scale: f32,
            _key: Option<&Array>,
        ) -> MlxResult<Self> {
            let _ = shape_to_i32(shape)?;
            Err(unsupported())
        }
        pub fn random_uniform(
            shape: &[usize],
            _low: f32,
            _high: f32,
            _dtype: DType,
            _key: Option<&Array>,
        ) -> MlxResult<Self> {
            let _ = shape_to_i32(shape)?;
            Err(unsupported())
        }
        pub fn astype(&self, _dtype: DType) -> MlxResult<Self> { Err(unsupported()) }
        pub fn contiguous(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn copy(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn stop_gradient(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn reshape(&self, shape: &[usize]) -> MlxResult<Self> {
            let _ = shape_to_i32(shape)?;
            Err(unsupported())
        }
        pub fn transpose(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn transpose_axes(&self, _axes: &[i32]) -> MlxResult<Self> { Err(unsupported()) }
        pub fn swapaxes(&self, _axis1: i32, _axis2: i32) -> MlxResult<Self> { Err(unsupported()) }
        pub fn expand_dims(&self, _axis: i32) -> MlxResult<Self> { Err(unsupported()) }
        pub fn squeeze(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn squeeze_axis(&self, _axis: i32) -> MlxResult<Self> { Err(unsupported()) }
        pub fn flatten(&self, _start_axis: i32, _end_axis: i32) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn slice(
            &self,
            start: &[i32],
            stop: &[i32],
            strides: Option<&[i32]>,
        ) -> MlxResult<Self> {
            let _ = validate_slice_args(start, stop, strides)?;
            Err(unsupported())
        }
        pub fn slice_update(
            &self,
            _update: &Array,
            start: &[i32],
            stop: &[i32],
            strides: Option<&[i32]>,
        ) -> MlxResult<Self> {
            let _ = validate_slice_args(start, stop, strides)?;
            Err(unsupported())
        }
        pub fn concatenate(arrays: &[Array], _axis: i32) -> MlxResult<Self> {
            validate_non_empty(arrays, "concatenate")?;
            Err(unsupported())
        }
        pub fn stack(arrays: &[Array], _axis: i32) -> MlxResult<Self> {
            validate_non_empty(arrays, "stack")?;
            Err(unsupported())
        }
        pub fn split(&self, _num_splits: i32, _axis: i32) -> MlxResult<Vec<Self>> {
            Err(unsupported())
        }
        pub fn broadcast_to(&self, shape: &[usize]) -> MlxResult<Self> {
            let _ = shape_to_i32(shape)?;
            Err(unsupported())
        }
        pub fn tile(&self, _reps: &[i32]) -> MlxResult<Self> { Err(unsupported()) }
        pub fn repeat(&self, _repeats: i32, _axis: i32) -> MlxResult<Self> { Err(unsupported()) }
        pub fn pad(
            &self,
            axes: &[i32],
            low_pad: &[i32],
            high_pad: &[i32],
            _pad_value: &Array,
            mode: &str,
        ) -> MlxResult<Self> {
            if axes.len() != low_pad.len() || axes.len() != high_pad.len() {
                return Err(MlxError::InvalidArgument(
                    "pad axes, low_pad, and high_pad must have equal length".into(),
                ));
            }
            let _ = validate_c_str(mode, "pad mode")?;
            Err(unsupported())
        }
        pub fn take(&self, _indices: &Array, _axis: i32) -> MlxResult<Self> { Err(unsupported()) }
        pub fn embedding(&self, _indices: &Array) -> MlxResult<Self> { Err(unsupported()) }
        pub fn take_along_axis(&self, _indices: &Array, _axis: i32) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn where_cond(_condition: &Array, _x: &Array, _y: &Array) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn add(&self, _other: &Array) -> MlxResult<Self> { Err(unsupported()) }
        pub fn sub(&self, _other: &Array) -> MlxResult<Self> { Err(unsupported()) }
        pub fn mul(&self, _other: &Array) -> MlxResult<Self> { Err(unsupported()) }
        pub fn div(&self, _other: &Array) -> MlxResult<Self> { Err(unsupported()) }
        pub fn neg(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn abs(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn exp(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn log(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn sqrt(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn rsqrt(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn square(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn pow(&self, _exp: &Array) -> MlxResult<Self> { Err(unsupported()) }
        pub fn sin(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn cos(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn tanh(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn sigmoid(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn erf(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn maximum(&self, _other: &Array) -> MlxResult<Self> { Err(unsupported()) }
        pub fn minimum(&self, _other: &Array) -> MlxResult<Self> { Err(unsupported()) }
        pub fn clip(&self, _min: Option<&Array>, _max: Option<&Array>) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn equal(&self, _other: &Array) -> MlxResult<Self> { Err(unsupported()) }
        pub fn not_equal(&self, _other: &Array) -> MlxResult<Self> { Err(unsupported()) }
        pub fn less(&self, _other: &Array) -> MlxResult<Self> { Err(unsupported()) }
        pub fn less_equal(&self, _other: &Array) -> MlxResult<Self> { Err(unsupported()) }
        pub fn greater(&self, _other: &Array) -> MlxResult<Self> { Err(unsupported()) }
        pub fn greater_equal(&self, _other: &Array) -> MlxResult<Self> { Err(unsupported()) }
        pub fn isnan(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn isinf(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn logical_and(&self, _other: &Array) -> MlxResult<Self> { Err(unsupported()) }
        pub fn logical_or(&self, _other: &Array) -> MlxResult<Self> { Err(unsupported()) }
        pub fn logical_not(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn relu(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn silu(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn gelu(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn gelu_tanh(&self) -> MlxResult<Self> { Err(unsupported()) }
        pub fn softmax(&self, _axis: i32, _precise: bool) -> MlxResult<Self> { Err(unsupported()) }
        pub fn log_softmax(&self, _axis: i32) -> MlxResult<Self> { Err(unsupported()) }
        pub fn cross_entropy(_logits: &Array, _targets: &Array) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn mse_loss(_pred: &Array, _target: &Array) -> MlxResult<Self> { Err(unsupported()) }
        pub fn matmul(&self, _other: &Array) -> MlxResult<Self> { Err(unsupported()) }
        pub fn addmm(_c: &Array, _a: &Array, _b: &Array, _alpha: f32, _beta: f32) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn linear(&self, _weight: &Array, _bias: Option<&Array>) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn conv2d(
            &self,
            _weight: &Array,
            _stride: (i32, i32),
            _padding: (i32, i32),
            _dilation: (i32, i32),
            _groups: i32,
        ) -> MlxResult<Self> {
            Err(unsupported())
        }
        #[allow(clippy::too_many_arguments)]
        pub fn conv_transpose2d(
            &self,
            _weight: &Array,
            _stride: (i32, i32),
            _padding: (i32, i32),
            _dilation: (i32, i32),
            _output_padding: (i32, i32),
            _groups: i32,
        ) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn avg_pool2d(
            &self,
            kernel: (i32, i32),
            stride: (i32, i32),
            padding: (i32, i32),
        ) -> MlxResult<Self> {
            validate_pool_params(kernel, stride, padding)?;
            Err(unsupported())
        }
        pub fn max_pool2d(
            &self,
            kernel: (i32, i32),
            stride: (i32, i32),
            padding: (i32, i32),
        ) -> MlxResult<Self> {
            validate_pool_params(kernel, stride, padding)?;
            Err(unsupported())
        }
        pub fn group_norm(
            &self,
            num_groups: usize,
            _weight: Option<&Array>,
            _bias: Option<&Array>,
            _eps: f32,
        ) -> MlxResult<Self> {
            if num_groups == 0 {
                return Err(MlxError::InvalidArgument(
                    "group_norm num_groups must be >= 1".into(),
                ));
            }
            Err(unsupported())
        }
        pub fn layer_norm(
            &self,
            _weight: Option<&Array>,
            _bias: Option<&Array>,
            _eps: f32,
        ) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn rms_norm(&self, _weight: Option<&Array>, _eps: f32) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn rope(
            &self,
            _dims: i32,
            _traditional: bool,
            _base: Option<f32>,
            _scale: f32,
            _offset: i32,
        ) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn rope_with_freqs(
            &self,
            _dims: i32,
            _traditional: bool,
            _scale: f32,
            _offset: i32,
            _freqs: &Array,
        ) -> MlxResult<Self> {
            Err(unsupported())
        }
        #[allow(clippy::too_many_arguments)]
        pub fn scaled_dot_product_attention(
            _queries: &Array,
            _keys: &Array,
            _values: &Array,
            _scale: f32,
            window_size: i32,
            mask_mode: &str,
            _mask: Option<&Array>,
            _sinks: Option<&Array>,
            _force_fused: bool,
        ) -> MlxResult<Self> {
            validate_sdpa_window(window_size)?;
            let _ = validate_c_str(mask_mode, "SDPA mask_mode")?;
            Err(unsupported())
        }
        pub fn sum(&self, _keepdims: bool) -> MlxResult<Self> { Err(unsupported()) }
        pub fn sum_axis(&self, _axis: i32, _keepdims: bool) -> MlxResult<Self> { Err(unsupported()) }
        pub fn sum_axes(&self, _axes: &[i32], _keepdims: bool) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn mean(&self, _keepdims: bool) -> MlxResult<Self> { Err(unsupported()) }
        pub fn mean_axis(&self, _axis: i32, _keepdims: bool) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn mean_axes(&self, _axes: &[i32], _keepdims: bool) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn max(&self, _keepdims: bool) -> MlxResult<Self> { Err(unsupported()) }
        pub fn max_axis(&self, _axis: i32, _keepdims: bool) -> MlxResult<Self> { Err(unsupported()) }
        pub fn max_axes(&self, _axes: &[i32], _keepdims: bool) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn min(&self, _keepdims: bool) -> MlxResult<Self> { Err(unsupported()) }
        pub fn min_axis(&self, _axis: i32, _keepdims: bool) -> MlxResult<Self> { Err(unsupported()) }
        pub fn min_axes(&self, _axes: &[i32], _keepdims: bool) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn argmax(&self, _keepdims: bool) -> MlxResult<Self> { Err(unsupported()) }
        pub fn argmax_axis(&self, _axis: i32, _keepdims: bool) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn argmin(&self, _keepdims: bool) -> MlxResult<Self> { Err(unsupported()) }
        pub fn argmin_axis(&self, _axis: i32, _keepdims: bool) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn logsumexp(&self, _keepdims: bool) -> MlxResult<Self> { Err(unsupported()) }
        pub fn logsumexp_axis(&self, _axis: i32, _keepdims: bool) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn prod(&self, _keepdims: bool) -> MlxResult<Self> { Err(unsupported()) }
        pub fn prod_axis(&self, _axis: i32, _keepdims: bool) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn var(&self, _keepdims: bool, _ddof: i32) -> MlxResult<Self> { Err(unsupported()) }
        pub fn var_axis(&self, _axis: i32, _keepdims: bool, _ddof: i32) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn var_axes(&self, _axes: &[i32], _keepdims: bool, _ddof: i32) -> MlxResult<Self> {
            Err(unsupported())
        }
    }
}

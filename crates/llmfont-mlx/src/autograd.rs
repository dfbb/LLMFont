use crate::{MlxError, MlxResult};

fn validate_argnums(args_len: usize, argnums: &[usize]) -> MlxResult<Vec<i32>> {
    if argnums.is_empty() {
        return Err(MlxError::InvalidArgument(
            "value_and_grad requires at least one argnum".into(),
        ));
    }
    let mut out = Vec::with_capacity(argnums.len());
    for &idx in argnums {
        if idx >= args_len {
            return Err(MlxError::InvalidArgument(format!(
                "argnum {idx} out of bounds for {args_len} arguments"
            )));
        }
        let raw = i32::try_from(idx)
            .map_err(|_| MlxError::InvalidArgument(format!("argnum overflows i32: {idx}")))?;
        out.push(raw);
    }
    Ok(out)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod imp {
    use std::ffi::{c_int, c_void};
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::{Arc, Mutex};

    use super::validate_argnums;
    use crate::array::{make_vector_array, unpack_vector_array};
    use crate::ffi;
    use crate::{Array, MlxError, MlxResult};

    type ClosureState<F> = Arc<Mutex<(Option<F>, Option<MlxError>)>>;

    unsafe extern "C" fn drop_closure_state<F>(ptr: *mut c_void) {
        if !ptr.is_null() {
            unsafe {
                drop(Box::from_raw(ptr as *mut ClosureState<F>));
            }
        }
    }

    fn read_input_arrays(vec: ffi::mlx_vector_array) -> MlxResult<Vec<Array>> {
        let len = unsafe { ffi::mlx_vector_array_size(vec) };
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let mut item = unsafe { ffi::mlx_array_new() };
            let rc = unsafe { ffi::mlx_vector_array_get(&mut item, vec, i) };
            if let Err(err) = ffi::check(rc, "mlx_vector_array_get") {
                if !item.ctx.is_null() {
                    unsafe {
                        let _ = ffi::mlx_array_free(item);
                    }
                }
                return Err(err);
            }
            let copied = Array::clone_from_borrowed(item);
            unsafe {
                let _ = ffi::mlx_array_free(item);
            }
            out.push(copied?);
        }
        Ok(out)
    }

    unsafe extern "C" fn closure_trampoline<F>(
        res: *mut ffi::mlx_vector_array,
        input: ffi::mlx_vector_array,
        payload: *mut c_void,
    ) -> c_int
    where
        F: FnMut(&[Array]) -> MlxResult<Vec<Array>>,
    {
        if payload.is_null() || res.is_null() {
            return 1;
        }
        let state = unsafe { &*(payload as *const ClosureState<F>) };
        let run = catch_unwind(AssertUnwindSafe(|| {
            let inputs = read_input_arrays(input)?;
            let mut guard = state.lock().map_err(|_| MlxError::Runtime {
                code: 1,
                message: "autograd closure mutex poisoned".into(),
            })?;
            let func = guard.0.as_mut().ok_or_else(|| MlxError::Runtime {
                code: 1,
                message: "autograd closure invoked after drop".into(),
            })?;
            func(&inputs)
        }));
        match run {
            Ok(Ok(outputs)) => {
                let vec = make_vector_array(&outputs);
                let rc = unsafe { ffi::mlx_vector_array_set(res, vec) };
                unsafe {
                    let _ = ffi::mlx_vector_array_free(vec);
                }
                if rc != 0 {
                    if let Ok(mut guard) = state.lock() {
                        guard.1 = Some(MlxError::Runtime {
                            code: rc,
                            message: "mlx_vector_array_set failed in autograd closure".into(),
                        });
                    }
                    return 1;
                }
                0
            }
            Ok(Err(err)) => {
                if let Ok(mut guard) = state.lock() {
                    guard.1 = Some(err);
                }
                1
            }
            Err(_) => {
                if let Ok(mut guard) = state.lock() {
                    guard.1 = Some(MlxError::Runtime {
                        code: 1,
                        message: "autograd closure panicked".into(),
                    });
                }
                1
            }
        }
    }

    struct ClosureGuard<F> {
        cls: ffi::mlx_closure,
        state: ClosureState<F>,
    }

    impl<F> Drop for ClosureGuard<F> {
        fn drop(&mut self) {
            if let Ok(mut guard) = self.state.lock() {
                // Ensure any borrowed references inside `F` are released before returning.
                let _ = guard.0.take();
            }
            if !self.cls.ctx.is_null() {
                unsafe {
                    let _ = ffi::mlx_closure_free(self.cls);
                }
            }
        }
    }

    fn make_closure<F>(f: F) -> MlxResult<ClosureGuard<F>>
    where
        F: FnMut(&[Array]) -> MlxResult<Vec<Array>>,
    {
        let state: ClosureState<F> = Arc::new(Mutex::new((Some(f), None)));
        let raw_payload = Box::into_raw(Box::new(Arc::clone(&state))) as *mut c_void;
        let cls = unsafe {
            ffi::mlx_closure_new_func_payload(
                Some(closure_trampoline::<F>),
                raw_payload,
                Some(drop_closure_state::<F>),
            )
        };
        if cls.ctx.is_null() {
            unsafe {
                drop(Box::from_raw(raw_payload as *mut ClosureState<F>));
            }
            return Err(MlxError::Runtime {
                code: 1,
                message: "mlx_closure_new_func_payload returned null".into(),
            });
        }
        Ok(ClosureGuard { cls, state })
    }

    fn take_closure_error<F>(state: &ClosureState<F>) -> Option<MlxError> {
        state.lock().ok().and_then(|mut g| g.1.take())
    }

    pub fn value_and_grad<F>(
        args: &[Array],
        argnums: &[usize],
        mut f: F,
    ) -> MlxResult<(Array, Vec<Array>)>
    where
        F: FnMut(&[Array]) -> MlxResult<Array>,
    {
        let c_argnums = validate_argnums(args.len(), argnums)?;
        ffi::ensure_error_handler();
        ffi::clear_last_error();

        let guard = make_closure(move |inputs: &[Array]| Ok(vec![f(inputs)?]))?;
        let mut vg = unsafe { ffi::mlx_closure_value_and_grad_new() };
        let rc = unsafe {
            ffi::mlx_value_and_grad(&mut vg, guard.cls, c_argnums.as_ptr(), c_argnums.len())
        };
        if let Err(err) = ffi::check(rc, "mlx_value_and_grad") {
            if !vg.ctx.is_null() {
                unsafe {
                    let _ = ffi::mlx_closure_value_and_grad_free(vg);
                }
            }
            return Err(take_closure_error(&guard.state).unwrap_or(err));
        }

        let in_vec = make_vector_array(args);
        let mut out_vals = unsafe { ffi::mlx_vector_array_new() };
        let mut out_grads = unsafe { ffi::mlx_vector_array_new() };
        let apply_rc = unsafe {
            ffi::mlx_closure_value_and_grad_apply(&mut out_vals, &mut out_grads, vg, in_vec)
        };
        unsafe {
            let _ = ffi::mlx_vector_array_free(in_vec);
            let _ = ffi::mlx_closure_value_and_grad_free(vg);
        }

        let result = (|| {
            if let Err(err) = ffi::check(apply_rc, "mlx_closure_value_and_grad_apply") {
                return Err(take_closure_error(&guard.state).unwrap_or(err));
            }
            if let Some(err) = take_closure_error(&guard.state) {
                return Err(err);
            }
            let mut vals = unpack_vector_array(out_vals)?;
            let grads = unpack_vector_array(out_grads)?;
            let loss = vals.pop().ok_or_else(|| MlxError::Runtime {
                code: 1,
                message: "value_and_grad produced empty value vector".into(),
            })?;
            Ok((loss, grads))
        })();

        unsafe {
            let _ = ffi::mlx_vector_array_free(out_vals);
            let _ = ffi::mlx_vector_array_free(out_grads);
        }
        result
    }

    pub fn vjp<F>(
        primals: &[Array],
        cotangents: &[Array],
        f: F,
    ) -> MlxResult<(Vec<Array>, Vec<Array>)>
    where
        F: FnMut(&[Array]) -> MlxResult<Vec<Array>>,
    {
        ffi::ensure_error_handler();
        ffi::clear_last_error();

        let guard = make_closure(f)?;
        let primals_vec = make_vector_array(primals);
        let cotangents_vec = make_vector_array(cotangents);
        let mut out_vals = unsafe { ffi::mlx_vector_array_new() };
        let mut out_vjps = unsafe { ffi::mlx_vector_array_new() };
        let rc = unsafe {
            ffi::mlx_vjp(
                &mut out_vals,
                &mut out_vjps,
                guard.cls,
                primals_vec,
                cotangents_vec,
            )
        };
        unsafe {
            let _ = ffi::mlx_vector_array_free(primals_vec);
            let _ = ffi::mlx_vector_array_free(cotangents_vec);
        }

        let result = (|| {
            if let Err(err) = ffi::check(rc, "mlx_vjp") {
                return Err(take_closure_error(&guard.state).unwrap_or(err));
            }
            if let Some(err) = take_closure_error(&guard.state) {
                return Err(err);
            }
            Ok((
                unpack_vector_array(out_vals)?,
                unpack_vector_array(out_vjps)?,
            ))
        })();

        unsafe {
            let _ = ffi::mlx_vector_array_free(out_vals);
            let _ = ffi::mlx_vector_array_free(out_vjps);
        }
        result
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
mod imp {
    use super::validate_argnums;
    use crate::{Array, MlxError, MlxResult};

    pub fn value_and_grad<F>(
        args: &[Array],
        argnums: &[usize],
        _f: F,
    ) -> MlxResult<(Array, Vec<Array>)>
    where
        F: FnMut(&[Array]) -> MlxResult<Array>,
    {
        let _ = validate_argnums(args.len(), argnums)?;
        Err(MlxError::UnsupportedPlatform(std::env::consts::OS))
    }

    pub fn vjp<F>(
        _primals: &[Array],
        _cotangents: &[Array],
        _f: F,
    ) -> MlxResult<(Vec<Array>, Vec<Array>)>
    where
        F: FnMut(&[Array]) -> MlxResult<Vec<Array>>,
    {
        Err(MlxError::UnsupportedPlatform(std::env::consts::OS))
    }
}

pub use imp::{value_and_grad, vjp};

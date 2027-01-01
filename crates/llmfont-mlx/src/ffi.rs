//! Direct `mlx-c 0.8.0_3` (MLX 0.33.0) C FFI bindings.
//! Every signature matches `/opt/homebrew/opt/mlx-c/include/mlx/c/*.h` verbatim.

use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::Once;

use crate::error::is_memory_pressure_message;
use crate::{DType, MlxError, MlxResult};

pub const MLX_DEVICE_CPU: c_int = 0;
pub const MLX_DEVICE_GPU: c_int = 1;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_string {
    pub ctx: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_device {
    pub ctx: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_stream {
    pub ctx: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_array {
    pub ctx: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_vector_array {
    pub ctx: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_closure {
    pub ctx: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_closure_value_and_grad {
    pub ctx: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct mlx_optional_float {
    pub value: f32,
    pub has_value: bool,
}

pub const NULL_ARRAY: mlx_array = mlx_array {
    ctx: std::ptr::null_mut(),
};

pub fn dtype_to_c(dtype: DType) -> c_int {
    match dtype {
        DType::Bool => 0,
        DType::Uint8 => 1,
        DType::Uint16 => 2,
        DType::Uint32 => 3,
        DType::Uint64 => 4,
        DType::Int8 => 5,
        DType::Int16 => 6,
        DType::Int32 => 7,
        DType::Int64 => 8,
        DType::Float16 => 9,
        DType::Float32 => 10,
        DType::Float64 => 11,
        DType::BFloat16 => 12,
        DType::Complex64 => 13,
    }
}

pub fn dtype_from_c(raw: c_int) -> MlxResult<DType> {
    match raw {
        0 => Ok(DType::Bool),
        1 => Ok(DType::Uint8),
        2 => Ok(DType::Uint16),
        3 => Ok(DType::Uint32),
        4 => Ok(DType::Uint64),
        5 => Ok(DType::Int8),
        6 => Ok(DType::Int16),
        7 => Ok(DType::Int32),
        8 => Ok(DType::Int64),
        9 => Ok(DType::Float16),
        10 => Ok(DType::Float32),
        11 => Ok(DType::Float64),
        12 => Ok(DType::BFloat16),
        13 => Ok(DType::Complex64),
        other => Err(MlxError::Runtime {
            code: other,
            message: format!("unknown mlx_dtype discriminant: {other}"),
        }),
    }
}

type ErrorHandlerFn = Option<unsafe extern "C" fn(msg: *const c_char, data: *mut c_void)>;
type DtorFn = Option<unsafe extern "C" fn(data: *mut c_void)>;

thread_local! {
    static LAST_MLX_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
}

unsafe extern "C" fn mlx_error_callback(msg: *const c_char, _data: *mut c_void) {
    if msg.is_null() {
        return;
    }
    let text = unsafe { CStr::from_ptr(msg) }.to_string_lossy().into_owned();
    LAST_MLX_ERROR.with(|slot| {
        *slot.borrow_mut() = Some(text);
    });
}

static INIT_ERROR_HANDLER: Once = Once::new();

pub fn ensure_error_handler() {
    INIT_ERROR_HANDLER.call_once(|| unsafe {
        mlx_set_error_handler(Some(mlx_error_callback), std::ptr::null_mut(), None);
    });
}

pub fn check(code: c_int, context: &str) -> MlxResult<()> {
    if code == 0 {
        return Ok(());
    }
    let captured = LAST_MLX_ERROR.with(|slot| slot.borrow_mut().take());
    let message = match captured {
        Some(msg) if !msg.is_empty() => format!("{context}: {msg}"),
        _ => context.to_string(),
    };
    if is_memory_pressure_message(&message) {
        Err(MlxError::OutOfMemory { message })
    } else {
        Err(MlxError::Runtime { code, message })
    }
}

pub fn clear_last_error() {
    LAST_MLX_ERROR.with(|slot| {
        *slot.borrow_mut() = None;
    });
}

pub fn read_mlx_string(s: mlx_string) -> String {
    let ptr = unsafe { mlx_string_data(s) };
    let out = if ptr.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
    };
    unsafe {
        let _ = mlx_string_free(s);
    }
    out
}

unsafe extern "C" {
    // error.h
    pub fn mlx_set_error_handler(handler: ErrorHandlerFn, data: *mut c_void, dtor: DtorFn);

    // string.h
    pub fn mlx_string_new() -> mlx_string;
    pub fn mlx_string_data(str: mlx_string) -> *const c_char;
    pub fn mlx_string_free(str: mlx_string) -> c_int;

    // version.h
    pub fn mlx_version(str_: *mut mlx_string) -> c_int;

    // metal.h
    pub fn mlx_metal_is_available(res: *mut bool) -> c_int;
    pub fn mlx_metal_is_nax_available(res: *mut bool) -> c_int;

    // memory.h
    pub fn mlx_clear_cache() -> c_int;
    pub fn mlx_get_active_memory(res: *mut usize) -> c_int;
    pub fn mlx_get_cache_memory(res: *mut usize) -> c_int;
    pub fn mlx_get_memory_limit(res: *mut usize) -> c_int;
    pub fn mlx_get_peak_memory(res: *mut usize) -> c_int;
    pub fn mlx_reset_peak_memory() -> c_int;
    pub fn mlx_set_cache_limit(res: *mut usize, limit: usize) -> c_int;
    pub fn mlx_set_memory_limit(res: *mut usize, limit: usize) -> c_int;
    pub fn mlx_set_wired_limit(res: *mut usize, limit: usize) -> c_int;

    // device.h
    pub fn mlx_device_new() -> mlx_device;
    pub fn mlx_device_new_type(dtype: c_int, index: c_int) -> mlx_device;
    pub fn mlx_device_free(dev: mlx_device) -> c_int;
    pub fn mlx_device_get_index(index: *mut c_int, dev: mlx_device) -> c_int;
    pub fn mlx_device_get_type(dtype: *mut c_int, dev: mlx_device) -> c_int;
    pub fn mlx_get_default_device(dev: *mut mlx_device) -> c_int;
    pub fn mlx_set_default_device(dev: mlx_device) -> c_int;
    pub fn mlx_device_is_available(avail: *mut bool, dev: mlx_device) -> c_int;
    pub fn mlx_device_count(count: *mut c_int, dtype: c_int) -> c_int;

    // stream.h
    pub fn mlx_stream_new() -> mlx_stream;
    pub fn mlx_stream_new_device(dev: mlx_device) -> mlx_stream;
    pub fn mlx_stream_free(stream: mlx_stream) -> c_int;
    pub fn mlx_stream_get_device(dev: *mut mlx_device, stream: mlx_stream) -> c_int;
    pub fn mlx_stream_get_index(index: *mut c_int, stream: mlx_stream) -> c_int;
    pub fn mlx_synchronize(stream: mlx_stream) -> c_int;
    pub fn mlx_synchronize_default() -> c_int;
    pub fn mlx_get_default_stream(stream: *mut mlx_stream, dev: mlx_device) -> c_int;
    pub fn mlx_set_default_stream(stream: mlx_stream) -> c_int;
    pub fn mlx_default_cpu_stream_new() -> mlx_stream;
    pub fn mlx_default_gpu_stream_new() -> mlx_stream;

    // array.h
    pub fn mlx_array_new() -> mlx_array;
    pub fn mlx_array_free(arr: mlx_array) -> c_int;
    pub fn mlx_array_new_bool(val: bool) -> mlx_array;
    pub fn mlx_array_new_int(val: c_int) -> mlx_array;
    pub fn mlx_array_new_float32(val: f32) -> mlx_array;
    pub fn mlx_array_new_data(
        data: *const c_void,
        shape: *const c_int,
        dim: c_int,
        dtype: c_int,
    ) -> mlx_array;
    pub fn mlx_array_set(arr: *mut mlx_array, src: mlx_array) -> c_int;
    pub fn mlx_array_itemsize(arr: mlx_array) -> usize;
    pub fn mlx_array_size(arr: mlx_array) -> usize;
    pub fn mlx_array_nbytes(arr: mlx_array) -> usize;
    pub fn mlx_array_ndim(arr: mlx_array) -> usize;
    pub fn mlx_array_shape(arr: mlx_array) -> *const c_int;
    pub fn mlx_array_dtype(arr: mlx_array) -> c_int;
    pub fn mlx_array_eval(arr: mlx_array) -> c_int;
    pub fn mlx_array_item_bool(res: *mut bool, arr: mlx_array) -> c_int;
    pub fn mlx_array_item_int32(res: *mut i32, arr: mlx_array) -> c_int;
    pub fn mlx_array_item_float32(res: *mut f32, arr: mlx_array) -> c_int;
    pub fn mlx_array_data_bool(arr: mlx_array) -> *const bool;
    pub fn mlx_array_data_uint8(arr: mlx_array) -> *const u8;
    pub fn mlx_array_data_uint32(arr: mlx_array) -> *const u32;
    pub fn mlx_array_data_int32(arr: mlx_array) -> *const i32;
    pub fn mlx_array_data_int64(arr: mlx_array) -> *const i64;
    pub fn mlx_array_data_float32(arr: mlx_array) -> *const f32;
    pub fn mlx_array_data_float16(arr: mlx_array) -> *const u16;
    pub fn mlx_array_data_bfloat16(arr: mlx_array) -> *const u16;
    pub fn _mlx_array_is_row_contiguous(res: *mut bool, arr: mlx_array) -> c_int;

    // vector.h
    pub fn mlx_vector_array_new() -> mlx_vector_array;
    pub fn mlx_vector_array_new_data(data: *const mlx_array, size: usize) -> mlx_vector_array;
    pub fn mlx_vector_array_free(vec: mlx_vector_array) -> c_int;
    pub fn mlx_vector_array_size(vec: mlx_vector_array) -> usize;
    pub fn mlx_vector_array_get(res: *mut mlx_array, vec: mlx_vector_array, idx: usize) -> c_int;
    pub fn mlx_vector_array_set(vec: *mut mlx_vector_array, src: mlx_vector_array) -> c_int;

    // closure.h
    pub fn mlx_closure_new_func_payload(
        fun: Option<
            unsafe extern "C" fn(
                res: *mut mlx_vector_array,
                input: mlx_vector_array,
                payload: *mut c_void,
            ) -> c_int,
        >,
        payload: *mut c_void,
        dtor: DtorFn,
    ) -> mlx_closure;
    pub fn mlx_closure_free(cls: mlx_closure) -> c_int;
    pub fn mlx_closure_value_and_grad_new() -> mlx_closure_value_and_grad;
    pub fn mlx_closure_value_and_grad_free(cls: mlx_closure_value_and_grad) -> c_int;
    pub fn mlx_closure_value_and_grad_apply(
        res_0: *mut mlx_vector_array,
        res_1: *mut mlx_vector_array,
        cls: mlx_closure_value_and_grad,
        input: mlx_vector_array,
    ) -> c_int;

    // transforms.h
    pub fn mlx_eval(outputs: mlx_vector_array) -> c_int;
    pub fn mlx_async_eval(outputs: mlx_vector_array) -> c_int;
    pub fn mlx_value_and_grad(
        res: *mut mlx_closure_value_and_grad,
        fun: mlx_closure,
        argnums: *const c_int,
        argnums_num: usize,
    ) -> c_int;
    pub fn mlx_vjp(
        res_0: *mut mlx_vector_array,
        res_1: *mut mlx_vector_array,
        fun: mlx_closure,
        primals: mlx_vector_array,
        cotangents: mlx_vector_array,
    ) -> c_int;

    // ops.h
    pub fn mlx_abs(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_add(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_addmm(
        res: *mut mlx_array,
        c: mlx_array,
        a: mlx_array,
        b: mlx_array,
        alpha: f32,
        beta: f32,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_arange(
        res: *mut mlx_array,
        start: f64,
        stop: f64,
        step: f64,
        dtype: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_argmax(
        res: *mut mlx_array,
        a: mlx_array,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_argmax_axis(
        res: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_argmin(
        res: *mut mlx_array,
        a: mlx_array,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_argmin_axis(
        res: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_astype(
        res: *mut mlx_array,
        a: mlx_array,
        dtype: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_broadcast_to(
        res: *mut mlx_array,
        a: mlx_array,
        shape: *const c_int,
        shape_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_clip(
        res: *mut mlx_array,
        a: mlx_array,
        a_min: mlx_array,
        a_max: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_concatenate_axis(
        res: *mut mlx_array,
        arrays: mlx_vector_array,
        axis: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_contiguous(
        res: *mut mlx_array,
        a: mlx_array,
        allow_col_major: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_conv2d(
        res: *mut mlx_array,
        input: mlx_array,
        weight: mlx_array,
        stride_0: c_int,
        stride_1: c_int,
        padding_0: c_int,
        padding_1: c_int,
        dilation_0: c_int,
        dilation_1: c_int,
        groups: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_conv_transpose2d(
        res: *mut mlx_array,
        input: mlx_array,
        weight: mlx_array,
        stride_0: c_int,
        stride_1: c_int,
        padding_0: c_int,
        padding_1: c_int,
        dilation_0: c_int,
        dilation_1: c_int,
        output_padding_0: c_int,
        output_padding_1: c_int,
        groups: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_copy(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_cos(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_divide(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_equal(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_erf(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_exp(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_expand_dims(
        res: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_flatten(
        res: *mut mlx_array,
        a: mlx_array,
        start_axis: c_int,
        end_axis: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_full(
        res: *mut mlx_array,
        shape: *const c_int,
        shape_num: usize,
        vals: mlx_array,
        dtype: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_greater(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_greater_equal(
        res: *mut mlx_array,
        a: mlx_array,
        b: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_isinf(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_isnan(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_less(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_less_equal(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_log(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_logical_and(
        res: *mut mlx_array,
        a: mlx_array,
        b: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_logical_not(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_logical_or(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_logsumexp(
        res: *mut mlx_array,
        a: mlx_array,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_logsumexp_axis(
        res: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_matmul(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_max(res: *mut mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) -> c_int;
    pub fn mlx_max_axis(
        res: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_max_axes(
        res: *mut mlx_array,
        a: mlx_array,
        axes: *const c_int,
        axes_num: usize,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_maximum(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_mean(res: *mut mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) -> c_int;
    pub fn mlx_mean_axis(
        res: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_mean_axes(
        res: *mut mlx_array,
        a: mlx_array,
        axes: *const c_int,
        axes_num: usize,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_min(res: *mut mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) -> c_int;
    pub fn mlx_min_axis(
        res: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_min_axes(
        res: *mut mlx_array,
        a: mlx_array,
        axes: *const c_int,
        axes_num: usize,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_minimum(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_multiply(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_negative(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_not_equal(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_ones(
        res: *mut mlx_array,
        shape: *const c_int,
        shape_num: usize,
        dtype: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_pad(
        res: *mut mlx_array,
        a: mlx_array,
        axes: *const c_int,
        axes_num: usize,
        low_pad_size: *const c_int,
        low_pad_size_num: usize,
        high_pad_size: *const c_int,
        high_pad_size_num: usize,
        pad_value: mlx_array,
        mode: *const c_char,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_power(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_prod(res: *mut mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) -> c_int;
    pub fn mlx_prod_axis(
        res: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_repeat_axis(
        res: *mut mlx_array,
        arr: mlx_array,
        repeats: c_int,
        axis: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_reshape(
        res: *mut mlx_array,
        a: mlx_array,
        shape: *const c_int,
        shape_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_rsqrt(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_sigmoid(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_sin(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_slice(
        res: *mut mlx_array,
        a: mlx_array,
        start: *const c_int,
        start_num: usize,
        stop: *const c_int,
        stop_num: usize,
        strides: *const c_int,
        strides_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_slice_update(
        res: *mut mlx_array,
        src: mlx_array,
        update: mlx_array,
        start: *const c_int,
        start_num: usize,
        stop: *const c_int,
        stop_num: usize,
        strides: *const c_int,
        strides_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_softmax_axis(
        res: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        precise: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_split(
        res: *mut mlx_vector_array,
        a: mlx_array,
        num_splits: c_int,
        axis: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_sqrt(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_square(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_squeeze(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_squeeze_axis(
        res: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_stack_axis(
        res: *mut mlx_array,
        arrays: mlx_vector_array,
        axis: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_stop_gradient(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_subtract(res: *mut mlx_array, a: mlx_array, b: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_sum(res: *mut mlx_array, a: mlx_array, keepdims: bool, s: mlx_stream) -> c_int;
    pub fn mlx_sum_axis(
        res: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_sum_axes(
        res: *mut mlx_array,
        a: mlx_array,
        axes: *const c_int,
        axes_num: usize,
        keepdims: bool,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_swapaxes(
        res: *mut mlx_array,
        a: mlx_array,
        axis1: c_int,
        axis2: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_take_axis(
        res: *mut mlx_array,
        a: mlx_array,
        indices: mlx_array,
        axis: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_take_along_axis(
        res: *mut mlx_array,
        a: mlx_array,
        indices: mlx_array,
        axis: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_tanh(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_tile(
        res: *mut mlx_array,
        arr: mlx_array,
        reps: *const c_int,
        reps_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_transpose(res: *mut mlx_array, a: mlx_array, s: mlx_stream) -> c_int;
    pub fn mlx_transpose_axes(
        res: *mut mlx_array,
        a: mlx_array,
        axes: *const c_int,
        axes_num: usize,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_tril(res: *mut mlx_array, x: mlx_array, k: c_int, s: mlx_stream) -> c_int;
    pub fn mlx_triu(res: *mut mlx_array, x: mlx_array, k: c_int, s: mlx_stream) -> c_int;
    pub fn mlx_var(
        res: *mut mlx_array,
        a: mlx_array,
        keepdims: bool,
        ddof: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_var_axis(
        res: *mut mlx_array,
        a: mlx_array,
        axis: c_int,
        keepdims: bool,
        ddof: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_var_axes(
        res: *mut mlx_array,
        a: mlx_array,
        axes: *const c_int,
        axes_num: usize,
        keepdims: bool,
        ddof: c_int,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_where(
        res: *mut mlx_array,
        condition: mlx_array,
        x: mlx_array,
        y: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_zeros(
        res: *mut mlx_array,
        shape: *const c_int,
        shape_num: usize,
        dtype: c_int,
        s: mlx_stream,
    ) -> c_int;

    // fast.h
    pub fn mlx_fast_layer_norm(
        res: *mut mlx_array,
        x: mlx_array,
        weight: mlx_array,
        bias: mlx_array,
        eps: f32,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_fast_rms_norm(
        res: *mut mlx_array,
        x: mlx_array,
        weight: mlx_array,
        eps: f32,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_fast_rope(
        res: *mut mlx_array,
        x: mlx_array,
        dims: c_int,
        traditional: bool,
        base: mlx_optional_float,
        scale: f32,
        offset: c_int,
        freqs: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_fast_scaled_dot_product_attention(
        res: *mut mlx_array,
        queries: mlx_array,
        keys: mlx_array,
        values: mlx_array,
        scale: f32,
        window_size: c_int,
        mask_mode: *const c_char,
        mask_arr: mlx_array,
        sinks: mlx_array,
        force_fused: bool,
        s: mlx_stream,
    ) -> c_int;

    // random.h
    pub fn mlx_random_key(res: *mut mlx_array, seed: u64) -> c_int;
    pub fn mlx_random_split(
        res_0: *mut mlx_array,
        res_1: *mut mlx_array,
        key: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_random_normal(
        res: *mut mlx_array,
        shape: *const c_int,
        shape_num: usize,
        dtype: c_int,
        loc: f32,
        scale: f32,
        key: mlx_array,
        s: mlx_stream,
    ) -> c_int;
    pub fn mlx_random_uniform(
        res: *mut mlx_array,
        low: mlx_array,
        high: mlx_array,
        shape: *const c_int,
        shape_num: usize,
        dtype: c_int,
        key: mlx_array,
        s: mlx_stream,
    ) -> c_int;
}

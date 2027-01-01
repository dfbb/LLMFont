use crate::{DType, MlxError, MlxResult};

pub(crate) fn checked_numel(shape: &[usize]) -> MlxResult<usize> {
    shape.iter().try_fold(1usize, |acc, &dim| {
        acc.checked_mul(dim)
            .ok_or_else(|| MlxError::InvalidArgument(format!("shape overflow: {shape:?}")))
    })
}

pub(crate) fn shape_to_i32(shape: &[usize]) -> MlxResult<Vec<i32>> {
    shape
        .iter()
        .map(|&d| {
            i32::try_from(d)
                .map_err(|_| MlxError::InvalidArgument(format!("shape dim overflows i32: {d}")))
        })
        .collect()
}

fn validate_len(data_len: usize, shape: &[usize], dtype: DType) -> MlxResult<Vec<i32>> {
    let expected = checked_numel(shape)?;
    if data_len != expected {
        return Err(MlxError::InvalidArgument(format!(
            "{} buffer length mismatch: expected {expected} elements for shape {shape:?}, got {data_len}",
            dtype.name()
        )));
    }
    shape_to_i32(shape)
}

fn validate_raw_bytes(bytes: &[u8], shape: &[usize], dtype: DType) -> MlxResult<Vec<i32>> {
    let numel = checked_numel(shape)?;
    let expected = numel
        .checked_mul(dtype.size_bytes())
        .ok_or_else(|| MlxError::InvalidArgument(format!("byte length overflow for {shape:?}")))?;
    if bytes.len() != expected {
        return Err(MlxError::InvalidArgument(format!(
            "raw byte buffer length mismatch for {} {shape:?}: expected {expected} bytes, got {}",
            dtype.name(),
            bytes.len()
        )));
    }
    if dtype == DType::Bool {
        if let Some((idx, &b)) = bytes.iter().enumerate().find(|(_, &b)| b > 1) {
            return Err(MlxError::InvalidArgument(format!(
                "invalid BOOL byte {b:#04x} at offset {idx}; expected 0 or 1"
            )));
        }
    }
    shape_to_i32(shape)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod imp {
    use std::ffi::c_void;
    use std::sync::Arc;

    use half::{bf16, f16};

    use super::{validate_len, validate_raw_bytes};
    use crate::device::{current_default_stream, raw_stream};
    use crate::ffi;
    use crate::{DType, MlxError, MlxResult};

    pub(crate) struct RawArray(pub(crate) ffi::mlx_array);
    unsafe impl Send for RawArray {}
    unsafe impl Sync for RawArray {}

    impl Drop for RawArray {
        fn drop(&mut self) {
            if !self.0.ctx.is_null() {
                unsafe {
                    let _ = ffi::mlx_array_free(self.0);
                }
            }
        }
    }

    /// Reference-counted RAII wrapper over `mlx_array`.
    #[derive(Clone)]
    pub struct Array(Arc<RawArray>);

    impl std::fmt::Debug for Array {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("Array")
                .field("shape", &self.shape())
                .field("dtype", &self.dtype())
                .finish()
        }
    }

    impl Array {
        pub(crate) fn from_raw(raw: ffi::mlx_array) -> MlxResult<Self> {
            if raw.ctx.is_null() {
                return Err(MlxError::Runtime {
                    code: 1,
                    message: "mlx-c returned null array handle".into(),
                });
            }
            Ok(Self(Arc::new(RawArray(raw))))
        }

        /// Copies handle reference from a borrowed `mlx_array` (safe for vector elements).
        pub(crate) fn clone_from_borrowed(src: ffi::mlx_array) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let mut dst = unsafe { ffi::mlx_array_new() };
            let rc = unsafe { ffi::mlx_array_set(&mut dst, src) };
            if let Err(err) = ffi::check(rc, "mlx_array_set") {
                if !dst.ctx.is_null() {
                    unsafe {
                        let _ = ffi::mlx_array_free(dst);
                    }
                }
                return Err(err);
            }
            Self::from_raw(dst)
        }

        pub(crate) fn raw(&self) -> ffi::mlx_array {
            self.0 .0
        }

        pub(crate) fn from_data_ptr(
            data: *const c_void,
            shape: &[i32],
            dtype: DType,
        ) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            let ndim = i32::try_from(shape.len())
                .map_err(|_| MlxError::InvalidArgument("ndim overflows i32".into()))?;
            let raw =
                unsafe { ffi::mlx_array_new_data(data, shape.as_ptr(), ndim, ffi::dtype_to_c(dtype)) };
            Self::from_raw(raw)
        }

        pub fn from_raw_bytes(bytes: &[u8], shape: &[usize], dtype: DType) -> MlxResult<Self> {
            let dims = validate_raw_bytes(bytes, shape, dtype)?;
            Self::from_data_ptr(bytes.as_ptr() as *const c_void, &dims, dtype)
        }

        pub fn from_f32(data: &[f32], shape: &[usize]) -> MlxResult<Self> {
            let dims = validate_len(data.len(), shape, DType::Float32)?;
            Self::from_data_ptr(data.as_ptr() as *const c_void, &dims, DType::Float32)
        }

        pub fn from_f16(data: &[f16], shape: &[usize]) -> MlxResult<Self> {
            let dims = validate_len(data.len(), shape, DType::Float16)?;
            let bits: Vec<u16> = data.iter().map(|v| v.to_bits()).collect();
            Self::from_data_ptr(bits.as_ptr() as *const c_void, &dims, DType::Float16)
        }

        pub fn from_bf16(data: &[bf16], shape: &[usize]) -> MlxResult<Self> {
            let dims = validate_len(data.len(), shape, DType::BFloat16)?;
            let bits: Vec<u16> = data.iter().map(|v| v.to_bits()).collect();
            Self::from_data_ptr(bits.as_ptr() as *const c_void, &dims, DType::BFloat16)
        }

        pub fn from_i32(data: &[i32], shape: &[usize]) -> MlxResult<Self> {
            let dims = validate_len(data.len(), shape, DType::Int32)?;
            Self::from_data_ptr(data.as_ptr() as *const c_void, &dims, DType::Int32)
        }

        pub fn from_u32(data: &[u32], shape: &[usize]) -> MlxResult<Self> {
            let dims = validate_len(data.len(), shape, DType::Uint32)?;
            Self::from_data_ptr(data.as_ptr() as *const c_void, &dims, DType::Uint32)
        }

        pub fn from_i64(data: &[i64], shape: &[usize]) -> MlxResult<Self> {
            let dims = validate_len(data.len(), shape, DType::Int64)?;
            Self::from_data_ptr(data.as_ptr() as *const c_void, &dims, DType::Int64)
        }

        pub fn from_u8(data: &[u8], shape: &[usize]) -> MlxResult<Self> {
            let dims = validate_len(data.len(), shape, DType::Uint8)?;
            Self::from_data_ptr(data.as_ptr() as *const c_void, &dims, DType::Uint8)
        }

        pub fn from_bool(data: &[bool], shape: &[usize]) -> MlxResult<Self> {
            let dims = validate_len(data.len(), shape, DType::Bool)?;
            Self::from_data_ptr(data.as_ptr() as *const c_void, &dims, DType::Bool)
        }

        pub fn scalar_f32(val: f32) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            Self::from_raw(unsafe { ffi::mlx_array_new_float32(val) })
        }

        pub fn scalar_i32(val: i32) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            Self::from_raw(unsafe { ffi::mlx_array_new_int(val) })
        }

        pub fn scalar_bool(val: bool) -> MlxResult<Self> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            Self::from_raw(unsafe { ffi::mlx_array_new_bool(val) })
        }

        pub fn ndim(&self) -> usize {
            unsafe { ffi::mlx_array_ndim(self.raw()) }
        }

        pub fn size(&self) -> usize {
            unsafe { ffi::mlx_array_size(self.raw()) }
        }

        pub fn nbytes(&self) -> usize {
            unsafe { ffi::mlx_array_nbytes(self.raw()) }
        }

        pub fn itemsize(&self) -> usize {
            unsafe { ffi::mlx_array_itemsize(self.raw()) }
        }

        pub fn shape(&self) -> Vec<usize> {
            let ndim = self.ndim();
            if ndim == 0 {
                return Vec::new();
            }
            let ptr = unsafe { ffi::mlx_array_shape(self.raw()) };
            if ptr.is_null() {
                return Vec::new();
            }
            let slice = unsafe { std::slice::from_raw_parts(ptr, ndim) };
            slice.iter().map(|&d| d as usize).collect()
        }

        pub fn dtype(&self) -> DType {
            let raw = unsafe { ffi::mlx_array_dtype(self.raw()) };
            ffi::dtype_from_c(raw).unwrap_or(DType::Float32)
        }

        pub fn eval(&self) -> MlxResult<()> {
            ffi::ensure_error_handler();
            ffi::clear_last_error();
            unsafe { ffi::check(ffi::mlx_array_eval(self.raw()), "mlx_array_eval") }
        }

        fn ensure_row_contiguous_eval(&self) -> MlxResult<Array> {
            self.eval()?;
            let mut is_contig = false;
            let rc = unsafe { ffi::_mlx_array_is_row_contiguous(&mut is_contig, self.raw()) };
            if rc == 0 && is_contig {
                return Ok(self.clone());
            }
            let s = current_default_stream()?;
            let mut out = unsafe { ffi::mlx_array_new() };
            let rc = unsafe { ffi::mlx_contiguous(&mut out, self.raw(), false, raw_stream(&s)) };
            if let Err(err) = ffi::check(rc, "mlx_contiguous") {
                if !out.ctx.is_null() {
                    unsafe {
                        let _ = ffi::mlx_array_free(out);
                    }
                }
                return Err(err);
            }
            let arr = Self::from_raw(out)?;
            arr.eval()?;
            Ok(arr)
        }

        fn expect_dtype(&self, expected: DType) -> MlxResult<()> {
            let actual = self.dtype();
            if actual != expected {
                return Err(MlxError::DTypeMismatch { expected, actual });
            }
            Ok(())
        }

        fn copy_slice<T: Copy>(
            &self,
            expected: DType,
            get_ptr: unsafe extern "C" fn(ffi::mlx_array) -> *const T,
        ) -> MlxResult<Vec<T>> {
            self.expect_dtype(expected)?;
            let arr = self.ensure_row_contiguous_eval()?;
            let len = arr.size();
            if len == 0 {
                return Ok(Vec::new());
            }
            let ptr = unsafe { get_ptr(arr.raw()) };
            if ptr.is_null() {
                return Err(MlxError::Runtime {
                    code: 1,
                    message: format!("mlx_array_data_{} returned null", expected.name()),
                });
            }
            Ok(unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec())
        }

        pub fn to_vec_f32(&self) -> MlxResult<Vec<f32>> {
            self.copy_slice(DType::Float32, ffi::mlx_array_data_float32)
        }

        pub fn to_vec_f16(&self) -> MlxResult<Vec<f16>> {
            let bits = self.copy_slice(DType::Float16, ffi::mlx_array_data_float16)?;
            Ok(bits.into_iter().map(f16::from_bits).collect())
        }

        pub fn to_vec_bf16(&self) -> MlxResult<Vec<bf16>> {
            let bits = self.copy_slice(DType::BFloat16, ffi::mlx_array_data_bfloat16)?;
            Ok(bits.into_iter().map(bf16::from_bits).collect())
        }

        pub fn to_vec_i32(&self) -> MlxResult<Vec<i32>> {
            self.copy_slice(DType::Int32, ffi::mlx_array_data_int32)
        }

        pub fn to_vec_u32(&self) -> MlxResult<Vec<u32>> {
            self.copy_slice(DType::Uint32, ffi::mlx_array_data_uint32)
        }

        pub fn to_vec_i64(&self) -> MlxResult<Vec<i64>> {
            self.copy_slice(DType::Int64, ffi::mlx_array_data_int64)
        }

        pub fn to_vec_u8(&self) -> MlxResult<Vec<u8>> {
            self.copy_slice(DType::Uint8, ffi::mlx_array_data_uint8)
        }

        pub fn to_vec_bool(&self) -> MlxResult<Vec<bool>> {
            self.expect_dtype(DType::Bool)?;
            let arr = self.ensure_row_contiguous_eval()?;
            let len = arr.size();
            if len == 0 {
                return Ok(Vec::new());
            }
            let ptr = unsafe { ffi::mlx_array_data_bool(arr.raw()) } as *const u8;
            if ptr.is_null() {
                return Err(MlxError::Runtime {
                    code: 1,
                    message: "mlx_array_data_bool returned null".into(),
                });
            }
            let raw = unsafe { std::slice::from_raw_parts(ptr, len) };
            Ok(raw.iter().map(|&b| b != 0).collect())
        }

        pub fn item_f32(&self) -> MlxResult<f32> {
            self.eval()?;
            let mut val = 0.0f32;
            unsafe {
                ffi::check(
                    ffi::mlx_array_item_float32(&mut val, self.raw()),
                    "mlx_array_item_float32",
                )?;
            }
            Ok(val)
        }

        pub fn item_i32(&self) -> MlxResult<i32> {
            self.eval()?;
            let mut val = 0i32;
            unsafe {
                ffi::check(
                    ffi::mlx_array_item_int32(&mut val, self.raw()),
                    "mlx_array_item_int32",
                )?;
            }
            Ok(val)
        }

        pub fn item_bool(&self) -> MlxResult<bool> {
            self.eval()?;
            let mut raw = 0u8;
            unsafe {
                ffi::check(
                    ffi::mlx_array_item_bool((&mut raw as *mut u8).cast::<bool>(), self.raw()),
                    "mlx_array_item_bool",
                )?;
            }
            Ok(raw != 0)
        }
    }

    pub(crate) fn make_vector_array(arrays: &[Array]) -> ffi::mlx_vector_array {
        let raw: Vec<ffi::mlx_array> = arrays.iter().map(Array::raw).collect();
        unsafe { ffi::mlx_vector_array_new_data(raw.as_ptr(), raw.len()) }
    }

    pub(crate) fn unpack_vector_array(vec: ffi::mlx_vector_array) -> MlxResult<Vec<Array>> {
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
            out.push(Array::from_raw(item)?);
        }
        Ok(out)
    }

    pub fn eval_all(arrays: &[Array]) -> MlxResult<()> {
        if arrays.is_empty() {
            return Ok(());
        }
        ffi::ensure_error_handler();
        ffi::clear_last_error();
        let vec = make_vector_array(arrays);
        let rc = unsafe { ffi::mlx_eval(vec) };
        unsafe {
            let _ = ffi::mlx_vector_array_free(vec);
        }
        ffi::check(rc, "mlx_eval")
    }

    pub fn async_eval_all(arrays: &[Array]) -> MlxResult<()> {
        if arrays.is_empty() {
            return Ok(());
        }
        ffi::ensure_error_handler();
        ffi::clear_last_error();
        let vec = make_vector_array(arrays);
        let rc = unsafe { ffi::mlx_async_eval(vec) };
        unsafe {
            let _ = ffi::mlx_vector_array_free(vec);
        }
        ffi::check(rc, "mlx_async_eval")
    }
}

#[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
mod imp {
    use half::{bf16, f16};

    use super::{validate_len, validate_raw_bytes};
    use crate::{DType, MlxError, MlxResult};

    fn unsupported() -> MlxError {
        MlxError::UnsupportedPlatform(std::env::consts::OS)
    }

    #[derive(Clone, Debug)]
    pub struct Array;

    impl Array {
        pub fn from_raw_bytes(bytes: &[u8], shape: &[usize], dtype: DType) -> MlxResult<Self> {
            let _ = validate_raw_bytes(bytes, shape, dtype)?;
            Err(unsupported())
        }
        pub fn from_f32(data: &[f32], shape: &[usize]) -> MlxResult<Self> {
            let _ = validate_len(data.len(), shape, DType::Float32)?;
            Err(unsupported())
        }
        pub fn from_f16(data: &[f16], shape: &[usize]) -> MlxResult<Self> {
            let _ = validate_len(data.len(), shape, DType::Float16)?;
            Err(unsupported())
        }
        pub fn from_bf16(data: &[bf16], shape: &[usize]) -> MlxResult<Self> {
            let _ = validate_len(data.len(), shape, DType::BFloat16)?;
            Err(unsupported())
        }
        pub fn from_i32(data: &[i32], shape: &[usize]) -> MlxResult<Self> {
            let _ = validate_len(data.len(), shape, DType::Int32)?;
            Err(unsupported())
        }
        pub fn from_u32(data: &[u32], shape: &[usize]) -> MlxResult<Self> {
            let _ = validate_len(data.len(), shape, DType::Uint32)?;
            Err(unsupported())
        }
        pub fn from_i64(data: &[i64], shape: &[usize]) -> MlxResult<Self> {
            let _ = validate_len(data.len(), shape, DType::Int64)?;
            Err(unsupported())
        }
        pub fn from_u8(data: &[u8], shape: &[usize]) -> MlxResult<Self> {
            let _ = validate_len(data.len(), shape, DType::Uint8)?;
            Err(unsupported())
        }
        pub fn from_bool(data: &[bool], shape: &[usize]) -> MlxResult<Self> {
            let _ = validate_len(data.len(), shape, DType::Bool)?;
            Err(unsupported())
        }
        pub fn scalar_f32(_val: f32) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn scalar_i32(_val: i32) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn scalar_bool(_val: bool) -> MlxResult<Self> {
            Err(unsupported())
        }
        pub fn ndim(&self) -> usize {
            0
        }
        pub fn size(&self) -> usize {
            0
        }
        pub fn nbytes(&self) -> usize {
            0
        }
        pub fn itemsize(&self) -> usize {
            0
        }
        pub fn shape(&self) -> Vec<usize> {
            Vec::new()
        }
        pub fn dtype(&self) -> DType {
            DType::Float32
        }
        pub fn eval(&self) -> MlxResult<()> {
            Err(unsupported())
        }
        pub fn to_vec_f32(&self) -> MlxResult<Vec<f32>> {
            Err(unsupported())
        }
        pub fn to_vec_f16(&self) -> MlxResult<Vec<f16>> {
            Err(unsupported())
        }
        pub fn to_vec_bf16(&self) -> MlxResult<Vec<bf16>> {
            Err(unsupported())
        }
        pub fn to_vec_i32(&self) -> MlxResult<Vec<i32>> {
            Err(unsupported())
        }
        pub fn to_vec_u32(&self) -> MlxResult<Vec<u32>> {
            Err(unsupported())
        }
        pub fn to_vec_i64(&self) -> MlxResult<Vec<i64>> {
            Err(unsupported())
        }
        pub fn to_vec_u8(&self) -> MlxResult<Vec<u8>> {
            Err(unsupported())
        }
        pub fn to_vec_bool(&self) -> MlxResult<Vec<bool>> {
            Err(unsupported())
        }
        pub fn item_f32(&self) -> MlxResult<f32> {
            Err(unsupported())
        }
        pub fn item_i32(&self) -> MlxResult<i32> {
            Err(unsupported())
        }
        pub fn item_bool(&self) -> MlxResult<bool> {
            Err(unsupported())
        }
    }

    pub fn eval_all(_arrays: &[Array]) -> MlxResult<()> {
        Err(unsupported())
    }

    pub fn async_eval_all(_arrays: &[Array]) -> MlxResult<()> {
        Err(unsupported())
    }
}

pub use imp::{async_eval_all, eval_all, Array};

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub(crate) use imp::{make_vector_array, unpack_vector_array};

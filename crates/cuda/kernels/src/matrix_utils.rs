//! FFI for matrix transposition and repeated-row expansion.
//!
//! Implemented in cuda/matrix_utils.cu. The repr(C) DeviceCompressedMatrixRef_
//! view shares its binary layout with the CUDA struct in matrix.cuh.
use std::ffi::c_void;

use crate::{cudart::binding::cudaStream_t, matrix::DeviceCompressedMatrixRef_};

extern "C" {
    /// Transpose an out-of-place base-field matrix.
    ///
    /// # Safety
    /// Input and output are nonoverlapping device buffers of `num_rows * num_cols`
    /// KoalaBear base elements; the dimensions must fit the native indexing domain.
    /// All device storage must be aligned, on the stream device, and remain live through
    /// stream completion. Outputs require exclusive writable capacity; launches do not synchronize.
    pub fn transpose_outplace_cuda(
        input: *const c_void,
        output: *mut c_void,
        num_rows: usize,
        num_cols: usize,
        stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;

    /// Materialize compressed columns and repeat them for the evaluation blowup.
    ///
    /// # Safety
    /// `input.ptr` follows the compressed matrix descriptor, including any retained
    /// padding row. Output capacity is `input.num_poly * 2^input.log_n * repeat_times`
    /// base elements and does not overlap input. Dimensions must fit native indexing.
    /// All device storage must be aligned, on the stream device, and remain live through
    /// stream completion. Outputs require exclusive writable capacity; launches do not synchronize.
    pub fn batch_repeat_outplace_cuda(
        input: DeviceCompressedMatrixRef_,
        output: *mut c_void,
        repeat_times: u32,
        stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
}

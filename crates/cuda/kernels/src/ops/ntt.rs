//! Reed-Solomon encoding helpers; the NTT dispatcher is crate::ntt_mle.
//!
//! Scalar commitments map encoded component columns directly to leaf columns.
use std::ffi::c_void;

use crate::cudart::binding::cudaStream_t;

extern "C" {
    /// Scatter the five base limbs of an extension polynomial into columns.
    ///
    /// # Safety
    /// `src` reads `height` device QuinticExt values; `output` writes
    /// `5 * height` base elements. Source and output must not overlap;
    /// all dimension products must fit u32. `height` describes the supplied evaluation rows.
    /// All device storage must be aligned, on the stream device, and remain live through
    /// stream completion. Outputs require exclusive writable capacity; launches do not synchronize.
    pub fn flatten_ext_columns_cuda(
        src: *const c_void,
        output: *mut c_void,
        height: u32,
        cuda_stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
}

// Map encoded Ext5 component columns directly to retained Merkle leaves.
extern "C" {
    /// Transpose encoded components into `(lane * 5 + component, row)` columns.
    ///
    /// # Safety
    /// Input and output each hold `5 * 2^log_n` base elements in disjoint buffers.
    /// log_row_width <= log_n; lengths describe the branch-local encoded interval.
    /// Dimension products and shifts must fit the native u32 indexing domain.
    /// All device storage must be aligned, on the stream device, and remain live through
    /// stream completion. Outputs require exclusive writable capacity; launches do not synchronize.
    pub fn encoded_ext5_leaves_cuda(
        inputs: *const c_void,
        outputs: *mut c_void,
        log_n: u32,
        log_row_width: u32,
        cuda_stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
}

//! Stacked commitment materialization and retained reduction operators.
//!
//! Build committed base SOA, residual Q matrices and factorized Ext pairs;
//! accumulate factored contributions into the combined evaluations.

use std::ffi::c_void;

use crate::cudart::binding::cudaStream_t;

extern "C" {
    /// Layout slots are disjoint; descriptors and original columns survive stream completion.
    pub fn stacked_original_columns_cuda(
        columns: *const c_void,
        sources: *const c_void,
        count: u32,
        log_height: u32,
        width: u32,
        output: *mut c_void,
        stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
}

/// POD source descriptor matching CUDA StackedSource_, with repr(C) u32 fields.
/// Field order must match cuda/open/stack.cu::StackedSource_.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct StackedSourceCuda {
    pub stacked_col: u32,
    pub slot: u32,
    pub selector_bits: u32,
}

/// repr(C) descriptor matching CUDA MergedSource_.
/// The host merges flattened extension-limb coefficients before upload;
/// destinations must be nonoverlapping within each (stacked_col,slot) group, avoiding atomic
/// writes. coeff holds five base-field representation limbs matching CUDA QuinticExt::bases.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct MergedSourceCuda {
    pub coeff: [u32; 5],
    pub selector_bits: u32,
    pub slot: u32,
    pub stacked_col: u32,
}

/// One `(selector_bits, slot)` group in the factorized opening planner.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FactorGroupCuda {
    pub source_offset: u32,
    pub source_count: u32,
    pub selector_bits: u32,
    pub slot: u32,
}

/// One physical stacked column and its transcript-derived coefficient.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FactorSourceCuda {
    pub coeff: [u32; 5],
    pub stacked_col: u32,
}

cuda_layout!(StackedSourceCuda, 12, 4, stacked_col: 0, slot: 4, selector_bits: 8);
cuda_layout!(MergedSourceCuda, 32, 4, coeff: 0, selector_bits: 20, slot: 24, stacked_col: 28);
cuda_layout!(
    FactorGroupCuda, 16, 4,
    source_offset: 0, source_count: 4, selector_bits: 8, slot: 12,
);
cuda_layout!(FactorSourceCuda, 24, 4, coeff: 0, stacked_col: 20);

extern "C" {
    /// Build `(R_group, selector * eq_group)` as two Ext column-major matrices.
    /// # Safety
    /// groups and sources are device FactorGroupCuda/FactorSourceCuda arrays with valid
    /// source ranges and physical column indices. base_soa holds column_count columns
    /// starting at first_column. Contiguous ranges start at zero: the first call writes F/Q,
    /// later calls accumulate F and preserve Q. Prefix offsets/sizes index
    /// eq_prefix_data in extension elements. f_out and q_out are disjoint extension
    /// column-major buffers of stack_height * num_groups elements.
    /// All device allocations use the stream device and native KoalaBear/QuinticExt layouts.
    /// Keep them alive, inputs unchanged and outputs exclusive until queued work completes.
    pub fn build_factorized_pair_cuda(
        groups: *const c_void,
        num_groups: u32,
        sources: *const c_void,
        base_soa: *const c_void,
        eq_prefix_data: *const c_void,
        eq_offsets: *const c_void,
        eq_sizes: *const c_void,
        f_out: *mut c_void,
        q_out: *mut c_void,
        stack_height: u32,
        first_column: u32,
        column_count: u32,
        stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
}

// Construct Q on the device without uploading the full matrix.
// sources: premerged device MergedSourceCuda descriptors with nonconflicting destinations.
// eq_prefix_data: concatenated device QuinticExt prefix tables for all used selector-bit counts.
// eq_offsets/eq_sizes: device unsigned[stack_log_height+1] tables of element offsets and lengths.
// q_matrix_out: device QuinticExt[stack_height*width] in column order.
extern "C" {
    /// # Safety
    /// sources contains num_sources device MergedSourceCuda descriptors with nonoverlapping
    /// destinations. eq_offsets/eq_sizes have stack_log_height + 1 u32 entries indexing
    /// the device extension prefix tables. q_matrix_out is a prezeroed, disjoint extension
    /// buffer of stack_height * width elements; all descriptor indices must be in bounds.
    /// All device allocations use the stream device and native KoalaBear/QuinticExt layouts.
    /// Keep them alive, inputs unchanged and outputs exclusive until queued work completes.
    pub fn build_q_matrix_cuda(
        sources: *const c_void, // Device MergedSourceCuda array.
        num_sources: u32,
        eq_prefix_data: *const c_void, // Concatenated device QuinticExt prefix tables.
        eq_offsets: *const c_void,     // device: unsigned[stack_log_height+1]
        eq_sizes: *const c_void,       // device: unsigned[stack_log_height+1]
        q_matrix_out: *mut c_void,     // device: QuinticExt[stack_height*width]
        stack_height: u32,
        width: u32,
        stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
}

extern "C" {
    pub fn stacked_base_dot_cuda(
        column: *const c_void,
        eq: *const c_void,
        partials: *mut c_void,
        n: u32,
        width: u32,
        stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
}

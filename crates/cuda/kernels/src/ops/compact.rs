//! Compact physical-column packing and query gathering. Sources retain original
//! row coordinates, compressed padding and explicit extension coefficient strides.

use crate::cudart::binding::{cudaError_t, cudaStream_t};
use std::ffi::c_void;

/// Maximum lanes of the trusted Compact geometries (Core and Apex).
pub const MAX_COMPACT_LANES: usize = 32;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct CompactColumn {
    pub lane: [*const c_void; MAX_COMPACT_LANES],
    /// Low 30 bits are the element stride; high bits tag canonical u8/u16 planes.
    /// Tag zero retains the ordinary field/coefficient representation.
    pub row_stride: [u32; MAX_COMPACT_LANES],
    pub true_height: [u32; MAX_COMPACT_LANES],
    pub prefix_bits: u32,
    pub tail_bits: u32,
    pub suffix: u32,
}
const _: () = {
    assert!(std::mem::size_of::<CompactColumn>() == 528);
    assert!(std::mem::offset_of!(CompactColumn, prefix_bits) == 512);
};
extern "C" {
    /// Add each original-source row once at its final-table anchor
    /// `row << (aggregate_bits - source_bits)`. Existing anchors are initialized.
    /// All descriptors, sources and weights remain live through stream completion.
    pub fn compact_accumulate_columns(
        columns: *const CompactColumn,
        weights: *const c_void,
        aggregate: *mut c_void,
        source_bits: u32,
        aggregate_bits: u32,
        count: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    /// Lift initialized source-height anchors to target-height anchors in the
    /// same final table. Source anchors remain untouched throughout this launch.
    /// Requires `source_bits < target_bits <= aggregate_bits` on the same stream.
    pub fn compact_lift_anchors(
        aggregate: *mut c_void,
        source_bits: u32,
        target_bits: u32,
        aggregate_bits: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    /// Borrow source columns and descriptor buffers through completion; output
    /// holds `count * 2^log_n` field words and does not alias a source.
    pub fn compact_pack_columns(
        columns: *const CompactColumn,
        out: *mut c_void,
        log_n: u32,
        count: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    /// Evaluate all row lanes of each scalar column against the short EQ table.
    pub fn compact_stride_dot(
        columns: *const c_void,
        eq: *const c_void,
        partial: *mut c_void,
        rows: u32,
        scalar_width: u32,
        stride_bits: u32,
        high_p: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    /// Gather `column_count` columns at the storage rows named by `queries`.
    /// Input columns are `column_stride` elements apart, with no power-of-two
    /// requirement. A zero `row_width` selects column-major output with `query_count`
    /// rows. Otherwise `row_width` is the row-major output stride. Both layouts
    /// start at `first_column`.
    pub fn compact_gather_columns(
        tile: *const c_void,
        queries: *const u32,
        rows: *mut c_void,
        column_stride: usize,
        column_count: u32,
        query_count: u32,
        row_width: u32,
        first_column: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
}

//! Native terminal vectors and matrix readers.
//! All pointer owners survive the supplied stream's real completion, including errors.
use crate::{
    cudart::binding::{cudaError_t, cudaStream_t},
    matrix::MatrixRead,
};
use std::ffi::c_void;
/// Immutable typed leaf spans borrowed by the first GKR operations.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct TerminalSource {
    pub spans: *const c_void,
    pub count: u32,
}
impl TerminalSource {
    pub const EMPTY: Self = Self { spans: std::ptr::null(), count: 0 };
}

/// One range of typed native leaves, addressed relative to a compute window.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct NativeLeafSpan<E> {
    pub end: u32,
    pub kind: u32,
    pub scalar: u32,
    pub dictionary_len: u32,
    pub literal_stride: u32,
    pub repeated: [E; 2],
    pub multiplicity: *const c_void,
    pub addresses: *const u32,
    pub dictionary: *const E,
    pub denominators: *const E,
}

/// Dense or constant rows in an absolute-order tile.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GkrSpan<E> {
    pub end: u32,
    pub stride: u32,
    pub values: *const E,
    pub constant: [E; 4],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GkrRows<E> {
    pub leaves: TerminalSource,
    pub spans: *const GkrSpan<E>,
    pub values: *const E,
    pub count: u32,
    pub packed: u32,
    pub stride: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct GkrParentSpan {
    pub end: u32,
    pub first_pair: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct AuxiliarySite {
    pub offset: u32,
    /// Local, activation, counter, or paired typed site.
    pub kind: u32,
    pub activation: u32,
    pub negative: u32,
    pub maximum: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct AuxiliaryBatch {
    pub first: u32,
    pub count: u32,
    pub fingerprint: u32,
    pub fingerprints: u32,
    pub count_sites: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BasisClock<E> {
    pub start: u32,
    pub bound_bits: u32,
    pub low: E,
    pub high: E,
    pub carry: E,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FoldColumn {
    pub bits: usize,
    pub dense: u32,
    pub origin: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct FoldJob {
    pub input: usize,
    pub offset: usize,
    pub first_block: u32,
    pub cells: u32,
    pub in_active: u32,
    pub in_stride: u32,
    pub out_active: u32,
    pub out_stride: u32,
    pub padded: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct BooleanFoldView {
    pub columns: *const FoldColumn,
    pub table: *const c_void,
    pub stored: u32,
    pub group: u32,
}

/// Original columns at the current row point. Before the Ext5 allocation,
/// `replay` folds the first low bit directly from the packed originals.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BasisRead<E> {
    pub main: MatrixRead,
    pub prep: MatrixRead,
    pub extra: MatrixRead,
    pub main_width: u32,
    pub prep_width: u32,
    pub mode: u32, // 0 raw, 1 replay, 2 limb-major folds, 3 projected affine rows
    pub replay: E,
    pub clock: BasisClock<E>,
    pub boolean: BooleanFoldView,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BasisAffine<E> {
    pub basis: BasisRead<E>,
    pub terms: *const c_void,
    pub offsets: *const u32,
    pub constants: *const c_void,
    pub start: u32,
    pub projected: *const E,
    pub projected_columns: *const u32,
    pub projected_stride: u32,
    pub projected_active: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BasisTrack<E> {
    pub input: BasisAffine<E>,
    pub eq: *const c_void,
    pub out: *mut c_void,
    pub pad_mass: E,
    pub form: u32,
    pub live: u32,
    pub pad_repeat: u32,
    pub pairs: u32,
    pub stripes: u32,
    pub first_block: u32,
    pub end_block: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct GkrAddressWindow {
    pub codes: *const u32,
    pub len: u32,
    pub mask_offset: u32,
}

#[repr(C)]
pub struct LinearWeight<E> {
    pub prefix: *const c_void,
    pub selector: E,
    pub same: E,
    pub edge: E,
    pub mode: u32,
    pub offset: u32,
}

unsafe extern "C" {
    pub fn terminal_replay_project_cuda(
        src: MatrixRead,
        out: *mut c_void,
        pairs: u32,
        cols: u32,
        points: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_auxiliary_witness_cuda(
        factors: MatrixRead,
        base: MatrixRead,
        columns: *const u32,
        sites: *const AuxiliarySite,
        batches: *const AuxiliaryBatch,
        width: u32,
        colors: u32,
        rows: u32,
        padding: u32,
        pitch: u32,
        output: *mut c_void,
        partials: *mut c_void,
        counts: *mut u64,
        error: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_xor_auxiliary_witness_cuda(
        factors: MatrixRead,
        main: MatrixRead,
        addresses: *const [u32; 3],
        bytes: *const c_void,
        dictionary: *const c_void,
        first: u32,
        rows: u32,
        padding: u32,
        width: u32,
        pitch: u32,
        output: *mut c_void,
        partials: *mut c_void,
        error: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_auxiliary_round_fused_cuda(
        factors: *const BasisAffine<prover_core::protocol::Challenge>,
        inverses: MatrixRead,
        sites: *const AuxiliarySite,
        batches: *const AuxiliaryBatch,
        inverse_weights: *const c_void,
        sum_weights: *const c_void,
        count_weights: *const c_void,
        eq: *const c_void,
        pairs: u32,
        points: u32,
        skip: u32,
        width: u32,
        batch_start: u32,
        batch_count: u32,
        four_affine: bool,
        blocks_x: u32,
        pad_eq_mass: *const c_void,
        pad_repeat: u32,
        partial: *mut c_void,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_auxiliary_fold_window_cuda(
        input: MatrixRead,
        output: *mut c_void,
        rows: u32,
        pitch: u32,
        width: u32,
        start: u32,
        challenge: *const c_void,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_mix_round_cuda(
        input: *const c_void,
        layout: *const u32,
        coefficients: *const c_void,
        output: *mut c_void,
        lanes: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_auxiliary_copy_cuda(
        input: MatrixRead,
        output: *mut c_void,
        rows: u32,
        width: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_fold_raw_to_ext_cuda(
        src: MatrixRead,
        out: *mut c_void,
        out_active: u32,
        out_stride: u32,
        columns: u32,
        padded: bool,
        host_r: *const c_void,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_quarter_fold_raw_to_ext_cuda(
        src: MatrixRead,
        out: *mut c_void,
        directory: *const FoldColumn,
        out_active: u32,
        out_stride: u32,
        columns: u32,
        padded: bool,
        host_weights: *const c_void,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_fold_group_cuda(
        jobs: *const FoldJob,
        count: u32,
        blocks: u32,
        output: *mut c_void,
        host_challenge: *const c_void,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_fold_ext_padded_cuda(
        input: *const c_void,
        out: *mut c_void,
        boolean: BooleanFoldView,
        retain_bits: bool,
        in_active: u32,
        in_stride: u32,
        in_padded: bool,
        out_active: u32,
        out_stride: u32,
        columns: u32,
        out_padded: bool,
        host_r: *const c_void,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_linear_round_cuda(
        eq: *const LinearWeight<prover_core::protocol::Challenge>,
        col: *const BasisAffine<prover_core::protocol::Challenge>,
        pairs: u32,
        blocks_x: u32,
        slope_only: bool,
        partial: *mut c_void,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_basis_tracks_cuda(
        jobs: *const BasisTrack<prover_core::protocol::Challenge>,
        count: u32,
        blocks: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_transpose_row_to_col_cuda(
        src: *const c_void,
        pad: *const c_void,
        dst: *mut c_void,
        stored: u32,
        stride: u32,
        width: u32,
        padded: bool,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_add_pair_cuda(
        out: *mut c_void,
        input: *const c_void,
        scale: *const c_void,
        stream: cudaStream_t,
    ) -> cudaError_t;
    /// CSR affine forms over a column-major base-field tile. Term records are
    /// one u32 column plus one Ext5 coefficient; offsets cover columns + 1.
    pub fn terminal_native_affine_cuda(
        source: *const c_void,
        terms: *const c_void,
        offsets: *const u32,
        constants: *const c_void,
        base: *mut c_void,
        ext: *mut c_void,
        rows: u32,
        columns: u32,
        base_columns: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_read_cells_cuda(
        source: MatrixRead,
        cells: *const c_void,
        out: *mut c_void,
        count: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_original_dot_cuda(
        source: MatrixRead,
        columns: *const u32,
        start: u32,
        eq: *const c_void,
        partials: *mut c_void,
        rows: u32,
        width: u32,
        padded: bool,
        stream: cudaStream_t,
    ) -> cudaError_t;
    /// Check the native XOR address range and tuple, producing u32::MAX
    /// for a literal exception instead of indexing the finite dictionary.
    pub fn terminal_native_xor_address_cuda(
        values: *const c_void,
        rows: u32,
        projection: u32,
        output: *mut u32,
        maximum: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_gkr_find_misses_cuda(
        windows: *const GkrAddressWindow,
        count: u32,
        output: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn gkr_project_windows_cuda(
        jobs: *const c_void,
        count: u32,
        blocks: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn gkr_patch_addresses_cuda(
        codes: *mut u32,
        rows: *const u32,
        count: u32,
        dictionary: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn gkr_sparse_denominators_cuda(
        terms: *const c_void,
        width: u32,
        constant: *const c_void,
        host: bool,
        start: u32,
        rows: *const u32,
        count: u32,
        values: *mut c_void,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_finite_dictionary_cuda(
        denominators: *const c_void,
        dictionary: *mut c_void,
        rows: u32,
        first: u32,
        stride: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_place_columns_cuda(
        fields: *const c_void,
        original: *mut c_void,
        count: usize,
        width: u32,
        pitch: u32,
        tag: u32,
        tag_bits: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_merge_rows_cuda(
        input: *const c_void,
        out: *mut c_void,
        rows: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_merge_parent_spans_cuda(
        input: *const c_void,
        spans: *const GkrParentSpan,
        count: u32,
        out: *mut c_void,
        rows: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_gkr_message_cuda(
        input: *const c_void,
        eq: *const c_void,
        out: *mut c_void,
        pairs: u32,
        args: *const c_void,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn terminal_gkr_fold_cuda(
        input: *const c_void,
        out: *mut c_void,
        rows: u32,
        r: *const c_void,
        eq: *const c_void,
        message: *mut c_void,
        args: *const c_void,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn twist_register_prefix_cuda(
        temporary: *mut c_void,
        bytes: *mut usize,
        main: MatrixRead,
        first_col: u32,
        grain: u32,
        num_blocks: u32,
        initial: *const u32,
        writes: *mut u64,
        before: *mut u32,
        events: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn twist_histogram_cuda(
        events: *const u32,
        grains: u32,
        blocks: u32,
        before: *const u32,
        low_weights: *const c_void,
        grain_eq: *const c_void,
        eta: *const c_void,
        partial: *mut c_void,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn twist_fill_val_table_cuda(
        events: *const u32,
        num_blocks: u32,
        before: *const c_void,
        eta: *const c_void,
        addr_w: *const c_void,
        val_table: *mut c_void,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn twist_selector_pairs_cuda(
        selectors: *const c_void,
        weights: *const c_void,
        skip: u32,
        table: *mut c_void,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn twist_batch_round_cuda(
        round: u32,
        jobs: *const c_void,
        members: u32,
        half: u32,
        blocks: u32,
        input: *const c_void,
        output: *mut c_void,
        stream: cudaStream_t,
    ) -> cudaError_t;
    pub fn twist_suffix_scan_cuda(
        scratch: *mut c_void,
        bytes: *mut usize,
        values: *mut c_void,
        rows: u32,
        exit_weight: *const c_void,
        stream: cudaStream_t,
    ) -> cudaError_t;

}

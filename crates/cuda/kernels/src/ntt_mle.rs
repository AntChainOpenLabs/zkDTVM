//! Optimized NTT(LDE) Rust FFI wrapper.
//!
//! CUDA implementation: `cuda/ntt_mle.cu`. The first stage kernels fuse
//! `batch_repeat_outplace_cuda` with the first NTT rounds.
use std::{
    ffi::c_void,
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc, Mutex,
    },
};

use crate::{
    cudart::{
        allocation::DeviceAllocation,
        binding::{cudaError_t, cudaStream_t},
        error::{cuda_check, CudaResult},
        memory_pool::CudaMemPool,
        stream::CudaStream,
    },
    matrix::DeviceCompressedMatrixRef_,
    matrix_utils::batch_repeat_outplace_cuda,
    ops::compact::CompactColumn,
};

extern "C" {
    fn ntt_cpu_full_group(
        columns: *const CompactColumn,
        output: *mut c_void,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn ntt_opt_final_selected(
        inout: *mut c_void,
        log_n: u32,
        log_blow_up: u32,
        num_poly: u32,
        stages: u32,
        groups: *const u32,
        count: u32,
        column_stride: usize,
        branch: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn ntt_compact_first_stage(
        columns: *const CompactColumn,
        output: *mut c_void,
        log_n: u32,
        log_blow_up: u32,
        num_poly: u32,
        stages: u32,
        slots: *const u32,
        suffix_bits: u32,
        column_stride: usize,
        branch: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    /// Initialize current-device NTT tables and kernel shared-memory attributes.
    ///
    /// # Safety
    /// A valid CUDA device must be current. Initialization allocates storage, launches
    /// on the default stream and synchronizes it; this is not a per-stream or per-device cache.
    pub fn ntt_set_up() -> cudaError_t;
    /// Transform base-field columns in place using the selected NTT stages.
    ///
    /// # Safety
    /// inout holds num_poly * 2^log_n base elements for the native stage domain. The
    /// selected stage range/specialization must match this height and prepared NTT tables;
    /// no unordered access may overlap the in-place transform.
    /// Device buffers use the stream device and native KoalaBear/QuinticExt layouts.
    /// Keep inputs unchanged and outputs exclusively writable until stream completion; the launch
    /// is queued.
    pub fn ntt_opt_native(
        inout: *mut c_void,
        log_n: u32,
        num_poly: u32,
        stream: cudaStream_t,
        start_stage: u32,
        end_stage: u32,
        branch: u32,
    ) -> cudaError_t;
    /// Expand compressed base columns and apply the initial NTT stages.
    ///
    /// # Safety
    /// Input columns have gpu_mem_height base elements including any retained padding row.
    /// Disjoint output contains num_poly * column_stride base elements. A null slots
    /// pointer selects full storage; otherwise slots maps absolute groups with u32::MAX
    /// for unselected output. Dimensions must match the prepared stage split/NTT tables.
    /// Device buffers use the stream device and native KoalaBear/QuinticExt layouts.
    /// Keep inputs unchanged and outputs exclusively writable until stream completion; the launch
    /// is queued.
    pub fn ntt_opt_first_6_stage(
        input: *const c_void,
        truly_height: u32,
        gpu_mem_height: u32,
        output: *mut c_void,
        log_blow_up: u32,
        log_n: u32,
        num_poly: u32,
        slots: *const u32,
        suffix_bits: u32,
        column_stride: usize,
        branch: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    /// Expand compressed base columns and apply the initial NTT stages.
    ///
    /// # Safety
    /// Input columns have gpu_mem_height base elements including any retained padding row.
    /// Disjoint output contains num_poly * column_stride base elements. A null slots
    /// pointer selects full storage; otherwise slots maps absolute groups with u32::MAX
    /// for unselected output. Dimensions must match the prepared stage split/NTT tables.
    /// Device buffers use the stream device and native KoalaBear/QuinticExt layouts.
    /// Keep inputs unchanged and outputs exclusively writable until stream completion; the launch
    /// is queued.
    pub fn ntt_opt_first_8_stage(
        input: *const c_void,
        truly_height: u32,
        gpu_mem_height: u32,
        output: *mut c_void,
        log_blow_up: u32,
        log_n: u32,
        num_poly: u32,
        slots: *const u32,
        suffix_bits: u32,
        column_stride: usize,
        branch: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    /// Expand compressed base columns and apply the initial NTT stages.
    ///
    /// # Safety
    /// Input columns have gpu_mem_height base elements including any retained padding row.
    /// Disjoint output contains num_poly * column_stride base elements. A null slots
    /// pointer selects full storage; otherwise slots maps absolute groups with u32::MAX
    /// for unselected output. Dimensions must match the prepared stage split/NTT tables.
    /// Device buffers use the stream device and native KoalaBear/QuinticExt layouts.
    /// Keep inputs unchanged and outputs exclusively writable until stream completion; the launch
    /// is queued.
    pub fn ntt_opt_first_10_stage(
        input: *const c_void,
        truly_height: u32,
        gpu_mem_height: u32,
        output: *mut c_void,
        log_blow_up: u32,
        log_n: u32,
        num_poly: u32,
        slots: *const u32,
        suffix_bits: u32,
        column_stride: usize,
        branch: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
}

type FirstStageKernel = unsafe extern "C" fn(
    input: *const c_void,
    truly_height: u32,
    gpu_mem_height: u32,
    output: *mut c_void,
    log_blow_up: u32,
    log_n: u32,
    num_poly: u32,
    slots: *const u32,
    suffix_bits: u32,
    column_stride: usize,
    branch: u32,
    stream: cudaStream_t,
) -> cudaError_t;

// Native tables and attributes belong to the CUDA primary context of each visible device.
// Cache the initialized SM count per device in lock-free AtomicU32 slots (0 = uninitialized).
const MAX_CACHED_DEVICES: usize = 32;
static NTT_SM_COUNTS: [AtomicU32; MAX_CACHED_DEVICES] =
    [const { AtomicU32::new(0) }; MAX_CACHED_DEVICES];
static NTT_INIT_LOCK: Mutex<()> = Mutex::new(());

pub fn ensure_ntt_set_up() -> crate::cudart::error::CudaResult<u32> {
    use crate::cudart::binding::*;
    let mut device = 0;
    cuda_check(unsafe { cudaGetDevice(&mut device) })?;
    if let Some(slot) = usize::try_from(device).ok().and_then(|i| NTT_SM_COUNTS.get(i)) {
        let cached = slot.load(Ordering::Acquire);
        if cached != 0 {
            return Ok(cached);
        }
        let _guard = NTT_INIT_LOCK.lock().unwrap();
        let cached = slot.load(Ordering::Acquire);
        if cached != 0 {
            return Ok(cached);
        }
        let sms = unsafe {
            cuda_check(ntt_set_up())?;
            cuda_check(cudaDeviceSynchronize())?;
            let mut multiprocessors = 0;
            cuda_check(cudaDeviceGetAttribute(
                &mut multiprocessors,
                cudaDeviceAttr_cudaDevAttrMultiProcessorCount,
                device,
            ))?;
            (multiprocessors as u32).max(1)
        };
        slot.store(sms, Ordering::Release);
        return Ok(sms);
    }
    let _guard = NTT_INIT_LOCK.lock().unwrap();
    let sms = unsafe {
        cuda_check(ntt_set_up())?;
        cuda_check(cudaDeviceSynchronize())?;
        let mut multiprocessors = 0;
        cuda_check(cudaDeviceGetAttribute(
            &mut multiprocessors,
            cudaDeviceAttr_cudaDevAttrMultiProcessorCount,
            device,
        ))?;
        (multiprocessors as u32).max(1)
    };
    Ok(sms)
}

static LAUNCH_CONFIG_13_24: [[u32; 2]; 12] = [
    [6, 7],
    [6, 8],
    [8, 7],
    [8, 8],
    [10, 7],
    [6, 12],
    [6, 13],
    [8, 12],
    [8, 13],
    [10, 12],
    [10, 13],
    [10, 14],
];

fn first_stage_kernel(stage_count: u32) -> FirstStageKernel {
    match stage_count {
        6 => ntt_opt_first_6_stage,
        8 => ntt_opt_first_8_stage,
        10 => ntt_opt_first_10_stage,
        _ => panic!("invalid ntt_opt first stage count: {stage_count}"),
    }
}

fn checked_pow2_u32(log: u32, name: &str) -> u32 {
    1u32.checked_shl(log).unwrap_or_else(|| panic!("{name} is too large: {log}"))
}

fn log_n_blowup(log_n: u32, log_blow_up: u32) -> u32 {
    log_n.checked_add(log_blow_up).expect("log_n + log_blow_up overflow")
}

fn run_repeat_then_native(
    input: DeviceCompressedMatrixRef_,
    output: *mut c_void,
    log_blow_up: u32,
    branch: u32,
    stream: cudaStream_t,
) -> CudaResult<()> {
    let log_n_blowup = log_n_blowup(input.log_n, log_blow_up);
    unsafe {
        cuda_check(batch_repeat_outplace_cuda(
            input,
            output,
            checked_pow2_u32(log_blow_up, "log_blow_up"),
            stream,
        ))?;
        cuda_check(ntt_opt_native(
            output,
            log_n_blowup,
            input.num_poly,
            stream,
            log_blow_up + 1,
            log_n_blowup,
            branch,
        ))
    }
}

/// A contiguous high-bit branch of the original codeword. Inputs remain complete
/// original columns; output row zero has the returned absolute range's origin.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NttBranch {
    log_parts: u32,
    rank: u32,
}

impl NttBranch {
    pub const FULL: Self = Self { log_parts: 0, rank: 0 };

    pub fn new(log_parts: u32, rank: u32) -> Self {
        assert!(rank < checked_pow2_u32(log_parts, "NTT branch count"));
        Self { log_parts, rank }
    }

    /// Packing must leave whole Merkle rows on each owner (scalar IOPP may
    /// pack several consecutive encoded values into one authenticated row).
    pub fn rows(self, log_n: u32, log_blow_up: u32, packing_bits: u32) -> std::ops::Range<usize> {
        assert!(self.log_parts <= log_blow_up, "NTT branch crosses nonidentity stages");
        let total = log_n_blowup(log_n, log_blow_up);
        assert!(total <= 24, "NTT domain exceeds supported log heights");
        let local = total - self.log_parts;
        assert!(packing_bits <= local, "NTT branch splits a packed Merkle row");
        let len = 1usize << (local - packing_bits);
        self.rank as usize * len..(self.rank as usize + 1) * len
    }
}

/// Full storage or packed selected groups. Groups retain absolute transform
/// identities; slots map them to storage, with an explicit scalar column stride.
/// All metadata and source allocations stay live through completion.
#[derive(Clone, Copy)]
pub enum NttOutput<'a> {
    Full,
    Groups {
        groups: &'a DeviceAllocation<u32>,
        slots: &'a DeviceAllocation<u32>,
        column_stride: usize,
    },
}

/// One query layout shared by Matrix, Compact and scalar encoders. Query order
/// and duplicates survive packing; group IDs are local to this absolute branch.
/// Retain this owner until both encoding and gather readers complete.
pub struct NttQueries {
    selected: Option<(DeviceAllocation<u32>, DeviceAllocation<u32>)>,
    pub mapped: DeviceAllocation<u32>,
    pub column_stride: usize,
}

/// Branch-relative query rows in request order and the distinct final groups
/// needed to size the tile.
pub struct QueryLayout {
    query_rows: Vec<u32>,
    groups: Vec<u32>,
    branch_log_rows: u32,
}

impl QueryLayout {
    pub fn new(log_n: u32, log_blowup: u32, branch: NttBranch, queries: &[u32]) -> Self {
        let branch_rows = branch.rows(log_n, log_blowup, 0);
        let branch_log_rows = branch_rows.len().ilog2();
        let query_rows = queries
            .iter()
            .map(|&query| {
                assert!(
                    branch_rows.contains(&(query as usize)),
                    "query belongs to another NTT row owner"
                );
                query - branch_rows.start as u32
            })
            .collect::<Vec<_>>();
        let groups = required_final_groups(log_n, branch_log_rows - log_n, &query_rows);
        Self { query_rows, groups, branch_log_rows }
    }

    pub fn group_count(&self) -> usize {
        self.groups.len()
    }
}

impl NttQueries {
    pub fn new(
        log_n: u32,
        log_blowup: u32,
        branch: NttBranch,
        queries: &[u32],
        packed: bool,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Result<Self, &'static str> {
        Self::from_layout(
            QueryLayout::new(log_n, log_blowup, branch, queries),
            packed,
            stream,
            pool,
        )
    }

    pub fn from_layout(
        layout: QueryLayout,
        packed: bool,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Result<Self, &'static str> {
        let QueryLayout { mut query_rows, groups, branch_log_rows } = layout;
        let upload = |indices: &[u32]| DeviceAllocation::from_host_staged(indices, stream, pool);
        let (selected, mapped, column_stride) = if packed {
            let [prefix, suffix] =
                stage_split(branch_log_rows).expect("packed queries require a split NTT");
            let mut slots = vec![u32::MAX; 1 << prefix];
            for (slot, &group) in groups.iter().enumerate() {
                slots[group as usize] = slot as u32;
            }
            // Replace the group ID with its packed slot and keep the row offset.
            for row in &mut query_rows {
                *row = (slots[(*row >> suffix) as usize] << suffix) | (*row & ((1 << suffix) - 1));
            }
            let stride = groups.len() << suffix;
            (Some((upload(&groups)?, upload(&slots)?)), query_rows, stride)
        } else {
            (None, query_rows, 1usize << branch_log_rows)
        };
        Ok(Self { selected, mapped: upload(&mapped)?, column_stride })
    }

    pub fn output(&self) -> NttOutput<'_> {
        match &self.selected {
            Some((groups, slots)) => {
                NttOutput::Groups { groups, slots, column_stride: self.column_stride }
            }
            None => NttOutput::Full,
        }
    }
}

/// Shared prefix/suffix stage planner; small domains use the native transform.
pub fn stage_split(total_log: u32) -> Option<[u32; 2]> {
    assert!(total_log <= 24, "NTT domain exceeds supported log heights");
    (total_log >= 13).then(|| LAUNCH_CONFIG_13_24[total_log as usize - 13])
}

/// Called after pool height shifts. Native small transforms stay full-output.
pub fn required_final_groups(log_n: u32, log_blow_up: u32, queries: &[u32]) -> Vec<u32> {
    let Some([_, suffix]) = stage_split(log_n_blowup(log_n, log_blow_up)) else {
        return Vec::new();
    };
    let mut groups = queries.iter().map(|q| q >> suffix).collect::<Vec<_>>();
    groups.sort_unstable();
    groups.dedup();
    groups
}

/// Require both a substantial coverage reduction and at least one saved device
/// wave across the whole pool at each layout's feasible tile width. If only
/// packed storage fits, choose it before allocation regardless of dense coverage.
pub fn prefer_selected_final_groups(
    log_n: u32,
    log_blow_up: u32,
    columns: usize,
    dense_width: usize,
    selected_width: usize,
    count: usize,
) -> bool {
    let Some([prefix, suffix]) = stage_split(log_n_blowup(log_n, log_blow_up)) else {
        return false;
    };
    if count == 0 || selected_width == 0 {
        return false;
    }
    if dense_width == 0 {
        return true;
    }
    let all = 1usize << prefix;
    if count * 2 > all {
        return false;
    }
    let groups_per_block = if suffix <= 8 { 4 } else { 1 };
    let sms = ensure_ntt_set_up().unwrap_or(1) as usize;
    let waves = |groups: usize, width: usize| {
        let batches = columns / width;
        let tail = columns % width;
        let blocks = |c: usize| (groups.div_ceil(groups_per_block) * c).div_ceil(sms);
        batches * blocks(width) + if tail > 0 { blocks(tail) } else { 0 }
    };
    waves(count, selected_width) < waves(all, dense_width)
}

enum NttInput {
    Matrix(DeviceCompressedMatrixRef_),
    Compact(*const CompactColumn),
}

/// Encode a batch of complete suffix groups with the core 22+2 geometry.
///
/// # Safety
/// Each descriptor must provide 2^22 rows. Output holds count * 2^24 fields
/// and all input and output storage stays live until stream completion.
pub unsafe fn ntt_cpu_full(
    columns: *const CompactColumn,
    count: usize,
    output: *mut c_void,
    stream: cudaStream_t,
) -> CudaResult<()> {
    assert!(count > 0 && count % 16 == 0);
    ensure_ntt_set_up()?;
    for start in (0..count).step_by(16) {
        let dst = output.cast::<u32>().add(start << 24).cast();
        cuda_check(ntt_cpu_full_group(columns.add(start), dst, stream))?;
    }
    Ok(())
}

/// Dispatch optimized blowup NTT from a compressed column-major matrix.
/// Output has `input.num_poly << (input.log_n + log_blow_up)` field elements.
pub fn ntt_mle(
    input: DeviceCompressedMatrixRef_,
    output: *mut c_void,
    log_blow_up: u32,
    branch: NttBranch,
    requested: NttOutput<'_>,
    stream: cudaStream_t,
) -> CudaResult<()> {
    let (log_n, num_poly) = (input.log_n, input.num_poly);
    dispatch_ntt(
        NttInput::Matrix(input),
        log_n,
        num_poly,
        output,
        log_blow_up,
        branch,
        requested,
        stream,
    )
}

/// Encode Compact physical columns directly from their immutable original sources.
///
/// # Safety
/// All descriptors and their source allocations must remain unchanged through
/// stream completion. Output exclusively owns num_poly * column_stride field
/// elements (full domain or selected packed groups). Descriptors map exactly
/// 2^log_n physical rows per column; selected groups require a split transform.
pub unsafe fn ntt_mle_compact(
    columns: *const CompactColumn,
    log_n: u32,
    num_poly: u32,
    output: *mut c_void,
    log_blow_up: u32,
    branch: NttBranch,
    requested: NttOutput<'_>,
    stream: cudaStream_t,
) -> CudaResult<()> {
    dispatch_ntt(
        NttInput::Compact(columns),
        log_n,
        num_poly,
        output,
        log_blow_up,
        branch,
        requested,
        stream,
    )
}

fn dispatch_ntt(
    input: NttInput,
    log_n: u32,
    num_poly: u32,
    output: *mut c_void,
    log_blow_up: u32,
    branch: NttBranch,
    requested: NttOutput<'_>,
    stream: cudaStream_t,
) -> CudaResult<()> {
    branch.rows(log_n, log_blow_up, 0);
    let log_blow_up = log_blow_up - branch.log_parts;
    ensure_ntt_set_up()?;
    let total_log = log_n_blowup(log_n, log_blow_up);
    let split = stage_split(total_log);
    if let NttOutput::Groups { groups, .. } = requested {
        if groups.len() == 0 {
            return Ok(());
        }
        assert!(split.is_some(), "selected NTT requires a split transform");
    }
    if split.is_none() {
        return match input {
            NttInput::Matrix(matrix) => {
                run_repeat_then_native(matrix, output, log_blow_up, branch.rank, stream)
            }
            NttInput::Compact(columns) => unsafe {
                cuda_check(ntt_compact_first_stage(
                    columns,
                    output,
                    log_n,
                    log_blow_up,
                    num_poly,
                    0,
                    std::ptr::null(),
                    0,
                    1usize << total_log,
                    branch.rank,
                    stream,
                ))?;
                cuda_check(ntt_opt_native(
                    output,
                    total_log,
                    num_poly,
                    stream,
                    log_blow_up + 1,
                    total_log,
                    branch.rank,
                ))
            },
        };
    }
    let [first, last] = split.unwrap();
    let (slots, groups, count, column_stride) = match requested {
        NttOutput::Full => (std::ptr::null(), std::ptr::null(), 0, 1usize << total_log),
        NttOutput::Groups { slots, groups, column_stride } => {
            (slots.as_ptr(), groups.as_ptr(), groups.len() as u32, column_stride)
        }
    };
    // Full-domain transforms need enough columns in flight to saturate the large stages.
    let batch = match requested {
        NttOutput::Full if total_log >= 23 => 16,
        NttOutput::Full => ((64 << 20) / (column_stride * size_of::<u32>())).max(1),
        NttOutput::Groups { .. } => num_poly.max(1) as usize,
    };
    unsafe {
        for start in (0..num_poly as usize).step_by(batch) {
            let width = batch.min(num_poly as usize - start) as u32;
            let output = output.cast::<u32>().add(start * column_stride).cast();
            cuda_check(match &input {
                NttInput::Matrix(matrix) => first_stage_kernel(first)(
                    matrix.ptr.cast::<u32>().add(start * matrix.gpu_mem_height as usize).cast(),
                    matrix.truly_height,
                    matrix.gpu_mem_height,
                    output,
                    log_blow_up,
                    log_n,
                    width,
                    slots,
                    last,
                    column_stride,
                    branch.rank,
                    stream,
                ),
                NttInput::Compact(columns) => ntt_compact_first_stage(
                    columns.add(start),
                    output,
                    log_n,
                    log_blow_up,
                    width,
                    first,
                    slots,
                    last,
                    column_stride,
                    branch.rank,
                    stream,
                ),
            })?;
            cuda_check(ntt_opt_final_selected(
                output,
                log_n,
                log_blow_up,
                width,
                last,
                groups,
                count,
                column_stride,
                branch.rank,
                stream,
            ))?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod test {
    use crate::{
        cudart::{allocation::DeviceAllocation, memory_pool::CudaMemPool, stream::CudaStream},
        matrix::DeviceCompressedMatrixConcrete,
    };
    use p3_dft::dft_eval::EvalsDft;
    use p3_matrix::{
        compressed::{CompressedMatrix, PaddingRow},
        dense::DenseMatrix,
    };
    use prover_core::KoalaBear;
    use std::sync::Arc;

    #[test]
    fn sparse_warp_matches_dense_and_scalar() {
        use crate::ops::compact::{CompactColumn, MAX_COMPACT_LANES};
        use p3_field::AbstractField;

        let stream = Arc::new(CudaStream::new().unwrap());
        let pool = CudaMemPool::create_perf().unwrap();
        for log_n in 20..=22u32 {
            let fields = (0..1usize << log_n)
                .map(|row| KoalaBear::from_canonical_usize((row * 17 + row / 7 + 191) % 65537))
                .collect::<Vec<_>>();
            let device_fields =
                DeviceAllocation::from_host_slice(&fields, Some(stream.clone()), Some(&pool))
                    .unwrap();
            let columns = (0..9)
                .map(|column| CompactColumn {
                    lane: [device_fields.as_ptr().cast(); MAX_COMPACT_LANES],
                    row_stride: [1; MAX_COMPACT_LANES],
                    true_height: [(1 << log_n) - 1 - 1021 * column; MAX_COMPACT_LANES],
                    prefix_bits: log_n,
                    tail_bits: 0,
                    suffix: 0,
                })
                .collect::<Vec<_>>();
            let descriptors =
                DeviceAllocation::from_host_slice(&columns, Some(stream.clone()), Some(&pool))
                    .unwrap();

            let suffix = log_n - 8;
            let queries = [
                0u32, 1, 2, 3, 4, 7, 11, 15, 16, 30, 31, 31, 32, 33, 62, 65, 128, 511, 512, 900,
                1023,
            ]
            .map(|group| group << suffix);
            let groups = super::required_final_groups(log_n, 2, &queries);
            let plan = super::NttQueries::new(
                log_n,
                2,
                super::NttBranch::FULL,
                &queries,
                true,
                &stream,
                &pool,
            )
            .unwrap();

            let packed = DeviceAllocation::<KoalaBear>::alloc_async_from_pool(
                columns.len() * plan.column_stride,
                stream.clone(),
                &pool,
            )
            .unwrap();
            super::dispatch_ntt(
                super::NttInput::Compact(descriptors.as_ptr()),
                log_n,
                columns.len() as u32,
                packed.as_mut_ptr().cast(),
                2,
                super::NttBranch::FULL,
                plan.output(),
                stream.as_raw(),
            )
            .unwrap();
            let packed_values = packed.to_host_vec_on(&stream).unwrap();

            let dense = DeviceAllocation::<KoalaBear>::alloc_async_from_pool(
                4 << log_n,
                stream.clone(),
                &pool,
            )
            .unwrap();
            for column in 0..columns.len() {
                super::dispatch_ntt(
                    super::NttInput::Compact(unsafe { descriptors.as_ptr().add(column) }),
                    log_n,
                    1,
                    dense.as_mut_ptr().cast(),
                    2,
                    super::NttBranch::FULL,
                    super::NttOutput::Full,
                    stream.as_raw(),
                )
                .unwrap();
                let dense_values = dense.to_host_vec_on(&stream).unwrap();
                for (slot, &group) in groups.iter().enumerate() {
                    let packed_start = column * plan.column_stride + (slot << suffix);
                    let dense_start = (group as usize) << suffix;
                    assert!(
                        packed_values[packed_start..packed_start + (1 << suffix)]
                            == dense_values[dense_start..dense_start + (1 << suffix)],
                        "h={log_n} col={column} group={group}"
                    );
                }
            }
        }
    }

    #[test]
    fn matrix_and_compact_readers_match_native_stage_splits() {
        use crate::ops::compact::CompactColumn;
        use p3_field::AbstractField;

        let dft = EvalsDft::new(1 << 24);
        let stream = Arc::new(CudaStream::new().unwrap());
        let pool = CudaMemPool::create_perf().unwrap();
        for (total_log, suffix) in
            [(12usize, 0usize), (14, 8), (15, 7), (17, 7), (18, 12), (19, 13), (24, 14)]
        {
            let log_n = total_log - 2;
            let prefix = log_n - 3;
            let rows = (1 << prefix) - 3;
            let native = CompressedMatrix::new(
                DenseMatrix::new(
                    (0..rows * 9).map(|i| KoalaBear::from_canonical_usize(17 + 31 * i)).collect(),
                    9,
                ),
                PaddingRow::General(
                    (0..9).map(|i| KoalaBear::from_canonical_usize(1009 + i)).collect(),
                ),
                1 << prefix,
            );
            let source = DeviceCompressedMatrixConcrete::from_host(&native, stream.clone(), &pool);
            let columns = (0..2)
                .map(|column| CompactColumn {
                    lane: std::array::from_fn(|lane| {
                        let c = column * 8 + lane;
                        if lane < 8 && c < 9 {
                            unsafe { source.values.as_ptr().add(c * source.gpu_mem_height).cast() }
                        } else {
                            std::ptr::null()
                        }
                    }),
                    row_stride: [1; crate::ops::compact::MAX_COMPACT_LANES],
                    true_height: [rows as u32; crate::ops::compact::MAX_COMPACT_LANES],
                    prefix_bits: prefix as u32,
                    tail_bits: 0,
                    suffix: 0,
                })
                .collect::<Vec<_>>();
            let descriptors =
                DeviceAllocation::from_host_slice(&columns, Some(stream.clone()), Some(&pool))
                    .unwrap();
            // Independent native physical-column construction, before either CUDA reader.
            let values = (0..(1 << log_n))
                .flat_map(|row| {
                    let lane = row >> prefix;
                    let source_row = row & ((1 << prefix) - 1);
                    let native = &native;
                    (0..2).map(move |column| {
                        let c = column * 8 + lane;
                        if c < 9 {
                            native.get_row(source_row)[c]
                        } else {
                            KoalaBear::zero()
                        }
                    })
                })
                .collect();
            let physical =
                CompressedMatrix::new(DenseMatrix::new(values, 2), PaddingRow::None, 1 << log_n);
            let expected =
                dft.dft_batch_by_evals_skip(physical.decompress_and_repeat(4), 2).transpose();
            let matrix =
                DeviceCompressedMatrixConcrete::from_host(&physical, stream.clone(), &pool);
            for compact in [false, true] {
                let output = DeviceAllocation::<KoalaBear>::alloc_async_from_pool(
                    2 << total_log,
                    stream.clone(),
                    &pool,
                )
                .unwrap();
                let source = || {
                    if compact {
                        super::NttInput::Compact(descriptors.as_ptr())
                    } else {
                        super::NttInput::Matrix(matrix.as_ref().into())
                    }
                };
                super::dispatch_ntt(
                    source(),
                    log_n as u32,
                    2,
                    output.as_mut_ptr().cast(),
                    2,
                    super::NttBranch::FULL,
                    super::NttOutput::Full,
                    stream.as_raw(),
                )
                .unwrap();
                assert_eq!(
                    output.to_host_vec_on(&stream).unwrap(),
                    expected.values,
                    "full total_log={total_log} compact={compact}"
                );
                if suffix == 0 {
                    continue;
                }
                let boundary = 1usize << suffix;
                let queries = [
                    0,
                    boundary - 1,
                    boundary,
                    2 * boundary + 11,
                    5 * boundary + 17,
                    7 * boundary + 3,
                    (1 << total_log) - 1,
                    boundary,
                ];
                let queries = queries.map(|q| q as u32);
                let groups = super::required_final_groups(log_n as u32, 2, &queries);
                assert_eq!(groups.len(), 6); // Partial final warp block for 7/8 stages.
                let column_stride = groups.len() << suffix;
                let mut slots = vec![u32::MAX; 1 << (total_log - suffix)];
                for (slot, &group) in groups.iter().enumerate() {
                    slots[group as usize] = slot as u32;
                }
                let slots =
                    DeviceAllocation::from_host_slice(&slots, Some(stream.clone()), Some(&pool))
                        .unwrap();
                let mapped = queries
                    .iter()
                    .map(|&q| {
                        ((groups.binary_search(&(q >> suffix)).unwrap() as u32) << suffix)
                            | (q & ((1 << suffix) - 1))
                    })
                    .collect::<Vec<_>>();
                let packed = DeviceAllocation::<KoalaBear>::alloc_async_from_pool(
                    2 * column_stride,
                    stream.clone(),
                    &pool,
                )
                .unwrap();
                let selected =
                    DeviceAllocation::from_host_slice(&groups, Some(stream.clone()), Some(&pool))
                        .unwrap();
                let qdev =
                    DeviceAllocation::from_host_slice(&mapped, Some(stream.clone()), Some(&pool))
                        .unwrap();
                let gathered = DeviceAllocation::<KoalaBear>::alloc_async_from_pool(
                    queries.len() * 2,
                    stream.clone(),
                    &pool,
                )
                .unwrap();
                super::dispatch_ntt(
                    source(),
                    log_n as u32,
                    2,
                    packed.as_mut_ptr().cast(),
                    2,
                    super::NttBranch::FULL,
                    super::NttOutput::Groups { groups: &selected, slots: &slots, column_stride },
                    stream.as_raw(),
                )
                .unwrap();
                unsafe {
                    crate::cudart::error::cuda_check(crate::ops::compact::compact_gather_columns(
                        packed.as_ptr().cast(),
                        qdev.as_ptr(),
                        gathered.as_mut_ptr().cast(),
                        column_stride,
                        2,
                        queries.len() as u32,
                        2,
                        0,
                        stream.as_raw(),
                    ))
                    .unwrap();
                }
                let wanted = queries
                    .iter()
                    .flat_map(|&q| {
                        let expected = &expected.values;
                        (0..2).map(move |column| expected[(column << total_log) + q as usize])
                    })
                    .collect::<Vec<_>>();
                assert_eq!(
                    gathered.to_host_vec_on(&stream).unwrap(),
                    wanted,
                    "selected total_log={total_log} compact={compact}"
                );
                let all = (0..(1u32 << (total_log - suffix))).collect::<Vec<_>>();
                assert!(!super::prefer_selected_final_groups(log_n as u32, 2, 2, 2, 2, all.len()));
                let all_slots =
                    DeviceAllocation::from_host_slice(&all, Some(stream.clone()), Some(&pool))
                        .unwrap();
                let all =
                    DeviceAllocation::from_host_slice(&all, Some(stream.clone()), Some(&pool))
                        .unwrap();
                super::dispatch_ntt(
                    source(),
                    log_n as u32,
                    2,
                    output.as_mut_ptr().cast(),
                    2,
                    super::NttBranch::FULL,
                    super::NttOutput::Groups {
                        groups: &all,
                        slots: &all_slots,
                        column_stride: 1 << total_log,
                    },
                    stream.as_raw(),
                )
                .unwrap();
                assert_eq!(
                    output.to_host_vec_on(&stream).unwrap(),
                    expected.values,
                    "all groups total_log={total_log} compact={compact}"
                );
            }
        }
    }

    #[test]
    fn absolute_branches_match_independent_codeword_and_selected_groups() {
        // Native/unit domains, fused splits, zero remaining blowup, nonzero
        // branch origins, and the terminal height-20/blowup-4 domain.
        compare_codewords(
            &[(0, 2), (1, 2), (10, 0), (10, 2), (12, 2), (14, 2), (15, 4), (20, 4)],
            2,
        );
    }

    #[test]
    fn seal_high_blowup_matches_independent_codeword_and_selected_groups() {
        compare_codewords(&[(16, 7)], 0);
    }

    fn compare_codewords(shapes: &[(usize, usize)], max_branch_bits: usize) {
        use super::{NttBranch, NttInput, NttOutput};
        use crate::ops::compact::CompactColumn;
        use p3_field::{AbstractField, TwoAdicField};

        let stream = Arc::new(CudaStream::new().unwrap());
        let pool = CudaMemPool::create_perf().unwrap();
        let dft = EvalsDft::new(1 << 24);
        for &(h, b) in shapes {
            let n = 1usize << h;
            let active = n.saturating_sub(3);
            let matrix = CompressedMatrix::new(
                DenseMatrix::new(
                    (0..active * 2)
                        .map(|i| KoalaBear::from_canonical_usize(17 + i * 13 % 1009))
                        .collect(),
                    2,
                ),
                PaddingRow::General(vec![
                    KoalaBear::from_canonical_u32(31),
                    KoalaBear::from_canonical_u32(37),
                ]),
                n,
            );
            let expected = if b > 0 {
                dft.dft_batch_by_evals_skip(matrix.decompress_and_repeat(1 << b), b)
                    .transpose()
                    .values
            } else {
                // Independent literal full-domain butterfly oracle in native order.
                // CPU skip(0) deliberately uses a different bit-reversal convention.
                use p3_matrix::Matrix;
                let mut values = (0..2)
                    .flat_map(|c| {
                        let matrix = &matrix;
                        (0..n).map(move |r| matrix.get(r, c))
                    })
                    .collect::<Vec<_>>();
                for stage in 1..=h {
                    let stride = 1 << (h - stage);
                    let omega = KoalaBear::two_adic_generator(stage);
                    for group in 0..(1usize << (stage - 1)) {
                        let reversed = if stage == 1 {
                            0
                        } else {
                            group.reverse_bits() >> (usize::BITS as usize - stage + 1)
                        };
                        let twiddle = omega.exp_u64(reversed as u64);
                        for c in 0..2 {
                            for i in 0..stride {
                                let l = c * n + group * 2 * stride + i;
                                let r = l + stride;
                                let delta = twiddle * (values[r] - values[l]);
                                values[r] = values[l] - delta;
                                values[l] += delta;
                            }
                        }
                    }
                }
                values
            };
            let device = DeviceCompressedMatrixConcrete::from_host(&matrix, stream.clone(), &pool);
            let columns = (0..2)
                .map(|c| CompactColumn {
                    lane: std::array::from_fn(|lane| {
                        if lane == 0 {
                            unsafe { device.values.as_ptr().add(c * device.gpu_mem_height).cast() }
                        } else {
                            std::ptr::null()
                        }
                    }),
                    row_stride: [1; 32],
                    true_height: [active as u32; 32],
                    prefix_bits: h as u32,
                    tail_bits: 0,
                    suffix: 0,
                })
                .collect::<Vec<_>>();
            let columns =
                DeviceAllocation::from_host_slice(&columns, Some(stream.clone()), Some(&pool))
                    .unwrap();
            for p in 0..=b.min(max_branch_bits) {
                let local_log = h + b - p;
                let len = 1usize << local_log;
                for rank in 0..(1u32 << p) {
                    let branch = NttBranch::new(p as u32, rank);
                    let rows = branch.rows(h as u32, b as u32, 0);
                    let wanted = (0..2)
                        .flat_map(|c| {
                            expected[(c << (h + b)) + rows.start..(c << (h + b)) + rows.end]
                                .iter()
                                .copied()
                        })
                        .collect::<Vec<_>>();
                    let source = |compact| {
                        if compact {
                            NttInput::Compact(columns.as_ptr())
                        } else {
                            NttInput::Matrix(device.as_ref().into())
                        }
                    };
                    for compact in [false, true] {
                        let output = DeviceAllocation::<KoalaBear>::alloc_async_from_pool(
                            2 * len,
                            stream.clone(),
                            &pool,
                        )
                        .unwrap();
                        super::dispatch_ntt(
                            source(compact),
                            h as u32,
                            2,
                            output.as_mut_ptr().cast(),
                            b as u32,
                            branch,
                            NttOutput::Full,
                            stream.as_raw(),
                        )
                        .unwrap();
                        assert_eq!(
                            output.to_host_vec_on(&stream).unwrap(),
                            wanted,
                            "full h={h} b={b} p={p} rank={rank} compact={compact}"
                        );
                        if let Some([prefix, suffix]) = super::stage_split(local_log as u32) {
                            let groups = [0, (1 << prefix) - 1];
                            let query_rows = [
                                rows.start as u32,
                                (rows.start + (1usize << suffix) - 1) as u32,
                                (rows.end - 1) as u32,
                                rows.start as u32,
                            ];
                            let plan = super::NttQueries::new(
                                h as u32,
                                b as u32,
                                branch,
                                &query_rows,
                                true,
                                &stream,
                                &pool,
                            )
                            .unwrap();
                            let stride = 2usize << suffix;
                            let packed = DeviceAllocation::<KoalaBear>::alloc_async_from_pool(
                                2 * stride,
                                stream.clone(),
                                &pool,
                            )
                            .unwrap();
                            super::dispatch_ntt(
                                source(compact),
                                h as u32,
                                2,
                                packed.as_mut_ptr().cast(),
                                b as u32,
                                branch,
                                plan.output(),
                                stream.as_raw(),
                            )
                            .unwrap();
                            assert_eq!(
                                plan.mapped.to_host_vec_on(&stream).unwrap(),
                                vec![0, (1 << suffix) - 1, (stride - 1) as u32, 0]
                            );
                            let expected_packed = (0..2)
                                .flat_map(|c| {
                                    let wanted = &wanted;
                                    groups.iter().flat_map(move |&g| {
                                        let first = c * len + ((g as usize) << suffix);
                                        wanted[first..first + (1 << suffix)].iter().copied()
                                    })
                                })
                                .collect::<Vec<_>>();
                            assert_eq!(
                                packed.to_host_vec_on(&stream).unwrap(),
                                expected_packed,
                                "selected h={h} b={b} p={p} rank={rank} compact={compact}"
                            );
                        }
                    }
                }
            }
        }
    }
}

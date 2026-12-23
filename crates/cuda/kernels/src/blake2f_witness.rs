//! Device-resident column planes for `Blake2fRound` (`K = 10`, `W = 5,998`).

use crate::{
    cudart::{
        allocation::{DeviceAllocation, PinnedSlabPool},
        binding::{cudaError_t, cudaMemsetAsync, cudaStream_t},
        error::cuda_check,
        memory_pool::CudaMemPool,
        stream::CudaStream,
    },
    matrix::{PackedBacking, PackedMatrix},
    KoalaBear as F,
};
use rv64::witness::{
    Blake2fSegment, BLAKE2F_MAX_ROUND_BLK, BLAKE2F_ROUNDS_PER_ROW, BLAKE2F_SEGMENT_MAX_ROWS,
    NATIVE_BYTE_BINS,
};
use std::{ptr, sync::Arc};

const ROUND_WIDTHS: &[u8] = include!(concat!(env!("OUT_DIR"), "/blake2f_widths.rs"));
const ROUND_WIDTH: usize = ROUND_WIDTHS.len();

unsafe extern "C" {
    fn native_blake2f_witness(
        segments: *const Blake2fSegment,
        segment_count: u32,
        offsets: *const u32,
        data: *mut u8,
        byte_counts: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
}

pub fn write(
    segments: &[Blake2fSegment],
    total_rows: usize,
    widths: Vec<u8>,
    bytes: Option<&DeviceAllocation<u32>>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    uploads: &mut PinnedSlabPool,
) -> Result<PackedMatrix<F>, &'static str> {
    if total_rows == 0 || segments.is_empty() {
        return Err("empty CUDA Blake2fRound packet");
    }
    if widths.len() != ROUND_WIDTH {
        return Err("CUDA Blake2fRound widths length mismatch");
    }
    if widths != ROUND_WIDTHS {
        return Err("CUDA Blake2fRound column width mismatch");
    }
    if bytes.is_some_and(|b| b.len() < NATIVE_BYTE_BINS) {
        return Err("CUDA Blake2fRound byte_counts buffer too small");
    }
    let mut expected_offset = 0usize;
    for seg in segments {
        if seg.row_offset as usize != expected_offset {
            return Err("CUDA Blake2fRound segment row_offset discontinuity");
        }
        if !(1..=BLAKE2F_SEGMENT_MAX_ROWS).contains(&seg.row_count) {
            return Err("CUDA Blake2fRound segment row_count out of range");
        }
        if !(1..=BLAKE2F_ROUNDS_PER_ROW).contains(&usize::from(seg.last_delta)) {
            return Err("CUDA Blake2fRound segment last_delta out of range");
        }
        if usize::from(seg.round_blk) + usize::from(seg.row_count) - 1
            > usize::from(BLAKE2F_MAX_ROUND_BLK)
        {
            return Err("CUDA Blake2fRound segment round_blk out of range");
        }
        expected_offset = expected_offset
            .checked_add(usize::from(seg.row_count))
            .ok_or("Blake2f row offset overflow")?;
    }
    if expected_offset != total_rows {
        return Err("CUDA Blake2fRound total_rows mismatch");
    }
    let (offsets, size) = PackedMatrix::<F>::column_planes(&widths, total_rows + 1);
    let offsets = offsets
        .into_iter()
        .map(|offset| u32::try_from(offset).map_err(|_| "CUDA Blake2fRound column offset"))
        .collect::<Result<Vec<_>, _>>()?;
    let offsets = uploads.allocate(&offsets)?;
    let input = uploads.allocate(segments)?;
    let data = DeviceAllocation::<u8>::alloc_async_from_pool(size, stream.clone(), pool)
        .map_err(|_| "CUDA Blake2fRound column allocation")?;
    cuda_check(unsafe { cudaMemsetAsync(data.as_mut_ptr().cast(), 0, size, stream.as_raw()) })
        .map_err(|_| "CUDA Blake2fRound column initialization")?;
    let byte_counts = bytes.map_or(ptr::null_mut(), DeviceAllocation::as_mut_ptr);
    let seg_count =
        u32::try_from(segments.len()).map_err(|_| "CUDA Blake2fRound segment count overflow")?;
    cuda_check(unsafe {
        native_blake2f_witness(
            input.as_ptr(),
            seg_count,
            offsets.as_ptr(),
            data.as_mut_ptr(),
            byte_counts,
            stream.as_raw(),
        )
    })
    .map_err(|_| "CUDA Blake2fRound trace generation")?;
    Ok(PackedMatrix::new(
        PackedBacking::Device(data),
        total_rows.next_power_of_two(),
        total_rows,
        widths,
        stream,
        pool,
    ))
}

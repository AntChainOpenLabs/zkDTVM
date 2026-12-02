//! Device-resident column planes for complete Keccak rounds.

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
use rv32::witness::{KeccakPermRecord, KeccakWitnessLayout};
use std::{ptr, sync::Arc};

const _: () = assert!(size_of::<KeccakWitnessLayout>() == 512);

unsafe extern "C" {
    fn native_keccak_witness(
        records: *const KeccakPermRecord,
        count: u32,
        layout: *const KeccakWitnessLayout,
        offsets: *const u32,
        data: *mut u8,
        byte_counts: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
}

pub fn write(
    records: &[&[KeccakPermRecord]],
    layout: &KeccakWitnessLayout,
    widths: Vec<u8>,
    bytes: Option<&DeviceAllocation<u32>>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    uploads: &mut PinnedSlabPool,
) -> Result<PackedMatrix<F>, &'static str> {
    const ROWS_PER_RECORD: usize = 12;
    let count: usize = records.iter().map(|chunk| chunk.len()).sum();
    let stored = count * ROWS_PER_RECORD;
    let (offsets, size) = PackedMatrix::<F>::column_planes(&widths, stored + 1);
    let offsets = offsets
        .into_iter()
        .map(|offset| u32::try_from(offset).map_err(|_| "CUDA Keccak column offset"))
        .collect::<Result<Vec<_>, _>>()?;
    let offsets = uploads.allocate(&offsets)?;
    let input = uploads.allocate_chunks(records)?;
    let data = DeviceAllocation::<u8>::alloc_async_from_pool(size, stream.clone(), pool)
        .map_err(|_| "CUDA Keccak column allocation")?;
    cuda_check(unsafe { cudaMemsetAsync(data.as_mut_ptr().cast(), 0, size, stream.as_raw()) })
        .map_err(|_| "CUDA Keccak column initialization")?;
    let byte_counts = bytes.map_or(ptr::null_mut(), DeviceAllocation::as_mut_ptr);
    cuda_check(unsafe {
        native_keccak_witness(
            input.as_ptr(),
            count as u32,
            layout,
            offsets.as_ptr(),
            data.as_mut_ptr(),
            byte_counts,
            stream.as_raw(),
        )
    })
    .map_err(|_| "CUDA Keccak trace generation")?;
    Ok(PackedMatrix::new(
        PackedBacking::Device(data),
        stored.next_power_of_two(),
        stored,
        widths,
        stream,
        pool,
    ))
}

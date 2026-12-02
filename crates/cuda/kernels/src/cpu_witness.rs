//! Prepared ROM and direct packed columns for the instruction-ordered trace.

use crate::{
    cudart::{
        allocation::{DeviceAllocation, HostUpload, PinnedSlabPool},
        binding::{cudaError_t, cudaMemsetAsync, cudaStream_t},
        error::cuda_check,
        memory_pool::CudaMemPool,
        stream::CudaStream,
    },
    matrix::{PackedBacking, PackedMatrix},
    KoalaBear as F,
};
use rv32::witness::{
    AluRecord, AluSpan, AluWitness, CpuRomRecord, CpuStepRecord, CpuWitnessSpec, DivRem256Record,
    Fixed256Record,
};
use std::{ptr, sync::Arc};

pub type Rom = DeviceAllocation<CpuRomRecord>;
pub type Counts = DeviceAllocation<u32>;
const TILE: usize = 256;

unsafe extern "C" {
    fn native_cpu_heads(
        records: *const CpuStepRecord,
        count: u32,
        heads: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_cpu_expand(
        records: *const CpuStepRecord,
        count: u32,
        rom: *const CpuRomRecord,
        spec: CpuWitnessSpec,
        tile_prefix: *const u32,
        columns: *const u64,
        output: *mut u8,
        program: *mut u32,
        bytes: *mut u32,
        padding: bool,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_alu_expand(
        records: *const AluRecord,
        count: u32,
        family: u32,
        lanes: u32,
        columns: *const u64,
        output: *mut u8,
        counts: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_static_column(
        counts: *const u32,
        length: u32,
        image: bool,
        output: *mut u8,
        present: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_fixed256_expand(
        records: *const std::ffi::c_void,
        count: u32,
        code: u32,
        columns: *const u64,
        output: *mut u8,
        counts: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
}

pub fn rom(entries: &[CpuRomRecord], uploads: &mut PinnedSlabPool) -> Result<Rom, &'static str> {
    uploads.allocate(entries)
}

pub fn counts(
    size: usize,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<Counts, &'static str> {
    let data = Counts::alloc_async_from_pool(size, stream.clone(), pool)
        .map_err(|_| "CUDA witness demand allocation")?;
    cuda_check(unsafe {
        cudaMemsetAsync(data.as_mut_ptr().cast(), 0, data.byte_len(), stream.as_raw())
    })
    .map_err(|_| "CUDA witness demand initialization")?;
    Ok(data)
}

pub fn static_columns(
    source: &Counts,
    capacity: usize,
    image: bool,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<Vec<Option<PackedMatrix<F>>>, &'static str> {
    let blocks = source.len().div_ceil(capacity);
    let present = counts(blocks, stream, pool)?;
    let width = if image { 1 } else { 4 };
    let mut traces = Vec::with_capacity(blocks);
    for block in 0..blocks {
        let first = block * capacity;
        let length = capacity.min(source.len() - first);
        let data =
            DeviceAllocation::alloc_async_from_pool((length + 1) * width, stream.clone(), pool)
                .map_err(|_| "CUDA Static column allocation")?;
        cuda_check(unsafe {
            native_static_column(
                source.as_ptr().add(first),
                length as u32,
                image,
                data.as_mut_ptr(),
                present.as_mut_ptr().add(block),
                stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA Static column encoding")?;
        traces.push(PackedMatrix::new(
            PackedBacking::Device(data),
            length.next_power_of_two(),
            length,
            vec![width as u8],
            stream,
            pool,
        ));
    }
    let flags = present.to_host_vec_on(stream).map_err(|_| "CUDA Static block inventory")?;
    Ok(traces
        .into_iter()
        .zip(flags)
        .map(|(trace, active)| (active != 0).then_some(trace))
        .collect())
}

fn column_storage(
    widths: &[u8],
    stored: usize,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    uploads: &mut PinnedSlabPool,
) -> Result<(DeviceAllocation<u64>, DeviceAllocation<u8>), &'static str> {
    let (offsets, size) = PackedMatrix::<F>::column_planes(widths, stored + 1);
    let columns = offsets
        .into_iter()
        .zip(widths)
        .map(|(offset, &width)| {
            ((offset as u64) << 2) | if width == 0 { 3 } else { u64::from(width.ilog2()) }
        })
        .collect::<Vec<_>>();
    let columns = uploads.allocate(&columns)?;
    let data = DeviceAllocation::alloc_async_from_pool(size, stream.clone(), pool)
        .map_err(|_| "CUDA record witness column allocation")?;
    Ok((columns, data))
}

pub fn write(
    rom: &Rom,
    records: &DeviceAllocation<CpuStepRecord>,
    spec: &CpuWitnessSpec,
    widths: Vec<u8>,
    program: Option<&Counts>,
    bytes: Option<&Counts>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    uploads: &mut PinnedSlabPool,
) -> Result<PackedMatrix<F>, &'static str> {
    let count = records.len();
    let height = count.next_power_of_two();
    let stored = count + usize::from(count < height);
    let (columns, data) = column_storage(&widths, stored, stream, pool, uploads)?;
    let prefix = if spec.full != 0 {
        None
    } else {
        let heads = Counts::alloc_async_from_pool(count.div_ceil(TILE), stream.clone(), pool)
            .map_err(|_| "CUDA Cpu head counts allocation")?;
        let prefix = Counts::alloc_async_from_pool(heads.len(), stream.clone(), pool)
            .map_err(|_| "CUDA Cpu head prefix allocation")?;
        cuda_check(unsafe {
            native_cpu_heads(records.as_ptr(), count as u32, heads.as_mut_ptr(), stream.as_raw())
        })
        .map_err(|_| "CUDA Cpu head counts")?;
        crate::ram_witness::scan(&heads, &prefix, stream, pool)?;
        Some(prefix)
    };
    cuda_check(unsafe {
        native_cpu_expand(
            records.as_ptr(),
            count as u32,
            rom.as_ptr(),
            *spec,
            prefix.as_ref().map_or(ptr::null(), Counts::as_ptr),
            columns.as_ptr(),
            data.as_mut_ptr(),
            program.map_or(ptr::null_mut(), Counts::as_mut_ptr),
            bytes.map_or(ptr::null_mut(), Counts::as_mut_ptr),
            count < height,
            stream.as_raw(),
        )
    })
    .map_err(|_| "CUDA Cpu trace expansion")?;
    Ok(PackedMatrix::new(PackedBacking::Device(data), height, stored, widths, stream, pool))
}

pub fn alu<P: Send + Sync + 'static>(
    family: AluWitness,
    spans: Arc<[AluSpan<P>]>,
    widths: Vec<u8>,
    bytes: Option<&Counts>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    uploads: &mut PinnedSlabPool,
) -> Result<PackedMatrix<F>, &'static str> {
    let count: usize = spans.iter().map(|span| span.range.len()).sum();
    use prover_core::schema::manifest::profile::Profile;
    let lanes = match family {
        AluWitness::Bitwise => Profile::Bitwise,
        AluWitness::Shift => Profile::Shift,
        AluWitness::Mul => Profile::Mul,
    }
    .lanes();
    if matches!(family, AluWitness::Shift) && count % lanes != 0 {
        return Err("incomplete Shift transport row");
    }
    let stored = count.div_ceil(lanes);
    let (columns, data) = column_storage(&widths, stored, stream, pool, uploads)?;
    let records = DeviceAllocation::alloc_async_from_pool(count, stream.clone(), pool)
        .map_err(|_| "CUDA ALU record allocation")?;
    let mut upload = HostUpload::new(spans, (), stream, pool);
    let mut offset = 0;
    for span in upload.source.iter() {
        unsafe { records.enqueue_copy_from_host_at(offset, span.records()) }
            .map_err(|_| "CUDA ALU records upload")?;
        offset += span.range.len();
    }
    upload.record_dma().map_err(|_| "CUDA ALU upload event")?;
    cuda_check(unsafe {
        native_alu_expand(
            records.as_ptr(),
            count as u32,
            family as u32,
            lanes as u32,
            columns.as_ptr(),
            data.as_mut_ptr(),
            bytes.map_or(ptr::null_mut(), Counts::as_mut_ptr),
            stream.as_raw(),
        )
    })
    .map_err(|_| "CUDA ALU trace expansion")?;
    upload.complete().map_err(|_| "CUDA ALU upload completion")?;
    Ok(PackedMatrix::new(
        PackedBacking::Device(data),
        stored.next_power_of_two(),
        stored,
        widths,
        stream,
        pool,
    ))
}

pub fn fixed256(
    code: u32,
    records: &[&[Fixed256Record]],
    widths: Vec<u8>,
    bytes: Option<&Counts>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    uploads: &mut PinnedSlabPool,
) -> Result<PackedMatrix<F>, &'static str> {
    expand_fixed256(code, records, widths, bytes, stream, pool, uploads)
}

pub fn divrem256(
    records: &[&[DivRem256Record]],
    widths: Vec<u8>,
    bytes: Option<&Counts>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    uploads: &mut PinnedSlabPool,
) -> Result<PackedMatrix<F>, &'static str> {
    expand_fixed256(0x013f, records, widths, bytes, stream, pool, uploads)
}

fn expand_fixed256<R: Copy + Send + Sync + 'static>(
    code: u32,
    records: &[&[R]],
    widths: Vec<u8>,
    bytes: Option<&Counts>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    uploads: &mut PinnedSlabPool,
) -> Result<PackedMatrix<F>, &'static str> {
    let stored = records.iter().map(|chunk| chunk.len()).sum();
    let (columns, data) = column_storage(&widths, stored, stream, pool, uploads)?;
    let records = uploads.allocate_chunks(records)?;
    cuda_check(unsafe {
        native_fixed256_expand(
            records.as_ptr().cast(),
            stored as u32,
            code,
            columns.as_ptr(),
            data.as_mut_ptr(),
            bytes.map_or(ptr::null_mut(), Counts::as_mut_ptr),
            stream.as_raw(),
        )
    })
    .map_err(|_| "CUDA fixed precompile expansion")?;
    Ok(PackedMatrix::new(
        PackedBacking::Device(data),
        stored.next_power_of_two(),
        stored,
        widths,
        stream,
        pool,
    ))
}

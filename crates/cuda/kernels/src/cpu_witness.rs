//! Prepared ROM and direct packed columns for the instruction-ordered trace.

use crate::{
    cudart::{
        allocation::{DeviceAllocation, DeviceInterval, HostUpload, PinnedSlabPool, UploadTiming},
        binding::{cudaError_t, cudaMemsetAsync, cudaStream_t},
        error::cuda_check,
        memory_pool::CudaMemPool,
        stream::{CudaEvent, CudaStream},
    },
    matrix::{PackedBacking, PackedMatrix},
    KoalaBear as F,
};
use prover_core::schema::manifest::profile::Profile;
use rv64::{
    native_record::{CpuRomRecord, CpuStepRecord},
    witness::{AluFamily, AluRecord, AluSpan, CpuWitnessSpec},
};
use std::{ptr, sync::Arc};

pub type Rom = DeviceAllocation<CpuRomRecord>;
pub type Counts = DeviceAllocation<u32>;

#[derive(Default)]
pub struct Timings {
    pub upload: UploadTiming,
    pub wait: Option<DeviceInterval>,
    pub writer: Option<DeviceInterval>,
}

impl Timings {
    pub fn enabled() -> Option<Self> {
        prover_core::witness_diagnostics().then(Self::default)
    }

    pub fn report(&self, kind: &str, rows: usize, bytes: usize) -> Result<(), &'static str> {
        let elapsed = |interval: &Option<DeviceInterval>| {
            interval.as_ref().map_or(Ok(0.0), DeviceInterval::elapsed_ms)
        };
        tracing::debug!(target: "zkdtvm::diagnostics",
            "WITNESS_GPU kind={} rows={} bytes={} copy_ns={} h2d_ms={} wait_ms={} writer_ms={}",
            kind,
            rows,
            bytes,
            self.upload.copy_ns,
            elapsed(&self.upload.dma)?,
            elapsed(&self.wait)?,
            elapsed(&self.writer)?
        );
        Ok(())
    }
}

unsafe extern "C" {
    fn native_cpu_expand64(
        records: *const CpuStepRecord,
        count: u32,
        rom: *const CpuRomRecord,
        spec: CpuWitnessSpec,
        columns: *const u64,
        output: *mut u8,
        program: *mut u32,
        bytes: *mut u32,
        padding: bool,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_high_expand64(
        records: *const u64,
        count: u32,
        columns: *const u64,
        output: *mut u8,
        counts: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_byte_mem_expand64(
        records: *const [u64; 4],
        count: u32,
        columns: *const u64,
        output: *mut u8,
        counts: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_alu_expand64(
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
    fn native_calls_expand64(
        records: *const std::ffi::c_void,
        stored: u32,
        family: u32,
        width: u32,
        columns: *const u64,
        output: *mut u8,
        counts: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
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

/// # Safety
/// The upload must be the immutable replay slice validated against this ROM.
/// The caller orders uploads and count updates before use on this stream.
pub unsafe fn write(
    rom: &Rom,
    records: &DeviceAllocation<CpuStepRecord>,
    spec: &CpuWitnessSpec,
    widths: Vec<u8>,
    program: Option<&Counts>,
    bytes: Option<&Counts>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    uploads: &mut PinnedSlabPool,
    timing: Option<&mut Timings>,
) -> Result<PackedMatrix<F>, &'static str> {
    let count = records.len();
    let owner = Some(stream.device().map_err(|_| "CUDA CPU stream")? as usize);
    if !Arc::ptr_eq(uploads.stream(), stream)
        || rom.device_id() != owner
        || records.device_id() != owner
        || Some(pool.device_id() as usize) != owner
        || program.is_some_and(|bins| bins.device_id() != owner || bins.len() < rom.len())
        || bytes.is_some_and(|bins| {
            bins.device_id() != owner || bins.len() != rv64::witness::NATIVE_BYTE_BINS
        })
    {
        return Err("invalid RV64 CPU device or count table");
    }
    if count == 0
        || rom.len() == 0
        || spec.full > 1
        || widths.iter().any(|w| !matches!(w, 0 | 1 | 2 | 4))
        || count > 1 << 23
        || widths.len() != if spec.full != 0 { 80 } else { 104 }
        || (spec.full != 0
            && (!count.is_power_of_two()
                || spec.first_step.checked_add(count as u32) != Some(spec.end_step)))
    {
        return Err("invalid RV64 CPU geometry");
    }
    let height = count.next_power_of_two();
    let stored = count + usize::from(count < height);
    let (columns, data) = column_storage(&widths, stored, stream, pool, uploads)?;
    // Replay supplies the true clock even when a U256 operation spans two rows.
    let timer = timing.as_ref().map(|_| DeviceInterval::begin(stream)).transpose()?;
    cuda_check(unsafe {
        native_cpu_expand64(
            records.as_ptr(),
            count as u32,
            rom.as_ptr(),
            *spec,
            columns.as_ptr(),
            data.as_mut_ptr(),
            program.map_or(ptr::null_mut(), Counts::as_mut_ptr),
            bytes.map_or(ptr::null_mut(), Counts::as_mut_ptr),
            count < height,
            stream.as_raw(),
        )
    })
    .map_err(|_| "CUDA Cpu trace expansion")?;
    if let (Some(timing), Some(timer)) = (timing, timer) {
        timer.end(stream)?;
        timing.writer = Some(timer);
    }
    Ok(PackedMatrix::new(PackedBacking::Device(data), height, stored, widths, stream, pool))
}

fn expand_spans<P: Send + Sync + 'static, R: Copy + Send + Sync + 'static>(
    profile: Profile,
    spans: Arc<[AluSpan<P, R>]>,
    count: usize,
    widths: Vec<u8>,
    bytes: Option<&Counts>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    uploads: &mut PinnedSlabPool,
    mut timing: Option<&mut Timings>,
    launch: impl FnOnce(*const R, u32, *const u64, *mut u8, *mut u32, cudaStream_t) -> cudaError_t,
) -> Result<PackedMatrix<F>, &'static str> {
    let stored = count.div_ceil(profile.lanes());
    macro_rules! failure {
        ($stage:literal) => {
            match profile {
                Profile::WideHigh => concat!("CUDA WideHigh ", $stage),
                Profile::ByteMem => concat!("CUDA ByteMem ", $stage),
                _ => concat!("CUDA ALU ", $stage),
            }
        };
    }
    let (columns, data) = column_storage(&widths, stored, stream, pool, uploads)?;
    let records = DeviceAllocation::alloc_async_from_pool(count, stream.clone(), pool)
        .map_err(|_| failure!("record allocation"))?;
    let mut upload = HostUpload::new(spans, (), stream, pool);
    let dma = timing.as_ref().map(|_| DeviceInterval::begin(stream)).transpose()?;
    let mut offset = 0;
    for span in upload.source.iter() {
        unsafe { records.enqueue_copy_from_host_at(offset, span.records()) }
            .map_err(|_| failure!("records upload"))?;
        offset += span.range.len();
    }
    if let (Some(timing), Some(dma)) = (timing.as_deref_mut(), dma) {
        dma.end(stream)?;
        timing.upload.dma = Some(dma);
    }
    upload.record_dma().map_err(|_| failure!("upload event"))?;
    let timer = timing.as_ref().map(|_| DeviceInterval::begin(stream)).transpose()?;
    cuda_check(launch(
        records.as_ptr(),
        count as u32,
        columns.as_ptr(),
        data.as_mut_ptr(),
        bytes.map_or(ptr::null_mut(), Counts::as_mut_ptr),
        stream.as_raw(),
    ))
    .map_err(|_| failure!("trace expansion"))?;
    if let (Some(timing), Some(timer)) = (timing, timer) {
        timer.end(stream)?;
        timing.writer = Some(timer);
    }
    upload.complete().map_err(|_| failure!("upload completion"))?;
    Ok(PackedMatrix::new(
        PackedBacking::Device(data),
        stored.next_power_of_two(),
        stored,
        widths,
        stream,
        pool,
    ))
}

pub fn alu<P: Send + Sync + 'static>(
    family: AluFamily,
    spans: Arc<[AluSpan<P, AluRecord>]>,
    widths: Vec<u8>,
    bytes: Option<&Counts>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    uploads: &mut PinnedSlabPool,
    timing: Option<&mut Timings>,
) -> Result<PackedMatrix<F>, &'static str> {
    let mut count = 0usize;
    for span in spans.iter() {
        let records = span.source.records.get(span.range.clone()).ok_or("invalid ALU span")?;
        count = count.checked_add(records.len()).ok_or("RV64 ALU record count")?;
        if !records.iter().all(|record| record.valid_for(family)) {
            return Err("invalid RV64 ALU slot");
        }
    }
    let (family_profile, expected_width) = match family {
        AluFamily::Bitwise => (Profile::Bitwise, 112),
        AluFamily::Shift => (Profile::Shift, 139),
        AluFamily::Mul => (Profile::Mul, 164),
        AluFamily::DivRem => (Profile::DivRem, 80),
    };
    let lanes = family_profile.lanes();
    if count == 0 || count > u32::MAX as usize || widths.len() != expected_width {
        return Err("invalid RV64 ALU geometry");
    }
    if matches!(family, AluFamily::Shift) && count % lanes != 0 {
        return Err("incomplete Shift transport row");
    }
    expand_spans(
        family_profile,
        spans,
        count,
        widths,
        bytes,
        stream,
        pool,
        uploads,
        timing,
        |records, count, columns, data, counts, stream| unsafe {
            native_alu_expand64(
                records,
                count,
                family as u32,
                lanes as u32,
                columns,
                data,
                counts,
                stream,
            )
        },
    )
}

/// Write the WideHigh trace from replay events. Each event pairs an execution step
/// with the upper 32 result bits, which the trace stores as two 16-bit limbs.
pub fn wide_high<P: Send + Sync + 'static>(
    event_spans: Arc<[AluSpan<P, u64>]>,
    column_widths: Vec<u8>,
    bytes: Option<&Counts>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    uploads: &mut PinnedSlabPool,
    timing: Option<&mut Timings>,
) -> Result<PackedMatrix<F>, &'static str> {
    const LANES: usize = Profile::WideHigh.lanes();

    let count: usize = event_spans.iter().map(|span| span.range.len()).sum();
    if count == 0
        || count > (LANES << 21)
        || column_widths != [[1, 2, 2, 2, 2]; LANES].as_flattened()
    {
        return Err("invalid WideHigh geometry");
    }
    expand_spans(
        Profile::WideHigh,
        event_spans,
        count,
        column_widths,
        bytes,
        stream,
        pool,
        uploads,
        timing,
        |records, count, columns, data, counts, stream| unsafe {
            native_high_expand64(records, count, columns, data, counts, stream)
        },
    )
}

pub fn byte_mem<P: Send + Sync + 'static>(
    spans: Arc<[AluSpan<P, [u64; 4]>]>,
    widths: Vec<u8>,
    bytes: Option<&Counts>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    uploads: &mut PinnedSlabPool,
    timing: Option<&mut Timings>,
) -> Result<PackedMatrix<F>, &'static str> {
    const LANES: usize = Profile::ByteMem.lanes();
    const LANE_WIDTHS: [u8; 36] = [
        1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 1, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2,
        2, 1, 1, 1, 1, 1,
    ];

    let count: usize = spans.iter().map(|span| span.range.len()).sum();
    if count == 0 || count > (LANES << 21) || widths != [LANE_WIDTHS; LANES].as_flattened() {
        return Err("invalid ByteMem geometry");
    }
    expand_spans(
        Profile::ByteMem,
        spans,
        count,
        widths,
        bytes,
        stream,
        pool,
        uploads,
        timing,
        |records, count, columns, data, counts, stream| unsafe {
            native_byte_mem_expand64(records, count, columns, data, counts, stream)
        },
    )
}

type UploadCalls<'a> = Box<
    dyn FnOnce(
            &mut PinnedSlabPool,
            Option<&mut UploadTiming>,
        ) -> Result<DeviceAllocation<u8>, &'static str>
        + 'a,
>;

/// The upload reservation covers only the input records. Output columns are allocated
/// when the call writer has a compute reservation.
pub struct CallUpload<'a> {
    count: usize,
    family: u32,
    kind: &'static str,
    bytes: usize,
    upload: UploadCalls<'a>,
}

impl<'a> CallUpload<'a> {
    pub fn new(records: rv64::witness::CallRecords<'a>) -> Result<Self, &'static str> {
        use rv64::witness::CallRecords::*;

        fn generated<'b, T: std::marker::Copy>(
            count: usize,
            family: u32,
            kind: &'static str,
            next: &'b mut dyn FnMut() -> Result<T, &'static str>,
        ) -> CallUpload<'b> {
            CallUpload {
                count,
                family,
                kind,
                bytes: count.saturating_mul(size_of::<T>()),
                upload: Box::new(move |pool, timing| {
                    pool.allocate_generated(count, next, timing)
                        .map(DeviceAllocation::into_device_bytes)
                }),
            }
        }

        let plan = match records {
            Swap256(count, next) => generated(count, 5, "Swap256", next),
            ReverseCopy32(count, next) => generated(count, 6, "ReverseCopy32", next),
            ShortReverse(count, next) => generated(count, 7, "ShortReverse", next),
            Uint256MulLo(count, next) => generated(count, 8, "Uint256MulLo", next),
            ShortMulLo(count, next) => generated(count, 9, "ShortMulLo", next),
            Shift256(count, next) => generated(count, 10, "Shift256", next),
            ShortShift(count, next) => generated(count, 11, "ShortShift", next),
            Uint256DivRem(count, next) => generated(count, 12, "Uint256DivRem", next),
            ProjectedDivRem(count, next) => generated(count, 13, "ProjectedDivRem", next),
            StreamAddCmp(count, next) => generated(count, 0, "AddCmp", next),
            StreamEquality(count, next) => generated(count, 1, "Equality", next),
            StreamCopy(count, fill) => Self {
                count,
                family: 2,
                kind: "MemcpyStream",
                bytes: count.saturating_mul(size_of::<rv64::witness::CopyChunk>()),
                upload: Box::new(move |pool, timing| {
                    pool.allocate_filled(count, fill, timing)
                        .map(DeviceAllocation::into_device_bytes)
                }),
            },
            StreamKeccak(count, next) => generated(count, 3, "Keccak", next),
            StreamSponge(count, next) => generated(count, 4, "Sponge", next),
        };
        if plan.count == 0 || plan.count > (1 << 23) {
            return Err("invalid RV64 call packet size");
        }
        Ok(plan)
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn submit(
        self,
        uploads: &mut PinnedSlabPool,
        timing: Option<&mut Timings>,
    ) -> Result<UploadedCalls, &'static str> {
        let buffer = (self.upload)(uploads, timing.map(|t| &mut t.upload))?;
        let producer = Arc::clone(uploads.stream());
        let ready = CudaEvent::new().map_err(|_| "CUDA call upload event")?;
        ready.record(&producer).map_err(|_| "CUDA call upload completion")?;
        Ok(UploadedCalls {
            buffer,
            producer,
            ready,
            family: self.family,
            count: self.count,
            kind: self.kind,
        })
    }
}

pub struct UploadedCalls {
    producer: Arc<CudaStream>,
    ready: CudaEvent,
    buffer: DeviceAllocation<u8>,
    family: u32,
    count: usize,
    kind: &'static str,
}

pub fn write_calls(
    records: UploadedCalls,
    widths: Vec<u8>,
    bytes: Option<&Counts>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    uploads: &mut PinnedSlabPool,
    timing: Option<&mut Timings>,
) -> Result<(PackedMatrix<F>, &'static str, usize, usize), &'static str> {
    let UploadedCalls { mut buffer, producer, ready, family, count, kind } = records;
    let device = pool.device_id() as usize;
    if stream.device().map_err(|_| "CUDA call device")? as usize != device
        || buffer.device_id() != Some(device)
        || bytes.is_some_and(|counts| counts.device_id() != Some(device))
        || !Arc::ptr_eq(uploads.stream(), stream)
    {
        return Err("incompatible RV64 call device or descriptor stream");
    }
    let mut timing = timing;
    if !Arc::ptr_eq(&producer, stream) {
        let wait = timing.as_ref().map(|_| DeviceInterval::begin(stream)).transpose()?;
        stream.wait_event(&ready).map_err(|_| "CUDA call upload dependency")?;
        // Until the consumer has queued the wait, the producer stream owns the buffer on drop.
        buffer.rebind_drop_stream(stream);
        if let (Some(t), Some(wait)) = (timing.as_deref_mut(), wait) {
            wait.end(stream)?;
            t.wait = Some(wait);
        }
    }
    let (columns, data) = column_storage(&widths, count, stream, pool, uploads)?;
    let timer = timing.as_ref().map(|_| DeviceInterval::begin(stream)).transpose()?;
    cuda_check(unsafe {
        native_calls_expand64(
            buffer.as_ptr().cast(),
            count as u32,
            family,
            widths.len() as u32,
            columns.as_ptr(),
            data.as_mut_ptr(),
            bytes.map_or(ptr::null_mut(), Counts::as_mut_ptr),
            stream.as_raw(),
        )
    })
    .map_err(|_| "CUDA RV64 call expansion")?;
    if let (Some(t), Some(timer)) = (timing, timer) {
        timer.end(stream)?;
        t.writer = Some(timer);
    }
    let matrix = PackedMatrix::new(
        PackedBacking::Device(data),
        count.next_power_of_two(),
        count,
        widths,
        stream,
        pool,
    );
    Ok((matrix, kind, count, buffer.len()))
}

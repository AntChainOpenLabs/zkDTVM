//! Address radix sort, RAM row layout, and resident trace expansion.

use crate::{
    cudart::{
        allocation::{
            copy_peer_tail, DeviceAllocation, DevicePlain, HostUpload, PinnedParkPool,
            PinnedSlabPool,
        },
        binding::{
            cudaError_t, cudaMemcpyAsync, cudaMemcpyKind_cudaMemcpyDeviceToDevice, cudaMemsetAsync,
            cudaStream_t,
        },
        error::cuda_check,
        memory_pool::CudaMemPool,
        stream::{CudaEvent, CudaStream},
    },
    matrix::{PackedBacking, PackedMatrix},
    KoalaBear as F,
};
use rv64::{
    native_record::{RamCutRecord, RAM_ACCESS_EVENTS_PER_ROW},
    witness::{RamCut, RamEffects, RamImageEntry, RamInput, RamRecord, RamStream, RAM_BUCKETS},
};
use std::{ffi::c_void, ptr, sync::Arc};

type Allocation<T> = DeviceAllocation<T>;
pub type Image = Allocation<RamImageEntry>;

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct Segment {
    address: u64,
    first: u32,
    image: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct ReplayTile {
    source: *const RamRecord,
    target: u32,
    count: u32,
}

const _: () = {
    assert!(size_of::<RamCut>() == 48);
    assert!(size_of::<Segment>() == 16);
    assert!(size_of::<RamRecord>() == 20);
    assert!(size_of::<RamImageEntry>() == 24);
};

// SAFETY: RamCut and its nested record contain only integers and share the CUDA Unit layout.
unsafe impl DevicePlain for RamCut {}

pub struct Rows {
    effects: Allocation<RamRecord>,
    segments: Allocation<Segment>,
    origin_offsets: Allocation<u32>,
    image: Arc<Image>,
    effect_base: u32,
}

impl Rows {
    pub fn device_id(&self) -> Option<usize> {
        self.effects.device_id()
    }
}

unsafe extern "C" {
    fn native_ram_assemble(
        tiles: *const ReplayTile,
        count: u32,
        records: *mut RamRecord,
        keys: *mut u64,
        indices: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_ram_sort(
        temp: *mut c_void,
        temp_size: *mut usize,
        input: *const RamRecord,
        count: i32,
        bits: i32,
        keys_in: *mut u64,
        keys_out: *mut u64,
        indices_in: *mut u32,
        indices_out: *mut u32,
        selector: *mut i32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_ram_scan(
        temp: *mut c_void,
        bytes: *mut usize,
        input: *const u32,
        output: *mut u32,
        count: i32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_ram_mark(
        addresses: *const u64,
        indices: *const u32,
        input: *const RamRecord,
        effects: *mut RamRecord,
        count: u32,
        masks: *mut u32,
        sizes: *mut u32,
        invalid: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_ram_segments(
        effects: *const RamRecord,
        count: u32,
        masks: *const u32,
        prefix: *const u32,
        segments: *mut Segment,
        segment_count: u32,
        image: *const RamImageEntry,
        image_count: u32,
        access: *mut u32,
        origin: *mut u32,
        image_used: *mut u32,
        invalid: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_ram_cuts(
        segments: *const Segment,
        segments_count: u32,
        offsets: *const u32,
        image: *const RamImageEntry,
        effects: *const RamRecord,
        capacity: u32,
        tail_split: u32,
        units: u32,
        cuts: *mut RamCut,
        origin: bool,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_ram_expand(
        segments: *const Segment,
        segments_count: u32,
        offsets: *const u32,
        image: *const RamImageEntry,
        effects: *const RamRecord,
        first: RamCut,
        last: RamCut,
        base: u32,
        first_row: u32,
        rows: u32,
        columns: *const u32,
        data: *mut u8,
        byte_counts: *mut u32,
        padding: bool,
        origin: bool,
        stream: cudaStream_t,
    ) -> cudaError_t;
}

fn alloc<T: Copy>(
    len: usize,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<Allocation<T>, &'static str> {
    Allocation::alloc_async_from_pool(len, stream.clone(), pool).map_err(|_| "CUDA RAM allocation")
}

fn clear<T: Copy>(data: &Allocation<T>, stream: &CudaStream) -> Result<(), &'static str> {
    cuda_check(unsafe {
        cudaMemsetAsync(data.as_mut_ptr().cast(), 0, data.byte_len(), stream.as_raw())
    })
    .map_err(|_| "CUDA RAM initialization")
}

pub fn image(
    entries: &[RamImageEntry],
    uploads: &mut PinnedSlabPool,
) -> Result<Image, &'static str> {
    uploads.allocate(entries)
}

// Event timing uses existing synchronization points and includes idle time on the stream.
fn stamp(stream: &CudaStream) -> Result<Option<CudaEvent>, &'static str> {
    if !prover_core::witness_diagnostics() {
        return Ok(None);
    }
    let event = CudaEvent::timed().map_err(|_| "CUDA RAM timing event")?;
    event.record(stream).map_err(|_| "CUDA RAM timing record")?;
    Ok(Some(event))
}

fn interval(start: &Option<CudaEvent>, end: &Option<CudaEvent>) -> f32 {
    start.as_ref().zip(end.as_ref()).and_then(|(a, b)| a.elapsed_ms(b).ok()).unwrap_or(-1.0)
}

struct UploadedEffects {
    records: Allocation<RamRecord>,
    bucket_offsets: [usize; RAM_BUCKETS + 1],
}

#[derive(Default)]
pub struct ReplayUploads {
    batches: Vec<(usize, UploadedEffects)>,
    ready: Option<CudaEvent>,
}

fn upload_effects<P: Send + Sync + 'static>(
    effects: Vec<RamEffects<P>>,
    ordinal: Option<usize>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<UploadedEffects, &'static str> {
    let mut bucket_offsets = [0; RAM_BUCKETS + 1];
    for bucket in 0..RAM_BUCKETS {
        bucket_offsets[bucket + 1] = bucket_offsets[bucket]
            + effects.iter().map(|group| group.buckets[bucket].len()).sum::<usize>();
    }
    let count = bucket_offsets[RAM_BUCKETS];
    let records = alloc::<RamRecord>(count, stream, pool)?;
    if count == 0 {
        return Ok(UploadedEffects { records, bucket_offsets });
    }
    let begin = stamp(stream)?;
    let sent = std::time::Instant::now();
    let mut upload = HostUpload::new(effects, (), stream, pool);
    for (bucket, &start) in bucket_offsets[..RAM_BUCKETS].iter().enumerate() {
        let mut offset = start;
        for group in upload.source.iter() {
            let segment = &group.buckets[bucket];
            if segment.is_empty() {
                continue;
            }
            unsafe { records.enqueue_copy_from_host_at(offset, segment) }
                .map_err(|_| "CUDA RAM segment upload")?;
            offset += segment.len();
        }
    }
    let end = stamp(stream)?;
    upload.record_dma().map_err(|_| "CUDA RAM upload event")?;
    let owner = upload.complete().map_err(|_| "CUDA RAM upload completion")?;
    if begin.is_some() {
        let host_ns = sent.elapsed().as_nanos();
        let released = std::time::Instant::now();
        drop(owner);
        let release_ns = released.elapsed().as_nanos();
        tracing::debug!(target: "zkdtvm::diagnostics", "ZKDTVM_RAM_UPLOAD ordinal={} events={count} bytes={} dma_stream_ms={} host_ns={host_ns} release_ns={release_ns}",
            ordinal.unwrap_or(usize::MAX), records.byte_len(), interval(&begin, &end));
    }
    Ok(UploadedEffects { records, bucket_offsets })
}

impl ReplayUploads {
    pub fn push<P: Send + Sync + 'static>(
        &mut self,
        ordinal: usize,
        effects: Vec<RamEffects<P>>,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Result<usize, &'static str> {
        let batch = upload_effects(effects, Some(ordinal), stream, pool)?;
        let events = batch.records.len();
        self.batches.push((ordinal, batch));
        Ok(events)
    }

    pub fn finish(&mut self, stream: &CudaStream) -> Result<(), &'static str> {
        let ready = CudaEvent::new().map_err(|_| "CUDA RAM staging event")?;
        ready.record(stream).map_err(|_| "CUDA RAM staging readiness")?;
        self.ready = Some(ready);
        self.batches.sort_unstable_by_key(|(ordinal, _)| *ordinal);
        if self.batches.iter().enumerate().any(|(i, (ordinal, _))| *ordinal != i) {
            return Err("disconnected RAM replay ordinal");
        }
        Ok(())
    }

    fn join(
        mut self,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
        uploads: &mut PinnedSlabPool,
    ) -> Result<SortBuffers, &'static str> {
        const RECORDS_PER_TILE: usize = 2048;

        stream
            .wait_event(&self.ready.take().expect("completed replay uploads"))
            .map_err(|_| "CUDA RAM staging dependency")?;
        let mut bucket_offsets = [0; RAM_BUCKETS + 1];
        for (_, batch) in &self.batches {
            for (count, range) in
                bucket_offsets[1..].iter_mut().zip(batch.bucket_offsets.windows(2))
            {
                *count += range[1] - range[0];
            }
        }
        for bucket in 0..RAM_BUCKETS {
            bucket_offsets[bucket + 1] += bucket_offsets[bucket];
        }
        let count = bucket_offsets[RAM_BUCKETS];
        i32::try_from(count).map_err(|_| "CUDA RAM assembly extent")?;
        let records = alloc::<RamRecord>(count, stream, pool)?;
        let keys = alloc::<u64>(count, stream, pool)?;
        let indices = alloc::<u32>(count, stream, pool)?;
        let mut next = bucket_offsets;
        let mut tiles = Vec::new();
        for (_, batch) in &mut self.batches {
            batch.records.rebind_drop_stream(stream);
            for (offset, range) in
                next[..RAM_BUCKETS].iter_mut().zip(batch.bucket_offsets.windows(2))
            {
                let first = range[0];
                let count = range[1] - first;
                // Stable radix order depends on replay order within each address bucket.
                for start in (0..count).step_by(RECORDS_PER_TILE) {
                    tiles.push(ReplayTile {
                        source: batch.records.as_ptr().wrapping_add(first + start),
                        target: (*offset + start) as u32,
                        count: RECORDS_PER_TILE.min(count - start) as u32,
                    });
                }
                *offset += count;
            }
        }
        if !tiles.is_empty() {
            let tiles = uploads.allocate(&tiles)?;
            cuda_check(unsafe {
                native_ram_assemble(
                    tiles.as_ptr(),
                    tiles.len() as u32,
                    records.as_mut_ptr(),
                    keys.as_mut_ptr(),
                    indices.as_mut_ptr(),
                    stream.as_raw(),
                )
            })
            .map_err(|_| "CUDA RAM replay bucket assembly")?;
        }
        for (_, mut batch) in self.batches {
            batch
                .records
                .try_free_async(stream)
                .map_err(|_| "CUDA RAM replay upload retirement")?;
        }
        Ok(SortBuffers {
            records,
            keys,
            indices,
            key_bits: radix_key_bits(&bucket_offsets),
            keys_ready: true,
        })
    }
}

struct SortBuffers {
    records: Allocation<RamRecord>,
    keys: Allocation<u64>,
    indices: Allocation<u32>,
    key_bits: i32,
    keys_ready: bool,
}

// Sorting uses eight-byte cell indices. Addresses below 4 GiB need 29 key bits.
// The last bucket also holds higher addresses, which require the full 45 bits.
fn radix_key_bits(bucket_offsets: &[usize; RAM_BUCKETS + 1]) -> i32 {
    if bucket_offsets[RAM_BUCKETS] == bucket_offsets[RAM_BUCKETS - 1] {
        29
    } else {
        45
    }
}

fn sort_addresses<P: Send + Sync + 'static>(
    input: RamInput<P, Arc<ReplayUploads>>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    uploads: &mut PinnedSlabPool,
) -> Result<SortBuffers, &'static str> {
    let SortBuffers { records, keys, indices, key_bits, keys_ready } = match input {
        RamInput::Host(effects) => {
            let UploadedEffects { records, bucket_offsets } =
                upload_effects(effects, None, stream, pool)?;
            SortBuffers {
                keys: alloc(records.len(), stream, pool)?,
                indices: alloc(records.len(), stream, pool)?,
                key_bits: radix_key_bits(&bucket_offsets),
                keys_ready: false,
                records,
            }
        }
        RamInput::Device { batches, .. } => Arc::try_unwrap(batches)
            .map_err(|_| "CUDA RAM replay upload must have one owner")?
            .join(stream, pool, uploads)?,
    };
    let count = records.len();
    let count_i32 = i32::try_from(count).map_err(|_| "CUDA RAM radix extent")?;
    if count == 0 {
        return Err("empty RAM request should not be staged");
    }
    let alternate_keys = alloc::<u64>(count, stream, pool)?;
    let alternate_indices = alloc::<u32>(count, stream, pool)?;
    let run = |temp, bytes: &mut usize, selector: &mut i32| {
        cuda_check(unsafe {
            native_ram_sort(
                temp,
                bytes,
                if keys_ready { ptr::null() } else { records.as_ptr() },
                count_i32,
                key_bits,
                keys.as_mut_ptr(),
                alternate_keys.as_mut_ptr(),
                indices.as_mut_ptr(),
                alternate_indices.as_mut_ptr(),
                selector,
                stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA RAM radix sort")
    };
    let mut scratch_bytes = 0;
    let mut selector = 0;
    run(ptr::null_mut(), &mut scratch_bytes, &mut selector)?;
    let scratch = alloc::<u8>(scratch_bytes, stream, pool)?;
    run(scratch.as_mut_ptr().cast(), &mut scratch_bytes, &mut selector)?;
    let (keys, indices) =
        if selector == 0 { (keys, indices) } else { (alternate_keys, alternate_indices) };
    Ok(SortBuffers { records, keys, indices, key_bits, keys_ready: true })
}

pub(crate) fn scan(
    input: &Allocation<u32>,
    output: &Allocation<u32>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<(), &'static str> {
    let len = i32::try_from(input.len()).map_err(|_| "CUDA RAM scan extent")?;
    let run = |temp, bytes: &mut usize| {
        cuda_check(unsafe {
            native_ram_scan(temp, bytes, input.as_ptr(), output.as_mut_ptr(), len, stream.as_raw())
        })
        .map_err(|_| "CUDA witness prefix scan")
    };
    let mut bytes = 0;
    run(ptr::null_mut(), &mut bytes)?;
    let scratch = alloc::<u8>(bytes, stream, pool)?;
    run(scratch.as_mut_ptr().cast(), &mut bytes)
}

fn read_scan_total(
    prefix_sums: &Allocation<u32>,
    stream: &CudaStream,
) -> Result<usize, &'static str> {
    prefix_sums
        .to_host_range_on(prefix_sums.len() - 1..prefix_sums.len(), stream)
        .map(|v| v[0] as usize)
        .map_err(|_| "CUDA RAM scan total")
}

/// Sort RAM effects by address and prepare the cuts for the access and origin traces.
/// The returned streams are in that order. The last buffer marks the image entries used.
pub fn prepare<P: Send + Sync + 'static>(
    image: Arc<Image>,
    effects: RamInput<P, Arc<ReplayUploads>>,
    capacity: usize,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    uploads: &mut PinnedSlabPool,
) -> Result<(Rows, [RamStream; 2], Allocation<u32>), &'static str> {
    let begin = stamp(stream)?;
    let SortBuffers { records, keys, indices, key_bits, .. } =
        sort_addresses(effects, stream, pool, uploads)?;
    let sorted = stamp(stream)?;
    let count = records.len();
    let warps = count.div_ceil(32);
    let group_masks = alloc(warps, stream, pool)?;
    let group_prefix = alloc(warps + 1, stream, pool)?;
    let sizes = alloc(warps + 1, stream, pool)?;
    let status = alloc::<u32>(3, stream, pool)?;
    clear(&status, stream)?;
    let effects = alloc(count, stream, pool)?;
    cuda_check(unsafe {
        native_ram_mark(
            keys.as_ptr(),
            indices.as_ptr(),
            records.as_ptr(),
            effects.as_mut_ptr(),
            count as u32,
            group_masks.as_mut_ptr(),
            sizes.as_mut_ptr(),
            status.as_mut_ptr(),
            stream.as_raw(),
        )
    })
    .map_err(|_| "CUDA RAM address boundaries")?;
    drop((records, keys, indices));
    scan(&sizes, &group_prefix, stream, pool)?;
    let grouped = stamp(stream)?;
    let segment_count = read_scan_total(&group_prefix, stream)?;
    let segments = alloc(segment_count, stream, pool)?;
    let origin_counts = alloc(segment_count + 1, stream, pool)?;
    let access_offsets = alloc(segment_count + 1, stream, pool)?;
    let origin_offsets = alloc(segment_count + 1, stream, pool)?;
    let image_used = alloc(image.len(), stream, pool)?;
    clear(&image_used, stream)?;
    let image_begin = stamp(stream)?;
    cuda_check(unsafe {
        native_ram_segments(
            effects.as_ptr(),
            count as u32,
            group_masks.as_ptr(),
            group_prefix.as_ptr(),
            segments.as_mut_ptr(),
            segment_count as u32,
            image.as_ptr(),
            image.len() as u32,
            access_offsets.as_mut_ptr(),
            origin_counts.as_mut_ptr(),
            image_used.as_mut_ptr(),
            status.as_mut_ptr(),
            stream.as_raw(),
        )
    })
    .map_err(|_| "CUDA RAM segment merge and image lookup")?;
    scan(&origin_counts, &origin_offsets, stream, pool)?;
    for (i, offsets) in [&access_offsets, &origin_offsets].into_iter().enumerate() {
        cuda_check(unsafe {
            cudaMemcpyAsync(
                status.as_mut_ptr().add(i + 1).cast(),
                offsets.as_ptr().add(segment_count).cast(),
                size_of::<u32>(),
                cudaMemcpyKind_cudaMemcpyDeviceToDevice,
                stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA RAM scan total staging")?;
    }
    let image_end = stamp(stream)?;
    let status = status.to_host_vec_on(stream).map_err(|_| "CUDA RAM segment status download")?;
    if status[0] & 1 != 0 {
        return Err("invalid RV64 RAM effect or non-initial hint");
    }
    if status[0] & 2 != 0 {
        return Err("RV64 RAM step/site did not increase within a cell");
    }
    if status[0] & 4 != 0 {
        return Err("RAM address outside trusted Image or hint overlaps initialized memory");
    }
    if begin.is_some() {
        tracing::debug!(target: "zkdtvm::diagnostics", "ZKDTVM_RAM_PLAN events={count} segments={segment_count} key_bits={key_bits} assemble_sort_ms={} gather_scan_ms={} image_scan_ms={}",
            interval(&begin, &sorted), interval(&sorted, &grouped), interval(&image_begin, &image_end));
    }
    let split = |offsets: &Allocation<u32>, events: u32, capacity: usize, origin: bool| {
        let events = events as usize;
        let full = events / capacity;
        let tail = events % capacity;
        let events_per_row = if origin { 1 } else { RAM_ACCESS_EVENTS_PER_ROW };
        let rows = tail.div_ceil(events_per_row);
        let padded = rows.next_power_of_two();
        // An extra proof is useful only for a large tail where a power-of-two
        // cut removes at least a quarter of the padded rows.
        let tail_split = if padded >= 1 << 17 && rows <= 3 * padded / 4 {
            full * capacity + padded / 2 * events_per_row
        } else {
            0
        };
        let ends = (1..=full)
            .map(|index| index * capacity)
            .chain((tail_split != 0).then_some(tail_split))
            .chain((tail != 0).then_some(events))
            .collect::<Vec<_>>();
        if ends.is_empty() {
            return Ok(RamStream { cuts: Vec::new() });
        }
        let cuts = alloc(ends.len(), stream, pool)?;
        cuda_check(unsafe {
            native_ram_cuts(
                segments.as_ptr(),
                segment_count as u32,
                offsets.as_ptr(),
                image.as_ptr(),
                effects.as_ptr(),
                capacity as u32,
                tail_split as u32,
                cuts.len() as u32,
                cuts.as_mut_ptr(),
                origin,
                stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA RAM unit cut extraction")?;
        let cuts = cuts.to_host_vec_on(stream).map_err(|_| "CUDA RAM unit cut download")?;
        Ok::<_, &'static str>(RamStream { cuts: ends.into_iter().zip(cuts).collect() })
    };
    let access = split(&access_offsets, status[1], capacity, false)?;
    let origin = split(&origin_offsets, status[2], capacity / RAM_ACCESS_EVENTS_PER_ROW, true)?;
    let source = Rows { effects, segments, origin_offsets, image, effect_base: 0 };
    Ok((source, [access, origin], image_used))
}

impl Rows {
    pub fn copy_access_tail(
        &self,
        start: RamCut,
        from: &Arc<CudaStream>,
        source_pool: &CudaMemPool,
        to: &Arc<CudaStream>,
        peer_pool: &CudaMemPool,
        park: &PinnedParkPool<u8>,
    ) -> Result<Self, &'static str> {
        // Access expansion consumes a contiguous range with one predecessor.
        let effect_base = start.effect.saturating_sub(1);
        if self.effect_base != 0 || effect_base as usize >= self.effects.len() {
            return Err("invalid RAM access tail");
        }
        let started = std::time::Instant::now();
        let effects = unsafe {
            copy_peer_tail(
                &self.effects,
                effect_base as usize,
                from,
                source_pool,
                to,
                peer_pool,
                park,
            )?
        };
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics",
                "ZKDTVM_CUDA_RAM_ACCESS_TAIL effect={effect_base} bytes={} seconds={:.6}",
                effects.byte_len(), started.elapsed().as_secs_f64());
        }
        Ok(Self {
            effects,
            segments: Allocation::default(),
            origin_offsets: Allocation::default(),
            image: Arc::new(Allocation::default()),
            effect_base,
        })
    }

    pub fn write(
        &self,
        origin: bool,
        first: usize,
        count: usize,
        start: Option<RamCut>,
        end: RamCut,
        widths: Vec<u8>,
        bytes: Option<&Allocation<u32>>,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
        uploads: &mut PinnedSlabPool,
    ) -> Result<PackedMatrix<F>, &'static str> {
        let expected_width = if origin { 44 } else { 87 };
        if widths.len() != expected_width || widths.iter().any(|&w| w != 1 && w != 2) {
            return Err("RAM witness geometry does not match the RV64 AIR");
        }
        if origin {
            if self.segments.len() <= end.segment as usize {
                return Err("RAM origin extent outside source");
            }
        } else if first.saturating_sub(1) < self.effect_base as usize
            || first.checked_add(count) != Some(end.effect as usize)
            || end.effect as usize > self.effect_base as usize + self.effects.len()
        {
            return Err("RAM access extent outside source");
        }
        let rows = if origin { count } else { count.div_ceil(RAM_ACCESS_EVENTS_PER_ROW) };
        let height = rows.next_power_of_two();
        let has_padding = rows < height;
        let stored = rows + usize::from(has_padding);
        let (offsets, size) = PackedMatrix::<F>::column_planes(&widths, stored + 1);
        let columns = offsets
            .into_iter()
            .zip(&widths)
            .map(|(offset, &width)| ((offset as u32) << 1) | u32::from(width == 2))
            .collect::<Vec<_>>();
        let columns = uploads.allocate(&columns)?;
        let data = alloc(size, stream, pool)?;
        let byte_counts = bytes.map_or(ptr::null_mut(), Allocation::as_mut_ptr);
        let start =
            start.unwrap_or_else(|| RamCut { end: RamCutRecord::default(), segment: 0, effect: 0 });
        cuda_check(unsafe {
            native_ram_expand(
                self.segments.as_ptr(),
                self.segments.len() as u32,
                self.origin_offsets.as_ptr(),
                self.image.as_ptr(),
                self.effects.as_ptr(),
                start,
                end,
                self.effect_base,
                first as u32,
                count as u32,
                columns.as_ptr(),
                data.as_mut_ptr(),
                byte_counts,
                has_padding,
                origin,
                stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA RAM unit expansion")?;
        Ok(PackedMatrix::new(PackedBacking::Device(data), height, stored, widths, stream, pool))
    }
}

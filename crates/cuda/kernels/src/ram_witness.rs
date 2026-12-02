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
        resource::CudaDeviceScope,
        stream::{CudaEvent, CudaStream},
    },
    matrix::{PackedBacking, PackedMatrix},
    KoalaBear as F,
};
use rv32::{
    native_record::RAM_ACCESS_EVENTS_PER_ROW,
    witness::{
        HintImportRecord, RamCut, RamEffectRecord, RamEffects, RamImageEntry, RamInput, RAM_BUCKETS,
    },
};
use std::{ffi::c_void, ptr, sync::Arc};

type Allocation<T> = DeviceAllocation<T>;
pub type Image = Allocation<RamImageEntry>;

#[derive(Clone, Copy)]
#[repr(C)]
struct AccessGroup([u32; 2]);

#[derive(Clone, Copy)]
#[repr(C)]
struct Segment {
    address: u32,
    first: u32,
    end: u32,
    hint: u32,
    image: u32,
}

unsafe impl DevicePlain for Segment {}
unsafe impl DevicePlain for RamCut {}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct TailOrigin {
    segment: u32,
    effect: u32,
    group: u32,
}

#[derive(Clone, Copy)]
#[repr(C)]
struct ReplayTile {
    source: *const RamEffectRecord,
    target: u32,
    count: u32,
    bucket: u32,
}

const _: () = assert!(size_of::<RamCut>() == 32);

pub struct Rows {
    effects: Allocation<RamEffectRecord>,
    group_masks: Allocation<u32>,
    group_prefix: Allocation<u32>,
    group_to_segment: Allocation<u32>,
    segments: Allocation<Segment>,
    access_offsets: Allocation<u32>,
    origin_offsets: Allocation<u32>,
    imports: Allocation<HintImportRecord>,
    image: Arc<Image>,
    origin: TailOrigin,
}

impl Rows {
    pub fn device_id(&self) -> Option<usize> {
        self.image.device_id()
    }
}

unsafe extern "C" {
    fn native_ram_assemble(
        tiles: *const ReplayTile,
        count: u32,
        records: *mut RamEffectRecord,
        keys: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_ram_sort(
        temp: *mut c_void,
        temp_size: *mut usize,
        records: *mut RamEffectRecord,
        alternate: *mut RamEffectRecord,
        count: i32,
        offsets: *const i32,
        keys_in: *mut u32,
        keys_out: *mut u32,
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
        addresses: *const u32,
        count: u32,
        masks: *mut u32,
        sizes: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_ram_groups(
        addresses: *const u32,
        masks: *const u32,
        prefix: *const u32,
        count: u32,
        groups: *mut AccessGroup,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_ram_match(
        imports: *const HintImportRecord,
        imports_count: u32,
        groups: *const AccessGroup,
        groups_count: u32,
        positions: *mut u32,
        group_import: *mut u32,
        missing: *mut u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_ram_segments(
        groups: *const AccessGroup,
        group_count: u32,
        effects: *const RamEffectRecord,
        effect_count: u32,
        imports: *const HintImportRecord,
        import_count: u32,
        missing: *const u32,
        prefix: *const u32,
        positions: *const u32,
        group_import: *const u32,
        group_to_segment: *mut u32,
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
        imports: *const HintImportRecord,
        effects: *const RamEffectRecord,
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
        imports: *const HintImportRecord,
        effects: *const RamEffectRecord,
        masks: *const u32,
        prefix: *const u32,
        to_segment: *const u32,
        first: RamCut,
        last: RamCut,
        tail: TailOrigin,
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

struct UploadedEffects {
    records: Allocation<RamEffectRecord>,
    ends: [usize; RAM_BUCKETS + 1],
}

#[derive(Default)]
pub struct ReplayUploads {
    batches: Vec<(usize, UploadedEffects)>,
    ready: Option<CudaEvent>,
}

fn upload<P: Send + Sync + 'static>(
    effects: Vec<RamEffects<P>>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<UploadedEffects, &'static str> {
    let mut ends = [0; RAM_BUCKETS + 1];
    for i in 0..RAM_BUCKETS {
        ends[i + 1] = ends[i] + effects.iter().map(|group| group.buckets[i].len()).sum::<usize>();
    }
    let count = ends[RAM_BUCKETS];
    let records = alloc::<RamEffectRecord>(count, stream, pool)?;
    if count == 0 {
        return Ok(UploadedEffects { records, ends });
    }
    let mut upload = HostUpload::new(effects, (), stream, pool);
    for (bucket, &start) in ends[..RAM_BUCKETS].iter().enumerate() {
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
    upload.record_dma().map_err(|_| "CUDA RAM upload event")?;
    upload.complete().map_err(|_| "CUDA RAM upload completion")?;
    Ok(UploadedEffects { records, ends })
}

impl ReplayUploads {
    pub fn push<P: Send + Sync + 'static>(
        &mut self,
        ordinal: usize,
        effects: Vec<RamEffects<P>>,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Result<usize, &'static str> {
        let batch = upload(effects, stream, pool)?;
        let events = batch.records.len();
        self.batches.push((ordinal, batch));
        Ok(events)
    }

    pub fn finish(&mut self, stream: &CudaStream) -> Result<(), &'static str> {
        let ready = CudaEvent::new().map_err(|_| "CUDA RAM staging event")?;
        ready.record(stream).map_err(|_| "CUDA RAM staging readiness")?;
        self.ready = Some(ready);
        self.batches.sort_unstable_by_key(|(ordinal, _)| *ordinal);
        Ok(())
    }

    fn join(
        mut self,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
        uploads: &mut PinnedSlabPool,
    ) -> Result<(Allocation<RamEffectRecord>, Allocation<u32>), &'static str> {
        const TILE: usize = 2048;
        stream
            .wait_event(&self.ready.take().expect("completed replay uploads"))
            .map_err(|_| "CUDA RAM staging dependency")?;
        let mut ends = [0; RAM_BUCKETS + 1];
        for (_, batch) in &self.batches {
            for (bucket, total) in ends[1..].iter_mut().enumerate() {
                *total += batch.ends[bucket + 1] - batch.ends[bucket];
            }
        }
        for bucket in 0..RAM_BUCKETS {
            ends[bucket + 1] += ends[bucket];
        }
        let records = alloc::<RamEffectRecord>(ends[RAM_BUCKETS], stream, pool)?;
        let keys = alloc::<u32>(records.len(), stream, pool)?;
        let mut next = ends;
        let mut tiles = Vec::new();
        for (_, batch) in &mut self.batches {
            batch.records.rebind_drop_stream(stream);
            for (bucket, offset) in next[..RAM_BUCKETS].iter_mut().enumerate() {
                let first = batch.ends[bucket];
                let count = batch.ends[bucket + 1] - first;
                // Stable radix order depends on replay order within each address bucket.
                for start in (0..count).step_by(TILE) {
                    tiles.push(ReplayTile {
                        source: batch.records.as_ptr().wrapping_add(first + start),
                        target: (*offset + start) as u32,
                        count: TILE.min(count - start) as u32,
                        bucket: bucket as u32,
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
        Ok((records, keys))
    }
}

fn sort<P: Send + Sync + 'static>(
    input: RamInput<P, Arc<ReplayUploads>>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    uploads: &mut PinnedSlabPool,
) -> Result<(Allocation<RamEffectRecord>, Allocation<u32>), &'static str> {
    let (records, addresses, offsets) = match input {
        RamInput::Host(effects) => {
            let UploadedEffects { records, ends } = upload(effects, stream, pool)?;
            let addresses = alloc::<u32>(records.len(), stream, pool)?;
            let offsets = uploads.allocate(&ends.map(|end| end as i32))?;
            (records, addresses, Some(offsets))
        }
        RamInput::Device { batches, .. } => {
            let (records, keys) = Arc::try_unwrap(batches)
                .map_err(|_| "CUDA RAM replay upload must have one owner")?
                .join(stream, pool, uploads)?;
            (records, keys, None)
        }
    };
    let count = records.len();
    let count_i32 = i32::try_from(count).map_err(|_| "CUDA RAM radix extent")?;
    if count == 0 {
        return Ok((records, addresses));
    }
    let alternate = alloc::<RamEffectRecord>(count, stream, pool)?;
    let alternate_addresses = alloc::<u32>(count, stream, pool)?;
    let run = |temp, bytes: &mut usize, selector: &mut i32| {
        cuda_check(unsafe {
            native_ram_sort(
                temp,
                bytes,
                records.as_mut_ptr(),
                alternate.as_mut_ptr(),
                count_i32,
                offsets.as_ref().map_or(ptr::null(), Allocation::as_ptr),
                addresses.as_mut_ptr(),
                alternate_addresses.as_mut_ptr(),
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
    Ok(if selector == 0 { (records, addresses) } else { (alternate, alternate_addresses) })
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

fn last(values: &Allocation<u32>, stream: &CudaStream) -> Result<usize, &'static str> {
    values
        .to_host_range_on(values.len() - 1..values.len(), stream)
        .map(|v| v[0] as usize)
        .map_err(|_| "CUDA RAM scan total")
}

pub fn prepare<P: Send + Sync + 'static>(
    image: Arc<Image>,
    effects: RamInput<P, Arc<ReplayUploads>>,
    imports: &[HintImportRecord],
    capacity: usize,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    uploads: &mut PinnedSlabPool,
) -> Result<(Rows, [rv32::witness::RamStream; 2], Allocation<u32>), &'static str> {
    let (effects, addresses) = sort(effects, stream, pool, uploads)?;
    let count = effects.len();
    let warps = count.div_ceil(32);
    let group_masks = alloc(warps, stream, pool)?;
    let group_prefix = alloc(warps + 1, stream, pool)?;
    let groups = if count == 0 {
        alloc(0, stream, pool)?
    } else {
        let sizes = alloc(warps + 1, stream, pool)?;
        cuda_check(unsafe {
            native_ram_mark(
                addresses.as_ptr(),
                count as u32,
                group_masks.as_mut_ptr(),
                sizes.as_mut_ptr(),
                stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA RAM address boundaries")?;
        scan(&sizes, &group_prefix, stream, pool)?;
        let groups = alloc(last(&group_prefix, stream)?, stream, pool)?;
        cuda_check(unsafe {
            native_ram_groups(
                addresses.as_ptr(),
                group_masks.as_ptr(),
                group_prefix.as_ptr(),
                count as u32,
                groups.as_mut_ptr(),
                stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA RAM access groups")?;
        groups
    };
    drop(addresses);
    let imports = uploads.allocate(imports)?;
    let positions = alloc(imports.len(), stream, pool)?;
    let group_import = alloc(groups.len(), stream, pool)?;
    let missing = alloc(imports.len() + 1, stream, pool)?;
    let prefix = alloc(imports.len() + 1, stream, pool)?;
    cuda_check(unsafe {
        native_ram_match(
            imports.as_ptr(),
            imports.len() as u32,
            groups.as_ptr(),
            groups.len() as u32,
            positions.as_mut_ptr(),
            group_import.as_mut_ptr(),
            missing.as_mut_ptr(),
            stream.as_raw(),
        )
    })
    .map_err(|_| "CUDA RAM import matching")?;
    scan(&missing, &prefix, stream, pool)?;
    let segment_count = groups.len() + last(&prefix, stream)?;
    let group_to_segment = alloc(groups.len(), stream, pool)?;
    let segments = alloc(segment_count, stream, pool)?;
    let origin_counts = alloc(segment_count + 1, stream, pool)?;
    let access_offsets = alloc(segment_count + 1, stream, pool)?;
    let origin_offsets = alloc(segment_count + 1, stream, pool)?;
    let image_used = alloc(image.len(), stream, pool)?;
    let status = alloc::<u32>(3, stream, pool)?;
    clear(&image_used, stream)?;
    clear(&status, stream)?;
    cuda_check(unsafe {
        native_ram_segments(
            groups.as_ptr(),
            groups.len() as u32,
            effects.as_ptr(),
            count as u32,
            imports.as_ptr(),
            imports.len() as u32,
            missing.as_ptr(),
            prefix.as_ptr(),
            positions.as_ptr(),
            group_import.as_ptr(),
            group_to_segment.as_mut_ptr(),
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
    let status = status.to_host_vec_on(stream).map_err(|_| "CUDA RAM segment status download")?;
    if status[0] != 0 {
        return Err("RAM address outside trusted Image or hint origin overlaps initialized memory");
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
            return Ok(rv32::witness::RamStream { cuts: Vec::new() });
        }
        let cuts = alloc(ends.len(), stream, pool)?;
        cuda_check(unsafe {
            native_ram_cuts(
                segments.as_ptr(),
                segment_count as u32,
                offsets.as_ptr(),
                image.as_ptr(),
                imports.as_ptr(),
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
        Ok::<_, &'static str>(rv32::witness::RamStream {
            cuts: ends.into_iter().zip(cuts).collect(),
        })
    };
    let access = split(&access_offsets, status[1], capacity, false)?;
    let origin = split(&origin_offsets, status[2], capacity / RAM_ACCESS_EVENTS_PER_ROW, true)?;
    let source = Rows {
        effects,
        group_masks,
        group_prefix,
        group_to_segment,
        segments,
        access_offsets,
        origin_offsets,
        imports,
        image,
        origin: TailOrigin::default(),
    };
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
        let segment = (start.segment as usize).saturating_sub(1);
        let (effect, group) = {
            let _device = CudaDeviceScope::new(source_pool.device_id() as usize)
                .map_err(|_| "bind RAM tail metadata")?;
            let first = self
                .segments
                .to_host_range_on(segment..segment + 1, from)
                .map_err(|_| "read RAM tail segment")?[0]
                .first as usize;
            let warp = first / 32;
            let group = self
                .group_prefix
                .to_host_range_on(warp..warp + 1, from)
                .map_err(|_| "read RAM tail group prefix")?[0] as usize;
            (warp * 32, group)
        };
        let started = std::time::Instant::now();
        // RAM expansion is complete. The proof owns both streams and the
        // immutable source throughout the transfer.
        let (
            effects,
            group_masks,
            group_prefix,
            group_to_segment,
            segments,
            access_offsets,
            imports,
            image,
        ) = unsafe {
            let copy = |first, source: &Allocation<u32>| {
                copy_peer_tail(source, first, from, source_pool, to, peer_pool, park)
            };
            (
                copy_peer_tail(&self.effects, effect, from, source_pool, to, peer_pool, park)?,
                copy(effect / 32, &self.group_masks)?,
                copy(effect / 32, &self.group_prefix)?,
                copy(group, &self.group_to_segment)?,
                copy_peer_tail(&self.segments, segment, from, source_pool, to, peer_pool, park)?,
                copy(segment, &self.access_offsets)?,
                copy_peer_tail(&self.imports, 0, from, source_pool, to, peer_pool, park)?,
                Arc::new(copy_peer_tail(&self.image, 0, from, source_pool, to, peer_pool, park)?),
            )
        };
        let origin =
            TailOrigin { segment: segment as u32, effect: effect as u32, group: group as u32 };
        if prover_core::diag_enabled() {
            let bytes = effects.byte_len()
                + group_masks.byte_len()
                + group_prefix.byte_len()
                + group_to_segment.byte_len()
                + segments.byte_len()
                + access_offsets.byte_len()
                + imports.byte_len()
                + image.byte_len();
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_RAM_ACCESS_TAIL segment={segment} effect={effect} group={group} bytes={bytes} seconds={:.6}", started.elapsed().as_secs_f64());
        }
        Ok(Self {
            effects,
            group_masks,
            group_prefix,
            group_to_segment,
            segments,
            access_offsets,
            origin_offsets: Allocation::default(),
            imports,
            image,
            origin,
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
        let start = start.unwrap_or_else(|| RamCut {
            end: rv32::native_record::RamCutRecord::default(),
            segment: 0,
            effect: 0,
        });
        let offsets = if origin { &self.origin_offsets } else { &self.access_offsets };
        cuda_check(unsafe {
            native_ram_expand(
                self.segments.as_ptr(),
                self.segments.len() as u32,
                offsets.as_ptr(),
                self.image.as_ptr(),
                self.imports.as_ptr(),
                self.effects.as_ptr(),
                self.group_masks.as_ptr(),
                self.group_prefix.as_ptr(),
                self.group_to_segment.as_ptr(),
                start,
                end,
                self.origin,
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

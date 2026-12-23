//! Bounded, narrow native BLAKE3 compression writer.
use crate::{
    cudart::{
        allocation::DeviceAllocation,
        binding::{cudaError_t, cudaMemsetAsync, cudaStream_t},
        error::cuda_check,
        memory_pool::CudaMemPool,
        stream::CudaStream,
    },
    matrix::{PackedBacking, PackedMatrix},
    KoalaBear as F,
};
pub use blake3_air::blake3::CompressionInput;
use blake3_air::{
    blake3::{CompressionCols, WIDTH},
    byte::XorByteCounts,
};
use p3_field::PrimeField32;
use prover_core::{
    engine::{raw::Packed, working_set::WorkingSet},
    schema::compression::{Layout, MAX_LOG_HEIGHT},
};
use std::sync::Arc;

const COUNTS: usize = 65536 * 3;

#[repr(C)]
#[derive(Clone, Copy)]
struct Source {
    cv: [u32; 8],
    message: [u32; 16],
    counter: u32,
    block_len: u32,
    flags: u32,
    count: u32,
}

const _: () = {
    assert!(size_of::<Source>() == 112 && align_of::<Source>() == 4);
    assert!(
        std::mem::offset_of!(Source, counter) == 96 && std::mem::offset_of!(Source, count) == 108
    );
};

unsafe extern "C" {
    fn native_blake3_compression_rows(
        input: *const Source,
        live: u32,
        rows: u32,
        padding: u32,
        origin: u32,
        stride: u32,
        output: *mut u8,
        counts: *mut u64,
        stream: cudaStream_t,
    ) -> cudaError_t;
}

fn formats() -> Vec<u8> {
    use std::mem::offset_of;
    type C = CompressionCols<u8>;
    let mut widths = vec![1; WIDTH];
    widths[..offset_of!(C, cv_high)].fill(2);
    widths[offset_of!(C, message)..offset_of!(C, counter)].fill(2);
    widths[offset_of!(C, multiplicity)] = 4;
    widths
}

pub enum WitnessRows<P = ()> {
    Resident(PackedMatrix<F>, P),
    Host(Arc<Packed<F>>),
}

fn counter_table(
    len: usize,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    allocation_error: &'static str,
    clear_error: &'static str,
) -> Result<DeviceAllocation<u64>, &'static str> {
    let counts = DeviceAllocation::<u64>::alloc_async_from_pool(len, stream.clone(), pool)
        .map_err(|_| allocation_error)?;
    cuda_check(unsafe {
        cudaMemsetAsync(counts.as_mut_ptr().cast(), 0, counts.byte_len(), stream.as_raw())
    })
    .map_err(|_| clear_error)?;
    Ok(counts)
}

/// Consume the already admitted native layout and add compression demand
/// directly to the shared providers. One tuple contributes one internal
/// evaluation regardless of the outer compression multiplicity.
pub fn write_compressions(
    tuples: &[(CompressionInput, u32)],
    layout: Layout,
    xor: Option<&mut XorByteCounts>,
    host: &Arc<WorkingSet>,
    device_workspace: usize,
    mut resident_bytes: usize,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<Vec<(&'static str, WitnessRows)>, &'static str> {
    if tuples.len() > layout.heights.iter().sum()
        || layout.heights.iter().any(|&h| h > 1 << MAX_LOG_HEIGHT)
    {
        return Err("native BLAKE3 compression span exceeds the role cap");
    }
    let formats = formats();
    let per_row = formats.iter().map(|&n| usize::from(n)).sum::<usize>() + size_of::<Source>();
    let fixed = COUNTS * size_of::<u64>() + WIDTH * 32;
    let tile = (device_workspace.saturating_sub(fixed) / per_row).min(tuples.len() + 1).min(16384);
    if tile == 0 {
        return Err("native BLAKE3 device workspace cannot fit a witness row");
    }
    let _staging = host
        .reserve(fixed + per_row * tile, "native BLAKE3 writer staging")
        .map_err(|_| "native BLAKE3 host staging budget")?;
    // A replica keeps the same admitted tile geometry but owns no supply table.
    let counts = xor
        .is_some()
        .then(|| {
            counter_table(
                COUNTS,
                stream,
                pool,
                "native BLAKE3 XOR counts",
                "native BLAKE3 XOR initialization",
            )
        })
        .transpose()?;
    let count_ptr = counts.as_ref().map_or(std::ptr::null_mut(), DeviceAllocation::as_mut_ptr);

    let mut result = Vec::with_capacity(layout.heights.len());
    for (name, source, height) in layout.spans(tuples) {
        let (offsets, bytes) = PackedMatrix::<F>::column_planes(&formats, source.len() + 1);
        if bytes <= resident_bytes {
            resident_bytes -= bytes + (WIDTH * 16).min(resident_bytes - bytes);
            let backing =
                DeviceAllocation::<u8>::alloc_async_from_pool(bytes, stream.clone(), pool)
                    .map_err(|_| "native BLAKE3 resident output allocation")?;
            for start in (0..=source.len()).step_by(tile) {
                let end = (start + tile).min(source.len() + 1);
                let live = &source[start..source.len().min(end)];
                let input = compression_inputs(live, stream, pool)?;
                cuda_check(unsafe {
                    native_blake3_compression_rows(
                        input.as_ptr(),
                        live.len() as u32,
                        (end - start) as u32,
                        (height - source.len()) as u32,
                        start as u32,
                        (source.len() + 1) as u32,
                        backing.as_mut_ptr(),
                        count_ptr,
                        stream.as_raw(),
                    )
                })
                .map_err(|_| "native BLAKE3 resident compression launch")?;
            }
            result.push((
                name,
                WitnessRows::Resident(
                    PackedMatrix::new(
                        PackedBacking::Device(backing),
                        height,
                        source.len(),
                        formats.clone(),
                        stream,
                        pool,
                    ),
                    (),
                ),
            ));
            continue;
        }
        let retained = bytes + WIDTH * (size_of::<usize>() + size_of::<u8>());
        let lease = host
            .reserve(retained, "native BLAKE3 packed originals")
            .map_err(|_| "native BLAKE3 packed original budget")?;
        let mut backing = vec![0u8; bytes];
        for start in (0..=source.len()).step_by(tile) {
            let end = (start + tile).min(source.len() + 1);
            let live = &source[start..source.len().min(end)];
            let input = compression_inputs(live, stream, pool)?;
            let (tile_offsets, tile_bytes) =
                PackedMatrix::<F>::column_planes(&formats, end - start);
            let output =
                DeviceAllocation::<u8>::alloc_async_from_pool(tile_bytes, stream.clone(), pool)
                    .map_err(|_| "native BLAKE3 packed output allocation")?;
            cuda_check(unsafe {
                native_blake3_compression_rows(
                    input.as_ptr(),
                    live.len() as u32,
                    (end - start) as u32,
                    (height - source.len()) as u32,
                    0,
                    (end - start) as u32,
                    output.as_mut_ptr(),
                    count_ptr,
                    stream.as_raw(),
                )
            })
            .map_err(|_| "native BLAKE3 compression launch")?;
            let packed = output
                .to_host_vec_on(stream)
                .map_err(|_| "native BLAKE3 packed output download")?;
            for ((&offset, &tile_offset), &size) in offsets.iter().zip(&tile_offsets).zip(&formats)
            {
                let size = usize::from(size);
                backing[offset + start * size..offset + end * size]
                    .copy_from_slice(&packed[tile_offset..tile_offset + (end - start) * size]);
            }
        }
        result.push((
            name,
            WitnessRows::Host(Arc::new(Packed {
                id: prover_core::engine::raw::MatrixId::fresh(),
                bytes: prover_core::engine::raw::PackedBytes::Owned(Arc::new(backing)),
                widths: formats.clone(),
                offsets,
                stored: source.len(),
                height,
                lease: Some(Arc::new(lease)),
                // The writer's four-byte plane consists of CUDA Montgomery limbs.
                decode: prover_core::engine::raw::val_from_raw,
            })),
        ));
    }
    let (Some(xor), Some(counts)) = (xor, counts) else {
        return Ok(result);
    };
    let demand = counts.to_host_vec_on(stream).map_err(|_| "native BLAKE3 XOR download")?;
    for (i, n) in demand.into_iter().enumerate().filter(|(_, n)| *n != 0) {
        xor.record_count((i / (3 * 256)) as u8, (i / 3 % 256) as u8, i % 3, canonical_count(n)?);
    }
    Ok(result)
}

fn compression_inputs(
    live: &[(CompressionInput, u32)],
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<DeviceAllocation<Source>, &'static str> {
    let sources = live
        .iter()
        .map(|(input, count)| Source {
            cv: input.cv,
            message: input.block,
            counter: input.counter,
            block_len: u32::from(input.block_len),
            flags: u32::from(input.flags),
            count: *count,
        })
        .collect::<Vec<_>>();
    DeviceAllocation::from_host_staged(&sources, stream, pool)
        .map_err(|_| "native BLAKE3 compact tuple upload")
}

#[cfg(test)]
mod tests;

use blake3_air::{
    blake3::{
        controllers::{self, Demand, Placement, Sources, WIDTHS},
        tree::CONSTANT_HEIGHT,
    },
    byte::{XOR_TABLE_HEIGHT, XOR_TABLE_WIDTH},
    sampler::{MASK_TABLE_HEIGHT, MASK_TABLE_WIDTH},
};
use p3_field::AbstractField;

unsafe extern "C" {
    fn native_blake3_controller_rows(
        kind: u32,
        sources: *const u32,
        count: u32,
        padding: u32,
        rows: u32,
        output: *mut F,
        origin: u32,
        step: u32,
        pitch: u32,
        xor_counts: *mut u64,
        mask_counts: *mut u64,
        initial_counts: *mut u64,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_blake3_provider_rows(
        counts: *const u32,
        output: *mut F,
        size: u32,
        width: u32,
        pitch: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
    fn native_blake3_pad_columns(
        output: *mut F,
        padding: *const F,
        pitch: u32,
        width: u32,
        stream: cudaStream_t,
    ) -> cudaError_t;
}

fn native_bytes(value: F) -> [u8; 4] {
    // Match the native Montgomery field representation written by CUDA.
    prover_core::engine::raw::val_to_raw(value)
}

enum Output {
    Device(DeviceAllocation<u8>),
    Host { bytes: Vec<u8>, lease: Arc<prover_core::engine::working_set::Lease> },
}
impl Output {
    fn new(
        bytes: usize,
        width: usize,
        stride: usize,
        pad: &[F],
        resident: &mut usize,
        host: &Arc<WorkingSet>,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Result<Self, &'static str> {
        let layout_bytes = bytes + width * 16;
        if layout_bytes <= *resident {
            *resident -= layout_bytes;
            let values = DeviceAllocation::<u8>::alloc_async_from_pool(bytes, stream.clone(), pool)
                .map_err(|_| "native BLAKE3 device original allocation")?;
            let padding = DeviceAllocation::from_host_staged(pad, stream, pool)
                .map_err(|_| "native BLAKE3 original padding upload")?;
            cuda_check(unsafe {
                native_blake3_pad_columns(
                    values.as_mut_ptr().cast(),
                    padding.as_ptr(),
                    stride as u32,
                    width as u32,
                    stream.as_raw(),
                )
            })
            .map_err(|_| "native BLAKE3 original padding")?;
            Ok(Self::Device(values))
        } else {
            let lease = host
                .reserve(layout_bytes, "native BLAKE3 parked original")
                .map_err(|_| "native BLAKE3 original host budget")?;
            let mut backing = vec![0; bytes];
            for (plane, &value) in backing.chunks_exact_mut(4 * stride).zip(pad) {
                if value == F::zero() {
                    continue;
                }
                let value = native_bytes(value);
                for dst in plane.chunks_exact_mut(4) {
                    dst.copy_from_slice(&value);
                }
            }
            Ok(Self::Host { bytes: backing, lease: Arc::new(lease) })
        }
    }

    fn finish(
        self,
        pad: Vec<F>,
        stored: usize,
        height: usize,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> WitnessRows<Vec<F>> {
        let width = pad.len();
        let widths = vec![4; width];
        match self {
            Self::Device(bytes) => WitnessRows::Resident(
                PackedMatrix::new(
                    PackedBacking::Device(bytes),
                    height,
                    stored,
                    widths,
                    stream,
                    pool,
                ),
                pad,
            ),
            Self::Host { bytes, lease } => WitnessRows::Host(Arc::new(Packed {
                id: prover_core::engine::raw::MatrixId::fresh(),
                bytes: prover_core::engine::raw::PackedBytes::Owned(Arc::new(bytes)),
                widths,
                offsets: (0..width).map(|c| c * (stored + 1) * 4).collect(),
                stored,
                height,
                lease: Some(lease),
                decode: prover_core::engine::raw::val_from_raw,
            })),
        }
    }
}

fn words(bytes: &[u8], output: &mut [u32]) {
    for (slot, chunk) in output.iter_mut().zip(bytes.chunks_exact(4)) {
        *slot = u32::from_le_bytes(chunk.try_into().unwrap());
    }
}

const INPUT_WORDS: usize = 59;
const PAYLOAD_WORDS: [usize; 4] = [44, 30, INPUT_WORDS, 44];

pub fn write_controllers(
    sources: &[Sources<'_>],
    placements: Option<Placement<'_>>,
    demand: Option<&mut Demand>,
    host: &Arc<WorkingSet>,
    capacity: usize,
    mut resident_bytes: usize,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<[WitnessRows<Vec<F>>; 4], &'static str> {
    const MASKS: usize = 4096;
    let mask_offset = COUNTS;
    let initial_offset = mask_offset + MASKS;
    let fixed = (initial_offset + 2 * CONSTANT_HEIGHT) * size_of::<u64>();
    let largest = WIDTHS.into_iter().max().unwrap();
    let max_rows = sources.iter().flat_map(|s| (0..4).map(|k| s.len(k))).max().unwrap_or(0) + 1;
    let tile =
        (capacity.saturating_sub(fixed) / (4 * (largest + INPUT_WORDS))).min(max_rows).min(8192);
    if tile == 0 {
        return Err("native BLAKE3 controller capacity");
    }
    let _staging = host
        .reserve(fixed + 4 * (largest + INPUT_WORDS) * tile, "native BLAKE3 controller staging")
        .map_err(|_| "native BLAKE3 controller host budget")?;
    let counts = demand
        .is_some()
        .then(|| {
            counter_table(
                initial_offset + 2 * CONSTANT_HEIGHT,
                stream,
                pool,
                "native BLAKE3 controller counts",
                "native BLAKE3 controller count initialization",
            )
        })
        .transpose()?;
    let [xor, mask, initial] = counts.as_ref().map_or([std::ptr::null_mut(); 3], |table| {
        let base = table.as_mut_ptr();
        [base, base.wrapping_add(mask_offset), base.wrapping_add(initial_offset)]
    });
    let mut result = Vec::with_capacity(4);
    for (kind, width) in WIDTHS.into_iter().enumerate() {
        let layout = placements.map(|p| p[kind]);
        let height = layout
            .map_or_else(|| controllers::padded(sources[0].len(kind)), |p| 1 << p.log_height());
        let pieces = if let Some(layout) = layout {
            layout
                .pieces()
                .iter()
                .map(|p| {
                    (p.slot, p.tag, 1 << (layout.log_height() - p.log_height), 1 << p.log_height)
                })
                .collect::<Vec<_>>()
        } else {
            vec![(0, 0, 1, height)]
        };
        let stored = pieces
            .iter()
            .filter_map(|&(slot, tag, step, _)| {
                sources[slot].len(kind).checked_sub(1).map(|r| r * step + tag + 1)
            })
            .max()
            .unwrap_or(0);
        let stride = stored + 1;
        let bytes = stride * width * size_of::<F>();
        let pad = controllers::padding(kind);
        let mut output =
            Output::new(bytes, width, stride, &pad, &mut resident_bytes, host, stream, pool)?;
        for (slot, tag, step, piece_height) in pieces {
            let source = &sources[slot];
            let n = source.len(kind);
            let padding = piece_height - n;
            let payload = PAYLOAD_WORDS[kind];
            for start in (0..=n).step_by(tile) {
                let end = (start + tile).min(n + 1);
                let live = n.min(end) - start;
                let mut input = vec![0u32; (live * payload).max(1)];
                for (i, row) in input.chunks_exact_mut(payload).enumerate() {
                    encode_controller(source, kind, start + i, row);
                }
                let data = DeviceAllocation::from_host_staged(&input, stream, pool)
                    .map_err(|_| "native BLAKE3 controller payload upload")?;
                let first = tag + start * step;
                let tile_output = matches!(&output, Output::Host { .. })
                    .then(|| {
                        DeviceAllocation::<F>::alloc_async_from_pool(
                            width * live.max(1),
                            stream.clone(),
                            pool,
                        )
                        .map_err(|_| "native BLAKE3 controller transfer tile")
                    })
                    .transpose()?;
                let (out, start_row, row_step, pitch) = match &output {
                    Output::Device(rows) => (rows.as_mut_ptr().cast(), first, step, stride),
                    Output::Host { .. } => (tile_output.as_ref().unwrap().as_mut_ptr(), 0, 0, 1),
                };
                cuda_check(unsafe {
                    native_blake3_controller_rows(
                        kind as u32,
                        data.as_ptr(),
                        live as u32,
                        padding as u32,
                        (end - start) as u32,
                        out,
                        start_row as u32,
                        row_step as u32,
                        pitch as u32,
                        xor,
                        mask,
                        initial,
                        stream.as_raw(),
                    )
                })
                .map_err(|_| "native BLAKE3 controller launch")?;
                if let (Output::Host { bytes, .. }, Some(tile_output)) = (&mut output, tile_output)
                {
                    if live != 0 {
                        let rows = tile_output
                            .to_host_vec_on(stream)
                            .map_err(|_| "native BLAKE3 controller parking")?;
                        for (i, row) in rows.chunks_exact(width).enumerate() {
                            for (column, &value) in row.iter().enumerate() {
                                let at = 4 * (column * stride + first + i * step);
                                bytes[at..at + 4].copy_from_slice(&native_bytes(value));
                            }
                        }
                    }
                }
            }
        }
        result.push(output.finish(pad, stored, height, stream, pool));
    }
    let result = result.try_into().unwrap_or_else(|_| unreachable!());
    // Replica completion is checked by the peer submitter on this stream.
    let (Some(demand), Some(counts)) = (demand, counts) else {
        return Ok(result);
    };
    let counts =
        counts.to_host_vec_on(stream).map_err(|_| "native BLAKE3 controller counts download")?;
    for (i, &n) in counts[..mask_offset].iter().enumerate().filter(|(_, n)| **n != 0) {
        demand.xor.record_count(
            (i / (3 * 256)) as u8,
            (i / 3 % 256) as u8,
            i % 3,
            canonical_count(n)?,
        );
    }
    for (i, &n) in counts[mask_offset..initial_offset].iter().enumerate().filter(|(_, n)| **n != 0)
    {
        let (cap, i) = if i < 9 * 256 { (8, i) } else { (6, i - 9 * 256) };
        demand.masks.record_count(cap, i / 256, i as u8, canonical_count(n)?);
    }
    for (dst, n) in demand.constants.as_flattened_mut().iter_mut().zip(&counts[initial_offset..]) {
        *dst = F::from_canonical_u32(canonical_count(u64::from(dst.as_canonical_u32()) + n)?);
    }
    Ok(result)
}

fn canonical_count(count: u64) -> Result<u32, &'static str> {
    if count >= u64::from(F::ORDER_U32) {
        return Err("native BLAKE3 count exceeds field capacity");
    }
    Ok(count as u32)
}

fn encode_controller(sources: &Sources<'_>, kind: usize, i: usize, row: &mut [u32]) {
    match kind {
        0 => {
            let s = &sources.blocks[i];
            row[..9].copy_from_slice(&s.scope);
            row[9..12].copy_from_slice(&[s.length, s.offset, u32::from(s.input.block_len)]);
            row[12..20].copy_from_slice(&s.input.cv);
            row[20..36].copy_from_slice(&s.input.block);
            row[36..44].copy_from_slice(&s.output);
        }
        1 => {
            let s = &sources.state[i];
            row[..12].copy_from_slice(&[
                s.proof_idx as u32,
                s.step as u32,
                s.tidx as u32,
                u32::from(s.last),
                s.raw,
                s.bits.map_or(u32::MAX, |n| n as u32),
                u32::from(s.flush),
                s.flush_idx as u32,
                s.observation_count as u32,
                u32::from(s.pending_field),
                u32::from(s.have_seed),
                s.lane as u32,
            ]);
            words(&s.seed, &mut row[12..20]);
            row[20..22].copy_from_slice(&[s.next_lane as u32, u32::from(s.next_have_seed)]);
            words(&s.next_seed, &mut row[22..30]);
        }
        2 => {
            let s = &sources.input[i];
            row[..10].copy_from_slice(&[
                s.proof_idx as u32,
                s.flush_idx as u32,
                s.block_idx as u32,
                u32::from(s.result),
                u32::from(s.have_seed),
                s.total_observations as u32,
                s.processed as u32,
                s.end as u32,
                u32::from(s.observed),
                s.observe_start_tidx as u32,
            ]);
            words(&s.old_seed, &mut row[10..18]);
            words(&s.before_h, &mut row[18..26]);
            words(&s.after_h, &mut row[26..34]);
            row[34..50].copy_from_slice(&s.fields);
            row[50..58].copy_from_slice(&s.first_message);
            row[58] = s.length as u32;
        }
        _ => {
            let s = &sources.merges[i];
            row[..9].copy_from_slice(&s.scope);
            row[9..12].copy_from_slice(&[s.start, s.count, s.root_length.unwrap_or(0)]);
            row[12..20].copy_from_slice(&s.input.cv);
            row[20..36].copy_from_slice(&s.input.block);
            row[36..44].copy_from_slice(&s.output);
        }
    }
}

pub fn write_providers(
    demand: Demand,
    host: &Arc<WorkingSet>,
    mut resident_bytes: usize,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
) -> Result<[WitnessRows<Vec<F>>; 3], &'static str> {
    let initial = demand.constants.map(|row| row.map(|n| n.as_canonical_u32()));
    let mut write = |counts: &[u32], width, height| {
        let stride = height + 1;
        let pad = vec![F::zero(); width];
        let mut rows = Output::new(
            width * stride * 4,
            width,
            stride,
            &pad,
            &mut resident_bytes,
            host,
            stream,
            pool,
        )?;
        match &mut rows {
            Output::Device(out) => {
                let _staging = host
                    .reserve(counts.len() * 4, "native BLAKE3 provider staging")
                    .map_err(|_| "native BLAKE3 provider host budget")?;
                let source = DeviceAllocation::from_host_staged(counts, stream, pool)
                    .map_err(|_| "native BLAKE3 provider upload")?;
                cuda_check(unsafe {
                    native_blake3_provider_rows(
                        source.as_ptr(),
                        out.as_mut_ptr().cast(),
                        counts.len() as u32,
                        width as u32,
                        stride as u32,
                        stream.as_raw(),
                    )
                })
                .map_err(|_| "native BLAKE3 provider launch")?;
            }
            Output::Host { bytes, .. } => {
                for (r, row) in counts.chunks_exact(width).enumerate() {
                    for (c, &value) in row.iter().enumerate() {
                        let at = (c * stride + r) * 4;
                        bytes[at..at + 4]
                            .copy_from_slice(&native_bytes(F::from_canonical_u32(value)));
                    }
                }
            }
        }
        Ok(rows.finish(pad, height, height, stream, pool))
    };
    let result = [
        write(initial.as_flattened(), 2, CONSTANT_HEIGHT)?,
        write(demand.xor.native_counts(), XOR_TABLE_WIDTH, XOR_TABLE_HEIGHT)?,
        write(demand.masks.native_counts(), MASK_TABLE_WIDTH, MASK_TABLE_HEIGHT)?,
    ];
    if result.iter().any(|row| matches!(row, WitnessRows::Resident(..))) {
        stream.synchronize().map_err(|_| "native BLAKE3 provider completion")?;
    }
    Ok(result)
}

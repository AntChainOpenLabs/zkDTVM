//! Bounded whole-domain Compact encoding. Original sources, not expanded
//! codewords, supply both commitment hashing and later queried-row regeneration.
use crate::pcs_config::{BackendChallenge, BackendVal};
use cuda_kernels::{
    blake3::Blake3Rows,
    cudart::{
        allocation::{DeviceAllocation, HostUpload, STAGING_TILE_BYTES},
        error::cuda_check,
        memory_pool::CudaMemPool,
        stream::CudaStream,
    },
    matrix::{DeviceCompressedMatrixRef, MatrixStorage},
    ntt_mle::{
        ntt_mle_compact, prefer_selected_final_groups, stage_split, NttBranch, NttOutput,
        NttQueries, QueryLayout,
    },
    ops::compact::{compact_gather_columns, CompactColumn},
    pcs_commit::MerkleTree,
};
use p3_field::AbstractExtensionField;
use p3_matrix::{
    compressed::{CompressedMatrix, PaddingPosition},
    Dimensions, Matrix,
};
use pcs::whir::{PairedBatchKind, PairedBatchLayout};
use rayon::prelude::*;
use std::{
    collections::HashMap,
    ffi::c_void,
    mem::size_of,
    ops::Range,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex,
    },
};

// Resident tiles use one full physical pool and a fourfold encoding.
const POOL_LOG_ROWS: usize = 22;
const LOG_EXPANSION: usize = 2;
const ENCODED_LOG_ROWS: usize = POOL_LOG_ROWS + LOG_EXPANSION;
const COLUMN_BYTES: usize = size_of::<u32>() << ENCODED_LOG_ROWS;
const HASH_BLOCK_WORDS: usize = 16;
const CHAINING_BYTES: usize = 8 * COLUMN_BYTES;
const MAX_TILE_COLUMNS: usize = 64;

/// One proof's optional encoding grant, after its ordinary phases are reserved.
#[derive(Clone)]
pub struct EncodingBudget {
    remaining: Arc<[AtomicUsize; 2]>,
    workspace: usize,
}
impl EncodingBudget {
    pub fn prefer_p(bytes: usize, workspace: usize, p: usize) -> Self {
        let p = p.min(bytes);
        Self { remaining: Arc::new([AtomicUsize::new(bytes - p), AtomicUsize::new(p)]), workspace }
    }

    pub fn new(bytes: usize, workspace: usize, inventory: [usize; 2]) -> Self {
        let main = if inventory.iter().sum::<usize>() == 0 {
            0
        } else {
            (bytes as u128 * inventory[0] as u128 / inventory.iter().sum::<usize>() as u128)
                as usize
        };
        Self {
            remaining: Arc::new([AtomicUsize::new(main), AtomicUsize::new(bytes - main)]),
            workspace,
        }
    }
    fn retain(&self, kind: PairedBatchKind, bytes: usize) -> bool {
        let index = match kind {
            PairedBatchKind::Main => 0,
            PairedBatchKind::P => 1,
            _ => return false,
        };
        self.remaining[index]
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |remaining| {
                remaining.checked_sub(bytes)
            })
            .is_ok()
    }
}

struct RetainedTile {
    first: usize,
    count: usize,
    stride: usize,
    values: DeviceAllocation<BackendVal>,
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq)]
enum QueryFailure {
    SecondGather,
    Tail,
}

#[derive(Default)]
struct RetainedPool {
    prefix: usize,
    tiles: Vec<RetainedTile>,
    #[cfg(test)]
    failure: Option<QueryFailure>,
}

/// Encoded columns with explicit storage geometry and mapped query addresses.
pub struct EncodedTile<'a> {
    pub values: DeviceAllocation<BackendVal>,
    pub column_stride: usize,
    pub queries: Option<&'a DeviceAllocation<u32>>,
}

/// Immutable original allocation view. EF storage exposes coefficient strides
/// explicitly; no flattened P allocation is created. The staged lease/key owns
/// device sources until all claims, aggregation and query readers complete.
#[derive(Clone, Copy, Debug)]
pub struct CompactDeviceSource {
    pub ptr: *const BackendVal,
    pub log_height: usize,
    pub scalar_width: usize,
    pub column_stride: usize,
    pub row_stride: usize,
    pub truly_height: usize,
    pub extension_interleaved: bool,
}

impl CompactDeviceSource {
    pub fn base(m: DeviceCompressedMatrixRef<BackendVal>) -> Self {
        Self {
            ptr: m.ptr,
            log_height: m.log_n,
            scalar_width: m.num_poly,
            column_stride: m.gpu_mem_height,
            row_stride: 1,
            truly_height: m.truly_height,
            extension_interleaved: false,
        }
    }
    pub fn extension(m: DeviceCompressedMatrixRef<BackendChallenge>) -> Self {
        Self {
            ptr: m.ptr.cast(),
            log_height: m.log_n,
            scalar_width: m.num_poly * 5,
            column_stride: m.gpu_mem_height * 5,
            row_stride: 5,
            truly_height: m.truly_height,
            extension_interleaved: true,
        }
    }
    fn column_ptr(&self, scalar_column: usize) -> *const c_void {
        let offset = if self.extension_interleaved {
            (scalar_column / 5) * self.column_stride + scalar_column % 5
        } else {
            scalar_column * self.column_stride
        };
        unsafe { self.ptr.add(offset).cast() }
    }
}

/// Source placement is chosen before encoding, never retried after allocation
/// failure. Host-backed originals stage only requested source columns; each
/// upload completes while its host borrow is alive.
#[derive(Clone)]
pub enum CompactSource {
    Device(CompactDeviceSource),
    Packed(Arc<cuda_kernels::matrix::PackedMatrix<BackendVal>>),
    /// The same row-major original used by host witness and prepared keys.
    Compressed(Arc<CompressedMatrix<BackendVal>>),
    Host(Arc<cuda_kernels::matrix::HostMatrix<BackendVal>>),
    /// Coefficient views borrow the one original EF backing.
    HostExt(Arc<cuda_kernels::matrix::HostMatrix<BackendChallenge>>),
}
impl CompactSource {
    pub fn extension_storage(matrix: &MatrixStorage<BackendChallenge>) -> Self {
        match matrix {
            MatrixStorage::Resident(m) => Self::Device(CompactDeviceSource::extension(m.as_ref())),
            MatrixStorage::Host(m) => Self::HostExt(m.clone()),
        }
    }
    pub fn dimensions(&self) -> Dimensions {
        match self {
            Self::Device(m) => Dimensions { width: m.scalar_width, height: 1 << m.log_height },
            Self::Compressed(m) => m.dimensions(),
            Self::Host(m) => m.dimensions(),
            Self::HostExt(m) => Dimensions { width: m.width() * 5, height: m.height() },
            Self::Packed(m) => Dimensions { width: m.element_bytes.len(), height: m.total_height },
        }
    }

    pub(super) fn single_column_upload_bytes(&self, column: usize) -> usize {
        match self {
            Self::Device(_) => 0,
            Self::Compressed(matrix) => compressed_column_rows(matrix) * size_of::<BackendVal>(),
            Self::Host(matrix) => matrix.column_stride * size_of::<BackendVal>(),
            Self::HostExt(matrix) => matrix.column_stride * size_of::<BackendChallenge>(),
            Self::Packed(matrix)
                if matches!(matrix.backing, cuda_kernels::matrix::PackedBacking::Host(_)) =>
            {
                let offset = matrix.offsets[column];
                (offset & 3)
                    + prover_core::engine::raw::plane_bytes(
                        matrix.element_bytes[column] as usize,
                        matrix.stride,
                    )
            }
            Self::Packed(_) => 0,
        }
    }
}

fn compressed_column_rows(matrix: &CompressedMatrix<BackendVal>) -> usize {
    let rows = matrix.main.height();
    rows + usize::from(rows < matrix.total_height)
}
impl From<DeviceCompressedMatrixRef<BackendVal>> for CompactSource {
    fn from(matrix: DeviceCompressedMatrixRef<BackendVal>) -> Self {
        Self::Device(CompactDeviceSource::base(matrix))
    }
}
// Device views follow the staged lease's stream/device contract, just as the
// existing matrix/tree views do. Host originals are immutable Arc owners.
unsafe impl Send for CompactSource {}
unsafe impl Sync for CompactSource {}

/// One staged original column. The stride's upper bits encode packed integer
/// widths and the front-padded field layout used by Compact and stacked readers.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct OriginalColumn {
    pub ptr: *const BackendVal,
    pub row_stride: u32,
    pub true_height: u32,
}

// Immutable device descriptors may cross submitter threads. Their source
// allocations remain with OriginalColumns/the staged lease, and every native
// reader binds the descriptor's actual CUDA device before enqueue.
unsafe impl Send for OriginalColumn {}
unsafe impl Sync for OriginalColumn {}

/// Bounded source/DMA owner shared by every physical layout. Readers must finish
/// before this owner (including uploaded host columns) retires.
pub struct OriginalColumns {
    pub views: Vec<OriginalColumn>,
    pub uploads: Vec<DeviceAllocation<u8>>,
}
impl OriginalColumns {
    pub fn new(
        sources: &[CompactSource],
        references: &[(usize, usize)],
        stream: &Arc<CudaStream>,
        allocator: &CudaMemPool,
    ) -> Result<Self, &'static str> {
        let mut views = Vec::with_capacity(references.len());
        let mut staging = Vec::new();
        let mut dma = allocator.staging();
        let mut pending = None;
        let mut staged_columns = HashMap::new();
        let mut needed = references
            .iter()
            .filter_map(|&(source, column)| match &sources[source] {
                CompactSource::Compressed(_) | CompactSource::Host(_) => Some((source, column)),
                CompactSource::HostExt(_) => Some((source, column / 5)),
                CompactSource::Packed(m)
                    if matches!(m.backing, cuda_kernels::matrix::PackedBacking::Host(_)) =>
                {
                    Some((source, column))
                }
                _ => None,
            })
            .collect::<Vec<_>>();
        needed.sort_unstable();
        needed.dedup();
        let mut first = 0;
        while first < needed.len() {
            let (source_index, first_column) = needed[first];
            let mut end = first + 1;
            while end < needed.len()
                && needed[end].0 == source_index
                && needed[end].1 == needed[end - 1].1 + 1
            {
                end += 1;
            }
            let last_column = needed[end - 1].1;
            let source = &sources[source_index];
            if let CompactSource::Compressed(matrix) = source {
                let count = end - first;
                if count >= 1 << 30 {
                    return Err("compressed original stride exceeds ABI");
                }
                let rows = matrix.main.height();
                let pad = rows < matrix.total_height;
                let front = pad && matrix.padding_position == PaddingPosition::Front;
                let height = u32::try_from(if front { matrix.total_height - rows } else { rows })
                    .map_err(|_| "compressed original height exceeds ABI")?;
                let stride = count as u32 | if front { 3 << 30 } else { 0 };
                let field_bytes = size_of::<BackendVal>();
                let pitch = count * field_bytes;
                let upload = DeviceAllocation::<u8>::alloc_async_from_pool(
                    compressed_column_rows(matrix) * pitch,
                    stream.clone(),
                    allocator,
                )
                .map_err(|_| "compressed original range allocation")?;
                let values = &matrix.main.values;
                let input = unsafe {
                    std::slice::from_raw_parts(
                        values.as_ptr().cast::<u8>(),
                        values.len() * field_bytes,
                    )
                };
                let input_pitch = matrix.main.width * field_bytes;
                let input_col = first_column * field_bytes;
                let offset = usize::from(front) * pitch;
                let padding_row = if front { 0 } else { rows };
                let padding = if pad {
                    (first_column..=last_column)
                        .map(|column| matrix.get(padding_row, column))
                        .collect::<Vec<_>>()
                } else {
                    Vec::new()
                };
                if let Some(dma) = dma.as_mut() {
                    let tile_rows = STAGING_TILE_BYTES / pitch;
                    for first in (0..rows).step_by(tile_rows) {
                        let count = tile_rows.min(rows - first);
                        dma.upload(
                            &upload,
                            offset + first * pitch,
                            count * pitch,
                            stream,
                            |target| {
                                if pitch == input_pitch {
                                    target.copy_from_slice(
                                        &input[first * pitch..(first + count) * pitch],
                                    );
                                } else {
                                    let pack = |first, target: &mut [u8]| {
                                        for (row, target) in
                                            target.chunks_exact_mut(pitch).enumerate()
                                        {
                                            let start = (first + row) * input_pitch + input_col;
                                            target.copy_from_slice(&input[start..start + pitch]);
                                        }
                                    };
                                    if target.len() >= 1 << 20 {
                                        let band_rows = (64 * 1024 / pitch).max(1);
                                        target
                                            .par_chunks_mut(band_rows * pitch)
                                            .enumerate()
                                            .for_each(|(band, target)| {
                                                pack(first + band * band_rows, target);
                                            });
                                    } else {
                                        pack(first, target);
                                    }
                                }
                            },
                        )
                        .map_err(|_| "compressed original range staging")?;
                    }
                    if pad {
                        let bytes =
                            unsafe { std::slice::from_raw_parts(padding.as_ptr().cast(), pitch) };
                        dma.upload(&upload, padding_row * pitch, pitch, stream, |target| {
                            target.copy_from_slice(bytes)
                        })
                        .map_err(|_| "compressed original padding staging")?;
                    }
                } else {
                    let retained = pending.get_or_insert_with(|| {
                        HostUpload::new((Vec::new(), Vec::new()), (), stream, allocator)
                    });
                    retained.source.0.push(source.clone());
                    if rows != 0 {
                        unsafe {
                            upload.enqueue_rows_from_host_at(
                                offset,
                                &input[input_col..],
                                input_pitch,
                                pitch,
                                rows,
                            )
                        }
                        .map_err(|_| "compressed original range upload")?;
                    }
                    if pad {
                        retained.source.1.push(padding);
                        let bytes = unsafe {
                            std::slice::from_raw_parts(
                                retained.source.1.last().unwrap().as_ptr().cast(),
                                pitch,
                            )
                        };
                        unsafe { upload.enqueue_copy_from_host_at(padding_row * pitch, bytes) }
                            .map_err(|_| "compressed original padding upload")?;
                    }
                }
                for column in first_column..=last_column {
                    let ptr = unsafe { upload.as_ptr().add((column - first_column) * field_bytes) };
                    staged_columns.insert(
                        (source_index, column),
                        OriginalColumn { ptr: ptr.cast(), row_stride: stride, true_height: height },
                    );
                }
                staging.push(upload);
                first = end;
                continue;
            }
            let (bytes, begin, stop): (&[u8], usize, usize) = match source {
                CompactSource::Host(m) => (
                    unsafe {
                        std::slice::from_raw_parts(m.values.as_ptr().cast(), m.values.len() * 4)
                    },
                    first_column * m.column_stride * 4,
                    (last_column + 1) * m.column_stride * 4,
                ),
                CompactSource::HostExt(m) => (
                    unsafe {
                        std::slice::from_raw_parts(m.values.as_ptr().cast(), m.values.len() * 20)
                    },
                    first_column * m.column_stride * 20,
                    (last_column + 1) * m.column_stride * 20,
                ),
                CompactSource::Packed(m) => {
                    let cuda_kernels::matrix::PackedBacking::Host(bytes) = &m.backing else {
                        unreachable!()
                    };
                    (
                        bytes.as_slice(),
                        m.offsets[first_column],
                        m.offsets[last_column]
                            + prover_core::engine::raw::plane_bytes(
                                m.element_bytes[last_column] as usize,
                                m.stride,
                            ),
                    )
                }
                _ => unreachable!(),
            };
            // Preserve every packed column's 1/2/4-byte alignment relative to
            // the CUDA allocation. At most three borrowed prefix bytes fit in
            // the existing decoded-column staging bound; no gap column is sent.
            let begin = begin & !3;
            let upload = DeviceAllocation::<u8>::alloc_async_from_pool(
                stop - begin,
                stream.clone(),
                allocator,
            )
            .map_err(|_| "compact source range allocation")?;
            let pinned = matches!(source, CompactSource::Packed(matrix) if matches!(
                matrix.backing,
                cuda_kernels::matrix::PackedBacking::Host(prover_core::engine::raw::PackedBytes::Parked(_))
            ));
            if let Some(dma) = dma.as_mut().filter(|_| !pinned) {
                for (tile, bytes) in bytes[begin..stop].chunks(STAGING_TILE_BYTES).enumerate() {
                    dma.upload(&upload, tile * STAGING_TILE_BYTES, bytes.len(), stream, |target| {
                        target.copy_from_slice(bytes)
                    })
                    .map_err(|_| "compact source range staging")?;
                }
            } else {
                let retained = pending.get_or_insert_with(|| {
                    HostUpload::new((Vec::new(), Vec::new()), (), stream, allocator)
                });
                retained.source.0.push(source.clone());
                unsafe { upload.enqueue_copy_from_host(&bytes[begin..stop]) }
                    .map_err(|_| "compact source range enqueue")?;
            }
            for &(_, column) in &needed[first..end] {
                let offset = match source {
                    CompactSource::Host(m) => column * m.column_stride * 4,
                    CompactSource::HostExt(m) => column * m.column_stride * 20,
                    CompactSource::Packed(m) => m.offsets[column],
                    _ => unreachable!(),
                };
                let ptr = unsafe { upload.as_ptr().add(offset - begin) };
                staged_columns.insert(
                    (source_index, column),
                    OriginalColumn { ptr: ptr.cast(), row_stride: 1, true_height: 0 },
                );
            }
            staging.push(upload);
            first = end;
        }
        for &(source_index, scalar_column) in references {
            let mut view = OriginalColumn { ptr: std::ptr::null(), row_stride: 1, true_height: 0 };
            match &sources[source_index] {
                CompactSource::Packed(m) => {
                    view.true_height = m.rows as u32;
                    view.ptr = m
                        .device_column(scalar_column)
                        .unwrap_or_else(|| {
                            staged_columns[&(source_index, scalar_column)].ptr.cast()
                        })
                        .cast();
                    view.row_stride = match m.element_bytes[scalar_column] {
                        0 => prover_core::engine::raw::BIT_PLANE_STRIDE,
                        1 => (1 << 30) | 1,
                        2 => (2 << 30) | 1,
                        4 => 1,
                        _ => unreachable!("original scalar plane width"),
                    };
                }
                CompactSource::Device(m) => {
                    view.ptr = m.column_ptr(scalar_column).cast();
                    view.row_stride = m.row_stride as u32;
                    view.true_height = m.truly_height as u32;
                }
                CompactSource::Compressed(_) => {
                    view = staged_columns[&(source_index, scalar_column)];
                }
                source @ (CompactSource::Host(_) | CompactSource::HostExt(_)) => {
                    let original_column = scalar_column / 5;
                    let (source_column, coefficient, row_stride) = match source {
                        CompactSource::Host(_) => (scalar_column, 0, 1),
                        CompactSource::HostExt(_) => (original_column, scalar_column % 5, 5),
                        _ => unreachable!(),
                    };
                    let stored = match source {
                        CompactSource::Host(m) => m.stored_height(),
                        CompactSource::HostExt(m) => m.stored_height(),
                        _ => unreachable!(),
                    };
                    view.ptr = unsafe {
                        staged_columns[&(source_index, source_column)].ptr.add(coefficient)
                    };
                    view.row_stride = row_stride;
                    view.true_height = u32::try_from(stored)
                        .map_err(|_| "compact host source height exceeds ABI")?;
                }
            }
            views.push(view);
        }
        if let Some(pending) = pending {
            pending.complete().map_err(|_| "compact source batch completion")?;
        }
        Ok(Self { views, uploads: staging })
    }
}

pub struct CompactCommitData {
    pub layout: PairedBatchLayout,
    pub sources: Vec<CompactSource>,
    pub log_blowup: usize,
    pub branch: NttBranch,
    pub tile_bytes: usize,
    pub encoding_budget: Option<EncodingBudget>,
    stride_bits: Vec<usize>,
    retained: Mutex<Vec<RetainedPool>>,
}

impl CompactCommitData {
    pub fn new(
        layout: PairedBatchLayout,
        sources: Vec<CompactSource>,
        log_blowup: usize,
        tile_bytes: usize,
    ) -> Result<Self, &'static str> {
        let dimensions = layout.source_dimensions();
        if dimensions.len() != sources.len() {
            return Err("compact source inventory differs from layout");
        }
        let e = if layout.kind() == PairedBatchKind::P { 5 } else { 1 };
        let stride_bits = sources
            .iter()
            .zip(dimensions)
            .map(|(source, dim)| {
                let original = source.dimensions();
                if dim == original {
                    Ok(0)
                } else if layout.kind() == PairedBatchKind::P
                    && layout.geometry() == pcs::whir::paired::CompactGeometry::CORE
                    && original.width == 30
                    && dim.width == 120
                    && original.height == 4 * dim.height
                {
                    // The trusted source plan has explicitly requested four
                    // interleaved rows for WideHigh P, never infer it by width alone.
                    Ok(2)
                } else if layout.kind() != PairedBatchKind::Preprocessed
                    && dim
                        == prover_core::engine::hart_rows::stride_dimensions(
                            original,
                            e,
                            layout.geometry(),
                        )
                {
                    Ok(prover_core::engine::hart_rows::stride_bits(
                        original.width / e,
                        layout.geometry(),
                    ))
                } else {
                    Err("compact source inventory differs from layout")
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        if tile_bytes == 0 {
            return Err("empty compact tile budget");
        }
        if layout.kind() != PairedBatchKind::P
            && sources.iter().any(|source| matches!(source, CompactSource::HostExt(_)))
        {
            return Err("extension source requires the native P coefficient layout");
        }
        Ok(Self {
            layout,
            sources,
            log_blowup,
            branch: NttBranch::FULL,
            tile_bytes,
            encoding_budget: None,
            stride_bits,
            retained: Mutex::new(Vec::new()),
        })
    }

    fn columns(
        &self,
        pool_index: usize,
        first: usize,
        count: usize,
        stream: &Arc<CudaStream>,
        allocator: &CudaMemPool,
    ) -> Result<(Vec<CompactColumn>, Vec<DeviceAllocation<u8>>), &'static str> {
        let pool = &self.layout.pools()[pool_index];
        let e = if self.layout.kind() == PairedBatchKind::P { 5 } else { 1 };
        let tail = 1 << pool.tail_log_height;
        let mut columns = Vec::with_capacity(count);
        let mut references = Vec::new();
        let mut destinations = Vec::new();
        for scalar in first..first + count {
            let k = scalar % e;
            let u = (scalar / e) % tail;
            let g = scalar / (e * tail);
            let c = CompactColumn {
                lane: [std::ptr::null(); cuda_kernels::ops::compact::MAX_COMPACT_LANES],
                row_stride: [1; cuda_kernels::ops::compact::MAX_COMPACT_LANES],
                true_height: [0; cuda_kernels::ops::compact::MAX_COMPACT_LANES],
                prefix_bits: pool.prefix_log_height as u32,
                tail_bits: pool.tail_log_height as u32,
                suffix: u as u32,
            };
            for b in 0..self.layout.geometry().lanes() {
                let logical = g * self.layout.geometry().lanes() + b;
                let Some(span) =
                    pool.spans.iter().find(|s| logical >= s.start && logical - s.start < s.width)
                else {
                    continue;
                };
                let lane = logical - span.start;
                let stride_bits = self.stride_bits[span.source];
                let logical_width = span.width >> stride_bits;
                let scalar_column = (lane % logical_width) * e + k;
                references.push((span.source, scalar_column));
                let stride_tag = if stride_bits == 0 {
                    0
                } else {
                    ((stride_bits as u32) << 24) | (((lane / logical_width) as u32) << 28)
                };
                destinations.push((columns.len(), b, stride_tag));
            }
            columns.push(c);
        }
        let staged = OriginalColumns::new(&self.sources, &references, stream, allocator)?;
        for ((column, lane, stride_tag), view) in destinations.into_iter().zip(staged.views) {
            columns[column].lane[lane] = view.ptr.cast();
            columns[column].row_stride[lane] = view.row_stride;
            columns[column].true_height[lane] = view.true_height | stride_tag;
        }
        Ok((columns, staged.uploads))
    }

    fn tile_columns(
        &self,
        pool_index: usize,
        output_bytes_per_column: usize,
        workspace_bytes: usize,
        available: usize,
    ) -> usize {
        let source_bytes = self.layout.pools()[pool_index]
            .spans
            .iter()
            .map(|span| match &self.sources[span.source] {
                CompactSource::Device(_) => 0,
                CompactSource::Compressed(m) => {
                    self.layout.geometry().lanes() * compressed_column_rows(m) * 4
                }
                CompactSource::Host(m) => self.layout.geometry().lanes() * m.column_stride * 4,
                CompactSource::HostExt(m) => self.layout.geometry().lanes() * m.column_stride * 20,
                CompactSource::Packed(m) => {
                    if matches!(m.backing, cuda_kernels::matrix::PackedBacking::Host(_)) {
                        self.layout.geometry().lanes() * m.stride * 4
                    } else {
                        0
                    }
                }
            })
            .max()
            .unwrap_or(0);
        let bytes_per_column =
            output_bytes_per_column + source_bytes + std::mem::size_of::<CompactColumn>();
        let minimum = workspace_bytes.saturating_add(bytes_per_column);
        let workspace = self
            .encoding_budget
            .as_ref()
            .map_or((available / 8).max(minimum).min(available), |b| b.workspace.min(available));
        let capacity = workspace.saturating_sub(workspace_bytes) / bytes_per_column;
        if capacity == 0 {
            return 0;
        }
        (self.tile_bytes / bytes_per_column)
            .max(1)
            .min(capacity)
            .min(self.layout.physical_dimensions()[pool_index].width)
    }

    /// Consecutive pools share the stream and reuse its ordered tile retirement.
    pub(crate) fn column_tiles(
        &self,
        pool_index: usize,
        output_bytes_per_column: usize,
        workspace_bytes: usize,
        stream: &Arc<CudaStream>,
        allocator: &CudaMemPool,
        consume: impl FnMut(usize, usize, &DeviceAllocation<CompactColumn>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let available = allocator.fast_available_bytes().map_err(|_| "compact phase capacity")?;
        let columns =
            self.tile_columns(pool_index, output_bytes_per_column, workspace_bytes, available);
        if columns == 0 {
            return Err("compact phase cannot fit one source/output column");
        }
        tracing::debug!(
            physical_height = self.layout.pools()[pool_index].physical_log_height,
            scalar_width = self.layout.physical_dimensions()[pool_index].width,
            available,
            tile_columns = columns,
            "Compact encoder capacity"
        );
        self.column_range_tiles(
            pool_index,
            0..self.layout.physical_dimensions()[pool_index].width,
            columns,
            stream,
            allocator,
            consume,
        )
    }

    fn column_range_tiles(
        &self,
        pool_index: usize,
        range: Range<usize>,
        tile_columns: usize,
        stream: &Arc<CudaStream>,
        allocator: &CudaMemPool,
        mut consume: impl FnMut(
            usize,
            usize,
            &DeviceAllocation<CompactColumn>,
        ) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let started = std::time::Instant::now();
        let mut source_upload_bytes = 0usize;
        let mut descriptor_upload_bytes = 0usize;
        let dimensions = self.layout.physical_dimensions()[pool_index];
        let h = self.layout.pools()[pool_index].physical_log_height;
        for first in (range.start..range.end).step_by(tile_columns) {
            let count = (range.end - first).min(tile_columns);
            let (columns, _source_staging) =
                self.columns(pool_index, first, count, stream, allocator)?;
            source_upload_bytes +=
                _source_staging.iter().map(DeviceAllocation::byte_len).sum::<usize>();
            descriptor_upload_bytes += columns.len() * std::mem::size_of::<CompactColumn>();
            let descriptors = DeviceAllocation::from_host_staged(&columns, stream, allocator)
                .map_err(|_| "compact column descriptor upload")?;
            consume(first, count, &descriptors)?;
            // Tile kernels and staging allocation frees are ordered on this stream.
        }
        tracing::debug!(
            physical_height = h,
            scalar_width = dimensions.width,
            tile_columns,
            source_upload_bytes,
            descriptor_upload_bytes,
            wall_ms = started.elapsed().as_secs_f64() * 1000.0,
            "Compact source columns"
        );
        Ok(())
    }

    pub fn encoded_tiles(
        &self,
        pool_index: usize,
        queries: Option<&[u32]>,
        stream: &Arc<CudaStream>,
        allocator: &CudaMemPool,
        consume: impl FnMut(usize, usize, EncodedTile<'_>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        self.encoded_columns(
            pool_index,
            0..self.layout.physical_dimensions()[pool_index].width,
            queries,
            None,
            None,
            stream,
            allocator,
            consume,
        )
    }

    fn encoded_columns(
        &self,
        pool_index: usize,
        range: Range<usize>,
        queries: Option<&[u32]>,
        row_words: Option<u64>,
        resident_tile_columns: Option<usize>,
        stream: &Arc<CudaStream>,
        allocator: &CudaMemPool,
        mut consume: impl FnMut(usize, usize, EncodedTile<'_>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        if range.is_empty() {
            return Ok(());
        }
        let h = self.layout.pools()[pool_index].physical_log_height;
        let interval = self.branch.rows(h as u32, self.log_blowup as u32, 0);
        let local_blowup = (interval.len().ilog2() as usize) - h;
        let total_log = interval.len().ilog2() as usize;
        let width = range.len();
        let layout =
            queries.map(|q| QueryLayout::new(h as u32, self.log_blowup as u32, self.branch, q));
        let groups = layout.as_ref().map(QueryLayout::group_count);
        let geometry = stage_split(total_log as u32);
        let available = allocator.fast_available_bytes().map_err(|_| "compact phase capacity")?;
        let query_bytes = queries.map_or(0, |q| q.len() * 4);
        let mut dense_width = self.tile_columns(pool_index, 4 << total_log, query_bytes, available);
        if let Some(words) = row_words {
            // Leave room for the lazily allocated state when this first tile
            // cannot hash the entire row on its own.
            if dense_width < width
                || width as u64 != words
                || !Blake3Rows::single_tile_fast_path(words)
            {
                let row_state = Blake3Rows::storage_bytes(total_log, words);
                dense_width = self.tile_columns(
                    pool_index,
                    4 << total_log,
                    query_bytes,
                    available.saturating_sub(row_state),
                );
            }
        }
        let selected_width = match (groups, geometry) {
            (Some(g), Some([prefix, suffix])) if g != 0 => self.tile_columns(
                pool_index,
                (g << suffix) * 4,
                query_bytes + ((1usize << prefix) + g) * 4,
                available,
            ),
            _ => 0,
        };
        let packed = groups.is_some_and(|g| {
            prefer_selected_final_groups(
                h as u32,
                local_blowup as u32,
                width,
                dense_width,
                selected_width,
                g,
            )
        });
        let tile_columns =
            resident_tile_columns.unwrap_or(if packed { selected_width } else { dense_width });
        if tile_columns == 0 {
            return Err("compact phase cannot fit one dense or packed column");
        }
        let query_plan = layout
            .map(|layout| {
                NttQueries::from_layout(layout, packed, stream, allocator)
                    .map_err(|_| "compact query layout upload")
            })
            .transpose()?;
        let column_stride = query_plan.as_ref().map_or(1usize << total_log, |q| q.column_stride);
        tracing::debug!(
            physical_height = h,
            scalar_width = width,
            packed,
            column_stride,
            tile_columns,
            dense_width,
            selected_width,
            available,
            "Compact encoder layout"
        );
        self.column_range_tiles(
            pool_index,
            range,
            tile_columns,
            stream,
            allocator,
            |first, count, columns| {
                let requested = query_plan.as_ref().map_or(NttOutput::Full, NttQueries::output);
                let encoded = DeviceAllocation::<BackendVal>::alloc_async_from_pool(
                    column_stride * count,
                    stream.clone(),
                    allocator,
                )
                .map_err(|error| {
                    tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_COMPACT_TILE_ALLOCATION kind={:?} pool={pool_index} height={h} first={first} count={count} bytes={} opening={} available_at_plan={available} available_now={:?} usage={:?} error={error:?}",
                        self.layout.kind(), column_stride * count * size_of::<BackendVal>(),
                        queries.is_some(), allocator.available_bytes(), allocator.usage());
                    "compact encoder allocation"
                })?;
                unsafe {
                    if resident_tile_columns.is_some() {
                        cuda_kernels::ntt_mle::ntt_cpu_full(
                            columns.as_ptr(),
                            count,
                            encoded.as_mut_ptr().cast(),
                            stream.as_raw(),
                        )
                        .map_err(|_| "CUDA CpuFull NTT launch")?;
                    } else {
                        ntt_mle_compact(
                            columns.as_ptr(),
                            h as u32,
                            count as u32,
                            encoded.as_mut_ptr().cast(),
                            self.log_blowup as u32,
                            self.branch,
                            requested,
                            stream.as_raw(),
                        )
                        .map_err(|_| "CUDA NTT launch")?;
                    }
                }
                consume(
                    first,
                    count,
                    EncodedTile {
                        values: encoded,
                        column_stride,
                        queries: query_plan.as_ref().map(|q| &q.mapped),
                    },
                )
            },
        )
    }

    // A resident single-chunk P row can trade the streaming absorber's
    // 16 partial words for 16 more encoded columns within the same peak.
    fn auxiliary_tile(&self, allocator: &CudaMemPool) -> Option<usize> {
        if self.layout.kind() != PairedBatchKind::P
            || self.branch != NttBranch::FULL
            || self.log_blowup != LOG_EXPANSION
            || self.layout.pools().len() != 1
            || self.layout.pools()[0].physical_log_height != POOL_LOG_ROWS
            || !self.sources.iter().all(|s| matches!(s, CompactSource::Device(_)))
        {
            return None;
        }
        let width = self.layout.physical_dimensions()[0].width;
        if !(32..=256).contains(&width) || width % HASH_BLOCK_WORDS != 0 {
            return None;
        }
        let free = allocator.fast_available_bytes().ok()?;
        let column = COLUMN_BYTES;
        if self.tile_columns(0, column, 0, free) >= width {
            return None; // Already covered by the stateless single-tile hash.
        }
        let stream_state = Blake3Rows::storage_bytes(ENCODED_LOG_ROWS, width as u64);
        let stream_columns = self.tile_columns(0, column, 0, free.saturating_sub(stream_state));
        let unit = column + size_of::<CompactColumn>();
        let peak = free.min(stream_state + stream_columns * unit);
        let budget = peak.saturating_sub(CHAINING_BYTES).min(self.tile_bytes);
        let tile =
            (budget / unit).min(MAX_TILE_COLUMNS).min(width) / HASH_BLOCK_WORDS * HASH_BLOCK_WORDS;
        (tile >= HASH_BLOCK_WORDS).then_some(tile)
    }

    // One resident RV64 CpuFull table. Use complete 16-column suffix
    // groups and keep at least two thirds of free memory for other work.
    fn cpu_full_tile(&self, allocator: &CudaMemPool) -> Option<usize> {
        use prover_core::schema::manifest::profile::CPU_FULL_WIDTH;

        const ROWS_PER_POOL_ROW: usize = 2;

        let [CompactSource::Packed(input)] = self.sources.as_slice() else { return None };
        if self.layout.kind() != PairedBatchKind::Main
            || self.layout.geometry() != pcs::whir::paired::CompactGeometry::CORE
            || self.branch != NttBranch::FULL
            || self.log_blowup != LOG_EXPANSION
            || self.encoding_budget.is_some()
            || input.total_height != ROWS_PER_POOL_ROW << POOL_LOG_ROWS
            || input.element_bytes.len() != CPU_FULL_WIDTH
            || !matches!(input.backing, cuda_kernels::matrix::PackedBacking::Device(_))
            || self.layout.pools().len() != 1
            || self.layout.pools()[0].physical_log_height != POOL_LOG_ROWS
            || self.layout.physical_dimensions()[0].width != CPU_FULL_WIDTH * ROWS_PER_POOL_ROW
        {
            return None;
        }
        let free = allocator.fast_available_bytes().ok()?;
        let budget = (free / 3).saturating_sub(CHAINING_BYTES).min(self.tile_bytes);
        let capacity = budget / (COLUMN_BYTES + size_of::<CompactColumn>());
        // Bound scratch to 4 GiB of encoded values and 512 MiB of CVs.
        let tile = capacity.min(MAX_TILE_COLUMNS) / HASH_BLOCK_WORDS * HASH_BLOCK_WORDS;
        if tile == 0 {
            return None;
        }
        if prover_core::witness_diagnostics() {
            tracing::debug!(
                target: "zkdtvm::diagnostics",
                "CPU_COMMIT logical={CPU_FULL_WIDTH} physical={} tile={tile} free={free} cv={CHAINING_BYTES} budget={budget}",
                CPU_FULL_WIDTH * ROWS_PER_POOL_ROW,
            );
        }
        Some(tile)
    }

    pub fn commit(
        &self,
        stream: &Arc<CudaStream>,
        allocator: &CudaMemPool,
        fold_bottom: bool,
    ) -> Result<MerkleTree<BackendVal>, &'static str> {
        let dimensions = self.layout.physical_dimensions();
        let heights = self
            .layout
            .pools()
            .iter()
            .map(|p| {
                self.branch
                    .rows(p.physical_log_height as u32, self.log_blowup as u32, 0)
                    .len()
                    .ilog2() as usize
            })
            .collect::<Vec<_>>();
        let mut retained = Vec::with_capacity(dimensions.len());
        retained.resize_with(dimensions.len(), RetainedPool::default);
        let bottom =
            if fold_bottom { cuda_kernels::pcs_commit::COMPACT_PARK_BOTTOM_LAYERS } else { 0 };
        let retained_heights = heights.iter().map(|&h| h - bottom).collect::<Vec<_>>();
        let mut tree = MerkleTree::from_row_hasher(
            &retained_heights,
            stream,
            allocator,
            |height, out, stride| {
                let height = height + bottom;
                let pools = heights
                    .iter()
                    .enumerate()
                    .filter(|(_, h)| **h == height)
                    .map(|(i, _)| i)
                    .collect::<Vec<_>>();
                let total_words = pools.iter().map(|&pool| dimensions[pool].width as u64).sum();
                let mut absorber = Blake3Rows::new(
                    height,
                    total_words,
                    prover_core::protocol::blake3::Purpose::Leaf,
                    stream.clone(),
                    allocator,
                );
                if fold_bottom {
                    absorber.fold_bottom_five();
                }
                let resident_tile_columns =
                    self.cpu_full_tile(allocator).or_else(|| self.auxiliary_tile(allocator));
                if resident_tile_columns.is_some() {
                    absorber.use_cpu_full_blocks();
                }
                for (index, &pool) in pools.iter().enumerate() {
                    self.encoded_columns(
                        pool,
                        0..dimensions[pool].width,
                        None,
                        (index == 0).then_some(total_words),
                        resident_tile_columns,
                        stream,
                        allocator,
                        |first, count, tile| {
                            unsafe {
                                absorber
                                    .absorb(tile.values.as_ptr().cast(), count, out, stride)
                                    .map_err(|_| "compact incremental leaf hashing")?;
                            }
                            // Retain only the actual whole tiles from this one encoding
                            // sequence. An insufficient quota never changes its geometry.
                            let cached = &mut retained[pool];
                            if first == cached.prefix
                                && self.encoding_budget.as_ref().is_some_and(|b| {
                                    b.retain(self.layout.kind(), tile.values.byte_len())
                                })
                            {
                                cached.prefix += count;
                                cached.tiles.push(RetainedTile {
                                    first,
                                    count,
                                    stride: tile.column_stride,
                                    values: tile.values,
                                });
                            }
                            Ok(())
                        },
                    )?;
                }
                Ok(())
            },
        )?;
        tracing::debug!(kind=?self.layout.kind(),
            retained_bytes=retained.iter().flat_map(|p| &p.tiles).map(|t| t.values.byte_len()).sum::<usize>(),
            prefix=?retained.iter().map(|p| p.prefix).collect::<Vec<_>>(), "Retained Compact encoding");
        *self.retained.lock().expect("Compact encoding owner") = retained;
        tree.max_log_n += bottom;
        Ok(tree)
    }

    /// Return `[unique query][pool][complete scalar row]` in native pool order.
    pub fn query_rows(
        &self,
        unique: &[usize],
        stream: &Arc<CudaStream>,
        allocator: &CudaMemPool,
    ) -> Result<Vec<Vec<Vec<BackendVal>>>, &'static str> {
        if unique.is_empty() {
            return Ok(Vec::new());
        }
        let max_height = self.layout.pools()[0].physical_log_height;
        let dimensions = self.layout.physical_dimensions();
        let (rows, offsets) = self.query_output(unique.len(), stream, allocator)?;
        for (pool, dims) in dimensions.iter().enumerate() {
            let h = self.layout.pools()[pool].physical_log_height;
            let queries = unique.iter().map(|q| (q >> (max_height - h)) as u32).collect::<Vec<_>>();
            self.query_pool(
                pool,
                dims.width,
                &queries,
                rows.as_mut_ptr().wrapping_add(offsets[pool]),
                false,
                stream,
                allocator,
            )?;
        }
        tracing::debug!(
            unique_rows = unique.len(),
            download_bytes = unique.len() * dimensions.iter().map(|d| d.width).sum::<usize>() * 4,
            "Compact regenerated query rows"
        );
        self.download_queries(rows, &offsets, unique.len(), stream)
    }

    fn query_output(
        &self,
        count: usize,
        stream: &Arc<CudaStream>,
        allocator: &CudaMemPool,
    ) -> Result<(DeviceAllocation<BackendVal>, Vec<usize>), &'static str> {
        let mut offsets = vec![0];
        for dims in self.layout.physical_dimensions() {
            offsets.push(offsets.last().unwrap() + count * dims.width);
        }
        let rows = DeviceAllocation::alloc_async_from_pool(
            *offsets.last().unwrap(),
            stream.clone(),
            allocator,
        )
        .map_err(|_| "compact query row allocation")?;
        Ok((rows, offsets))
    }

    fn download_queries(
        &self,
        rows: DeviceAllocation<BackendVal>,
        offsets: &[usize],
        count: usize,
        stream: &CudaStream,
    ) -> Result<Vec<Vec<Vec<BackendVal>>>, &'static str> {
        let host = rows.to_host_vec_on(stream).map_err(|_| "compact query download")?;
        let dimensions = self.layout.physical_dimensions();
        let mut result = vec![Vec::with_capacity(dimensions.len()); count];
        for (dims, range) in dimensions.iter().zip(offsets.windows(2)) {
            for (dst, row) in
                result.iter_mut().zip(host[range[0]..range[1]].chunks_exact(dims.width))
            {
                dst.push(row.to_vec());
            }
        }
        Ok(result)
    }

    pub(crate) fn stride_claims(
        &self,
        point: &[BackendChallenge],
        d: &crate::row_eval::numerics::Terminal<'_>,
    ) -> Result<Vec<Vec<BackendChallenge>>, &'static str> {
        let coefficients = if self.layout.kind() == PairedBatchKind::P { 5 } else { 1 };
        self.stride_bits
            .iter()
            .copied()
            .zip(self.layout.source_dimensions())
            .enumerate()
            .filter(|(_, (bits, _))| *bits != 0)
            .map(|(source, (bits, dims))| {
                let count = dims.height;
                let scalar_width = dims.width >> bits;
                let references = (0..scalar_width).map(|c| (source, c)).collect::<Vec<_>>();
                let staged = OriginalColumns::new(&self.sources, &references, d.stream, d.pool)?;
                let columns = d.upload(staged.views)?;
                let eq = d.eq(&point[..count.ilog2() as usize])?;
                let blocks = count.div_ceil(256);
                let wide_high_p = coefficients == 5 && scalar_width == 30 && bits == 2;
                let output_width = if wide_high_p { 24 } else { dims.width };
                let partial = d.alloc::<BackendChallenge>(blocks * output_width)?;
                unsafe {
                    cuda_check(cuda_kernels::ops::compact::compact_stride_dot(
                        columns.as_ptr().cast(),
                        eq.as_ptr().cast(),
                        partial.as_mut_ptr().cast(),
                        count as u32,
                        scalar_width as u32,
                        bits as u32,
                        u32::from(wide_high_p),
                        d.stream.as_raw(),
                    ))
                }
                .map_err(|_| "compact stride claim evaluation")?;
                let values = d.sums(&partial, blocks, output_width)?;
                if wide_high_p {
                    return Ok(values);
                }
                Ok(values
                    .chunks_exact(coefficients)
                    .map(|column| {
                        column.iter().enumerate().map(|(k, &value)| {
                            value * <BackendChallenge as AbstractExtensionField<BackendVal>>::monomial(k)
                        }).sum()
                    })
                    .collect())
            })
            .collect()
    }

    fn query_pool(
        &self,
        pool: usize,
        width: usize,
        queries: &[u32],
        output: *mut BackendVal,
        column_major: bool,
        stream: &Arc<CudaStream>,
        allocator: &CudaMemPool,
    ) -> Result<(), &'static str> {
        let h = self.layout.pools()[pool].physical_log_height;
        let row_width = if column_major { 0 } else { width as u32 };
        let mut retained = self.retained.lock().expect("Compact encoding owner");
        // Retirement is irreversible even if a later gather or regeneration fails.
        let cached = retained.get_mut(pool).map(std::mem::take).unwrap_or_default();
        let prefix = cached.prefix;
        if prefix != 0 {
            let origin = self.branch.rows(h as u32, self.log_blowup as u32, 0).start as u32;
            let local = queries.iter().map(|q| q - origin).collect::<Vec<_>>();
            let qdev = DeviceAllocation::from_host_staged(&local, stream, allocator)
                .map_err(|_| "compact retained query upload")?;
            for mut tile in cached.tiles {
                tile.values.rebind_drop_stream(stream);
                #[cfg(test)]
                if tile.first != 0 && cached.failure == Some(QueryFailure::SecondGather) {
                    return Err("injected second gather failure");
                }
                unsafe {
                    cuda_check(compact_gather_columns(
                        tile.values.as_ptr().cast(),
                        qdev.as_ptr(),
                        output.cast(),
                        tile.stride,
                        tile.count as u32,
                        queries.len() as u32,
                        row_width,
                        tile.first as u32,
                        stream.as_raw(),
                    ))
                    .map_err(|_| "compact retained query gather")?;
                }
                tile.values
                    .try_free_async(stream)
                    .map_err(|_| "compact retained encoding retirement")?;
            }
        }
        self.encoded_columns(
            pool,
            prefix..width,
            Some(queries),
            None,
            None,
            stream,
            allocator,
            |first, count, tile| unsafe {
                #[cfg(test)]
                if cached.failure == Some(QueryFailure::Tail) {
                    return Err("injected tail regeneration failure");
                }
                cuda_check(compact_gather_columns(
                    tile.values.as_ptr().cast(),
                    tile.queries.expect("requested queries are mapped").as_ptr(),
                    output.cast(),
                    tile.column_stride,
                    count as u32,
                    queries.len() as u32,
                    row_width,
                    first as u32,
                    stream.as_raw(),
                ))
                .map_err(|_| "compact query gather")
            },
        )?;
        tracing::debug!(kind=?self.layout.kind(), pool, retained_columns=prefix,
            regenerated_columns=width-prefix,
            regenerated_codeword_bytes=(width-prefix)*(4 << (h+self.log_blowup)),
            "Compact late encoding coverage");
        Ok(())
    }

    /// Reconstruct the low authentication paths and return the selected LDE rows.
    /// Each compacted subtree keeps its own mixed-height injections in heap order.
    pub fn query_parked(
        &self,
        unique: &[usize],
        bottom_layers: usize,
        paths: &mut [Vec<[u32; 8]>],
        stream: &Arc<CudaStream>,
        allocator: &CudaMemPool,
    ) -> Result<Vec<Vec<Vec<BackendVal>>>, &'static str> {
        if unique.is_empty() {
            return Ok(Vec::new());
        }
        let dimensions = self.layout.physical_dimensions();
        let max_height = self.layout.pools()[0].physical_log_height;
        let heights = self.layout.pools().iter().map(|p| p.physical_log_height).collect::<Vec<_>>();
        let mut subtrees = unique.iter().map(|q| q >> bottom_layers).collect::<Vec<_>>();
        subtrees.dedup();
        let slots = unique
            .iter()
            .map(|&q| {
                let subtree = subtrees.binary_search(&(q >> bottom_layers)).unwrap();
                (subtree << bottom_layers) | (q & ((1 << bottom_layers) - 1))
            })
            .collect::<Vec<_>>();
        subtrees.resize(subtrees.len().next_power_of_two(), *subtrees.last().unwrap());
        let packed_height = subtrees.len().ilog2() as usize + bottom_layers;
        let levels = heights.iter().map(|&h| max_height - h).collect::<Vec<_>>();
        let rebuilt_heights = levels
            .iter()
            .filter(|&&level| level < bottom_layers)
            .map(|&level| packed_height - level)
            .collect::<Vec<_>>();
        let (openings, offsets) = self.query_output(unique.len(), stream, allocator)?;
        let rebuilt = MerkleTree::<BackendVal>::from_row_hasher(
            &rebuilt_heights,
            stream,
            allocator,
            |height, digests, stride| {
                let level = packed_height - height;
                let bits = bottom_layers - level;
                let queries = subtrees
                    .iter()
                    .flat_map(|&node| {
                        let first = (node << bits) as u32;
                        first..first + (1 << bits)
                    })
                    .collect::<Vec<_>>();
                let selected = slots.iter().map(|&q| (q >> level) as u32).collect::<Vec<_>>();
                let selected = DeviceAllocation::from_host_staged(&selected, stream, allocator)
                    .map_err(|_| "compact subtree query slots")?;
                let total_words = levels
                    .iter()
                    .zip(&dimensions)
                    .filter(|(l, _)| **l == level)
                    .map(|(_, d)| d.width as u64)
                    .sum();
                let mut absorber = Blake3Rows::new(
                    height,
                    total_words,
                    prover_core::protocol::blake3::Purpose::Leaf,
                    stream.clone(),
                    allocator,
                );
                for (pool, dims) in
                    dimensions.iter().enumerate().filter(|(p, _)| levels[*p] == level)
                {
                    let columns = DeviceAllocation::<BackendVal>::alloc_async_from_pool(
                        queries.len() * dims.width,
                        stream.clone(),
                        allocator,
                    )
                    .map_err(|_| "compact subtree query rows")?;
                    self.query_pool(
                        pool,
                        dims.width,
                        &queries,
                        columns.as_mut_ptr(),
                        true,
                        stream,
                        allocator,
                    )?;
                    unsafe {
                        absorber
                            .absorb(columns.as_ptr().cast(), dims.width, digests, stride)
                            .map_err(|_| "compact subtree leaf hashing")?;
                        cuda_check(compact_gather_columns(
                            columns.as_ptr().cast(),
                            selected.as_ptr(),
                            openings.as_mut_ptr().add(offsets[pool]).cast(),
                            queries.len(),
                            dims.width as u32,
                            unique.len() as u32,
                            dims.width as u32,
                            0,
                            stream.as_raw(),
                        ))
                        .map_err(|_| "compact subtree query gather")?;
                    }
                }
                Ok(())
            },
        )?;
        for (pool, dims) in
            dimensions.iter().enumerate().filter(|(p, _)| levels[*p] >= bottom_layers)
        {
            let level = levels[pool];
            let queries = unique.iter().map(|q| (q >> level) as u32).collect::<Vec<_>>();
            self.query_pool(
                pool,
                dims.width,
                &queries,
                openings.as_mut_ptr().wrapping_add(offsets[pool]),
                false,
                stream,
                allocator,
            )?;
        }
        let slots = slots.into_iter().map(|q| q as u32).collect::<Vec<_>>();
        let low = cuda_kernels::ops::iopp::get_merkle_paths(
            &rebuilt,
            packed_height as u32,
            &slots,
            stream,
            allocator,
        )?;
        for (upper, mut full) in paths.iter_mut().zip(low) {
            full.truncate(bottom_layers);
            full.append(upper);
            *upper = full;
        }
        self.download_queries(openings, &offsets, unique.len(), stream)
    }
}

#[cfg(test)]
mod tests;

//! Folded CUDA row bases, gate launch, and packed evaluation.

use crate::{
    eq_basis::EqPyramid,
    pcs_config::{BackendChallenge as E, BackendVal as F},
    row_eval::numerics::{
        dense_auxiliary_view, retain_native_projection, AuxiliaryColumns, NativeProjectionSplit,
        ProjectedAuxiliary, Term, Terminal,
    },
};
use cuda_kernels::{
    cuda_sum::{
        reduce_round_segments, reduce_small_round_segments, reduce_uniform_lanes, RoundSegment,
    },
    cudart::{
        allocation::{DeviceAllocation, STAGING_TILE_BYTES},
        binding::{cudaMemcpyAsync, cudaMemcpyKind_cudaMemcpyDeviceToDevice},
        error::cuda_check,
        stream::{CudaEvent, CudaStream},
    },
    jit::{
        CompiledGateKernel, FoldedView, GateBatch, GateExtLaunchArgs, GateModules,
        GateRawLaunchArgs, GateReplayArgs, GateStaticSpec, GateTarget, PositionalArgs, RawView,
        SUBWARP_PAIRS,
    },
    matrix::{DeviceCompressedMatrixConcrete, MatrixRead, MatrixSource},
    ops::terminal::{
        terminal_auxiliary_fold_window_cuda, terminal_auxiliary_round_fused_cuda,
        terminal_basis_tracks_cuda, terminal_fold_ext_padded_cuda, terminal_fold_group_cuda,
        terminal_fold_raw_to_ext_cuda, terminal_linear_round_cuda, terminal_mix_round_cuda,
        terminal_quarter_fold_raw_to_ext_cuda, terminal_replay_project_cuda,
        terminal_transpose_row_to_col_cuda, BasisAffine, BasisClock, BasisRead, BasisTrack,
        BooleanFoldView, FoldColumn, FoldJob, LinearWeight,
    },
};
use p3_field::{AbstractExtensionField, AbstractField, Field};
use p3_matrix::{compressed::PaddingPosition, Matrix};
use prover_core::{
    engine::{
        auxiliary,
        backend::NativeGroupRows,
        raw::{BackendTrace, RowBacking, Rows},
        rows::{LinearSpec, PrepRows, RowSources},
        sumcheck::evaluate,
    },
    ir::program::{Affine, Program, RowVar, Source},
    schema::virtual_prep::PlacedRows,
};
use rayon::prelude::*;
use std::{collections::BTreeMap, ptr, sync::Arc};

const BLOCK: usize = 256;
// Affine terms use the top bit for the two public clock limbs.
const BASIS_CLOCK_LIMB: usize = 1 << 31;

/// Collects all device-side lane reductions for one sumcheck round and downloads
/// them in a single D2H transfer with a single `cudaStreamSynchronize`.
pub(crate) struct RoundCollector {
    jobs: Vec<(*mut E, usize, usize)>,
    owned: Vec<DeviceAllocation<E>>,
    joint: bool,
    arena_len: usize,
    arena_jobs: Vec<(usize, usize)>,
    gates: Vec<(usize, CompiledGateKernel, u32, GateLaunch)>,
    track_jobs: Vec<usize>,
    replay_columns: Vec<DeviceAllocation<F>>,
    tracks: Vec<BasisTrack<E>>,
    total_lanes: usize,
    worker: Option<std::rc::Rc<RoundWorker>>,
    launches: usize,
    worker_pending: bool,
}

enum GateLaunch {
    Raw(GateRawLaunchArgs, Option<E>, u32),
    Ext(GateExtLaunchArgs, bool, bool, u32),
}

impl GateLaunch {
    fn pairs(&self) -> usize {
        (match self {
            Self::Raw(a, ..) => a.work_pairs,
            Self::Ext(a, ..) => a.work_pairs,
        }) as usize
    }

    fn run(
        self,
        kernel: &CompiledGateKernel,
        output: *mut E,
        blocks: u32,
        target: GateTarget<'_>,
    ) -> Result<(), &'static str> {
        unsafe {
            match self {
                Self::Raw(mut a, odd, bucket_bits) => {
                    a.partial = output.cast();
                    kernel.launch_raw(&a, blocks, odd, bucket_bits, target)
                }
                Self::Ext(mut a, points, subwarp, bucket_bits) => {
                    a.partial = output.cast();
                    kernel.launch_ext(&a, blocks, points, subwarp, bucket_bits, target)
                }
            }
        }
    }
}

struct RoundWorker {
    main: Arc<CudaStream>,
    other: Arc<CudaStream>,
    ready: CudaEvent,
    done: CudaEvent,
}

impl RoundCollector {
    pub(crate) fn new() -> Self {
        Self {
            jobs: Vec::new(),
            owned: Vec::new(),
            joint: false,
            arena_len: 0,
            arena_jobs: Vec::new(),
            gates: Vec::new(),
            track_jobs: Vec::new(),
            replay_columns: Vec::new(),
            tracks: Vec::new(),
            total_lanes: 0,
            worker: None,
            launches: 0,
            worker_pending: false,
        }
    }

    fn gate_stream<'a>(
        &'a mut self,
        main: &'a CudaStream,
        pairs: usize,
    ) -> Result<&'a CudaStream, &'static str> {
        self.launches += 1;
        let Some(worker) = self.worker.as_ref().filter(|_| pairs >= 512 && self.launches % 2 == 0)
        else {
            return Ok(main);
        };
        worker.ready.record(main).map_err(|_| "record CUDA gate-source readiness")?;
        worker.other.wait_event(&worker.ready).map_err(|_| "wait for CUDA gate sources")?;
        self.worker_pending = true;
        Ok(&worker.other)
    }

    fn join_worker(&mut self) -> Result<(), &'static str> {
        if self.worker_pending {
            let worker = self.worker.as_ref().unwrap();
            worker.done.record(&worker.other).map_err(|_| "record CUDA gate completion")?;
            worker.main.wait_event(&worker.done).map_err(|_| "join CUDA gate workers")?;
            self.worker_pending = false;
        }
        Ok(())
    }

    /// Register a `partial` buffer laid out as `lanes` contiguous rows of length `workers`.
    /// Returns the starting offset in the flat `Vec<E>` produced by `finish`.
    pub(crate) fn push(
        &mut self,
        partial: DeviceAllocation<E>,
        workers: usize,
        lanes: usize,
    ) -> usize {
        let offset = self.total_lanes;
        self.jobs.push((partial.as_mut_ptr(), workers, lanes));
        self.owned.push(partial);
        self.total_lanes += lanes;
        offset
    }

    pub(crate) fn joint(mut self) -> Self {
        self.joint = true;
        self
    }

    fn partial(
        &mut self,
        d: &Terminal<'_>,
        workers: usize,
        lanes: usize,
    ) -> Result<(usize, usize), &'static str> {
        let job = self.jobs.len();
        let len = lanes * workers;
        let offset = if self.joint {
            self.arena_jobs.push((job, self.arena_len));
            self.arena_len += len;
            self.jobs.push((ptr::null_mut(), workers, lanes));
            let offset = self.total_lanes;
            self.total_lanes += lanes;
            offset
        } else {
            self.push(d.alloc(len)?, workers, lanes)
        };
        Ok((job, offset))
    }

    fn gate(
        &mut self,
        d: &Terminal<'_>,
        job: usize,
        kernel: &CompiledGateKernel,
        blocks: u32,
        gate: GateLaunch,
    ) -> Result<(), &'static str> {
        if self.joint {
            self.gates.push((job, kernel.clone(), blocks, gate));
            Ok(())
        } else {
            let output = self.jobs[job].0;
            let stream = self.gate_stream(d.stream, gate.pairs())?;
            gate.run(kernel, output, blocks, GateTarget::Stream(stream.as_raw()))
        }
    }

    pub(crate) fn finish(self, d: &Terminal<'_>) -> Result<Vec<E>, &'static str> {
        if self.total_lanes == 0 {
            return Ok(Vec::new());
        }
        let mut input = None;
        let mut scratch = None;
        d.read(self.reduce(d, &mut input, &mut scratch, &mut None, &mut None, &mut None)?)
    }

    fn reduce<'a>(
        mut self,
        d: &Terminal<'_>,
        input: &'a mut Option<DeviceAllocation<E>>,
        scratch: &mut Option<DeviceAllocation<E>>,
        tracks: &mut Option<DeviceAllocation<BasisTrack<E>>>,
        segments: &mut Option<DeviceAllocation<RoundSegment<E>>>,
        arena: &mut Option<DeviceAllocation<E>>,
    ) -> Result<&'a DeviceAllocation<E>, &'static str> {
        if self.arena_len != 0 {
            let buffer = round_buffer(d, arena, self.arena_len)?;
            for &(job, offset) in &self.arena_jobs {
                self.jobs[job].0 = buffer.as_mut_ptr().wrapping_add(offset);
            }
            let batch = (self.gates.len() > 1).then(GateBatch::new).transpose()?;
            for (job, kernel, blocks, gate) in std::mem::take(&mut self.gates) {
                let target =
                    batch.as_ref().map_or(GateTarget::Stream(d.stream.as_raw()), GateTarget::Batch);
                gate.run(&kernel, self.jobs[job].0, blocks, target)?;
            }
            if let Some(batch) = batch {
                batch.launch(d.stream)?;
            }
        }
        for (track, &job) in self.tracks.iter_mut().zip(&self.track_jobs) {
            track.out = self.jobs[job].0.cast();
        }
        if let Some(last) = self.tracks.last() {
            let device = round_buffer(d, tracks, self.tracks.len())?;
            round_upload(d, device, &self.tracks)?;
            cuda_check(unsafe {
                terminal_basis_tracks_cuda(
                    device.as_ptr(),
                    self.tracks.len() as u32,
                    last.end_block,
                    d.stream.as_raw(),
                )
            })
            .map_err(|_| "CUDA count and binding round")?;
        }
        self.join_worker()?;
        let out = round_buffer(d, input, self.total_lanes)?;
        let max_scratch = self
            .jobs
            .iter()
            .filter(|_| !self.joint)
            .map(|&(_, workers, lanes)| {
                let blocks = workers.div_ceil(8 * BLOCK).max(1);
                if blocks > 1 {
                    blocks * lanes
                } else {
                    0
                }
            })
            .max()
            .unwrap_or(0);
        let scratch = round_buffer(d, scratch, max_scratch)?;
        let batch_small = self
            .jobs
            .iter()
            .filter(|(_, workers, lanes)| (1..=8 * BLOCK).contains(workers) && *lanes != 0)
            .take(3)
            .count()
            == 3;
        let mut small = Vec::new();
        let mut offset = 0usize;
        for (partial, workers, lanes) in &self.jobs {
            if *workers == 0 || *lanes == 0 {
                offset += *lanes;
                continue;
            }
            if self.joint || (batch_small && *workers <= 8 * BLOCK) {
                small.extend((0..*lanes).map(|lane| RoundSegment {
                    input: partial.wrapping_add(lane * workers),
                    length: *workers as u32,
                    output: (offset + lane) as u32,
                    block_end: 0,
                }));
            } else if *workers == 1 {
                cuda_check(unsafe {
                    cudaMemcpyAsync(
                        out.as_mut_ptr().add(offset).cast(),
                        (*partial).cast(),
                        *lanes * size_of::<E>(),
                        cudaMemcpyKind_cudaMemcpyDeviceToDevice,
                        d.stream.as_raw(),
                    )
                })
                .map_err(|_| "CUDA round collector copy")?;
            } else {
                let blocks = workers.div_ceil(8 * BLOCK).max(1);
                cuda_check(unsafe {
                    reduce_uniform_lanes(
                        (*partial).cast(),
                        *workers as u32,
                        *lanes as u32,
                        blocks as u32,
                        if blocks > 1 { scratch.as_mut_ptr().cast() } else { ptr::null_mut() },
                        out.as_mut_ptr().add(offset).cast(),
                        d.stream.as_raw(),
                    )
                })
                .map_err(|_| "CUDA round collector reduction")?;
            }
            offset += *lanes;
        }
        if !small.is_empty() {
            let jobs = round_buffer(d, segments, small.len())?;
            let multiple = self.joint && small.iter().any(|s| s.length as usize > 8 * BLOCK);
            if multiple {
                let mut blocks = 0;
                for segment in &mut small {
                    blocks += segment.length.div_ceil((8 * BLOCK) as u32).max(1);
                    segment.block_end = blocks;
                }
                let partials = d.alloc::<E>(blocks as usize)?;
                round_upload(d, jobs, &small)?;
                cuda_check(unsafe {
                    reduce_round_segments(
                        jobs.as_ptr().cast(),
                        small.len() as u32,
                        blocks,
                        partials.as_mut_ptr().cast(),
                        out.as_mut_ptr().cast(),
                        d.stream.as_raw(),
                    )
                })
                .map_err(|_| "CUDA round reduction")?;
            } else {
                round_upload(d, jobs, &small)?;
                cuda_check(unsafe {
                    reduce_small_round_segments(
                        jobs.as_ptr().cast(),
                        small.len() as u32,
                        out.as_mut_ptr().cast(),
                        d.stream.as_raw(),
                    )
                })
                .map_err(|_| "CUDA batched round reduction")?;
            }
        }
        Ok(out)
    }
}

impl Drop for RoundCollector {
    fn drop(&mut self) {
        // Partial allocations return to the main stream. Join any emitted
        // work before they are retired, including on a failed round.
        if self.join_worker().is_err() {
            cuda_kernels::cudart::resource::recover_active_in_flight();
        }
    }
}

fn round_buffer<'a, T: Copy>(
    d: &Terminal<'_>,
    storage: &'a mut Option<DeviceAllocation<T>>,
    len: usize,
) -> Result<&'a DeviceAllocation<T>, &'static str> {
    if storage.as_ref().is_none_or(|buffer| buffer.len() < len) {
        *storage = Some(d.alloc(len)?);
    }
    Ok(storage.as_ref().unwrap())
}

pub(crate) fn round_upload<T: Copy>(
    d: &Terminal<'_>,
    buffer: &DeviceAllocation<T>,
    values: &[T],
) -> Result<(), &'static str> {
    let result = if let Some(mut staging) = d.pool.staging() {
        staging.copy(buffer, values, d.stream)
    } else {
        buffer.copy_from_host(values)
    };
    result.map_err(|_| "CUDA round upload")
}

pub(crate) struct RoundValue {
    pub(crate) constant: E,
    terms: Vec<Term>,
}

impl RoundValue {
    pub(crate) fn new() -> Self {
        Self { constant: E::zero(), terms: Vec::new() }
    }

    pub(crate) fn add(&mut self, lane: usize, weight: E) {
        if !weight.is_zero() {
            self.terms.push(Term { column: lane as u32, weight });
        }
    }
}

fn interpolation_weight(n: usize, x: usize, i: usize) -> F {
    if x < n {
        return F::from_bool(x == i);
    }
    // Lagrange basis of sample i at the integer x beyond all n samples.
    let binomial = |a: usize, b: usize| (1..=b).fold(1usize, |v, j| v * (a + 1 - j) / j);
    let k = n - 1 - i;
    let magnitude = F::from_canonical_usize(binomial(x, i) * binomial(x - i - 1, k));
    if k & 1 == 0 {
        magnitude
    } else {
        -magnitude
    }
}

/// Temporary storage owned by one sumcheck on one stream.
#[derive(Default)]
pub(crate) struct RoundWorkspace {
    arena: Option<DeviceAllocation<E>>,
    input: Option<DeviceAllocation<E>>,
    scratch: Option<DeviceAllocation<E>>,
    tracks: Option<DeviceAllocation<BasisTrack<E>>>,
    segments: Option<DeviceAllocation<RoundSegment<E>>>,
    layout: Option<DeviceAllocation<u32>>,
    coefficients: Option<DeviceAllocation<E>>,
    output: Option<DeviceAllocation<E>>,
    uploaded_layout: Vec<u32>,
    worker: Option<std::rc::Rc<RoundWorker>>,
}

impl RoundWorkspace {
    pub(crate) fn with_gate_stream(d: &Terminal<'_>, multiple: bool) -> Result<Self, &'static str> {
        let worker = if let Some(other) = d.companion.filter(|_| multiple) {
            Some(std::rc::Rc::new(RoundWorker {
                main: Arc::clone(d.stream),
                other: Arc::clone(other),
                ready: CudaEvent::new().map_err(|_| "create CUDA gate ready event")?,
                done: CudaEvent::new().map_err(|_| "create CUDA gate done event")?,
            }))
        } else {
            None
        };
        Ok(Self { worker, ..Self::default() })
    }

    pub(crate) fn collector(&self, bit: usize) -> RoundCollector {
        let mut collector = RoundCollector::new();
        if bit <= 14 {
            collector.worker.clone_from(&self.worker);
        }
        collector
    }

    pub(crate) fn finish(
        &mut self,
        d: &Terminal<'_>,
        collector: RoundCollector,
        values: Vec<RoundValue>,
    ) -> Result<Vec<E>, &'static str> {
        if collector.total_lanes == 0 {
            return Ok(values.into_iter().map(|value| value.constant).collect());
        }
        let len = values.len();
        let term_count = values.iter().map(|value| value.terms.len()).sum::<usize>();
        let mut layout = Vec::with_capacity(len + 1 + term_count);
        layout.resize(len + 1, 0u32);
        let mut coefficients = Vec::with_capacity(len + term_count);
        coefficients.extend(values.iter().map(|value| value.constant));
        for (lane, value) in values.into_iter().enumerate() {
            for term in value.terms {
                layout.push(term.column);
                coefficients.push(term.weight);
            }
            layout[lane + 1] = (coefficients.len() - len) as u32;
        }
        let input = collector.reduce(
            d,
            &mut self.input,
            &mut self.scratch,
            &mut self.tracks,
            &mut self.segments,
            &mut self.arena,
        )?;
        let dev_layout = round_buffer(d, &mut self.layout, layout.len())?;
        let dev_coefficients = round_buffer(d, &mut self.coefficients, coefficients.len())?;
        let out = round_buffer(d, &mut self.output, len)?;
        let upload_layout = layout != self.uploaded_layout;
        if upload_layout {
            round_upload(d, dev_layout, &layout)?;
        }
        round_upload(d, dev_coefficients, &coefficients)?;
        cuda_check(unsafe {
            terminal_mix_round_cuda(
                input.as_ptr().cast(),
                dev_layout.as_ptr(),
                dev_coefficients.as_ptr().cast(),
                out.as_mut_ptr().cast(),
                len as u32,
                d.stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA round message assembly")?;
        let values = out.to_host_range_on(0..len, d.stream).map_err(|_| "CUDA round download")?;
        if upload_layout {
            self.uploaded_layout = layout;
        }
        Ok(values)
    }
}

// --- Single-Owner SourceBasis ---

enum RawMain {
    Resident(Arc<cuda_kernels::matrix::PackedMatrix<F>>),
    Dense(Arc<DenseRawF>),
}

impl RawMain {
    fn raw_view(&self) -> RawView {
        match self {
            Self::Resident(m) => {
                let v = m.device_view().unwrap().raw;
                RawView {
                    ptr: v.ptr,
                    packed: v.packed,
                    stride: v.stride,
                    active_rows: v.active_rows,
                    ..RawView::EMPTY
                }
            }
            Self::Dense(m) => m.raw_view(),
        }
    }

    fn matrix_read(&self) -> MatrixRead {
        match self {
            Self::Resident(m) => m.device_view().unwrap().raw,
            Self::Dense(m) => m.matrix_read(),
        }
    }

    fn active_rows(&self) -> usize {
        match self {
            Self::Resident(m) => m.rows,
            Self::Dense(m) => m.active_rows,
        }
    }
}

pub(crate) struct DenseRawF {
    data: DeviceAllocation<F>,
    stride: usize,
    active_rows: usize,
}

impl DenseRawF {
    pub(crate) fn column(&self, index: usize) -> *const u8 {
        self.data.as_ptr().wrapping_add(self.stride * index).cast()
    }

    pub(crate) fn compact_source(
        &self,
        matrix: &p3_matrix::compressed::CompressedMatrix<F>,
    ) -> crate::pcs_commit::compact::CompactSource {
        cuda_kernels::matrix::DeviceCompressedMatrixRef {
            ptr: self.data.as_mut_ptr(),
            log_n: matrix.total_height.ilog2() as usize,
            num_poly: matrix.width(),
            truly_height: self.active_rows,
            gpu_mem_height: self.stride,
            no_pad: self.active_rows == matrix.total_height,
        }
        .into()
    }

    fn raw_view(&self) -> RawView {
        RawView {
            ptr: self.data.as_ptr().cast(),
            packed: ptr::null(),
            stride: self.stride as u32,
            active_rows: self.active_rows as u32,
            ..RawView::EMPTY
        }
    }

    fn matrix_read(&self) -> MatrixRead {
        MatrixRead {
            ptr: self.data.as_ptr().cast(),
            stride: self.stride as u32,
            row_origin: 0,
            active_rows: self.active_rows as u32,
            packed: ptr::null(),
        }
    }
}

struct BooleanBasis {
    raw: Arc<cuda_kernels::matrix::PackedMatrix<F>>,
    directory: DeviceAllocation<FoldColumn>,
    values: Vec<E>,
    table: DeviceAllocation<E>,
    dense_width: usize,
}

impl BooleanBasis {
    fn extend_table(values: &[E], challenge: E) -> Vec<E> {
        values
            .iter()
            .flat_map(|&hi| values.iter().map(move |&lo| lo + challenge * (hi - lo)))
            .collect()
    }

    fn new(
        d: &Terminal<'_>,
        raw: &Arc<cuda_kernels::matrix::PackedMatrix<F>>,
        width: usize,
        r: E,
        s: E,
    ) -> Result<Self, &'static str> {
        let mut dense_width = 0;
        let directory: Vec<_> = (0..width)
            .map(|col| {
                if raw.element_bytes.get(col) == Some(&0) {
                    FoldColumn {
                        bits: raw.device_column(col).unwrap() as usize,
                        dense: 0,
                        origin: 0,
                    }
                } else {
                    dense_width += 1;
                    FoldColumn { bits: 0, dense: (dense_width - 1) as u32, origin: 0 }
                }
            })
            .collect();
        let values = Self::extend_table(&Self::extend_table(&[E::zero(), E::one()], r), s);
        Ok(Self {
            raw: Arc::clone(raw),
            directory: d.upload(directory)?,
            table: d.upload(&values)?,
            values,
            dense_width,
        })
    }

    fn view(&self) -> BooleanFoldView {
        BooleanFoldView {
            columns: self.directory.as_ptr(),
            table: self.table.as_ptr().cast(),
            stored: self.raw.rows as u32,
            group: self.values.len().ilog2(),
        }
    }
}

struct BasisSlice {
    allocation: Arc<DeviceAllocation<F>>,
    offset: usize,
}

impl From<DeviceAllocation<F>> for BasisSlice {
    fn from(data: DeviceAllocation<F>) -> Self {
        Self { allocation: Arc::new(data), offset: 0 }
    }
}

impl BasisSlice {
    fn as_ptr(&self) -> *const F {
        self.allocation.as_ptr().wrapping_add(self.offset)
    }
}

struct FoldedRows<D> {
    data: D,
    active_rows: usize,
    stride: usize,
    padded: bool,
    height: usize,
}

/// Single folding owner for one chip's Main + Prep + optional positional columns.
/// Round 0 (and round 1 under delayed lift) reads resident packed 1/2/4B Main directly;
/// subsequent rounds fold the narrow original columns once in VRAM and deliver final
/// opening values at `height == 1` with zero host spills and zero `evaluate_rows` redo.
pub(crate) struct SourceBasis {
    bit_planes: bool,
    main_width: usize,
    prep_width: usize,
    extra_vars: Vec<RowVar>,
    clock: BasisClock<E>,
    height: usize,
    raw_active_rows: usize,
    main_raw: Option<RawMain>,
    prep_raw: Option<Arc<DenseRawF>>,
    extra_raw: Option<DenseRawF>,
    // Each source column contains five contiguous limb planes at this stride.
    folded: Option<FoldedRows<BasisSlice>>,
    boolean: Option<BooleanBasis>,
    replay: Option<E>,
}

pub(crate) fn upload_placed_rows<T: Copy>(
    d: &Terminal<'_>,
    rows: PlacedRows<'_, F>,
    output: &DeviceAllocation<T>,
) -> Result<(), &'static str> {
    let width = rows.width();
    let stored = rows.stored_rows();
    let stride = stored + 1;
    let row_bytes = width * size_of::<F>();
    let tile_rows = (STAGING_TILE_BYTES / row_bytes).min(stride);
    let tile = d.alloc::<F>(width * tile_rows)?;
    let mut staging = d.pool.staging().ok_or("CUDA placed rows require DMA staging")?;
    for first in (0..stride).step_by(tile_rows) {
        let count = tile_rows.min(stride - first);
        staging
            .upload(&tile, 0, count * row_bytes, d.stream, |target| {
                target.par_chunks_mut(row_bytes * 64).enumerate().for_each(|(band, target)| {
                    for (local, target) in target.chunks_exact_mut(row_bytes).enumerate() {
                        let row = first + band * 64 + local;
                        let mut copy = |source: &[F]| {
                            let bytes = unsafe {
                                std::slice::from_raw_parts(source.as_ptr().cast(), row_bytes)
                            };
                            target.copy_from_slice(bytes);
                        };
                        if row == stored {
                            copy(rows.padding_row());
                        } else {
                            rows.with_row(row, copy);
                        }
                    }
                });
            })
            .map_err(|_| "CUDA placed row tile upload")?;
        cuda_check(unsafe {
            terminal_transpose_row_to_col_cuda(
                tile.as_ptr().cast(),
                ptr::null(),
                output.as_mut_ptr().cast::<F>().add(first).cast(),
                count as u32,
                stride as u32,
                width as u32,
                false,
                d.stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA placed row tile transpose")?;
    }
    Ok(())
}

pub(crate) fn upload_compressed_col_major(
    d: &Terminal<'_>,
    m: &p3_matrix::compressed::CompressedMatrix<F>,
) -> Result<DenseRawF, &'static str> {
    let width = m.width();
    let height = m.total_height;
    if width == 0 {
        return Ok(DenseRawF { data: d.alloc(0)?, stride: 0, active_rows: 0 });
    }
    if matches!(m.padding_position, PaddingPosition::Back) {
        let stored = m.stored_height();
        let padded = stored < height;
        let stride = stored + usize::from(padded);
        let src = if stored > 0 {
            DeviceAllocation::from_host_staged(&m.main.values, d.stream, d.pool)
                .map_err(|_| "CUDA source basis compressed upload")?
        } else {
            d.alloc(0)?
        };
        let pad_dev = if padded {
            let pad = (0..width).map(|c| m.get(stored, c)).collect::<Vec<_>>();
            Some(d.upload(pad)?)
        } else {
            None
        };
        let dst = d.alloc::<F>(width * stride)?;
        cuda_check(unsafe {
            terminal_transpose_row_to_col_cuda(
                src.as_ptr().cast(),
                pad_dev.as_ref().map_or(ptr::null(), |p| p.as_ptr().cast()),
                dst.as_mut_ptr().cast(),
                stored as u32,
                stride as u32,
                width as u32,
                padded,
                d.stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA source basis transpose")?;
        Ok(DenseRawF { data: dst, stride, active_rows: stored })
    } else {
        // Front padding is explicit. Fill bounded DMA slots in final column order.
        let len = width * height;
        let data = if let Some(mut staging) = d.pool.staging() {
            let data = d.alloc::<F>(len)?;
            let tile = STAGING_TILE_BYTES / size_of::<F>();
            for start in (0..len).step_by(tile) {
                let count = (len - start).min(tile);
                staging
                    .upload(
                        &data,
                        start * size_of::<F>(),
                        count * size_of::<F>(),
                        d.stream,
                        |bytes| {
                            let mut column = start / height;
                            let mut row = start % height;
                            let mut remaining = bytes;
                            while !remaining.is_empty() {
                                let count = (height - row).min(remaining.len() / size_of::<F>());
                                let (run, rest) = remaining.split_at_mut(count * size_of::<F>());
                                for (r, output) in (row..).zip(run.chunks_exact_mut(size_of::<F>()))
                                {
                                    output.copy_from_slice(&prover_core::engine::raw::val_to_raw(
                                        m.get(r, column),
                                    ));
                                }
                                remaining = rest;
                                row = 0;
                                column += 1;
                            }
                        },
                    )
                    .map_err(|_| "CUDA front-padded matrix upload")?;
            }
            data
        } else {
            let values =
                (0..width).flat_map(|c| (0..height).map(move |r| m.get(r, c))).collect::<Vec<_>>();
            d.upload(values)?
        };
        Ok(DenseRawF { data, stride: height, active_rows: height })
    }
}

#[test]
fn front_padding_across_dma_tiles() {
    use cuda_kernels::cudart::memory_pool::CudaMemPool;
    use p3_matrix::{
        compressed::{CompressedMatrix, PaddingRow},
        dense::RowMajorMatrix,
    };
    let stream = Arc::new(CudaStream::new().unwrap());
    let pool = CudaMemPool::create_perf().unwrap();
    let host = prover_core::engine::working_set::WorkingSet::new(256 << 20);
    let d = Terminal {
        stream: &stream,
        pool: &pool,
        host: &host,
        bytes: 256 << 20,
        multiprocessors: 1,
        gates: None,
        prepared: None,
        companion: None,
    };
    // The final case starts the second DMA tile partway through a column.
    for height in [1, 1 << 20, (1 << 20) + 1] {
        if height > 1 && pool.staging().is_none() {
            pool.prepare_staging(&host).unwrap();
        }
        let width = 9;
        let mut m = CompressedMatrix::new(
            RowMajorMatrix::new(
                (0..width).map(|i| F::from_canonical_usize(i + 1)).collect(),
                width,
            ),
            PaddingRow::General((0..width).map(|i| F::from_canonical_usize(i + 11)).collect()),
            height,
        );
        m.padding_position = PaddingPosition::Front;
        let raw = upload_compressed_col_major(&d, &m).unwrap();
        assert_eq!((raw.stride, raw.active_rows), (height, height));
        let values = d.read(&raw.data).unwrap();
        for c in 0..width {
            for r in 0..height {
                assert_eq!(values[c * height + r], m.get(r, c));
            }
        }
    }
}

fn basis_clock(start: u32) -> BasisClock<E> {
    BasisClock {
        start,
        bound_bits: 0,
        low: E::from_canonical_u16(start as u16),
        high: E::from_canonical_u16((start >> 16) as u16),
        carry: E::zero(),
    }
}

impl SourceBasis {
    pub(crate) fn new(
        d: &Terminal<'_>,
        source: RowSources<'_, F, crate::device::CudaResident>,
        main_width: usize,
        prep_width: usize,
        extra_vars: &[RowVar],
        bit_planes: bool,
    ) -> Result<Self, &'static str> {
        let height = source.main().height();
        let main_raw = match source.main() {
            Rows::Resident(m) => RawMain::Resident(Terminal::original(m)),
            Rows::Packed(m) => {
                let device_bytes =
                    DeviceAllocation::from_host_staged(m.bytes.as_slice(), d.stream, d.pool)
                        .map_err(|_| "CUDA source basis packed upload")?;
                let packed = cuda_kernels::matrix::PackedMatrix::new(
                    cuda_kernels::matrix::PackedBacking::Device(device_bytes),
                    m.height,
                    m.stored,
                    m.widths.clone(),
                    d.stream,
                    d.pool,
                );
                RawMain::Resident(Arc::new(packed))
            }
            Rows::Compressed(m) => RawMain::Dense(match d.prepared_columns(m.id) {
                Some(columns) => Arc::clone(columns),
                None => Arc::new(upload_compressed_col_major(d, m.matrix)?),
            }),
        };

        let prep_raw = if prep_width > 0 {
            let prep = source.prep().ok_or("missing Prep for SourceBasis")?;
            let dense = match prep {
                PrepRows::Original(m) => match d.prepared_columns(m.id) {
                    Some(columns) => Arc::clone(columns),
                    None => Arc::new(upload_compressed_col_major(d, m.matrix)?),
                },
                PrepRows::Virtual(m) => {
                    let stored = m.stored_rows();
                    let stride = stored + 1;
                    let data = d.alloc(prep_width * stride)?;
                    upload_placed_rows(d, m, &data)?;
                    Arc::new(DenseRawF { data, stride, active_rows: stored })
                }
            };
            Some(dense)
        } else {
            None
        };

        let clock = basis_clock(
            extra_vars
                .iter()
                .find_map(|&v| match v {
                    RowVar::IndexLimb { origin, .. } => Some(source.index_start(origin)),
                    _ => None,
                })
                .unwrap_or(0),
        );
        let extra_vars = extra_vars
            .iter()
            .copied()
            .filter(|v| !matches!(v, RowVar::IndexLimb { .. }))
            .collect::<Vec<_>>();
        let extra_raw = if !extra_vars.is_empty() {
            let mut col_major = Vec::with_capacity(extra_vars.len() * height);
            for &var in &extra_vars {
                for r in 0..height {
                    col_major.push(source.at(r, var));
                }
            }
            Some(DenseRawF { data: d.upload(col_major)?, stride: height, active_rows: height })
        } else {
            None
        };

        let raw_active_rows = main_raw
            .active_rows()
            .max(prep_raw.as_ref().map_or(0, |p| p.active_rows))
            .max(extra_raw.as_ref().map_or(0, |e| e.active_rows))
            .min(height);

        Ok(Self {
            bit_planes,
            main_width,
            prep_width,
            extra_vars,
            clock,
            height,
            raw_active_rows,
            main_raw: Some(main_raw),
            prep_raw,
            extra_raw,
            folded: None,
            boolean: None,
            replay: None,
        })
    }

    fn total_width(&self) -> usize {
        self.main_width + self.prep_width + self.extra_vars.len()
    }

    fn column(&self, var: RowVar) -> usize {
        match var {
            RowVar::Source(Source::Main(c)) => c,
            RowVar::Source(Source::Prep(c)) => self.main_width + c,
            RowVar::IndexLimb { high, .. } => BASIS_CLOCK_LIMB | usize::from(high),
            _ => {
                self.main_width
                    + self.prep_width
                    + self
                        .extra_vars
                        .iter()
                        .position(|&x| x == var)
                        .expect("basis positional column")
            }
        }
    }

    fn read_view(&self) -> BasisRead<E> {
        let empty = dense_auxiliary_view(ptr::null(), 0);
        let folded = self.folded.as_ref();
        BasisRead {
            main: if let Some(f) = folded {
                let mut view = dense_auxiliary_view(f.data.as_ptr().cast(), f.stride);
                view.active_rows = f.active_rows as u32;
                view
            } else {
                self.main_raw.as_ref().map_or(empty, RawMain::matrix_read)
            },
            prep: self.prep_raw.as_deref().map_or(empty, DenseRawF::matrix_read),
            extra: self.extra_raw.as_ref().map_or(empty, DenseRawF::matrix_read),
            main_width: self.main_width as u32,
            prep_width: self.prep_width as u32,
            mode: folded.map_or(u32::from(self.replay.is_some()), |_| 2),
            replay: self.replay.unwrap_or_else(E::zero),
            clock: self.clock,
            boolean: self.boolean.as_ref().map_or_else(Default::default, BooleanBasis::view),
        }
    }

    fn raw_views(&self) -> (RawView, RawView, RawView) {
        let m = self.main_raw.as_ref().map_or(RawView::EMPTY, RawMain::raw_view);
        let p = self.prep_raw.as_deref().map_or(RawView::EMPTY, DenseRawF::raw_view);
        let e = self.extra_raw.as_ref().map_or(RawView::EMPTY, DenseRawF::raw_view);
        (m, p, e)
    }

    fn folded_view(&self) -> FoldedView {
        let f = self.folded.as_ref().unwrap();
        FoldedView {
            ptr: f.data.as_ptr().cast(),
            stride: f.stride as u32,
            active_rows: f.active_rows as u32,
            padded: u32::from(f.padded),
            boolean: self.boolean.as_ref().map_or_else(Default::default, BooleanBasis::view),
        }
    }

    fn active_rows(&self) -> usize {
        match &self.folded {
            Some(f) => f.active_rows,
            None => self.raw_active_rows.div_ceil(1 << usize::from(self.replay.is_some())),
        }
    }

    fn eager_lift_bytes(&self) -> usize {
        let stride = |scale| {
            let active = self.raw_active_rows.div_ceil(scale);
            active + usize::from(active < self.height / scale)
        };
        // Both folded layers are live during the second fold.
        (stride(2) + stride(4)) * self.total_width() * size_of::<E>()
    }

    fn bind_clock(&mut self, r: E) {
        let bit = self.clock.bound_bits;
        if bit < 16 {
            self.clock.low += r * F::from_canonical_u32(1 << bit);
            let carry = self.clock.carry;
            self.clock.carry = if self.clock.start >> bit & 1 == 0 {
                r * carry
            } else {
                r + (E::one() - r) * carry
            };
        } else {
            self.clock.high += r * F::from_canonical_u32(1 << (bit - 16));
        }
        self.clock.bound_bits += 1;
    }

    pub(crate) fn fold(&mut self, d: &Terminal<'_>, r: E, delay: bool) -> Result<(), &'static str> {
        self.bind_clock(r);
        if self.folded.is_some() {
            self.fold_ext(d, r)
        } else if let Some(past) = self.replay.take() {
            self.quarter_fold_raw(d, past, r)
        } else if delay {
            self.replay = Some(r);
            Ok(())
        } else {
            self.half_fold_raw(d, r)
        }
    }

    fn half_fold_raw(&mut self, d: &Terminal<'_>, r: E) -> Result<(), &'static str> {
        let next_height = self.height / 2;
        let out_active = self.raw_active_rows.div_ceil(2).min(next_height);
        let out_padded = out_active < next_height;
        let out_stride = out_active + usize::from(out_padded);
        let data = d.alloc::<F>(5 * self.total_width() * out_stride)?;
        if let Some(m) = self.main_raw.as_ref() {
            if self.main_width > 0 {
                cuda_check(unsafe {
                    terminal_fold_raw_to_ext_cuda(
                        m.matrix_read(),
                        data.as_mut_ptr().cast(),
                        out_active as u32,
                        out_stride as u32,
                        self.main_width as u32,
                        out_padded,
                        (&r as *const E).cast(),
                        d.stream.as_raw(),
                    )
                })
                .map_err(|_| "CUDA source basis raw half-fold main")?;
            }
        }
        if let Some(p) = self.prep_raw.as_ref() {
            if self.prep_width > 0 {
                cuda_check(unsafe {
                    terminal_fold_raw_to_ext_cuda(
                        p.matrix_read(),
                        data.as_mut_ptr().add(5 * self.main_width * out_stride).cast(),
                        out_active as u32,
                        out_stride as u32,
                        self.prep_width as u32,
                        out_padded,
                        (&r as *const E).cast(),
                        d.stream.as_raw(),
                    )
                })
                .map_err(|_| "CUDA source basis raw half-fold prep")?;
            }
        }
        if let Some(e) = self.extra_raw.as_ref() {
            if !self.extra_vars.is_empty() {
                cuda_check(unsafe {
                    terminal_fold_raw_to_ext_cuda(
                        e.matrix_read(),
                        data.as_mut_ptr()
                            .add(5 * (self.main_width + self.prep_width) * out_stride)
                            .cast(),
                        out_active as u32,
                        out_stride as u32,
                        self.extra_vars.len() as u32,
                        out_padded,
                        (&r as *const E).cast(),
                        d.stream.as_raw(),
                    )
                })
                .map_err(|_| "CUDA source basis raw half-fold extra")?;
            }
        }
        self.main_raw = None;
        self.prep_raw = None;
        self.extra_raw = None;
        self.folded = Some(FoldedRows {
            data: data.into(),
            active_rows: out_active,
            stride: out_stride,
            padded: out_padded,
            height: next_height,
        });
        Ok(())
    }

    fn quarter_fold_raw(&mut self, d: &Terminal<'_>, past: E, r: E) -> Result<(), &'static str> {
        // Every column uses the same cross term. Keep interpolation of the
        // four original values in the base field until the scaled sums.
        let weights = [past, r, past * r];
        let width = self.total_width();
        if let Some(RawMain::Resident(raw)) = &self.main_raw {
            if self.bit_planes && self.height >= 1 << 18 && raw.element_bytes.contains(&0) {
                self.boolean = Some(BooleanBasis::new(d, raw, width, past, r)?);
            }
        }
        let dense_width = self.boolean.as_ref().map_or(width, |b| b.dense_width);
        let dense_main = self.main_width - (width - dense_width);
        let directory = self.boolean.as_ref().map_or(ptr::null(), |b| b.directory.as_ptr());
        let next_height = self.height / 4;
        let out_active = self.raw_active_rows.div_ceil(4).min(next_height);
        let out_padded = out_active < next_height;
        let out_stride = out_active + usize::from(out_padded);
        let data = d.alloc::<F>(5 * dense_width * out_stride)?;
        if let Some(m) = self.main_raw.as_ref() {
            if self.main_width > 0 {
                cuda_check(unsafe {
                    terminal_quarter_fold_raw_to_ext_cuda(
                        m.matrix_read(),
                        data.as_mut_ptr().cast(),
                        directory,
                        out_active as u32,
                        out_stride as u32,
                        self.main_width as u32,
                        out_padded,
                        weights.as_ptr().cast(),
                        d.stream.as_raw(),
                    )
                })
                .map_err(|_| "CUDA source basis quarter-fold main")?;
            }
        }
        if let Some(p) = self.prep_raw.as_ref() {
            if self.prep_width > 0 {
                cuda_check(unsafe {
                    terminal_quarter_fold_raw_to_ext_cuda(
                        p.matrix_read(),
                        data.as_mut_ptr().add(5 * dense_main * out_stride).cast(),
                        ptr::null(),
                        out_active as u32,
                        out_stride as u32,
                        self.prep_width as u32,
                        out_padded,
                        weights.as_ptr().cast(),
                        d.stream.as_raw(),
                    )
                })
                .map_err(|_| "CUDA source basis quarter-fold prep")?;
            }
        }
        if let Some(e) = self.extra_raw.as_ref() {
            if !self.extra_vars.is_empty() {
                cuda_check(unsafe {
                    terminal_quarter_fold_raw_to_ext_cuda(
                        e.matrix_read(),
                        data.as_mut_ptr()
                            .add(5 * (dense_main + self.prep_width) * out_stride)
                            .cast(),
                        ptr::null(),
                        out_active as u32,
                        out_stride as u32,
                        self.extra_vars.len() as u32,
                        out_padded,
                        weights.as_ptr().cast(),
                        d.stream.as_raw(),
                    )
                })
                .map_err(|_| "CUDA source basis quarter-fold extra")?;
            }
        }
        self.main_raw = None;
        self.prep_raw = None;
        self.extra_raw = None;
        self.folded = Some(FoldedRows {
            data: data.into(),
            active_rows: out_active,
            stride: out_stride,
            padded: out_padded,
            height: next_height,
        });
        Ok(())
    }

    fn fold_ext(&mut self, d: &Terminal<'_>, r: E) -> Result<(), &'static str> {
        let prev = self.folded.as_ref().unwrap();
        let next_height = prev.height / 2;
        let out_active =
            if next_height == 1 { 1 } else { prev.active_rows.div_ceil(2).min(next_height) };
        let out_padded = out_active < next_height;
        let out_stride = out_active + usize::from(out_padded);
        let view = self.boolean.as_ref().map_or_else(Default::default, BooleanBasis::view);
        let retain_bits = view.group == 4;
        let width = self.total_width();
        let next_width =
            self.boolean.as_ref().filter(|_| retain_bits).map_or(width, |b| b.dense_width);
        let next = d.alloc::<F>(5 * next_width * out_stride)?;
        cuda_check(unsafe {
            terminal_fold_ext_padded_cuda(
                prev.data.as_ptr().cast(),
                next.as_mut_ptr().cast(),
                view,
                retain_bits,
                prev.active_rows as u32,
                prev.stride as u32,
                prev.padded,
                out_active as u32,
                out_stride as u32,
                self.total_width() as u32,
                out_padded,
                (&r as *const E).cast(),
                d.stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA source basis ext fold")?;
        if retain_bits {
            let b = self.boolean.as_mut().unwrap();
            b.values = BooleanBasis::extend_table(&b.values, r);
            b.table = d.upload(&b.values)?;
        } else {
            self.boolean = None;
        }
        self.folded = Some(FoldedRows {
            data: next.into(),
            active_rows: out_active,
            stride: out_stride,
            padded: out_padded,
            height: next_height,
        });
        Ok(())
    }

    pub(crate) fn fold_group(
        d: &Terminal<'_>,
        bases: Vec<&mut Self>,
        r: E,
    ) -> Result<(), &'static str> {
        if bases.len() <= 1 {
            for basis in bases {
                basis.fold_ext(d, r)?;
            }
            return Ok(());
        }
        let mut fields = 0usize;
        let mut blocks = 0u32;
        let jobs = bases
            .iter()
            .map(|basis| {
                let layer = basis.folded.as_ref().unwrap();
                let height = layer.height / 2;
                let active =
                    if height == 1 { 1 } else { layer.active_rows.div_ceil(2).min(height) };
                let stride = active + usize::from(active < height);
                let cells = stride * basis.total_width();
                let job = FoldJob {
                    input: layer.data.as_ptr() as usize,
                    offset: fields,
                    first_block: blocks,
                    cells: cells as u32,
                    in_active: layer.active_rows as u32,
                    in_stride: layer.stride as u32,
                    out_active: active as u32,
                    out_stride: stride as u32,
                    padded: u32::from(active < height),
                };
                blocks += cells.div_ceil(BLOCK) as u32;
                fields += cells * 5;
                job
            })
            .collect::<Vec<_>>();
        let available = d.pool.fast_available_bytes().map_err(|_| "CUDA Joint fold capacity")?;
        if fields * size_of::<F>() > available.saturating_sub(256 << 20) {
            for basis in bases {
                basis.fold_ext(d, r)?;
            }
            return Ok(());
        }
        let allocation = Arc::new(d.alloc::<F>(fields)?);
        let descriptors = d.upload(&jobs)?;
        cuda_check(unsafe {
            terminal_fold_group_cuda(
                descriptors.as_ptr(),
                jobs.len() as u32,
                blocks,
                allocation.as_mut_ptr().cast(),
                (&r as *const E).cast(),
                d.stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA Joint fold batch")?;
        for (basis, job) in bases.into_iter().zip(jobs) {
            let height = basis.folded.as_ref().unwrap().height / 2;
            basis.folded = Some(FoldedRows {
                data: BasisSlice { allocation: Arc::clone(&allocation), offset: job.offset },
                active_rows: job.out_active as usize,
                stride: job.out_stride as usize,
                padded: job.padded != 0,
                height,
            });
        }
        Ok(())
    }

    /// Read final `(main, prep)` evaluations after the last fold (`height == 1`).
    pub(crate) fn read_final(&self, d: &Terminal<'_>) -> Result<(Vec<E>, Vec<E>), &'static str> {
        let f = self.folded.as_ref().ok_or("SourceBasis not folded to endpoint")?;
        if f.height != 1 || f.stride != 1 {
            return Err("SourceBasis endpoint stride mismatch");
        }
        let offset = f.data.offset;
        let limbs = f
            .data
            .allocation
            .to_host_range_on(offset..offset + 5 * self.total_width(), d.stream)
            .map_err(|_| "CUDA folded basis endpoint download")?;
        let all = limbs.chunks_exact(5).map(E::from_base_slice).collect::<Vec<_>>();
        let main = all[..self.main_width].to_vec();
        let prep = all[self.main_width..self.main_width + self.prep_width].to_vec();
        Ok((main, prep))
    }
}

// --- JIT Static AIR Gate Rows ---

pub(crate) struct JitGateRows {
    kernel: CompiledGateKernel,
    const_base: DeviceAllocation<F>,
    const_ext: DeviceAllocation<E>,
    weights: DeviceAllocation<E>,
    log_height: usize,
    pub(crate) delay: bool,
    round_k: usize,
    claim: E,
    reuse_endpoints: Vec<[E; 2]>,
    first_scale: E,
    last_scale: E,
    index_offset: E,
}

pub(crate) struct GateRoundHandle {
    offset: usize,
    points: usize,
    start: usize,
    skip: usize,
    first: bool,
    degree: usize,
    // One EQ weight per retained low-bit assignment. A singleton has no split.
    weights: Vec<E>,
    endpoints: Vec<[E; 2]>,
    known: Option<[E; 2]>,
    cubic_coefficient: bool,
}

pub(crate) struct GateRoundSamples {
    message: Vec<E>,
    parts: Vec<Vec<E>>,
}

// The kernel returns the leading coefficient in slot 3. The third forward
// difference is six times that coefficient, which recovers the sample at 3.
fn recover_cubic(msg: &mut [E]) {
    let three = F::from_canonical_u32(3);
    let six = F::from_canonical_u32(6);
    msg[3] = msg[0] - msg[1] * three + msg[2] * three + msg[3] * six;
}

impl JitGateRows {
    fn delays_first_fold(spec: &GateStaticSpec, log_height: usize) -> bool {
        spec.base_gates && log_height >= 2 && (2..=4).contains(&spec.degree)
    }

    pub(crate) fn new(
        d: &Terminal<'_>,
        program: &Program<E>,
        gate_weights: &[E],
        beta: E,
        public: &[F],
        source: RowSources<'_, F, crate::device::CudaResident>,
        placed: bool,
    ) -> Result<Option<Self>, &'static str> {
        let modules = d.gates.ok_or("CUDA gate evaluation outside prepared client")?;
        let Some(kernel) = modules.get(program, placed)? else {
            return Ok(None);
        };
        let spec = kernel.spec();
        let mut vals = Vec::new();
        program.evaluate(
            |_| E::zero(),
            |k| {
                prover_core::engine::row_protocol::known(
                    public,
                    E::zero(),
                    beta,
                    k,
                    E::zero(),
                    E::zero(),
                    E::zero(),
                )
            },
            &mut vals,
        );
        let const_base_vec: Vec<F> =
            spec.const_base_nodes.iter().map(|&i| vals[i].as_base_slice()[0]).collect();
        let const_ext_vec: Vec<E> = spec.const_ext_nodes.iter().map(|&i| vals[i]).collect();
        let mut root_weights = vec![E::zero(); spec.unique_roots.len()];
        for &(g_idx, slot) in &spec.gate_to_root {
            root_weights[slot] += gate_weights[g_idx];
        }
        let log_height = source.main().height().ilog2() as usize;
        let delay = Self::delays_first_fold(spec, log_height);
        Ok(Some(Self {
            kernel,
            const_base: d.upload(const_base_vec)?,
            const_ext: d.upload(const_ext_vec)?,
            weights: d.upload(root_weights)?,
            log_height,
            delay,
            round_k: 0,
            claim: E::zero(),
            reuse_endpoints: Vec::new(),
            first_scale: E::one(),
            last_scale: E::one(),
            index_offset: E::zero(),
        }))
    }

    pub(crate) fn enqueue_round(
        &mut self,
        d: &Terminal<'_>,
        basis: &SourceBasis,
        eq_pyr: &EqPyramid,
        bit: usize,
        selector: E,
        collector: &mut RoundCollector,
    ) -> Result<GateRoundHandle, &'static str> {
        let spec = self.kernel.spec();
        let first = self.round_k == 0;
        let endpoints = std::mem::take(&mut self.reuse_endpoints);
        let initial_split = first && self.log_height >= 22 && self.delay && spec.first_split;
        // Only a complete tiled cubic basis can carry extra low pair bits.
        // Then each new endpoint is a previous bucket evaluated at the challenge.
        let deep_split = initial_split
            && spec.raw_tiles != 0
            && spec.r1_samples != 0
            && basis.active_rows() == 2usize << bit
            && self.kernel.uses_cubic_coefficient(2, bit - 2, 1usize << (bit - 2));
        let bucket_bits = if deep_split {
            // The shared kernel reduces entirely within each warp. The
            // non-shared cubic path has room for only two R2 buckets.
            if self.kernel.tiled_cubic() {
                4
            } else {
                3
            }
        } else if initial_split {
            1
        } else {
            endpoints.len().max(1).ilog2() as usize
        };
        let buckets = 1usize << bucket_bits;
        let mut weights = Vec::with_capacity(buckets);
        weights.push(E::one());
        for &r in eq_pyr.point()[bit - bucket_bits..bit].iter().rev() {
            let n = weights.len();
            for i in 0..n {
                let hi = weights[i] * r;
                weights[i] -= hi;
                weights.push(hi);
            }
        }
        let known = (!endpoints.is_empty()).then(|| {
            debug_assert_eq!(endpoints.len(), buckets);
            let mut sums = [E::zero(); 2];
            for (pair, &w) in endpoints.iter().zip(&weights) {
                for k in 0..2 {
                    sums[k] += pair[k] * w;
                }
            }
            sums
        });
        let start = if first || known.is_some() { 2 } else { 0 };
        let skip = if start == 2 { usize::MAX } else { usize::from(!selector.is_zero()) };
        let points = spec.degree.saturating_sub(1) + usize::from(start == 0);
        if points == 0 {
            return Ok(GateRoundHandle {
                offset: 0,
                points: 0,
                start,
                skip,
                first,
                degree: spec.degree,
                weights,
                endpoints,
                known,
                cubic_coefficient: false,
            });
        }
        let total_pairs = 1usize << bit;
        let is_replay = basis.replay.is_some();
        let (work_pairs, has_last_pair, has_pad, pad_eq_mass) = if spec.uses_varying_position {
            (total_pairs, false, false, E::zero())
        } else {
            let active_pairs = basis.active_rows().div_ceil(2);
            let work = active_pairs.max(usize::from(spec.uses_first)).min(total_pairs);
            let has_last = spec.uses_last && work < total_pairs;
            let pad_end = if has_last { total_pairs - 1 } else { total_pairs };
            let has_pad = pad_end > work;
            let mass = if has_pad { eq_pyr.range_mass(bit, work, pad_end) } else { E::zero() };
            (work, has_last, has_pad, mass)
        };

        let num_groups = self.kernel.num_groups();
        let cubic_coefficient = !first
            && !is_replay
            && self.kernel.uses_cubic_coefficient(self.round_k, bit, work_pairs);
        let subwarp =
            !first && !is_replay && spec.subwarp_points && bit <= 9 && (3..=4).contains(&points);
        let pairs_per_block = if subwarp { SUBWARP_PAIRS } else { BLOCK };
        let tiled_pair = spec.raw_tiles != 0 && (initial_split || (is_replay && start == 2));
        let blocks_x = if tiled_pair {
            work_pairs.div_ceil(BLOCK).clamp(1, 4096)
        } else if cubic_coefficient && self.kernel.tiled_cubic() {
            // All groups share a CTA. Supply enough independent tiles even
            // after the row count has halved several times.
            work_pairs.div_ceil(512)
        } else {
            match self.kernel.pairs_per_tile(self.round_k, bit, start, points) {
                Some(tile) => work_pairs.div_ceil(tile).max(1),
                None => work_pairs
                    .div_ceil(pairs_per_block)
                    .max(1)
                    .min((2048usize / num_groups.max(1)).max(16)),
            }
        };
        // Keep the same or a smaller partial arena as the one-bit split.
        let blocks_x = blocks_x.div_ceil(if first { (buckets / 2).max(1) } else { buckets });
        let replay_points = if is_replay { spec.degree + 1 } else { 1 };
        let paired_replay = is_replay && start == 2 && spec.r1_samples != 0;
        let samples = if paired_replay { spec.r1_samples } else { num_groups * replay_points };
        let workers = blocks_x * samples;
        let lanes = points * buckets;
        let (job, offset) = collector.partial(d, workers, lanes)?;

        if first || is_replay {
            let (mut main_raw, mut prep_raw, mut extra_raw) = basis.raw_views();
            let mut replay = GateReplayArgs { count: 0, lagrange: [[E::zero(); 5]; 5] };
            if let Some(past) = basis.replay {
                let nodes: Vec<F> = (0..=spec.degree).map(F::from_canonical_usize).collect();
                replay.count = nodes.len() as u32;
                for degree in 2..=spec.degree {
                    let support = &nodes[..=degree];
                    for (i, &x) in support.iter().enumerate() {
                        replay.lagrange[degree][i] = support
                            .iter()
                            .enumerate()
                            .filter(|&(j, _)| i != j)
                            .map(|(_, &y)| (past - E::from_base(y)) * (x - y).inverse())
                            .product();
                    }
                }
            }
            if is_replay && !paired_replay {
                let projected_points = spec.degree - 1;
                let bytes_per_pair = 2 * projected_points * basis.total_width() * size_of::<F>();
                let available =
                    d.pool.fast_available_bytes().map_err(|_| "CUDA gate replay capacity")?;
                let cache_budget = d.bytes.min(available) / 8;
                let cached_pairs = work_pairs
                    .min(basis.raw_active_rows.div_ceil(4))
                    .min(cache_budget / bytes_per_pair.max(1));
                for (view, source, width) in [
                    (
                        &mut main_raw,
                        basis.main_raw.as_ref().map(RawMain::matrix_read),
                        basis.main_width,
                    ),
                    (
                        &mut prep_raw,
                        basis.prep_raw.as_deref().map(DenseRawF::matrix_read),
                        basis.prep_width,
                    ),
                    (
                        &mut extra_raw,
                        basis.extra_raw.as_ref().map(DenseRawF::matrix_read),
                        basis.extra_vars.len(),
                    ),
                ] {
                    let Some(source) = source.filter(|_| cached_pairs != 0 && width != 0) else {
                        continue;
                    };
                    let projected = d.alloc::<F>(2 * projected_points * cached_pairs * width)?;
                    cuda_check(unsafe {
                        terminal_replay_project_cuda(
                            source,
                            projected.as_mut_ptr().cast(),
                            cached_pairs as u32,
                            width as u32,
                            projected_points as u32,
                            d.stream.as_raw(),
                        )
                    })
                    .map_err(|_| "CUDA gate replay input projection")?;
                    view.replay = projected.as_ptr();
                    view.replay_pairs = cached_pairs as u32;
                    view.replay_width = width as u32;
                    collector.replay_columns.push(projected);
                }
            }
            let full_buckets = deep_split || (is_replay && bucket_bits != 0);
            let (eq_bit, pad_eq_mass, split_pad_odd) = if full_buckets {
                debug_assert!(!has_pad && !has_last_pair && total_pairs == work_pairs);
                (bit - bucket_bits, E::zero(), first.then(E::zero))
            } else if initial_split {
                let pad_end = total_pairs - usize::from(has_last_pair);
                let even = if has_pad {
                    eq_pyr.range_mass(bit - 1, work_pairs.div_ceil(2), pad_end.div_ceil(2))
                } else {
                    E::zero()
                };
                let odd = if has_pad {
                    eq_pyr.range_mass(bit - 1, work_pairs / 2, pad_end / 2)
                } else {
                    E::zero()
                };
                (bit - 1, even, Some(odd))
            } else {
                (bit, pad_eq_mass, None)
            };
            let args = GateRawLaunchArgs {
                main_raw,
                prep_raw,
                extra_raw,
                const_base: self.const_base.as_ptr().cast(),
                const_ext: self.const_ext.as_ptr().cast(),
                weights: self.weights.as_ptr().cast(),
                eq: eq_pyr.layer_ptr(eq_bit),
                partial: ptr::null_mut(),
                total_pairs: total_pairs as u32,
                work_pairs: work_pairs as u32,
                has_pad: u32::from(has_pad),
                has_last_pair: u32::from(has_last_pair),
                pad_eq_mass,
                points: points as u32,
                point_start: start as u32,
                skip: if skip == usize::MAX { u32::MAX } else { skip as u32 },
                replay,
            };
            collector.gate(
                d,
                job,
                &self.kernel,
                blocks_x as u32,
                GateLaunch::Raw(
                    args,
                    split_pad_odd,
                    if deep_split || is_replay { bucket_bits as u32 } else { 0 },
                ),
            )?;
        } else {
            let args = GateExtLaunchArgs {
                orig: basis.folded_view(),
                const_base: self.const_base.as_ptr().cast(),
                const_ext: self.const_ext.as_ptr().cast(),
                weights: self.weights.as_ptr().cast(),
                eq: eq_pyr.layer_ptr(bit - bucket_bits),
                partial: ptr::null_mut(),
                pos: PositionalArgs {
                    total_pairs: total_pairs as u32,
                    round_k: self.round_k as u32,
                    first_scale: self.first_scale,
                    last_scale: self.last_scale,
                    index_offset: self.index_offset,
                },
                work_pairs: work_pairs as u32,
                has_pad: u32::from(has_pad),
                has_last_pair: u32::from(has_last_pair),
                cubic_coefficient: u32::from(cubic_coefficient),
                pad_eq_mass,
                points: points as u32,
                point_start: start as u32,
                skip: if skip == usize::MAX { u32::MAX } else { skip as u32 },
            };
            collector.gate(
                d,
                job,
                &self.kernel,
                blocks_x as u32,
                GateLaunch::Ext(args, bit <= 14 && points >= 3, subwarp, bucket_bits as u32),
            )?;
        }

        Ok(GateRoundHandle {
            offset,
            points,
            start,
            skip,
            first,
            degree: spec.degree,
            weights,
            endpoints,
            known,
            cubic_coefficient,
        })
    }

    pub(crate) fn decode_message(
        &self,
        handle: &GateRoundHandle,
        flat: &[E],
        selector: E,
    ) -> GateRoundSamples {
        let mut msg = vec![E::zero(); handle.degree + 1];
        if let Some(known) = handle.known {
            msg[..2].copy_from_slice(&known);
        }
        let samples = &flat[handle.offset..handle.offset + handle.points];
        let mut parts = Vec::new();
        if handle.weights.len() > 1 {
            debug_assert_eq!(handle.start, 2);
            for (j, &weight) in handle.weights.iter().enumerate() {
                let offset = handle.offset + j * handle.points;
                let mut part = vec![E::zero(); msg.len()];
                if !handle.first {
                    part[..2].copy_from_slice(&handle.endpoints[j]);
                }
                part[2..].copy_from_slice(&flat[offset..offset + handle.points]);
                for i in 2..msg.len() {
                    msg[i] += weight * part[i];
                }
                if handle.cubic_coefficient {
                    recover_cubic(&mut part);
                }
                parts.push(part);
            }
        } else {
            for (lane, &val) in samples.iter().enumerate() {
                let x = handle.start + lane;
                msg[x + usize::from(x >= handle.skip)] = val;
            }
        }
        if !handle.first && handle.known.is_none() {
            if selector.is_zero() {
                msg[0] = self.claim;
            } else {
                msg[1] = (self.claim - (E::one() - selector) * msg[0]) * selector.inverse();
            }
        }
        if handle.cubic_coefficient {
            recover_cubic(&mut msg);
        }
        GateRoundSamples { message: msg, parts }
    }

    pub(crate) fn mix_message(
        &self,
        handle: &GateRoundHandle,
        selector: E,
        scale: E,
        out: &mut [RoundValue],
    ) {
        let restore = !handle.first && handle.known.is_none();
        let missing = if restore && !selector.is_zero() { selector.inverse() } else { E::one() };
        for (x, value) in out.iter_mut().enumerate() {
            let weight = scale
                * (selector * F::from_canonical_usize(x)
                    + (E::one() - selector) * (F::one() - F::from_canonical_usize(x)));
            let coefficient = |i| {
                let weight = interpolation_weight(handle.degree + 1, x, i);
                if !handle.cubic_coefficient {
                    return weight;
                }
                let cubic = interpolation_weight(handle.degree + 1, x, 3);
                let three = F::from_canonical_u32(3);
                let factor = [F::one(), -three, three, F::from_canonical_u32(5)][i];
                weight + factor * cubic
            };
            let reconstruct =
                if restore { weight * coefficient(handle.skip) * missing } else { E::zero() };
            value.constant += reconstruct * self.claim;
            if let Some(known) = handle.known {
                value.constant += weight * (known[0] * coefficient(0) + known[1] * coefficient(1));
            }
            for lane in 0..handle.points {
                let i = handle.start + lane;
                let i = i + usize::from(i >= handle.skip);
                let mut coeff = weight * coefficient(i);
                if i == 0 && handle.skip == 1 {
                    coeff -= reconstruct * (E::one() - selector);
                }
                for (j, &w) in handle.weights.iter().enumerate() {
                    value.add(handle.offset + j * handle.points + lane, coeff * w);
                }
            }
        }
    }

    /// Only the per-gate samples needed to update the skipped-point claims
    /// accompany the complete round messages back to the transcript owner.
    pub(crate) fn keep_samples(handle: &mut GateRoundHandle, out: &mut Vec<RoundValue>) {
        let start = out.len();
        let lanes = handle.points * handle.weights.len();
        for lane in handle.offset..handle.offset + lanes {
            let mut value = RoundValue::new();
            value.add(lane, E::one());
            out.push(value);
        }
        handle.offset = start;
    }

    pub(crate) fn bind(&mut self, challenge: E, samples: &GateRoundSamples) {
        self.claim = evaluate(&samples.message, challenge);
        self.reuse_endpoints = samples
            .parts
            .chunks_exact(2)
            .map(|p| [evaluate(&p[0], challenge), evaluate(&p[1], challenge)])
            .collect();
        self.first_scale *= E::one() - challenge;
        self.last_scale *= challenge;
        self.index_offset += challenge * E::from_canonical_usize(1usize << self.round_k);

        self.round_k += 1;
    }
}

// --- Count and binding tracks over the original-column basis ---

pub(crate) struct FastTrack {
    forms: AffineBasis,
    term_stripes: [usize; 2],
    pub(crate) binding_col: Option<usize>,
    pub(crate) count_col: Option<usize>,
    pub(crate) binding_before: E,
    pub(crate) count_before: E,
}

impl FastTrack {
    fn new(
        d: &Terminal<'_>,
        basis: &SourceBasis,
        lookup: Option<&Affine<E>>,
        step_columns: Option<&[usize]>,
    ) -> Result<Self, &'static str> {
        let mut forms = Vec::new();
        let binding_col = lookup.map(|form| {
            forms.push(form.clone());
            0
        });
        let count_col = step_columns.map(|cols| {
            let col = forms.len();
            forms.push(Affine {
                constant: E::zero(),
                terms: cols.iter().map(|&c| (RowVar::Source(Source::Main(c)), E::one())).collect(),
            });
            col
        });
        let term_stripes = std::array::from_fn(|i| {
            forms
                .get(i)
                .map_or(1, |form| form.terms.len().div_ceil(8).clamp(1, 32).next_power_of_two())
        });
        Ok(Self {
            forms: AffineBasis::new(d, &forms, |v| basis.column(v))?,
            term_stripes,
            binding_col,
            count_col,
            binding_before: E::zero(),
            count_before: E::zero(),
        })
    }

    pub(crate) fn step_columns(p: &Program<E>) -> Option<&[usize]> {
        p.step_count.as_ref().map(|(_, c)| c.as_slice()).filter(|c| !c.is_empty())
    }

    pub(crate) fn enqueue(
        &self,
        d: &Terminal<'_>,
        basis: &SourceBasis,
        bit: usize,
        q: Option<&EqPyramid>,
        pairs: bool,
        collector: &mut RoundCollector,
    ) -> Result<(Option<usize>, Option<usize>), &'static str> {
        let total = 1usize << bit;
        let live = basis.active_rows().div_ceil(1 << usize::from(pairs)).min(total);
        let pad = total - live;
        let lanes = 1 + usize::from(pairs);
        let mut enqueue = |form: usize, eq: Option<&EqPyramid>| {
            let stripes = if collector.joint { self.term_stripes[form] } else { 1 };
            let blocks = live.div_ceil(BLOCK / stripes).clamp(1, 4096);
            let mass = eq.map_or(E::zero(), |q| q.range_mass(bit, live, total));
            let (job, offset) = collector.partial(d, blocks, lanes)?;
            collector.track_jobs.push(job);
            let first_block = collector.tracks.last().map_or(0, |track| track.end_block);
            collector.tracks.push(BasisTrack {
                input: self.forms.view(basis, 0),
                eq: eq.map_or(ptr::null(), |q| q.layer_ptr(bit)),
                out: ptr::null_mut(),
                pad_mass: mass,
                form: form as u32,
                live: live as u32,
                pad_repeat: pad as u32,
                pairs: u32::from(pairs),
                stripes: stripes as u32,
                first_block,
                end_block: first_block + blocks as u32,
            });
            Ok(offset)
        };
        let binding = self.binding_col.map(|col| enqueue(col, q)).transpose()?;
        let count = self.count_col.map(|col| enqueue(col, None)).transpose()?;
        Ok((binding, count))
    }

    pub(crate) fn bind_initial(
        &mut self,
        (binding, count): (Option<usize>, Option<usize>),
        flat: &[E],
    ) {
        if let Some(off) = binding {
            self.binding_before = flat[off];
        }
        if let Some(off) = count {
            self.count_before = flat[off];
        }
    }
}

pub(crate) struct ChipRows {
    pub(crate) gates: Option<JitGateRows>,
    pub(crate) track: Option<FastTrack>,
    pub(crate) basis: Option<SourceBasis>,
}

fn basis_extra_vars(
    spec: Option<&GateStaticSpec>,
    forms: impl IntoIterator<Item = RowVar>,
) -> Vec<RowVar> {
    let mut extra = spec.map_or_else(Vec::new, |spec| spec.extra_vars.clone());
    for var in forms {
        if !matches!(var, RowVar::Source(_)) && !extra.contains(&var) {
            extra.push(var);
        }
    }
    extra
}

fn fold_stride(stored: usize, height: usize, factor: usize) -> usize {
    let stored = stored.div_ceil(factor);
    stored + usize::from(stored < height / factor)
}

pub(super) fn compact_eq_layers(members: usize, height: usize, bit: usize) -> bool {
    members >= 4 && height >= 22 && bit + 2 == height
}

/// Peak of the shared CUDA row phase, beyond the already-resident Main owners.
pub(crate) fn native_group_row_bytes(
    gates: &GateModules,
    members: &[NativeGroupRows<'_, crate::device::CudaResident>],
    capacity: usize,
    tree_bytes: usize,
) -> Result<usize, &'static str> {
    struct RowsWork {
        height: usize,
        pyramids: usize,
        basis_width: usize,
        boolean_columns: usize,
        basis_rows: usize,
        auxiliary_rows: usize,
        projection_width: usize,
        inverse_width: usize,
        delayed_degree: Option<usize>,
        caches_replay: bool,
        basis: usize,
        projection: usize,
        inverse: usize,
    }

    // P authentication and bounded round-reduction / writer scratch.
    let mut stable = tree_bytes + (256 << 20);
    let mut work = Vec::with_capacity(members.len());
    for member in members {
        let main = member.main.rows();
        let height = main.height();
        let rows = RowSources::with_main(main, None);
        let kernel = gates.get(member.program, false)?;
        let spec = kernel.as_ref().map(CompiledGateKernel::spec);
        let forms = member.auxiliary.into_iter().flat_map(|source| &source.forms);
        let extra = basis_extra_vars(
            spec,
            forms.clone().flat_map(|form| form.terms.iter().map(|&(var, _)| var)),
        );
        let positional_width =
            extra.iter().filter(|var| !matches!(var, RowVar::IndexLimb { .. })).count();
        let basis_rows = if positional_width != 0 || main.extent().start != 0 {
            height
        } else {
            main.extent().end
        };
        let auxiliary_rows = forms
            .flat_map(|form| &form.terms)
            .map(|&(var, _)| rows.extent(var).end)
            .max()
            .unwrap_or(0);
        let inverse_width = member.auxiliary.map_or(0, |source| source.layout.width());
        let projection_width = member
            .auxiliary
            .filter(|source| retain_native_projection(source))
            .map_or(0, |source| {
                NativeProjectionSplit::new(source)
                    .map_or(source.forms.len(), |split| split.retained_width())
            });
        let delayed_degree = spec
            .filter(|spec| JitGateRows::delays_first_fold(spec, height.ilog2() as usize))
            .map(|spec| spec.degree);
        let boolean_columns = if cuda_kernels::jit::uses_paired_basis(member.program)
            && height >= 1 << 18
            && delayed_degree.is_some()
        {
            match member.main {
                BackendTrace::Packed(m) => m.widths.iter().filter(|&&w| w == 0).count(),
                BackendTrace::Resident(m) => m.widths.iter().filter(|&&w| w == 0).count(),
                BackendTrace::Compressed(_) => 0,
            }
        } else {
            0
        };
        let auxiliary_stride = fold_stride(auxiliary_rows, height, 1);
        stable += match member.main {
            BackendTrace::Resident(_) => 0,
            BackendTrace::Packed(packed) => packed.bytes.len(),
            BackendTrace::Compressed(_) => {
                2 * fold_stride(basis_rows, height, 1) * member.program.main_width * size_of::<F>()
            }
        };
        stable += height * positional_width * size_of::<F>();
        stable += (height - 1) * (1 + member.linear_points) * size_of::<E>();
        // The original inverse columns remain owned by P until opening.
        stable += auxiliary_stride * inverse_width * size_of::<E>();
        work.push(RowsWork {
            height,
            pyramids: 1 + member.linear_points,
            basis_width: member.program.main_width + positional_width,
            boolean_columns,
            basis_rows,
            auxiliary_rows,
            projection_width,
            inverse_width,
            delayed_degree,
            basis: 0,
            caches_replay: !spec.is_some_and(|s| s.r1_samples != 0 && height.ilog2() >= 22),
            projection: auxiliary_stride * projection_width * size_of::<E>(),
            inverse: 0,
        });
    }

    let mut live = stable + work.iter().map(|rows| rows.projection).sum::<usize>();
    let mut peak = live;
    let mut largest_fold = 0usize;
    let max_height = work.iter().map(|rows| rows.height).max().unwrap();
    for bit in (0..max_height.ilog2()).rev() {
        let current_height = 1usize << (bit + 1);
        // Round evaluation retains every active replay cache until reduction.
        let replay: usize = work
            .iter()
            .filter(|rows| rows.caches_replay && rows.height / 2 == current_height)
            .filter_map(|rows| {
                rows.delayed_degree.map(|degree| {
                    let full = rows.basis_rows.div_ceil(4)
                        * 2
                        * (degree - 1)
                        * rows.basis_width
                        * size_of::<F>();
                    full.min(capacity / 8)
                })
            })
            .sum();
        peak = peak.max(live + replay);

        // Reduction is complete. Retiring the split upper layers does not
        // need a second copy of the lower layers.
        for rows in &work {
            if compact_eq_layers(members.len(), rows.height.ilog2() as usize, bit as usize) {
                let retained = 1usize << bit;
                live -= (rows.height - retained) * rows.pyramids * size_of::<E>();
            }
        }

        // Each member folds in order, keeping its old allocation through the
        // launch and every other member's current allocation throughout.
        for rows in work.iter_mut().filter(|rows| rows.height >= current_height) {
            let factor = 2 * rows.height / current_height;
            let mut replace = |old: &mut usize, next: usize| {
                largest_fold = largest_fold.max(next);
                peak = peak.max(live + next);
                live = live + next - *old;
                *old = next;
            };
            if factor != 2 || rows.delayed_degree.is_none() {
                let stride = fold_stride(rows.basis_rows, rows.height, factor);
                let dense = if matches!(factor, 4 | 8) {
                    rows.basis_width - rows.boolean_columns
                } else {
                    rows.basis_width
                };
                replace(&mut rows.basis, stride * dense * size_of::<E>());
            }
            let stride = fold_stride(rows.auxiliary_rows, rows.height, factor);
            if bit != 0 {
                replace(&mut rows.projection, stride * rows.projection_width * size_of::<E>());
            }
            replace(&mut rows.inverse, stride * rows.inverse_width * size_of::<E>());
        }
    }
    // Recycled pages can be split among allocations retired on different
    // streams. Allow the largest new fold to be backed as one allocation.
    Ok(peak + largest_fold)
}

impl ChipRows {
    pub(crate) fn new(
        d: &Terminal<'_>,
        program: &Program<E>,
        rows: RowSources<'_, F, crate::device::CudaResident>,
        placed: bool,
        weights: &[E],
        beta: E,
        public: &[F],
        binding: Option<&Affine<E>>,
        auxiliary: &[Affine<E>],
        linear: bool,
    ) -> Result<Self, &'static str> {
        let gates = JitGateRows::new(d, program, weights, beta, public, rows, placed)?;
        let step_columns = FastTrack::step_columns(program);
        let needs_track = step_columns.is_some() || binding.is_some();
        let basis = if gates.is_some() || needs_track || !auxiliary.is_empty() || linear {
            let spec = gates.as_ref().map(|gates| gates.kernel.spec());
            let extra = basis_extra_vars(
                spec,
                auxiliary
                    .iter()
                    .chain(binding)
                    .flat_map(|form| form.terms.iter().map(|&(var, _)| var)),
            );
            Some(SourceBasis::new(
                d,
                rows,
                program.main_width,
                program.prep_width,
                &extra,
                cuda_kernels::jit::uses_paired_basis(program),
            )?)
        } else {
            None
        };
        let track = needs_track
            .then(|| FastTrack::new(d, basis.as_ref().unwrap(), binding, step_columns))
            .transpose()?;
        Ok(Self { gates, track, basis })
    }

    pub(crate) fn queue_joint_fold<'a>(
        &'a mut self,
        d: &Terminal<'_>,
        r: E,
        gate: Option<&GateRoundSamples>,
        first: bool,
        queue: &mut Vec<&'a mut SourceBasis>,
    ) -> Result<(), &'static str> {
        if self
            .basis
            .as_ref()
            .is_some_and(|basis| basis.folded.is_some() && basis.boolean.is_none())
        {
            if let Some(gates) = &mut self.gates {
                gates.bind(r, gate.expect("CUDA gate samples"));
            }
            let basis = self.basis.as_mut().unwrap();
            basis.bind_clock(r);
            queue.push(basis);
            Ok(())
        } else {
            self.fold(d, r, gate, first, false)
        }
    }

    pub(crate) fn fold(
        &mut self,
        d: &Terminal<'_>,
        r: E,
        gate: Option<&GateRoundSamples>,
        first: bool,
        single_source: bool,
    ) -> Result<(), &'static str> {
        if let Some(gates) = &mut self.gates {
            gates.bind(r, gate.expect("CUDA gate samples"));
        }
        if let Some(basis) = &mut self.basis {
            let mut delay = first && self.gates.as_ref().is_some_and(|g| g.delay);
            if delay && single_source {
                let available = d
                    .pool
                    .fast_available_bytes()
                    .map_err(|_| "CUDA source lift capacity")?
                    .min(d.bytes);
                // Preserve room for inverse columns and round reductions.
                delay = basis.height >= (1 << 22) || basis.eager_lift_bytes() > available / 2;
            }
            basis.fold(d, r, delay)?;
        }
        Ok(())
    }
}

// --- Auxiliary row rounds over folded originals ---

struct AffineBasis {
    terms: DeviceAllocation<Term>,
    offsets: DeviceAllocation<u32>,
    constants: DeviceAllocation<E>,
}

impl AffineBasis {
    fn new(
        d: &Terminal<'_>,
        forms: &[Affine<E>],
        column: impl Fn(RowVar) -> usize,
    ) -> Result<Self, &'static str> {
        let mut terms = Vec::new();
        let mut offsets = vec![0];
        for form in forms {
            terms.extend(
                form.terms.iter().map(|&(var, weight)| Term { column: column(var) as u32, weight }),
            );
            offsets
                .push(u32::try_from(terms.len()).map_err(|_| "CUDA affine term offset overflow")?);
        }
        Ok(Self {
            terms: d.upload(terms)?,
            offsets: d.upload(offsets)?,
            constants: d.upload(forms.iter().map(|form| form.constant).collect::<Vec<_>>())?,
        })
    }

    fn single(&self, basis: &SourceBasis, form: usize) -> BasisAffine<E> {
        // pair(0, ...) indexes the chosen form. Term offsets remain absolute.
        let mut view = self.view(basis, 0);
        view.offsets = self.offsets.as_ptr().wrapping_add(form);
        view.constants = self.constants.as_ptr().wrapping_add(form).cast();
        view
    }

    fn view(&self, basis: &SourceBasis, start: usize) -> BasisAffine<E> {
        BasisAffine {
            basis: basis.read_view(),
            terms: self.terms.as_ptr().cast(),
            offsets: self.offsets.as_ptr(),
            constants: self.constants.as_ptr().cast(),
            start: start as u32,
            projected: ptr::null(),
            projected_columns: ptr::null(),
            projected_stride: 0,
            projected_active: 0,
        }
    }
}

pub(crate) struct FastAuxiliaryRows<'a> {
    columns: &'a AuxiliaryColumns,
    factors: AuxiliaryFactors,
    inverses: Option<FoldedRows<DeviceAllocation<E>>>,
    inverse_weights: DeviceAllocation<E>,
    sum_weights: DeviceAllocation<E>,
    count_weights: Option<DeviceAllocation<E>>,
    residual_claim: E,
    total_claim: E,
}

enum AuxiliaryFactors {
    Basis(AffineBasis),
    Projected(ProjectedAuxiliary, Option<AffineBasis>),
}

impl ProjectedAuxiliary {
    fn matrix(&self) -> MatrixRead {
        let mut view = dense_auxiliary_view(self.data.as_ptr(), self.stride);
        view.active_rows = self.stored as u32;
        view
    }

    fn fold(&mut self, d: &Terminal<'_>, height: usize, challenge: E) -> Result<(), &'static str> {
        let stored = self.stored.div_ceil(2);
        let stride = stored + usize::from(stored < height);
        let data = d.alloc::<E>(stride * self.width)?;
        cuda_check(unsafe {
            terminal_auxiliary_fold_window_cuda(
                self.matrix(),
                data.as_mut_ptr().cast(),
                stride as u32,
                stride as u32,
                self.width as u32,
                0,
                (&challenge as *const E).cast(),
                d.stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA projected auxiliary fold")?;
        self.data = data;
        self.stored = stored;
        self.stride = stride;
        Ok(())
    }
}

impl AuxiliaryFactors {
    fn view(&self, basis: &SourceBasis, start: usize) -> BasisAffine<E> {
        match self {
            Self::Basis(forms) => forms.view(basis, start),
            Self::Projected(rows, Some(forms)) => {
                let mut view = forms.view(basis, start);
                view.projected = rows.data.as_ptr();
                view.projected_columns = rows.columns.as_ref().unwrap().as_ptr();
                view.projected_stride = rows.stride as u32;
                view.projected_active = rows.stored as u32;
                view
            }
            Self::Projected(rows, None) => {
                let empty = dense_auxiliary_view(ptr::null(), 0);
                BasisAffine {
                    basis: BasisRead {
                        main: rows.matrix(),
                        prep: empty,
                        extra: empty,
                        main_width: rows.width as u32,
                        prep_width: 0,
                        mode: 3,
                        replay: E::zero(),
                        clock: basis_clock(0),
                        boolean: Default::default(),
                    },
                    terms: ptr::null(),
                    offsets: ptr::null(),
                    constants: ptr::null(),
                    start: start as u32,
                    projected: ptr::null(),
                    projected_columns: ptr::null(),
                    projected_stride: 0,
                    projected_active: 0,
                }
            }
        }
    }
}

pub(crate) struct AuxRoundHandle {
    slots: Vec<usize>,
    points: usize,
    skip: usize,
    samples: usize,
}

impl<'a> FastAuxiliaryRows<'a> {
    pub(crate) fn new_local(
        d: &Terminal<'_>,
        columns: &'a AuxiliaryColumns,
        forms: &[Affine<E>],
        basis: &SourceBasis,
        inverse_weights: &[E],
        sum_weights: &[E],
        count_weights: Option<&[E]>,
        total_claim: E,
    ) -> Result<Self, &'static str> {
        let projected =
            columns.projected.lock().map_err(|_| "CUDA auxiliary projection owner")?.take();
        let factors = match projected {
            Some(rows) => {
                let forms = rows
                    .columns
                    .as_ref()
                    .map(|_| AffineBasis::new(d, forms, |var| basis.column(var)))
                    .transpose()?;
                AuxiliaryFactors::Projected(rows, forms)
            }
            None => AuxiliaryFactors::Basis(AffineBasis::new(d, forms, |var| basis.column(var))?),
        };
        Ok(Self {
            columns,
            factors,
            inverses: None,
            inverse_weights: d.upload(inverse_weights)?,
            sum_weights: d.upload(sum_weights)?,
            count_weights: count_weights.map(|w| d.upload(w)).transpose()?,
            residual_claim: E::zero(),
            total_claim,
        })
    }

    fn inverse_active(&self) -> usize {
        self.inverses.as_ref().map_or_else(|| self.columns.matrix.true_height(), |f| f.active_rows)
    }

    fn tile(&self, d: &Terminal<'_>, height: usize) -> Result<usize, &'static str> {
        if self.inverses.is_some()
            || MatrixSource::from(&*self.columns.matrix).device_view().is_some()
        {
            return Ok(height);
        }
        d.tile(height, self.columns.matrix.width() * size_of::<E>(), 2)
    }

    fn inverse_window(
        &self,
        d: &Terminal<'_>,
        start: usize,
        end: usize,
        staging: &mut Option<DeviceCompressedMatrixConcrete<E>>,
    ) -> MatrixRead {
        if let Some(f) = &self.inverses {
            let mut view = dense_auxiliary_view(f.data.as_ptr(), f.stride);
            view.row_origin = start as u32;
            view.active_rows = f.active_rows as u32;
            return view;
        }
        let source = MatrixSource::from(&*self.columns.matrix);
        let stored = source.true_height();
        let rows = end.min(stored).saturating_sub(start);
        source
            .read_production_window(
                start,
                rows,
                usize::from(end > stored),
                staging,
                d.stream.clone(),
                d.pool,
            )
            .raw
    }

    pub(crate) fn enqueue_round(
        &self,
        d: &Terminal<'_>,
        basis: &SourceBasis,
        eq_pyr: &EqPyramid,
        bit: usize,
        degree: usize,
        target: E,
        collector: &mut RoundCollector,
    ) -> Result<AuxRoundHandle, &'static str> {
        let width = self.columns.matrix.width();
        let points = degree;
        // Skip an endpoint whose equality weight can recover it from the claim.
        let skip = usize::from(!target.is_zero());
        let total_pairs = 1usize << bit;
        let work = basis.active_rows().max(self.inverse_active()).div_ceil(2).min(total_pairs);
        let (sites, batches) = self.columns.descriptors();
        let tile_pairs = self.tile(d, 2 * total_pairs)? / 2;
        let mut slots = Vec::new();
        let mut start = 0;
        loop {
            let end = (start + tile_pairs).min(work);
            let pairs = end - start;
            let pad = if end == work { total_pairs - work } else { 0 };
            let mass = if pad == 0 { E::zero() } else { eq_pyr.range_mass(bit, work, total_pairs) };
            let mut staging = None;
            let inverses =
                self.inverse_window(d, 2 * start, 2 * end + usize::from(pad != 0), &mut staging);
            // Bands launch separately. Size the common reduction stride for
            // the widest actual launch, bounding the combined partial buffer.
            let launch_width = if points == 5 && self.columns.round_bands.len() > 1 {
                self.columns.round_bands.iter().map(|(band, _)| band.len()).max().unwrap_or(width)
            } else {
                width
            };
            let limit = if launch_width == 1 {
                (8192 / width).clamp(16, 4096)
            } else {
                (1024 / launch_width).min(8192 / width).max(16)
            };
            let blocks = pairs.div_ceil(BLOCK).clamp(1, limit);
            let workers = width * blocks;
            let partial = d.alloc::<E>(2 * points * workers)?;
            let eq = unsafe { eq_pyr.layer_ptr(bit).cast::<E>().add(start).cast() };
            let whole = [(0..width as u32, 0u8)];
            let bands = if points == 5 { &self.columns.round_bands[..] } else { &whole };
            let factors = self.factors.view(basis, 2 * start);
            for (band, affine_count) in bands {
                cuda_check(unsafe {
                    terminal_auxiliary_round_fused_cuda(
                        &factors,
                        inverses,
                        sites,
                        batches,
                        self.inverse_weights.as_ptr().cast(),
                        self.sum_weights.as_ptr().cast(),
                        self.count_weights.as_ref().map_or(ptr::null(), |w| w.as_ptr().cast()),
                        eq,
                        pairs as u32,
                        points as u32,
                        skip as u32,
                        width as u32,
                        band.start,
                        band.end - band.start,
                        *affine_count,
                        blocks as u32,
                        (&mass as *const E).cast(),
                        pad as u32,
                        partial.as_mut_ptr().cast(),
                        d.stream.as_raw(),
                    )
                })
                .map_err(|_| "CUDA auxiliary round over original basis")?;
            }
            slots.push(collector.push(partial, workers, 2 * points));
            if end == work {
                break;
            }
            start = end;
        }
        Ok(AuxRoundHandle { slots, points, skip, samples: 0 })
    }

    pub(crate) fn mix_message(
        &self,
        handle: &AuxRoundHandle,
        target: E,
        suffix: E,
        normalization: E,
        out: &mut [RoundValue],
    ) {
        let weights = [E::one() - target, target];
        let kept = 1 - handle.skip;
        let inv = weights[handle.skip].inverse();
        for (x, value) in out.iter_mut().enumerate() {
            let node = F::from_canonical_usize(x);
            let eq = target * node + weights[0] * (F::one() - node);
            let coefficient = |i| interpolation_weight(handle.points + 1, x, i);
            let omitted = coefficient(handle.skip);
            let restore_residual = suffix * eq * omitted * inv;
            let restore_total = normalization * omitted;
            value.constant +=
                restore_residual * self.residual_claim + restore_total * self.total_claim;
            for lane in 0..handle.points {
                let i = lane + usize::from(lane >= handle.skip);
                let mut residual_weight = suffix * eq * coefficient(i);
                let mut total_weight = normalization * coefficient(i);
                if i == kept {
                    residual_weight -= restore_residual * weights[kept];
                    total_weight -= restore_total;
                }
                for &off in &handle.slots {
                    value.add(off + lane, residual_weight);
                    value.add(off + handle.points + lane, total_weight);
                }
            }
        }
    }

    pub(crate) fn keep_samples(handle: &mut AuxRoundHandle, out: &mut Vec<RoundValue>) {
        handle.samples = out.len();
        for lane in 0..2 * handle.points {
            let mut value = RoundValue::new();
            for &offset in &handle.slots {
                value.add(offset + lane, E::one());
            }
            out.push(value);
        }
    }

    pub(crate) fn bind(&mut self, handle: &AuxRoundHandle, flat: &[E], target: E, challenge: E) {
        let mut residual = [E::zero(); prover_core::engine::auxiliary::ROUND_VALUES];
        let mut total = residual;
        for lane in 0..handle.points {
            let i = lane + usize::from(lane >= handle.skip);
            residual[i] = flat[handle.samples + lane];
            total[i] = flat[handle.samples + handle.points + lane];
        }
        let weights = [E::one() - target, target];
        let kept = 1 - handle.skip;
        residual[handle.skip] =
            (self.residual_claim - weights[kept] * residual[kept]) * weights[handle.skip].inverse();
        total[handle.skip] = self.total_claim - total[kept];
        self.residual_claim = evaluate(&residual[..=handle.points], challenge);
        self.total_claim = evaluate(&total[..=handle.points], challenge);
    }

    pub(crate) fn fold(
        &mut self,
        d: &Terminal<'_>,
        bit: usize,
        challenge: E,
    ) -> Result<(), &'static str> {
        let height = 1usize << bit;
        if bit != 0 {
            if let AuxiliaryFactors::Projected(rows, _) = &mut self.factors {
                rows.fold(d, height, challenge)?;
            }
        }
        let width = self.columns.matrix.width();
        let active_rows = if height == 1 { 1 } else { self.inverse_active().div_ceil(2) };
        let padded = active_rows < height;
        let stride = active_rows + usize::from(padded);
        let data = d.alloc::<E>(stride * width)?;
        let tile = self.tile(d, 2 * height)? / 2;
        for start in (0..stride).step_by(tile) {
            let end = (start + tile).min(stride);
            let mut staging = None;
            let input = self.inverse_window(d, 2 * start, 2 * end, &mut staging);
            cuda_check(unsafe {
                terminal_auxiliary_fold_window_cuda(
                    input,
                    data.as_mut_ptr().cast(),
                    (end - start) as u32,
                    stride as u32,
                    width as u32,
                    start as u32,
                    (&challenge as *const E).cast(),
                    d.stream.as_raw(),
                )
            })
            .map_err(|_| "CUDA inverse column fold")?;
        }
        self.inverses = Some(FoldedRows { data, active_rows, stride, padded, height });
        Ok(())
    }

    pub(crate) fn opened_values(&self, d: &Terminal<'_>) -> Result<Vec<E>, &'static str> {
        let inverses = self.inverses.as_ref().ok_or("CUDA auxiliary point not bound")?;
        if inverses.height != 1 || inverses.stride != 1 {
            return Err("CUDA auxiliary point not fully bound");
        }
        d.read(&inverses.data)
    }

    pub(crate) fn open_singleton(
        d: &Terminal<'_>,
        columns: &AuxiliaryColumns,
    ) -> Result<Vec<E>, &'static str> {
        let width = columns.matrix.width();
        let mut staging = None;
        let view = MatrixSource::from(&*columns.matrix).read_window(
            0,
            1,
            &mut staging,
            d.stream.clone(),
            d.pool,
        );
        let values = d.alloc::<E>(width)?;
        cuda_check(unsafe {
            cuda_kernels::ops::terminal::terminal_auxiliary_copy_cuda(
                view.raw,
                values.as_mut_ptr().cast(),
                1,
                width as u32,
                d.stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA height-1 auxiliary open")?;
        d.read(&values)
    }
}

// --- GPU LinearRows (`LinearClaim` + shifted-EQ `Adjacency`) ---

struct GpuLinearTrack {
    source: usize,
    weight: usize,
    kind: LinearWeightKind,
    form: usize,
}

#[derive(Clone, Copy)]
enum LinearWeightKind {
    Full,
    MaskLast,
    Shifted,
}

struct LinearEq {
    prefix: EqPyramid,
    stride_log: usize,
    total: E,
    independent: bool,
    same: E,
    last: E,
    shifted: E,
    borrow: E,
}

impl LinearEq {
    fn new(
        d: &Terminal<'_>,
        target: &[E],
        stride_log: usize,
        total: E,
        independent: bool,
        split: Option<usize>,
    ) -> Result<Self, &'static str> {
        Ok(Self {
            prefix: EqPyramid::for_rows(d, target, split)?,
            stride_log,
            total,
            independent,
            same: E::one(),
            last: E::one(),
            shifted: E::zero(),
            borrow: E::one(),
        })
    }

    fn view(&self, kind: LinearWeightKind, bit: usize) -> LinearWeight<E> {
        let height = self.prefix.point().len();
        let bound = height - 1 - bit;
        let (mode, offset, same, edge) = match kind {
            LinearWeightKind::Full => (0, 0, self.same, E::zero()),
            LinearWeightKind::MaskLast => {
                (1, ((1 << height) - (1 << self.stride_log)) >> bound, self.same, self.last)
            }
            LinearWeightKind::Shifted if bound <= self.stride_log => {
                (2, 1 << (self.stride_log - bound), self.same, E::zero())
            }
            LinearWeightKind::Shifted => (3, 0, self.shifted, self.borrow),
        };
        LinearWeight {
            prefix: self.prefix.layer_ptr(bit),
            selector: self.prefix.point()[bit],
            same,
            edge,
            mode,
            offset: offset as u32,
        }
    }

    fn bind(&mut self, bit: usize, r: E) {
        let height = self.prefix.point().len();
        if bit >= height {
            return;
        }
        let t = self.prefix.point()[bit];
        let equal = t * r + (E::one() - t) * (E::one() - r);
        self.same *= equal;
        // Lower bits than the stride do not participate in the subtraction.
        if height - 1 - bit < self.stride_log {
            self.borrow *= equal;
            self.last *= equal;
        } else {
            self.shifted = self.shifted * equal + self.borrow * (E::one() - t) * r;
            self.borrow *= t * (E::one() - r);
            self.last *= t * r;
        }
    }

    fn coefficients(&self, bit: usize, x: E) -> [E; 3] {
        if self.independent {
            // For eq(x) * (a + x*d), the sum of the endpoints is a + target*d.
            let target = self.prefix.point()[bit];
            let eq = x * target + (E::one() - x) * (E::one() - target);
            [eq, eq * (x - target), E::zero()]
        } else {
            // Take A and C over the whole adjacency group. Its endpoint sum
            // determines the missing coefficient B = total - 2*A - C.
            [x, E::one() - x.double(), x * (x - E::one())]
        }
    }
}

pub(crate) struct GpuLinearRows {
    tracks: Vec<GpuLinearTrack>,
    forms: Option<AffineBasis>,
    weights: Vec<LinearEq>,
    scope_height: usize,
}

impl GpuLinearRows {
    pub(super) fn retain_lower_layers(&mut self, bit: usize) {
        for weight in &mut self.weights {
            weight.prefix.retain_lower_layers(bit);
        }
    }

    pub(crate) fn new(
        d: &Terminal<'_>,
        scope_height: usize,
        spec: &LinearSpec<'_, E>,
        split: Option<usize>,
    ) -> Result<Self, &'static str> {
        let mut tracks = Vec::new();
        let mut weights = Vec::new();
        let mut forms = Vec::new();
        let mut push_track = |source, weight, kind, form| {
            tracks.push(GpuLinearTrack { source, weight, kind, form: forms.len() });
            forms.push(form);
        };

        for (claim, coefficients) in spec.claims.iter().zip(spec.weights) {
            let height = claim.point.len();
            let weight = weights.len();
            // The first active round binds the declared sum to the originals.
            weights.push(LinearEq::new(
                d,
                &claim.point,
                height,
                claim.homogeneous_claim(coefficients),
                true,
                split,
            )?);
            let form = Affine {
                constant: E::zero(),
                terms: claim
                    .weighted_columns(coefficients)
                    .into_iter()
                    .map(|(c, w)| (RowVar::Source(Source::Main(c)), w))
                    .collect(),
            };
            push_track(claim.source, weight, LinearWeightKind::Full, form);
        }

        for &(adjacent, coefficients, target) in &spec.adjacency {
            let height = target.len();
            if height == adjacent.stride_log && adjacent.relations.iter().all(|r| !r.terminal_zero)
            {
                continue;
            }
            let weight = weights.len();
            weights.push(LinearEq::new(d, target, adjacent.stride_log, E::zero(), false, split)?);
            let scale_i32 = |value: i32| {
                let mag = F::from_canonical_u32(value.unsigned_abs());
                if value < 0 {
                    -mag
                } else {
                    mag
                }
            };
            let project_forms = |forms: Vec<(&[(usize, i32)], i32, E)>| -> Affine<E> {
                let mut terms = BTreeMap::<usize, E>::new();
                let mut constant = E::zero();
                for (columns, c_val, weight) in forms {
                    constant += weight * scale_i32(c_val);
                    for &(column, coeff) in columns {
                        *terms.entry(column).or_insert(E::zero()) += weight * scale_i32(coeff);
                    }
                }
                Affine {
                    constant,
                    terms: terms
                        .into_iter()
                        .map(|(c, w)| (RowVar::Source(Source::Main(c)), w))
                        .collect(),
                }
            };

            for terminal_zero in [false, true] {
                let terms: Vec<_> = adjacent
                    .relations
                    .iter()
                    .zip(coefficients)
                    .filter(|(rel, _)| rel.terminal_zero == terminal_zero)
                    .map(|(rel, &w)| (rel.outgoing, 0, w))
                    .collect();
                if terms.is_empty() {
                    continue;
                }
                let kind =
                    if terminal_zero { LinearWeightKind::Full } else { LinearWeightKind::MaskLast };
                // Terms of one adjacency relation enter the scope together.
                push_track(adjacent.rank, weight, kind, project_forms(terms));
            }

            let incoming: Vec<_> = adjacent
                .relations
                .iter()
                .zip(coefficients)
                .map(|(rel, &w)| (rel.incoming, rel.incoming_constant, -w))
                .collect();
            push_track(adjacent.rank, weight, LinearWeightKind::Shifted, project_forms(incoming));
        }

        let forms = (!forms.is_empty())
            .then(|| {
                AffineBasis::new(d, &forms, |var| {
                    let RowVar::Source(Source::Main(c)) = var else { unreachable!() };
                    c
                })
            })
            .transpose()?;
        Ok(Self { tracks, forms, weights, scope_height })
    }

    pub(crate) fn uses(&self, rank: usize) -> bool {
        self.tracks.iter().any(|track| track.source == rank)
    }

    pub(crate) fn enqueue_round<'a>(
        &self,
        d: &Terminal<'_>,
        basis: impl Fn(usize) -> &'a SourceBasis,
        bit: usize,
        collector: &mut RoundCollector,
    ) -> Result<Vec<Option<usize>>, &'static str> {
        let Some(forms) = &self.forms else { return Ok(Vec::new()) };
        let mut handles = Vec::with_capacity(self.tracks.len());
        for track in &self.tracks {
            let weight = &self.weights[track.weight];
            if bit >= weight.prefix.point().len() {
                handles.push(None);
                continue;
            }
            let pairs = 1usize << bit;
            let blocks_x = pairs.div_ceil(BLOCK).clamp(1, 4096);
            let width = if weight.independent { 1 } else { 2 };
            let partial = d.alloc::<E>(width * blocks_x)?;
            cuda_check(unsafe {
                terminal_linear_round_cuda(
                    &weight.view(track.kind, bit),
                    &forms.single(basis(track.source), track.form),
                    pairs as u32,
                    blocks_x as u32,
                    weight.independent,
                    partial.as_mut_ptr().cast(),
                    d.stream.as_raw(),
                )
            })
            .map_err(|_| "CUDA linear round")?;
            handles.push(Some(collector.push(partial, blocks_x, width)));
        }
        Ok(handles)
    }

    pub(crate) fn mix_message(
        &self,
        bit: usize,
        handles: &[Option<usize>],
        values: &mut [RoundValue],
    ) -> Vec<[RoundValue; 2]> {
        let mut moments = (0..self.weights.len())
            .map(|_| [RoundValue::new(), RoundValue::new()])
            .collect::<Vec<_>>();
        for (track, handle) in self.tracks.iter().zip(handles) {
            let Some(off) = *handle else {
                continue;
            };
            let weight = &self.weights[track.weight];
            let entry = &mut moments[track.weight];
            if weight.independent {
                entry[0].add(off, weight.same);
            } else {
                entry[0].add(off, E::one());
                entry[1].add(off + 1, E::one());
            }
        }
        for (weight, terms) in self.weights.iter().zip(&moments) {
            let height = weight.prefix.point().len();
            if bit >= height {
                let v = auxiliary::row_normalization::<E>(self.scope_height, bit) * weight.total;
                values.iter_mut().for_each(|x| x.constant += v);
                continue;
            }
            let scale = auxiliary::row_normalization::<E>(self.scope_height, height);
            for (i, value) in values.iter_mut().enumerate() {
                let [total, a, c] = weight.coefficients(bit, E::from_canonical_usize(i));
                value.constant += scale * total * weight.total;
                for (moment, coefficient) in terms.iter().zip([a, c]) {
                    let factor = scale * coefficient;
                    for term in &moment.terms {
                        value.add(term.column as usize, factor * term.weight);
                    }
                }
            }
        }
        moments
    }

    pub(crate) fn bind(&mut self, bit: usize, challenge: E, moments: &[E]) {
        for (eq, values) in self.weights.iter_mut().zip(moments.chunks_exact(2)) {
            if bit < eq.prefix.point().len() {
                let [total, a, c] = eq.coefficients(bit, challenge);
                eq.total = total * eq.total + a * values[0] + c * values[1];
            }
            eq.bind(bit, challenge);
        }
    }
}

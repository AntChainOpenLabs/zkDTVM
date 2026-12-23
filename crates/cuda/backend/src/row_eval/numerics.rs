//! Numerical execution of the native terminal plans. Protocol challenges,
//! chip placement, sumcheck framing and original source order are shared.
use crate::{
    eq_basis::{tile_eq, EqPyramid},
    gkr::{
        self, DeviceDictionary, DeviceLeaves, DeviceMultiplicity, LeafBatch, LeafPlane, LeafWindows,
    },
    pcs_config::{BackendChallenge as E, BackendVal as F},
    row_eval::basis::{DenseRawF, RoundValue},
};
use cuda_kernels::{
    cuda_sum::reduce_uniform_lanes,
    cudart::{
        allocation::{DeviceAllocation, HostUpload, PinnedSlabPool, STAGING_TILE_BYTES},
        binding::{cudaMemcpy2DAsync, cudaMemcpyKind_cudaMemcpyDeviceToDevice, cudaMemsetAsync},
        error::cuda_check,
        memory_pool::CudaMemPool,
        stream::CudaStream,
    },
    matrix::{
        DeviceCompressedMatrixConcrete, MatrixBuilder, MatrixRead, MatrixStorage, MatrixView,
    },
    ops::{
        common::get_evals_serial_ext_cuda,
        stacking::stacked_base_dot_cuda,
        terminal::{
            terminal_auxiliary_witness_cuda, terminal_finite_dictionary_cuda,
            terminal_native_affine_cuda, terminal_native_xor_address_cuda,
            terminal_original_dot_cuda, terminal_read_cells_cuda,
            terminal_xor_auxiliary_witness_cuda, AuxiliaryBatch, AuxiliarySite,
        },
    },
};
use p3_field::{AbstractExtensionField, AbstractField, Field, PrimeField32};
use prover_core::{
    engine::{
        auxiliary::{self, NativeNumerator, NativeSource, SourceLayout},
        backend::{LocalAuxiliaryWrite, LocalRows},
        gkr::{GkrProof, InputClaim, LeafRun},
        global_rows,
        raw::{MatrixId, Rows},
        row_protocol::{JointInputs, JointResult, LookupInputs, SiteLeaves, TerminalNumerics},
        rows::{JointRounds, LocalAuxiliaryInput, PrepRows, RowSources},
        sumcheck::SumcheckTranscript,
        working_set::{Lease, WorkingSet},
    },
    ir::{
        air::FiniteLookupMapping,
        program::{Affine, Node, Program, RowVar, Source},
    },
};
use rayon::prelude::*;
use std::{
    cell::RefCell,
    collections::{BTreeMap, BTreeSet, HashMap},
    ops::Range,
    ptr,
    sync::{Arc, Mutex},
};

const BLOCK: usize = 256;
const BASIS_FACTOR: u32 = 1 << 31;
const XOR_ENTRIES: usize = 256 * 256 * 3;
const XOR_PROVIDER_WIDTH: usize = 24;
const XOR_SITES: usize = 928;

pub(crate) type PreparedPreprocessing =
    BTreeMap<prover_core::engine::raw::MatrixId, Arc<DenseRawF>>;

#[derive(Clone, Copy)]
pub struct Terminal<'a> {
    pub host: &'a Arc<WorkingSet>,
    pub bytes: usize,
    pub multiprocessors: usize,
    pub stream: &'a Arc<CudaStream>,
    pub(crate) companion: Option<&'a Arc<CudaStream>>,
    pub pool: &'a CudaMemPool,
    pub(crate) gates: Option<&'a Arc<cuda_kernels::jit::GateModules>>,
    pub(crate) prepared: Option<&'a Arc<PreparedPreprocessing>>,
}

fn mix_track(
    values: &mut [RoundValue],
    handle: Option<usize>,
    before: E,
    scale: E,
    target: Option<E>,
) {
    for (i, value) in values.iter_mut().enumerate() {
        if let Some(offset) = handle {
            let x = F::from_canonical_usize(i);
            let weight =
                target.map_or(scale, |q| scale * (q * x + (E::one() - q) * (F::one() - x)));
            value.add(offset, weight * (F::one() - x));
            value.add(offset + 1, weight * x);
        } else {
            value.constant += scale * before;
        }
    }
}

impl Terminal<'_> {
    pub(crate) fn original(
        source: &prover_core::engine::raw::Resident<F, crate::device::CudaResident>,
    ) -> Arc<cuda_kernels::matrix::PackedMatrix<F>> {
        Arc::clone(&source.backing)
    }

    pub(crate) fn prepared_columns(
        &self,
        id: Option<prover_core::engine::raw::MatrixId>,
    ) -> Option<&Arc<DenseRawF>> {
        self.prepared?.get(&id?)
    }

    pub(crate) fn packed_column<'r>(
        &self,
        source: RowSources<'r, F, crate::device::CudaResident>,
        var: RowVar,
    ) -> Option<PackedColumn<'r>> {
        if let RowVar::IndexLimb { origin, high } = var {
            return Some(PackedColumn::IndexLimb(source.index_start(origin), high));
        }
        let (rows, c) = match var {
            RowVar::Source(Source::Main(c)) => (source.main(), c),
            RowVar::Source(Source::Prep(c)) => match source.prep()? {
                PrepRows::Original(matrix) => (Rows::Compressed(matrix), c),
                PrepRows::Virtual(_) => return None,
            },
            _ => return None,
        };
        match rows {
            Rows::Packed(m) => {
                let width = m.widths[c] as usize;
                let len = prover_core::engine::raw::plane_bytes(width, m.stored);
                Some(PackedColumn::Host(&m.bytes[m.offsets[c]..][..len], width))
            }
            Rows::Resident(m) => Some(PackedColumn::Device(
                Self::original(m).device_column(c).unwrap(),
                m.widths[c] as usize,
                0,
            )),
            Rows::Compressed(matrix) => self
                .prepared_columns(matrix.id)
                .map(|columns| PackedColumn::Device(columns.column(c), size_of::<F>(), 0)),
        }
    }

    #[track_caller]
    pub(crate) fn alloc<T: Copy>(&self, count: usize) -> Result<DeviceAllocation<T>, &'static str> {
        let caller = std::panic::Location::caller();
        DeviceAllocation::alloc_async_from_pool(count, self.stream.clone(), self.pool).map_err(|error| {
            tracing::error!("CUDA terminal allocation failed at {caller}: bytes={} available={:?} usage={:?} error={error}",
                count * size_of::<T>(), self.pool.available_bytes(), self.pool.usage());
            "CUDA terminal allocation"
        })
    }

    pub(crate) fn upload<T: Copy>(
        &self,
        values: impl AsRef<[T]>,
    ) -> Result<DeviceAllocation<T>, &'static str> {
        DeviceAllocation::from_host_staged(values.as_ref(), self.stream, self.pool)
            .map_err(|_| "CUDA terminal upload")
    }

    #[track_caller]
    pub(crate) fn read<T: cuda_kernels::cudart::allocation::DevicePlain>(
        &self,
        values: &DeviceAllocation<T>,
    ) -> Result<Vec<T>, &'static str> {
        let caller = std::panic::Location::caller();
        values.to_host_vec_on(self.stream).map_err(|error| {
            tracing::error!("CUDA terminal download failed at {caller}: {error}");
            "CUDA terminal download"
        })
    }

    pub(crate) fn reserve(&self, bytes: usize, what: &'static str) -> Result<Lease, &'static str> {
        self.host.reserve(bytes, what).map_err(|error| {
            tracing::error!(%error, "CUDA host backing admission");
            what
        })
    }

    pub(crate) fn eq(&self, point: &[E]) -> Result<DeviceAllocation<E>, &'static str> {
        let height = 1 << point.len();
        let p = self.upload(point)?;
        let out = self.alloc::<E>(height)?;
        unsafe {
            get_evals_serial_ext_cuda(
                height as u32,
                point.len() as u32,
                0,
                p.as_ptr().cast(),
                out.as_mut_ptr().cast(),
                self.stream,
                self.pool,
            )
            .map_err(|_| "CUDA equality polynomial launch")?;
        }
        Ok(out)
    }

    pub(crate) fn sums(
        &self,
        partial: &DeviceAllocation<E>,
        workers: usize,
        lanes: usize,
    ) -> Result<Vec<E>, &'static str> {
        let out = self.alloc::<E>(lanes)?;
        let blocks = workers.div_ceil(8 * BLOCK).max(1);
        let scratch = self.alloc::<E>(if blocks > 1 { blocks * lanes } else { 0 })?;
        cuda_check(unsafe {
            reduce_uniform_lanes(
                partial.as_ptr().cast(),
                workers as u32,
                lanes as u32,
                blocks as u32,
                scratch.as_mut_ptr().cast(),
                out.as_mut_ptr().cast(),
                self.stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA terminal reduction")?;
        self.read(&out)
    }

    pub(crate) fn dot_columns(
        &self,
        rows: RowSources<'_, F, crate::device::CudaResident>,
        cols: Range<usize>,
        prep: bool,
        point: &[E],
    ) -> Result<Vec<E>, &'static str> {
        self.dot_selected(rows, &cols.collect::<Vec<_>>(), prep, point)
    }

    pub(crate) fn dot_selected(
        &self,
        rows: RowSources<'_, F, crate::device::CudaResident>,
        cols: &[usize],
        prep: bool,
        point: &[E],
    ) -> Result<Vec<E>, &'static str> {
        if let (false, Rows::Resident(original)) = (prep, rows.main()) {
            let source = Self::original(original);
            let matrix = source.device_view().unwrap().raw;
            let padded = original.stored != original.height;
            let mut result = cols
                .iter()
                .map(|&c| if padded { E::from_base(original.padding[c]) } else { E::zero() })
                .collect::<Vec<_>>();
            if cols.is_empty() || original.stored == 0 {
                return Ok(result);
            }
            let indices = self.upload(cols.iter().map(|&c| c as u32).collect::<Vec<_>>())?;
            let available = self
                .pool
                .fast_available_bytes()
                .map_err(|_| "CUDA resident evaluation capacity")?
                .min(self.bytes);
            let fit = available / (size_of::<E>() * (2 + cols.len().div_ceil(BLOCK)));
            if fit == 0 {
                return Err("CUDA resident evaluation workspace");
            }
            let mut start = 0;
            while start < original.stored {
                let n = 1 << (original.stored - start).min(fit).ilog2().min(start.trailing_zeros());
                let (scale, suffix) = tile_eq(point, start, n);
                let eq = self.eq(suffix)?;
                let blocks = n.div_ceil(BLOCK);
                let partial = self.alloc::<E>(blocks * cols.len())?;
                cuda_check(unsafe {
                    terminal_original_dot_cuda(
                        matrix,
                        indices.as_ptr(),
                        start as u32,
                        eq.as_ptr().cast(),
                        partial.as_mut_ptr().cast(),
                        n as u32,
                        cols.len() as u32,
                        padded,
                        self.stream.as_raw(),
                    )
                })
                .map_err(|_| "CUDA resident original evaluation")?;
                for (x, y) in result.iter_mut().zip(self.sums(&partial, blocks, cols.len())?) {
                    *x += scale * y;
                }
                start += n;
            }
            return Ok(result);
        }
        let height = 1 << point.len();
        let vars = cols
            .iter()
            .map(|&c| RowVar::Source(if prep { Source::Prep(c) } else { Source::Main(c) }))
            .collect::<Vec<_>>();
        let pad = vars
            .iter()
            .map(|&v| if rows.extent(v).len() == height { F::zero() } else { rows.padding(v) })
            .collect::<Vec<_>>();
        let mut result = pad.iter().copied().map(E::from_base).collect::<Vec<_>>();
        if vars.is_empty() {
            return Ok(result);
        }
        let extent = rows.extent(vars[0]);
        let forms = vars
            .iter()
            .zip(&pad)
            .map(|(&var, &pad)| Affine {
                constant: -E::from_base(pad),
                terms: vec![(var, E::one())],
            })
            .collect::<Vec<_>>();
        let projection = Projection::new(self, rows, &forms)?;
        let per_row = (projection.source_width() + cols.len()) * size_of::<F>()
            + 2 * size_of::<E>()
            + (cols.len() * size_of::<E>()).div_ceil(BLOCK);
        let tile = self.tile(height, per_row, 1)?;
        let mut start = extent.start;
        while start < extent.end {
            let n = 1 << (extent.end - start).min(tile).ilog2().min(start.trailing_zeros());
            let (scale, suffix) = tile_eq(point, start, n);
            let eq = self.eq(suffix)?;
            let values = projection.project_split(
                self,
                start..start + n,
                |r, var| rows.at(r, var),
                |var| self.packed_column(rows, var),
                cols.len(),
            )?;
            let blocks = n.div_ceil(BLOCK);
            let partial = self.alloc::<E>(blocks * cols.len())?;
            cuda_check(unsafe {
                stacked_base_dot_cuda(
                    values.base.as_ptr().cast(),
                    eq.as_ptr().cast(),
                    partial.as_mut_ptr().cast(),
                    n as u32,
                    cols.len() as u32,
                    self.stream.as_raw(),
                )
            })
            .map_err(|_| "CUDA terminal original evaluation")?;
            for (dst, v) in result.iter_mut().zip(self.sums(&partial, blocks, cols.len())?) {
                *dst += scale * v;
            }
            start += n;
        }
        Ok(result)
    }

    pub(crate) fn tile(
        &self,
        height: usize,
        per_row: usize,
        at_least: usize,
    ) -> Result<usize, &'static str> {
        let preferred = (self.bytes / 3).min(64 << 20);
        let available = self
            .pool
            .fast_available_bytes()
            .map_err(|_| "CUDA row window capacity")?
            .min(self.bytes);
        let capacity = available.saturating_sub(16 << 10) / per_row;
        if capacity < at_least {
            return Err("CUDA terminal budget cannot fit one window");
        }
        let rows = (preferred.saturating_sub(16 << 10) / per_row).max(at_least).min(capacity);
        Ok(1 << rows.min(height).ilog2())
    }
}

pub(crate) struct DeviceTile {
    pub(crate) base: DeviceAllocation<F>,
    pub(crate) ext: DeviceAllocation<E>,
}

type LocalInput<'a> = LocalAuxiliaryInput<'a, F, E, AuxiliaryColumns, crate::device::CudaResident>;

pub(crate) struct LocalAuxiliaryReplica {
    pub sources: Vec<Option<prover_core::engine::raw::BackendTrace<crate::device::CudaResident>>>,
    pub columns: Vec<AuxiliaryColumns>,
}

struct LocalValues {
    inverses: Vec<Vec<E>>,
    main: Vec<Vec<E>>,
    prep: Vec<Vec<E>>,
}

fn finish_local_rows(rounds: JointRounds<E>, values: LocalValues) -> LocalRows {
    let (proof, point, endpoint) = rounds.finish();
    LocalRows {
        proof,
        point,
        endpoint,
        inverses: values.inverses,
        main: values.main,
        prep: values.prep,
    }
}

fn accept_local_round(
    heights: &[usize],
    rounds: &mut [JointRounds<E>],
    bit: usize,
    messages: Vec<Vec<E>>,
    tape: &mut impl SumcheckTranscript<E>,
) -> Result<E, &'static str> {
    let active = || heights.iter().enumerate().filter_map(move |(i, &h)| (bit < h).then_some(i));
    for (i, values) in active().zip(&messages) {
        rounds[i].observe(values, tape)?;
    }
    let challenge = tape.sample();
    for (i, values) in active().zip(messages) {
        rounds[i].accept(values, challenge);
    }
    Ok(challenge)
}

impl Terminal<'_> {
    pub(crate) fn prove_local_auxiliary(
        &self,
        inputs: &mut [LocalInput<'_>],
        tape: &mut impl SumcheckTranscript<E>,
        pending_main: Option<&crate::device::PendingMain>,
    ) -> Result<Vec<LocalRows>, &'static str> {
        let heights = inputs.iter().map(|input| input.layout.height).collect::<Vec<_>>();
        let mut rounds = inputs
            .iter()
            .map(|input| JointRounds::new(input.count_claim, input.layout.height, true))
            .collect::<Vec<_>>();
        let linear = inputs.iter_mut().map(|input| input.linear.take()).collect();
        let values = self.local_auxiliary_values(
            inputs,
            linear,
            None,
            None,
            pending_main,
            |bit, messages| accept_local_round(&heights, &mut rounds, bit, messages, tape),
        )?;
        Ok(rounds
            .into_iter()
            .zip(values)
            .map(|(rounds, values)| finish_local_rows(rounds, values))
            .collect())
    }

    pub(crate) fn prove_local_auxiliary_pair(
        &self,
        peer: &Terminal<'_>,
        lane: &crate::staged_backend::DeviceLane,
        input: &LocalInput<'_>,
        assigned: &[bool],
        replica: &LocalAuxiliaryReplica,
        tape: &mut impl SumcheckTranscript<E>,
    ) -> Result<Vec<LocalRows>, &'static str> {
        let leader = assigned.iter().map(|&remote| !remote).collect::<Vec<_>>();
        let inputs = std::slice::from_ref(input);
        let heights = [input.layout.height];
        let mut rounds = [JointRounds::new(input.count_claim, input.layout.height, true)];
        let (mut local, mut remote) = std::thread::scope(|scope| {
            let (messages_tx, messages_rx) = std::sync::mpsc::sync_channel(0);
            let (challenge_tx, challenge_rx) = std::sync::mpsc::sync_channel(0);
            let peer = scope.spawn(move || {
                lane.group.submit(lane.rank, || {
                    let _device = cuda_kernels::cudart::resource::CudaDeviceScope::new(
                        lane.session().device_id(),
                    )
                    .map_err(|_| "bind recursive row rank")?;
                    peer.local_auxiliary_values(
                        inputs,
                        vec![None],
                        Some(assigned),
                        Some(replica),
                        None,
                        |_, messages| {
                            messages_tx.send(messages).map_err(|_| "recursive leader stopped")?;
                            challenge_rx.recv().map_err(|_| "recursive leader challenge stopped")
                        },
                    )
                })
            });
            let local = self.local_auxiliary_values(
                inputs,
                vec![None],
                Some(&leader),
                None,
                None,
                |bit, mut messages| {
                    let remote: Vec<Vec<E>> =
                        messages_rx.recv().map_err(|_| "recursive peer stopped")?;
                    for (local, remote) in messages.iter_mut().zip(remote) {
                        for (local, remote) in local.iter_mut().zip(remote) {
                            *local += remote;
                        }
                    }
                    let challenge = accept_local_round(&heights, &mut rounds, bit, messages, tape)?;
                    challenge_tx.send(challenge).map_err(|_| "recursive peer challenge stopped")?;
                    Ok(challenge)
                },
            );
            drop(challenge_tx);
            drop(messages_rx);
            let remote = peer.join().map_err(|_| "recursive peer panicked")?;
            match (&local, &remote) {
                (
                    Err("recursive peer stopped" | "recursive peer challenge stopped"),
                    Err(error),
                ) => Err(*error),
                _ => Ok((local?, remote?)),
            }
        })?;
        let mut local = local.pop().unwrap();
        let remote = remote.pop().unwrap();
        for (rank, (main, prep)) in remote.main.into_iter().zip(remote.prep).enumerate() {
            if assigned[rank] {
                local.main[rank] = main;
                local.prep[rank] = prep;
            }
        }
        for (j, values) in remote.inverses.into_iter().enumerate() {
            if assigned[input.layout.sources[j].rank] {
                local.inverses[j] = values;
            }
        }
        let [rounds] = rounds;
        Ok(vec![finish_local_rows(rounds, local)])
    }

    fn local_auxiliary_values<'a>(
        &self,
        inputs: &[LocalInput<'a>],
        linear: Vec<Option<global_rows::LinearRows<E>>>,
        owned: Option<&[bool]>,
        replica: Option<&'a LocalAuxiliaryReplica>,
        pending_main: Option<&crate::device::PendingMain>,
        mut accept: impl FnMut(usize, Vec<Vec<E>>) -> Result<E, &'static str>,
    ) -> Result<Vec<LocalValues>, &'static str> {
        use crate::row_eval::basis::{
            compact_eq_layers, AuxRoundHandle, ChipRows, FastAuxiliaryRows, FastTrack,
            GateRoundHandle, GpuLinearRows, JitGateRows, RoundCollector, RoundWorkspace,
            SourceBasis,
        };
        struct FastChip {
            log: usize,
            rows: Option<ChipRows>,
            initial: Option<(Option<usize>, Option<usize>)>,
        }
        struct Member<'a> {
            eq: EqPyramid,
            chips: Vec<FastChip>,
            lookup: Vec<Option<FastAuxiliaryRows<'a>>>,
            source_totals: Vec<E>,
            point: Vec<E>,
            suffix: E,
            linear_cpu: Option<global_rows::LinearRows<E>>,
            linear_gpu: Option<GpuLinearRows>,
        }
        fn prepare_chip(
            device: &Terminal<'_>,
            input: &LocalAuxiliaryInput<'_, F, E, AuxiliaryColumns, crate::device::CudaResident>,
            rank: usize,
            rows: RowSources<'_, F, crate::device::CudaResident>,
            linear: Option<&GpuLinearRows>,
        ) -> Result<ChipRows, &'static str> {
            let forms = input
                .layout
                .sources
                .iter()
                .position(|source| source.rank == rank)
                .map_or(&[][..], |i| input.lookup[i].factors.forms());
            ChipRows::new(
                device,
                &input.programs[rank],
                rows,
                input.placed,
                &input.mix.gates[rank],
                input.beta,
                input.public.source(rank),
                None,
                forms,
                linear.is_some_and(|linear| linear.uses(rank)),
            )
        }
        use prover_core::engine::raw::RowBacking;
        let owns = |rank: usize| owned.is_none_or(|ranks| ranks[rank]);
        let rows = |source: RowSources<'a, F, crate::device::CudaResident>, rank: usize| {
            replica
                .and_then(|r| r.sources[rank].as_ref())
                .map_or(source, |trace| source.replace_main(trace.rows()))
        };
        let witness =
            |columns: &'a AuxiliaryColumns, j: usize| replica.map_or(columns, |r| &r.columns[j]);
        let mut startup = RoundCollector::new();
        let mut members = inputs
            .iter()
            .zip(linear)
            .map(|(input, linear)| {
                let height = input.layout.height;
                let split = height
                    .checked_sub(2)
                    .filter(|&bit| compact_eq_layers(inputs.len(), height, bit));
                let eq = EqPyramid::for_rows(self, &input.mix.point, split)?;
                let linear_gpu = match input.linear_spec.as_ref() {
                    Some(spec) => Some(GpuLinearRows::new(self, height, spec, split)?),
                    None => None,
                };
                let chips = input
                    .programs
                    .iter()
                    .zip(input.sources)
                    .enumerate()
                    .map(|(rank, (p, &source))| {
                        let log = source.main().height().ilog2() as usize;
                        let (rows, initial) = if owns(rank)
                            && log < input.layout.height
                            && FastTrack::step_columns(p).is_some()
                        {
                            let rows = prepare_chip(
                                self,
                                input,
                                rank,
                                rows(source, rank),
                                linear_gpu.as_ref(),
                            )?;
                            let handle = rows.track.as_ref().unwrap().enqueue(
                                self,
                                rows.basis.as_ref().unwrap(),
                                log,
                                None,
                                false,
                                &mut startup,
                            )?;
                            (Some(rows), Some(handle))
                        } else {
                            (None, None)
                        };
                        Ok(FastChip { log, rows, initial })
                    })
                    .collect::<Result<Vec<_>, &'static str>>()?;
                let linear_cpu = if linear_gpu.is_some() { None } else { linear };
                let source_totals = input
                    .lookup
                    .iter()
                    .enumerate()
                    .map(|(j, column)| {
                        let accounts = input.site_weights.map_or(E::zero(), |weights| {
                            weights[j]
                                .iter()
                                .zip(&column.witness.counts)
                                .map(|(&weight, &count)| weight * E::from_canonical_u64(count))
                                .sum()
                        });
                        input.mix.initial(&column.witness.sums, accounts)
                    })
                    .collect();
                Ok(Member {
                    eq,
                    chips,
                    lookup: input.lookup.iter().map(|_| None).collect(),
                    source_totals,
                    point: Vec::with_capacity(input.layout.height),
                    suffix: E::one(),
                    linear_cpu,
                    linear_gpu,
                })
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        let initial = startup.finish(self)?;
        for chip in members.iter_mut().flat_map(|member| &mut member.chips) {
            if let Some(handle) = chip.initial.take() {
                chip.rows.as_mut().unwrap().track.as_mut().unwrap().bind_initial(handle, &initial);
            }
        }

        fn prepare_aux<'a>(
            device: &Terminal<'_>,
            input: &LocalAuxiliaryInput<'a, F, E, AuxiliaryColumns, crate::device::CudaResident>,
            j: usize,
            witness: &'a AuxiliaryColumns,
            basis: &SourceBasis,
            total_claim: E,
        ) -> Result<FastAuxiliaryRows<'a>, &'static str> {
            let columns = &input.lookup[j];
            FastAuxiliaryRows::new_local(
                device,
                witness,
                columns.factors.forms(),
                basis,
                &input.mix.inverses[j],
                &input.mix.sums,
                input.site_weights.map(|weights| weights[j].as_slice()),
                total_claim,
            )
        }

        let height = inputs.iter().map(|input| input.layout.height).max().unwrap_or(0);
        let single_source = inputs.len() == 1 && inputs[0].programs.len() == 1;
        let mut round = RoundWorkspace::with_gate_stream(self, !single_source)?;
        for bit in (0..height).rev() {
            struct EnqueuedMember {
                member_idx: usize,
                gate_handles: Vec<Option<GateRoundHandle>>,
                count_handles: Vec<Option<usize>>,
                aux_handles: Vec<Option<AuxRoundHandle>>,
                linear_handles: Vec<Option<usize>>,
            }
            let mut collector = round.collector(bit);
            let mut enqueued = Vec::with_capacity(inputs.len());
            for (i, (input, member)) in inputs.iter().zip(&mut members).enumerate() {
                let h = input.layout.height;
                if bit >= h {
                    continue;
                }
                let mut gate_handles = Vec::with_capacity(member.chips.len());
                let mut count_handles = Vec::with_capacity(member.chips.len());
                for (j, chip) in member.chips.iter_mut().enumerate() {
                    if !owns(j) || bit >= chip.log {
                        gate_handles.push(None);
                        count_handles.push(None);
                        continue;
                    }
                    if chip.rows.is_none() {
                        chip.rows = Some(prepare_chip(
                            self,
                            input,
                            j,
                            rows(input.sources[j], j),
                            member.linear_gpu.as_ref(),
                        )?);
                    }
                    let rows = chip.rows.as_mut().unwrap();
                    let gh = match rows.gates.as_mut() {
                        Some(gates) => Some(gates.enqueue_round(
                            self,
                            rows.basis.as_ref().unwrap(),
                            &member.eq,
                            bit,
                            input.mix.point[bit],
                            &mut collector,
                        )?),
                        _ => None,
                    };
                    let ch = match &rows.track {
                        Some(track) => {
                            track
                                .enqueue(
                                    self,
                                    rows.basis.as_ref().unwrap(),
                                    bit,
                                    None,
                                    true,
                                    &mut collector,
                                )?
                                .1
                        }
                        None => None,
                    };
                    gate_handles.push(gh);
                    count_handles.push(ch);
                }
                let mut aux_handles = Vec::with_capacity(input.layout.sources.len());
                for (j, source) in input.layout.sources.iter().enumerate() {
                    if !owns(source.rank) || bit >= source.log_height {
                        aux_handles.push(None);
                        continue;
                    }
                    let basis =
                        member.chips[source.rank].rows.as_ref().unwrap().basis.as_ref().unwrap();
                    if member.lookup[j].is_none() {
                        member.lookup[j] = Some(prepare_aux(
                            self,
                            input,
                            j,
                            witness(&input.lookup[j].witness, j),
                            basis,
                            member.source_totals[j],
                        )?);
                    }
                    let degree = source
                        .batches
                        .iter()
                        .map(auxiliary::Batch::inner_row_degree)
                        .max()
                        .unwrap();
                    let ah = member.lookup[j].as_mut().unwrap().enqueue_round(
                        self,
                        basis,
                        &member.eq,
                        bit,
                        degree,
                        input.mix.point[bit],
                        &mut collector,
                    )?;
                    aux_handles.push(Some(ah));
                }
                let linear_handles = match &member.linear_gpu {
                    Some(lg) => lg.enqueue_round(
                        self,
                        |rank| member.chips[rank].rows.as_ref().unwrap().basis.as_ref().unwrap(),
                        bit,
                        &mut collector,
                    )?,
                    None => Vec::new(),
                };
                enqueued.push(EnqueuedMember {
                    member_idx: i,
                    gate_handles,
                    count_handles,
                    aux_handles,
                    linear_handles,
                });
            }

            let mut mixed = Vec::new();
            let mut messages = Vec::with_capacity(enqueued.len());
            for mut em in enqueued {
                let input = &inputs[em.member_idx];
                let member = &members[em.member_idx];
                let h = input.layout.height;
                let target = input.mix.point[bit];
                let mut values =
                    (0..=input.layout.degree).map(|_| RoundValue::new()).collect::<Vec<_>>();
                for (j, chip) in member.chips.iter().enumerate() {
                    let rows = chip.rows.as_ref();
                    if let Some(handle) = &em.gate_handles[j] {
                        rows.unwrap().gates.as_ref().unwrap().mix_message(
                            handle,
                            target,
                            member.suffix,
                            &mut values,
                        );
                    }
                    let track = rows.and_then(|rows| rows.track.as_ref());
                    if let Some(track) = track.filter(|t| t.count_col.is_some()) {
                        let log = if bit < chip.log { chip.log } else { bit };
                        let scale = input.count_mix * auxiliary::row_normalization::<E>(h, log);
                        mix_track(
                            &mut values,
                            em.count_handles[j],
                            track.count_before,
                            scale,
                            None,
                        );
                    }
                }
                for (j, source) in input.layout.sources.iter().enumerate() {
                    if !owns(source.rank) {
                        continue;
                    }
                    if bit >= source.log_height {
                        let value =
                            auxiliary::row_normalization::<E>(h, bit) * member.source_totals[j];
                        values.iter_mut().for_each(|x| x.constant += value);
                    } else {
                        let handle = em.aux_handles[j].as_ref().unwrap();
                        member.lookup[j].as_ref().unwrap().mix_message(
                            handle,
                            target,
                            member.suffix,
                            auxiliary::row_normalization(h, source.log_height),
                            &mut values,
                        );
                    }
                }
                let linear = member
                    .linear_gpu
                    .as_ref()
                    .map(|lg| lg.mix_message(bit, &em.linear_handles, &mut values));
                if let Some(linear) = &member.linear_cpu {
                    let mut terms = vec![E::zero(); values.len()];
                    linear.add_round(bit, &mut terms);
                    for (value, term) in values.iter_mut().zip(terms) {
                        value.constant += term;
                    }
                }
                let start = mixed.len();
                mixed.extend(values);
                let range = start..mixed.len();
                for handle in em.gate_handles.iter_mut().flatten() {
                    JitGateRows::keep_samples(handle, &mut mixed);
                }
                for handle in em.aux_handles.iter_mut().flatten() {
                    FastAuxiliaryRows::keep_samples(handle, &mut mixed);
                }
                let linear_start = mixed.len();
                if let Some(linear) = linear {
                    mixed.extend(linear.into_iter().flatten());
                }
                messages.push((em, range, linear_start..mixed.len()));
            }

            // Overlap Main uploads with replay, once the first round has
            // uploaded the input descriptors.
            if let Some(queue) = pending_main.filter(|_| bit + 2 == height) {
                queue.issue()?;
            }
            let flat = round.finish(self, collector, mixed)?;
            let mut pending = Vec::with_capacity(messages.len());
            let mut round_messages = Vec::with_capacity(messages.len());
            for (em, range, linear) in messages {
                let member = &mut members[em.member_idx];
                let target = inputs[em.member_idx].mix.point[bit];
                let values = flat[range].to_vec();
                round_messages.push(values);
                let gates = member
                    .chips
                    .iter()
                    .zip(&em.gate_handles)
                    .map(|(chip, handle)| {
                        handle.as_ref().map(|handle| {
                            chip.rows
                                .as_ref()
                                .unwrap()
                                .gates
                                .as_ref()
                                .unwrap()
                                .decode_message(handle, &flat, target)
                        })
                    })
                    .collect::<Vec<_>>();
                pending.push((em.member_idx, gates, em.aux_handles, linear));
            }

            let challenge = accept(bit, round_messages)?;
            // Retire every active member's two consumed layers before any
            // quarter fold, in the same order as native_group_row_bytes.
            for (input, member) in inputs.iter().zip(&mut members) {
                if compact_eq_layers(inputs.len(), input.layout.height, bit) {
                    member.eq.retain_lower_layers(bit);
                    if let Some(linear) = &mut member.linear_gpu {
                        linear.retain_lower_layers(bit);
                    }
                }
            }
            for (i, gates, aux_handles, linear) in pending {
                let input = &inputs[i];
                let member = &mut members[i];
                member.point.push(challenge);
                if let Some(lg) = &mut member.linear_gpu {
                    lg.bind(bit, challenge, &flat[linear]);
                }
                if let Some(linear) = &mut member.linear_cpu {
                    linear.fold(bit, challenge);
                }
                for (_, (chip, gate)) in member
                    .chips
                    .iter_mut()
                    .zip(&gates)
                    .enumerate()
                    .filter(|(j, (chip, _))| owns(*j) && bit < chip.log)
                {
                    chip.rows.as_mut().unwrap().fold(
                        self,
                        challenge,
                        gate.as_ref(),
                        bit + 1 == chip.log,
                        single_source,
                    )?;
                }
                for (state, handle) in member.lookup.iter_mut().zip(aux_handles) {
                    let Some(handle) = handle else { continue };
                    let state = state.as_mut().unwrap();
                    state.bind(&handle, &flat, input.mix.point[bit], challenge);
                    state.fold(self, bit, challenge)?;
                }
                member.suffix *=
                    prover_core::engine::multilinear::eq(&[input.mix.point[bit]], &[challenge]);
            }
        }

        members
            .into_iter()
            .zip(inputs)
            .map(|(member, input)| {
                let mut point = member.point;
                point.reverse();
                let inverses = member
                    .lookup
                    .into_iter()
                    .zip(input.lookup)
                    .enumerate()
                    .map(|(j, (state, columns))| {
                        if !owns(input.layout.sources[j].rank) {
                            return Ok(Vec::new());
                        }
                        match state {
                            Some(state) => state.opened_values(self),
                            None => FastAuxiliaryRows::open_singleton(
                                self,
                                witness(&columns.witness, j),
                            ),
                        }
                    })
                    .collect::<Result<Vec<_>, &'static str>>()?;
                let mut main = Vec::with_capacity(member.chips.len());
                let mut prep = Vec::with_capacity(member.chips.len());
                for (rank, ((chip, program), &source)) in
                    member.chips.into_iter().zip(input.programs).zip(input.sources).enumerate()
                {
                    if !owns(rank) {
                        main.push(Vec::new());
                        prep.push(Vec::new());
                        continue;
                    }
                    let rows = rows(source, rank);
                    if let Some(basis) =
                        chip.rows.and_then(|rows| rows.basis).filter(|_| chip.log != 0)
                    {
                        let (m, p) = basis.read_final(self)?;
                        main.push(m);
                        prep.push(p);
                    } else {
                        let u = &point[..chip.log];
                        main.push(if program.main_width == 0 {
                            Vec::new()
                        } else if chip.log == 0 && !matches!(rows.main(), Rows::Resident(_)) {
                            (0..program.main_width)
                                .map(|c| E::from_base(rows.at(0, RowVar::Source(Source::Main(c)))))
                                .collect()
                        } else {
                            self.dot_columns(rows, 0..program.main_width, false, u)?
                        });
                        prep.push(if program.prep_width == 0 {
                            Vec::new()
                        } else if chip.log == 0 {
                            (0..program.prep_width)
                                .map(|c| E::from_base(rows.at(0, RowVar::Source(Source::Prep(c)))))
                                .collect()
                        } else {
                            self.dot_columns(rows, 0..program.prep_width, true, u)?
                        });
                    }
                }
                Ok(LocalValues { inverses, main, prep })
            })
            .collect()
    }
}

impl TerminalNumerics<F, E, crate::device::CudaResident> for Terminal<'_> {
    fn gkr(
        &mut self,
        plan: LookupInputs<'_, F, E, crate::device::CudaResident>,
        tape: &mut impl SumcheckTranscript<E>,
    ) -> Result<(GkrProof<E>, InputClaim<E>), &'static str> {
        let dictionary = self.dictionary(&plan)?;
        let representative = self.representatives(&plan)?;
        let (ranges, site) =
            plan.runs_with(dictionary.as_ref().map(|d| d.host.as_slice()), |i, row, var| {
                let source = plan.sites[i].rows;
                match (source.main(), var) {
                    (Rows::Resident(m), RowVar::Source(Source::Main(c))) if row < m.stored => {
                        representative[&(m as *const _ as usize, row, c)]
                    }
                    _ => source.at(row, var),
                }
            });
        drop(representative);
        let depth = plan.depth;
        let staged = stage_lookup_columns(self, &plan, &ranges, &site)?;
        let mut source = SourceWindows {
            d: self,
            plan,
            ranges,
            site,
            dictionary,
            staged,
            projections: Vec::new(),
            slabs: None,
            columns: None,
            pending: Vec::new(),
            arena: None,
        };
        source.prepare_reads()?;
        let bytes = self
            .pool
            .fast_available_bytes()
            .map_err(|_| "CUDA GKR phase capacity")?
            .min(self.bytes);
        source.reserve_outputs(bytes)?;
        gkr::prove(depth, &mut source, self.host, bytes, self.stream, self.pool, tape)
    }

    fn joint_many(
        &mut self,
        inputs: &[JointInputs<'_, '_, F, E, crate::device::CudaResident>],
        tape: &mut impl SumcheckTranscript<E>,
    ) -> Result<Vec<JointResult<E>>, &'static str> {
        let mut rounds = inputs
            .iter()
            .map(|input| JointRounds::new(input.initial, input.t.len(), false))
            .collect::<Vec<_>>();
        let originals = self.joint_values(inputs, None, None, |idx, messages| {
            accept_joint_round(inputs, &mut rounds, idx, messages, tape)
        })?;
        Ok(rounds
            .into_iter()
            .zip(originals)
            .map(|(rounds, originals)| {
                let (proof, point, claim) = rounds.finish();
                (proof, point, claim, originals)
            })
            .collect())
    }
}

fn accept_joint_round(
    inputs: &[JointInputs<'_, '_, F, E, crate::device::CudaResident>],
    rounds: &mut [JointRounds<E>],
    idx: usize,
    messages: Vec<Vec<E>>,
    tape: &mut impl SumcheckTranscript<E>,
) -> Result<E, &'static str> {
    let active =
        || inputs.iter().enumerate().filter(|(_, input)| idx < input.t.len()).map(|(i, _)| i);
    for (i, message) in active().zip(&messages) {
        rounds[i].observe(message, tape)?;
    }
    let challenge = tape.sample();
    for (i, message) in active().zip(messages) {
        rounds[i].accept(message, challenge);
    }
    Ok(challenge)
}

impl Terminal<'_> {
    pub(crate) fn joint_pair(
        &self,
        input: &JointInputs<'_, '_, F, E, crate::device::CudaResident>,
        peer: &Self,
        lane: &crate::staged_backend::DeviceLane,
        assigned: &[bool],
        replicas: &[Option<prover_core::engine::raw::BackendTrace<crate::device::CudaResident>>],
        tape: &mut impl SumcheckTranscript<E>,
    ) -> Result<Vec<JointResult<E>>, &'static str> {
        let inputs = std::slice::from_ref(input);
        let leader = assigned.iter().map(|&remote| !remote).collect::<Vec<_>>();
        let mut rounds = [JointRounds::new(input.initial, input.t.len(), false)];
        let (local, peer_values) = std::thread::scope(|scope| {
            let (send, receive) = std::sync::mpsc::sync_channel(0);
            let (challenge, bind) = std::sync::mpsc::sync_channel(0);
            let worker = scope.spawn(move || {
                lane.group.submit(lane.rank, || {
                    let _device = cuda_kernels::cudart::resource::CudaDeviceScope::new(
                        lane.session().device_id(),
                    )
                    .map_err(|_| "bind Seal Joint peer")?;
                    peer.joint_values(inputs, Some(assigned), Some(replicas), |_, messages| {
                        send.send(messages).map_err(|_| "Seal Joint leader stopped")?;
                        bind.recv().map_err(|_| "Seal Joint leader challenge stopped")
                    })
                })
            });
            let local = self.joint_values(inputs, Some(&leader), None, |idx, mut messages| {
                let remote: Vec<Vec<E>> = receive.recv().map_err(|_| "Seal Joint peer stopped")?;
                for (message, remote) in messages.iter_mut().zip(remote) {
                    for (value, remote) in message.iter_mut().zip(remote) {
                        *value += remote;
                    }
                }
                let r = accept_joint_round(inputs, &mut rounds, idx, messages, tape)?;
                challenge.send(r).map_err(|_| "Seal Joint peer challenge stopped")?;
                Ok(r)
            });
            drop(challenge);
            drop(receive);
            let remote = worker.join().map_err(|_| "Seal Joint peer panicked")?;
            match (&local, &remote) {
                (
                    Err("Seal Joint peer stopped" | "Seal Joint peer challenge stopped"),
                    Err(error),
                ) => Err(*error),
                _ => Ok((local?, remote?)),
            }
        })?;
        let [rounds] = rounds;
        let (proof, point, claim) = rounds.finish();
        let mut originals = local.into_iter().next().unwrap();
        let peer = peer_values.into_iter().next().unwrap();
        for (i, (&remote, program)) in assigned.iter().zip(input.programs).enumerate() {
            if !remote {
                continue;
            }
            let start = input.layout.main_offsets[i];
            let range = start..start + program.main_width;
            originals[range.clone()].copy_from_slice(&peer[range]);
            if let Some(j) = input.prep_indices[i] {
                let start = input.layout.prep_offsets[j];
                let range = start..start + program.prep_width;
                originals[range.clone()].copy_from_slice(&peer[range]);
            }
        }
        Ok(vec![(proof, point, claim, originals)])
    }

    fn joint_values<'r>(
        &self,
        inputs: &[JointInputs<'_, 'r, F, E, crate::device::CudaResident>],
        owned: Option<&[bool]>,
        replicas: Option<
            &'r [Option<prover_core::engine::raw::BackendTrace<crate::device::CudaResident>>],
        >,
        mut accept: impl FnMut(usize, Vec<Vec<E>>) -> Result<E, &'static str>,
    ) -> Result<Vec<Vec<E>>, &'static str> {
        use crate::row_eval::basis::{
            ChipRows, FastTrack, GateRoundHandle, JitGateRows, RoundCollector, RoundWorkspace,
        };
        let initial = std::time::Instant::now();
        let (mut gate_setup, mut messages, mut row_folds) =
            (std::time::Duration::ZERO, std::time::Duration::ZERO, std::time::Duration::ZERO);
        struct JointChip {
            log: usize,
            rows: Option<ChipRows>,
            initial: Option<(Option<usize>, Option<usize>)>,
            suffix: E,
        }
        struct JointState {
            t_pyr: EqPyramid,
            q_pyrs: BTreeMap<usize, EqPyramid>,
            chips: Vec<JointChip>,
            point: Vec<E>,
            gate_suffix: E,
            degree: usize,
        }
        fn prepare_joint_chip(
            device: &Terminal<'_>,
            input: &JointInputs<'_, '_, F, E, crate::device::CudaResident>,
            rank: usize,
            rows: RowSources<'_, F, crate::device::CudaResident>,
        ) -> Result<ChipRows, &'static str> {
            let program = &input.programs[rank];
            ChipRows::new(
                device,
                program,
                rows,
                false,
                &input.gate_weights[rank],
                input.beta,
                input.public,
                (!program.lookups.is_empty()).then_some(&input.bindings[rank]),
                &[],
                false,
            )
        }
        use prover_core::engine::raw::RowBacking;
        let owns = |rank: usize| owned.is_none_or(|ranks| ranks[rank]);
        let source = |rows: RowSources<'r, F, crate::device::CudaResident>, rank: usize| {
            replicas
                .and_then(|r| r[rank].as_ref())
                .map_or(rows, |trace| rows.replace_main(trace.rows()))
        };
        let mut startup = RoundCollector::new().joint();
        let mut states = inputs
            .iter()
            .map(|input| -> Result<JointState, &'static str> {
                let t_pyr = EqPyramid::new(self, input.t)?;
                let mut q_pyrs = BTreeMap::new();
                let mut chips = Vec::with_capacity(input.programs.len());
                for (i, p) in input.programs.iter().enumerate() {
                    let rows = input.sources[i];
                    let log = rows.main().height().ilog2() as usize;
                    let has_lookup = !p.lookups.is_empty();
                    if owns(i) && has_lookup && !q_pyrs.contains_key(&log) {
                        let q = &input.lookup_point[input.lookup_point.len() - log..];
                        q_pyrs.insert(log, EqPyramid::new_inclusive(self, q)?);
                    }
                    let (rows, initial) = if owns(i)
                        && log < input.t.len()
                        && (has_lookup || FastTrack::step_columns(p).is_some())
                    {
                        let rows = prepare_joint_chip(self, input, i, source(rows, i))?;
                        let handle = rows.track.as_ref().unwrap().enqueue(
                            self,
                            rows.basis.as_ref().unwrap(),
                            log,
                            has_lookup.then(|| &q_pyrs[&log]),
                            false,
                            &mut startup,
                        )?;
                        (Some(rows), Some(handle))
                    } else {
                        (None, None)
                    };
                    chips.push(JointChip { log, rows, initial, suffix: E::one() });
                }
                Ok(JointState {
                    t_pyr,
                    q_pyrs,
                    chips,
                    point: Vec::with_capacity(input.t.len()),
                    gate_suffix: E::one(),
                    degree: input
                        .programs
                        .iter()
                        .map(|program| program.joint_degree())
                        .max()
                        .unwrap_or(1),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let initial_totals = startup.finish(self)?;
        for chip in states.iter_mut().flat_map(|state| &mut state.chips) {
            if let Some(handle) = chip.initial.take() {
                chip.rows
                    .as_mut()
                    .unwrap()
                    .track
                    .as_mut()
                    .unwrap()
                    .bind_initial(handle, &initial_totals);
            }
        }
        let tracks_setup = initial.elapsed();
        let height = inputs.iter().map(|input| input.t.len()).max().unwrap_or(0);
        let multiple = inputs.iter().map(|input| input.programs.len()).sum::<usize>() > 1;
        let mut round = RoundWorkspace::with_gate_stream(self, multiple)?;
        for idx in (0..height).rev() {
            let start = std::time::Instant::now();
            struct EnqueuedJoint {
                member: usize,
                gate_handles: Vec<Option<GateRoundHandle>>,
                track_handles: Vec<(Option<usize>, Option<usize>)>,
            }
            let mut collector = round.collector(idx).joint();
            let mut enqueued = Vec::with_capacity(inputs.len());
            for (member, (input, state)) in inputs.iter().zip(&mut states).enumerate() {
                if idx >= input.t.len() {
                    continue;
                }
                let mut gate_handles = Vec::with_capacity(state.chips.len());
                let mut track_handles = Vec::with_capacity(state.chips.len());
                for (i, chip) in state.chips.iter_mut().enumerate() {
                    if !owns(i) || idx >= chip.log {
                        gate_handles.push(None);
                        track_handles.push((None, None));
                        continue;
                    }
                    if chip.rows.is_none() {
                        let setup = std::time::Instant::now();
                        chip.rows =
                            Some(prepare_joint_chip(self, input, i, source(input.sources[i], i))?);
                        gate_setup += setup.elapsed();
                    }
                    let rows = chip.rows.as_mut().unwrap();
                    let msg_t = std::time::Instant::now();
                    let gh = match rows.gates.as_mut() {
                        Some(g) => Some(g.enqueue_round(
                            self,
                            rows.basis.as_ref().unwrap(),
                            &state.t_pyr,
                            idx,
                            input.t[idx],
                            &mut collector,
                        )?),
                        _ => None,
                    };
                    let th = match &rows.track {
                        Some(track) => {
                            let q_pyr = track.binding_col.map(|_| &state.q_pyrs[&chip.log]);
                            track.enqueue(
                                self,
                                rows.basis.as_ref().unwrap(),
                                idx,
                                q_pyr,
                                true,
                                &mut collector,
                            )?
                        }
                        None => (None, None),
                    };
                    messages += msg_t.elapsed();
                    gate_handles.push(gh);
                    track_handles.push(th);
                }
                enqueued.push(EnqueuedJoint { member, gate_handles, track_handles });
            }

            let msg_t = std::time::Instant::now();
            let mut mixed = Vec::new();
            let mut round_messages = Vec::with_capacity(enqueued.len());
            for mut ej in enqueued {
                let input = &inputs[ej.member];
                let state = &states[ej.member];
                let mut values = (0..=state.degree).map(|_| RoundValue::new()).collect::<Vec<_>>();
                for (i, chip) in state.chips.iter().enumerate() {
                    let rows = chip.rows.as_ref();
                    if let Some(handle) = &ej.gate_handles[i] {
                        rows.unwrap().gates.as_ref().unwrap().mix_message(
                            handle,
                            input.t[idx],
                            input.eta * state.gate_suffix,
                            &mut values,
                        );
                    }
                    if let Some(track) = rows.and_then(|rows| rows.track.as_ref()) {
                        let active = idx < chip.log;
                        let scale = auxiliary::row_normalization(
                            input.t.len(),
                            if active { chip.log } else { idx },
                        );
                        let (binding, count) = ej.track_handles[i];
                        if track.binding_col.is_some() {
                            let q = active.then(|| {
                                input.lookup_point[input.lookup_point.len() - chip.log + idx]
                            });
                            let scale = if active { scale * chip.suffix } else { scale };
                            mix_track(&mut values, binding, track.binding_before, scale, q);
                        }
                        if track.count_col.is_some() {
                            mix_track(
                                &mut values,
                                count,
                                track.count_before,
                                input.count_mix * scale,
                                None,
                            );
                        }
                    }
                }
                let start = mixed.len();
                mixed.extend(values);
                let range = start..mixed.len();
                for handle in ej.gate_handles.iter_mut().flatten() {
                    JitGateRows::keep_samples(handle, &mut mixed);
                }
                round_messages.push((ej, range));
            }
            let flat = round.finish(self, collector, mixed)?;
            messages += msg_t.elapsed();

            let values =
                round_messages.iter().map(|(_, range)| flat[range.clone()].to_vec()).collect();
            let r = accept(idx, values)?;
            for (ej, _) in round_messages {
                let state = &mut states[ej.member];
                let selector = inputs[ej.member].t[idx];
                let gates = state
                    .chips
                    .iter()
                    .zip(&ej.gate_handles)
                    .map(|(chip, handle)| {
                        handle.as_ref().map(|handle| {
                            chip.rows
                                .as_ref()
                                .unwrap()
                                .gates
                                .as_ref()
                                .unwrap()
                                .decode_message(handle, &flat, selector)
                        })
                    })
                    .collect::<Vec<_>>();
                let input = &inputs[ej.member];
                state.point.push(r);
                let fold = std::time::Instant::now();
                let mut folded = Vec::with_capacity(state.chips.len());
                for (_, (chip, gate)) in state
                    .chips
                    .iter_mut()
                    .zip(&gates)
                    .enumerate()
                    .filter(|(i, (chip, _))| owns(*i) && idx < chip.log)
                {
                    let rows = chip.rows.as_mut().unwrap();
                    let binding = rows.track.as_ref().is_some_and(|t| t.binding_col.is_some());
                    rows.queue_joint_fold(
                        self,
                        r,
                        gate.as_ref(),
                        idx + 1 == chip.log,
                        &mut folded,
                    )?;
                    if binding {
                        let q = input.lookup_point[input.lookup_point.len() - chip.log + idx];
                        chip.suffix *= r * q + (E::one() - r) * (E::one() - q);
                    }
                }
                crate::row_eval::basis::SourceBasis::fold_group(self, folded, r)?;
                row_folds += fold.elapsed();
                let t = input.t[idx];
                state.gate_suffix *= r * t + (E::one() - r) * (E::one() - t);
            }
            tracing::debug!(
                round = height - idx,
                members = inputs.len(),
                seconds = start.elapsed().as_secs_f64(),
                "CUDA joint group round"
            );
        }
        let endpoint = std::time::Instant::now();
        let mut results = Vec::with_capacity(inputs.len());
        for (input, mut state) in inputs.iter().zip(states) {
            state.point.reverse();
            let mut originals = vec![E::zero(); input.layout.sources];
            for ((i, chip), program) in state.chips.into_iter().enumerate().zip(input.programs) {
                if !owns(i) {
                    continue;
                }
                let source = source(input.sources[i], i);
                let h = chip.log;
                let u = &state.point[..h];
                if let Some(basis) = chip.rows.and_then(|rows| rows.basis).filter(|_| h != 0) {
                    let (m, p) = basis.read_final(self)?;
                    originals[input.layout.main_offsets[i]..][..program.main_width]
                        .copy_from_slice(&m);
                    if let Some(j) = input.prep_indices[i] {
                        originals[input.layout.prep_offsets[j]..][..program.prep_width]
                            .copy_from_slice(&p);
                    }
                } else {
                    let m = if program.main_width == 0 {
                        Vec::new()
                    } else if h == 0 && !matches!(source.main(), Rows::Resident(_)) {
                        (0..program.main_width)
                            .map(|c| E::from_base(source.at(0, RowVar::Source(Source::Main(c)))))
                            .collect()
                    } else {
                        self.dot_columns(source, 0..program.main_width, false, u)?
                    };
                    originals[input.layout.main_offsets[i]..][..program.main_width]
                        .copy_from_slice(&m);
                    if let Some(j) = input.prep_indices[i] {
                        let p = if program.prep_width == 0 {
                            Vec::new()
                        } else if h == 0 {
                            (0..program.prep_width)
                                .map(|c| {
                                    E::from_base(source.at(0, RowVar::Source(Source::Prep(c))))
                                })
                                .collect()
                        } else {
                            self.dot_columns(source, 0..program.prep_width, true, u)?
                        };
                        originals[input.layout.prep_offsets[j]..][..program.prep_width]
                            .copy_from_slice(&p);
                    }
                }
            }
            results.push(originals);
        }
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_JOINT_PHASES members={} tracks_setup_ms={} gate_setup_ms={} messages_ms={} row_folds_ms={} endpoint_ms={}",
                inputs.len(), tracks_setup.as_millis(), gate_setup.as_millis(), messages.as_millis(),
                row_folds.as_millis(), endpoint.elapsed().as_millis());
        }
        Ok(results)
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Term {
    pub(crate) column: u32,
    pub(crate) weight: E,
}
const _: () = assert!(size_of::<Term>() == 24 && align_of::<Term>() == 4);

#[derive(Clone, Copy)]
#[repr(C)]
struct AffineColumn {
    values: usize,
    first: u32,
    end: u32,
    before: F,
    after: F,
    stride: u32,
}

pub(crate) fn retain_native_projection(source: &NativeSource<E>) -> bool {
    let terms = source.forms.iter().map(|form| form.terms.len()).sum::<usize>();
    source.layout.log_height >= 17 && terms >= 3 * source.forms.len()
}

pub(crate) struct NativeProjectionSplit {
    order: Vec<usize>,
    columns: Vec<u32>,
    base: usize,
}

impl NativeProjectionSplit {
    // A single fingerprint lets sites share projections within one source
    // and challenge. Each occurrence keeps its own multiplicity.
    fn local(forms: &[Affine<E>]) -> Option<Self> {
        let mut order = Vec::new();
        let mut columns = vec![0; forms.len()];
        let mut seen = HashMap::new();
        let is_base = |x: &E| {
            let limbs: &[F] = x.as_base_slice();
            limbs[1..].iter().all(|limb| limb.is_zero())
        };
        for (i, form) in forms.iter().enumerate().step_by(2) {
            if is_base(&form.constant) && form.terms.iter().all(|(_, weight)| is_base(weight)) {
                columns[i] = *seen.entry(form).or_insert_with(|| {
                    let slot = order.len() as u32;
                    order.push(i);
                    BASIS_FACTOR | slot
                });
            }
        }
        let base = order.len();
        if base == 0 {
            return None;
        }
        seen.clear();
        for (i, form) in forms.iter().enumerate() {
            if columns[i] & BASIS_FACTOR == 0 {
                columns[i] = *seen.entry(form).or_insert_with(|| {
                    let slot = (order.len() - base) as u32;
                    order.push(i);
                    slot
                });
            }
        }
        Some(Self { order, columns, base })
    }

    pub(crate) fn new(source: &NativeSource<E>) -> Option<Self> {
        // Cheap signed occurrence multiplicities can be lifted from the Main
        // basis in the row rounds. The writer only needs their base values.
        let mut short = Vec::new();
        let mut columns = vec![0; source.forms.len()];
        let mut base_columns = HashMap::new();
        for site in &source.sites {
            if !matches!(site.numerator, NativeNumerator::Affine) {
                continue;
            }
            let index = site.factors.start;
            let form = &source.forms[index];
            let constant: &[F] = form.constant.as_base_slice();
            if form.terms.len() <= 4
                && constant[1..].iter().all(|limb| limb.is_zero())
                && form.terms.iter().all(|&(var, weight)| {
                    matches!(var, RowVar::Source(Source::Main(_)))
                        && (weight == E::one() || weight == -E::one())
                })
            {
                let column = *base_columns.entry(form).or_insert_with(|| {
                    let column = short.len() as u32;
                    short.push(index);
                    column
                });
                columns[index] = BASIS_FACTOR | column;
            }
        }
        if short.is_empty() {
            return None;
        }
        let base = short.len();
        // Two high-limb range checks use exactly the same wide-add multiplicity.
        // Equal affine forms project and fold identically at every challenge.
        // Keep site indices and the counted population of each occurrence intact.
        let mut extension_columns = HashMap::new();
        for (form, column) in columns.iter_mut().enumerate() {
            if *column & BASIS_FACTOR == 0 {
                *column = *extension_columns.entry(&source.forms[form]).or_insert_with(|| {
                    let index = (short.len() - base) as u32;
                    short.push(form);
                    index
                });
            }
        }
        Some(Self { order: short, columns, base })
    }

    pub(crate) fn retained_width(&self) -> usize {
        self.order.len() - self.base
    }
}

fn packed_stride(width: usize, row: usize) -> u32 {
    if width == 0 {
        prover_core::engine::raw::BIT_PLANE_STRIDE | (row % 32) as u32
    } else {
        1 | if width == 4 { 0 } else { (width as u32) << 30 }
    }
}

pub(crate) enum PackedColumn<'a> {
    Host(&'a [u8], usize),
    Device(*const u8, usize, usize),
    IndexLimb(u32, bool),
}

pub(crate) struct Projection<K = RowVar> {
    vars: Vec<K>,
    spans: Vec<Range<usize>>,
    program: Arc<ProjectionProgram>,
    term_start: usize,
    offset_start: usize,
    constant_start: usize,
    width: usize,
    upload: RefCell<Option<HostUpload<(Vec<u8>, Vec<AffineColumn>), Lease>>>,
}

struct ProjectionProgram {
    terms: DeviceAllocation<Term>,
    offsets: DeviceAllocation<u32>,
    constants: DeviceAllocation<E>,
}

#[derive(Default)]
struct ProjectionBuilder {
    terms: Vec<Term>,
    offsets: Vec<u32>,
    constants: Vec<E>,
}

struct ProjectionLayout<K> {
    vars: Vec<K>,
    spans: Vec<Range<usize>>,
    term_start: usize,
    offset_start: usize,
    constant_start: usize,
    width: usize,
}

impl ProjectionBuilder {
    fn append<'a, K: Copy + Ord + 'a>(
        &mut self,
        forms: impl Iterator<Item = (E, &'a [(K, E)])>,
        extent: impl Fn(K) -> Range<usize>,
    ) -> ProjectionLayout<K> {
        let forms = forms.collect::<Vec<_>>();
        let vars = forms
            .iter()
            .flat_map(|(_, terms)| terms.iter().map(|&(v, _)| v))
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect::<Vec<_>>();
        let term_start = self.terms.len();
        let offset_start = self.offsets.len();
        let constant_start = self.constants.len();
        self.offsets.push(0);
        for (constant, inputs) in forms {
            self.constants.push(constant);
            self.terms.extend(inputs.iter().map(|&(var, weight)| Term {
                column: vars.binary_search(&var).unwrap() as u32,
                weight,
            }));
            self.offsets.push((self.terms.len() - term_start) as u32);
        }
        let spans = vars.iter().map(|&v| extent(v)).collect();
        ProjectionLayout {
            vars,
            spans,
            term_start,
            offset_start,
            constant_start,
            width: self.constants.len() - constant_start,
        }
    }
}

impl<K> ProjectionLayout<K> {
    fn bind(self, program: Arc<ProjectionProgram>) -> Projection<K> {
        let Self { vars, spans, term_start, offset_start, constant_start, width } = self;
        Projection {
            vars,
            spans,
            program,
            term_start,
            offset_start,
            constant_start,
            width,
            upload: RefCell::new(None),
        }
    }
}

impl Projection {
    fn new(
        d: &Terminal<'_>,
        source: RowSources<'_, F, crate::device::CudaResident>,
        forms: &[Affine<E>],
    ) -> Result<Self, &'static str> {
        Self::compile(d, forms.iter().map(|f| (f.constant, f.terms.as_slice())), |v| {
            source.extent(v)
        })
    }
}

impl<K: Copy + Ord + Send + Sync> Projection<K> {
    pub(crate) fn bounds(&self, rows: usize) -> (usize, usize) {
        (
            self.spans.iter().filter(|s| !s.is_empty()).map(|s| s.start).min().unwrap_or(rows),
            self.spans.iter().map(|s| s.end).max().unwrap_or(0),
        )
    }

    pub(crate) fn compile<'a>(
        d: &Terminal<'_>,
        forms: impl Iterator<Item = (E, &'a [(K, E)])>,
        extent: impl Fn(K) -> Range<usize>,
    ) -> Result<Self, &'static str>
    where
        K: 'a,
    {
        let mut builder = ProjectionBuilder::default();
        let layout = builder.append(forms, extent);
        Ok(layout.bind(Arc::new(ProjectionProgram {
            terms: d.upload(builder.terms)?,
            offsets: d.upload(builder.offsets)?,
            constants: d.upload(builder.constants)?,
        })))
    }

    pub(crate) fn source_width(&self) -> usize {
        self.vars.len()
    }
    fn width(&self) -> usize {
        self.width
    }
    fn bytes_per_row(&self) -> usize {
        self.vars.len() * 4 + self.width() * 40 + 80
    }

    fn project_split<'r>(
        &self,
        d: &Terminal<'_>,
        rows: Range<usize>,
        read: impl Fn(usize, K) -> F + Copy + Sync,
        narrow: impl Fn(K) -> Option<PackedColumn<'r>>,
        base: usize,
    ) -> Result<DeviceTile, &'static str> {
        self.project_columns(d, rows, read, narrow, base, None)
    }

    fn project_columns<'r>(
        &self,
        d: &Terminal<'_>,
        rows: Range<usize>,
        read: impl Fn(usize, K) -> F + Copy + Sync,
        narrow: impl Fn(K) -> Option<PackedColumn<'r>>,
        base: usize,
        slabs: Option<&mut PinnedSlabPool>,
    ) -> Result<DeviceTile, &'static str> {
        let len = rows.len();
        let mut bytes = 0;
        let mut inputs = Vec::with_capacity(self.vars.len());
        let mut host_columns = Vec::new();
        let mut columns = self
            .vars
            .iter()
            .zip(&self.spans)
            .enumerate()
            .map(|(column, (&var, span))| {
                let first = span.start.clamp(rows.start, rows.end);
                let end = span.end.clamp(first, rows.end);
                let before = if first > rows.start { read(rows.start, var) } else { F::zero() };
                let after = if end < rows.end { read(end, var) } else { F::zero() };
                let packed = narrow(var);
                if let Some(PackedColumn::IndexLimb(origin, high)) = packed {
                    return AffineColumn {
                        values: origin as usize + first,
                        first: (first - rows.start) as u32,
                        end: (end - rows.start) as u32,
                        before,
                        after,
                        stride: (3 << 30) | u32::from(high),
                    };
                }
                use prover_core::engine::raw::{plane_bytes, plane_start};
                let (values, width, source_row) = match packed {
                    Some(PackedColumn::Device(ptr, width, origin)) => {
                        // The ready scope still owns this allocation; the
                        // numerical window borrows only its active row span.
                        let row = first.saturating_sub(origin);
                        (ptr.wrapping_add(plane_start(width, row)) as usize, width, row)
                    }
                    packed => {
                        let packed = packed.map(|p| match p {
                            PackedColumn::Host(data, width) => (data, width),
                            _ => unreachable!(),
                        });
                        let width = packed.map_or(size_of::<F>(), |(_, width)| width);
                        let offset = (bytes + 3) & !3;
                        let gap = offset - bytes;
                        let source_bytes = if end == first {
                            0
                        } else {
                            plane_bytes(width, end) - plane_start(width, first)
                        };
                        bytes = offset + source_bytes;
                        inputs.push((var, first, source_bytes, gap, packed));
                        host_columns.push(column);
                        (offset, width, first)
                    }
                };
                let stride = packed_stride(width, source_row);
                AffineColumn {
                    values,
                    first: (first - rows.start) as u32,
                    end: (end - rows.start) as u32,
                    before,
                    after,
                    stride,
                }
            })
            .collect::<Vec<_>>();
        let storage = (bytes != 0 || slabs.is_none())
            .then(|| {
                d.reserve(
                    bytes
                        + usize::from(slabs.is_none()) * columns.len() * size_of::<AffineColumn>(),
                    "CUDA affine source window",
                )
            })
            .transpose()?;
        let mut values = vec![0u8; bytes];
        let mut remaining = values.as_mut_slice();
        let work = inputs
            .into_iter()
            .map(|(var, first, n, gap, packed)| {
                let (out, rest) = std::mem::take(&mut remaining).split_at_mut(gap + n);
                remaining = rest;
                (var, first, &mut out[gap..], packed)
            })
            .collect::<Vec<_>>();
        let fill = |(var, first, values, packed): (K, usize, &mut [u8], Option<(&[u8], usize)>)| {
            if values.is_empty() {
                return;
            }
            if let Some((data, width)) = packed {
                let offset = prover_core::engine::raw::plane_start(width, first);
                values.copy_from_slice(&data[offset..offset + values.len()]);
            } else {
                for (i, bytes) in values.chunks_exact_mut(4).enumerate() {
                    let value: [u8; 4] = prover_core::engine::raw::val_to_raw(read(first + i, var));
                    bytes.copy_from_slice(&value);
                }
            }
        };
        if bytes >= 1 << 18 {
            work.into_par_iter().for_each(fill);
        } else {
            work.into_iter().for_each(fill);
        }
        let raw = d.alloc::<u8>(values.len())?;
        for i in host_columns {
            columns[i].values = raw.as_ptr().wrapping_add(columns[i].values) as usize;
        }
        let descriptors = d.alloc(columns.len())?;
        let upload = if let Some(slabs) = slabs {
            slabs.upload(&descriptors, &columns)?;
            if values.is_empty() {
                None
            } else if let Some(mut dma) = d.pool.staging() {
                for (tile, source) in values.chunks(STAGING_TILE_BYTES).enumerate() {
                    dma.upload(&raw, tile * STAGING_TILE_BYTES, source.len(), d.stream, |out| {
                        out.copy_from_slice(source)
                    })
                    .map_err(|_| "CUDA terminal source staging")?;
                }
                None
            } else {
                // A caller without the prepared ring still owns the bulk rows
                // through their transfer. Descriptors always use the slabs.
                let mut upload = HostUpload::new(values, storage.unwrap(), d.stream, d.pool);
                unsafe { raw.enqueue_copy_from_host(&upload.source) }
                    .map_err(|_| "CUDA terminal source upload")?;
                upload.record_dma().map_err(|_| "CUDA terminal source event")?;
                upload.complete().map_err(|_| "CUDA terminal source retirement")?;
                None
            }
        } else {
            let upload = HostUpload::new((values, columns), storage.unwrap(), d.stream, d.pool);
            unsafe {
                raw.enqueue_copy_from_host(&upload.source.0)
                    .map_err(|_| "CUDA terminal source upload")?;
                descriptors
                    .enqueue_copy_from_host(&upload.source.1)
                    .map_err(|_| "CUDA affine descriptors upload")?;
            }
            Some(upload)
        };
        let upload = upload
            .map(|mut upload| {
                upload.record_dma().map_err(|_| "CUDA projection upload event")?;
                Ok(upload)
            })
            .transpose()?;
        let out =
            DeviceTile { base: d.alloc(len * base)?, ext: d.alloc(len * (self.width() - base))? };
        cuda_check(unsafe {
            terminal_native_affine_cuda(
                descriptors.as_ptr().cast(),
                self.program.terms.as_ptr().wrapping_add(self.term_start).cast(),
                self.program.offsets.as_ptr().wrapping_add(self.offset_start),
                self.program.constants.as_ptr().wrapping_add(self.constant_start).cast(),
                out.base.as_mut_ptr().cast(),
                out.ext.as_mut_ptr().cast(),
                len as u32,
                self.width() as u32,
                base as u32,
                d.stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA terminal affine projection")?;
        if let Some(previous) = self.upload.replace(upload) {
            previous.complete().map_err(|_| "CUDA terminal projection upload retirement")?;
        }
        tracing::trace!(
            rows = len,
            h2d_bytes = bytes,
            base_cols = base,
            ext_cols = self.width() - base,
            "CUDA affine window"
        );
        Ok(out)
    }
}

fn denominator_for(site: &SiteLeaves<'_, F, E, crate::device::CudaResident>) -> Affine<E> {
    Affine { constant: site.constant, terms: site.denominators.clone() }
}

fn finite_tuple(
    site: &SiteLeaves<'_, F, E, crate::device::CudaResident>,
) -> Option<(u32, Vec<Affine<E>>)> {
    let finite = site.finite.as_ref()?;
    let mapping = u32::from(finite.mapping?.projection);
    let forms = finite
        .inputs
        .iter()
        .map(|f| Affine {
            constant: E::from_base(f.constant),
            terms: f.terms.iter().map(|&(v, x)| (v, E::from_base(x))).collect(),
        })
        .collect();
    Some((mapping, forms))
}

fn local_auxiliary_sites(layout: &SourceLayout, forms: usize) -> Vec<AuxiliarySite> {
    (0..forms)
        .step_by(layout.fingerprints() + 1)
        .map(|offset| AuxiliarySite {
            offset: offset as u32,
            kind: 0,
            activation: 0,
            negative: 0,
            maximum: 0,
        })
        .collect()
}

fn auxiliary_batches(layout: &SourceLayout, sites: &[AuxiliarySite]) -> Vec<AuxiliaryBatch> {
    let first = layout.sites().start;
    let mut counted = vec![false; sites.len()];
    layout
        .batches
        .iter()
        .map(|batch| {
            let range = batch.sites.start - first..batch.sites.end - first;
            let count_sites = range.clone().enumerate().fold(0, |mask, (i, site)| {
                if sites[site].maximum != 0 && !std::mem::replace(&mut counted[site], true) {
                    mask | (1 << i)
                } else {
                    mask
                }
            });
            AuxiliaryBatch {
                first: range.start as u32,
                count: range.len() as u32,
                fingerprint: batch.fingerprints.start as u32,
                fingerprints: batch.fingerprints.len() as u32,
                count_sites,
            }
        })
        .collect()
}

// Consecutive degree-five batch columns with the same round kernel keep their
// original inverse and partial-output positions.
fn auxiliary_round_bands(
    sites: &[AuxiliarySite],
    batches: &[AuxiliaryBatch],
    minus_one_prefix: usize,
    local_forms: Option<&[Affine<E>]>,
) -> Vec<(Range<u32>, u8)> {
    let mut bands: Vec<(Range<u32>, u8)> = Vec::new();
    for (index, batch) in batches.iter().enumerate() {
        let first = batch.first as usize;
        let affine = if matches!(batch.count, 2 | 4)
            && batch.fingerprints == 1
            && batch.count_sites == 0
            && sites[first..first + batch.count as usize].iter().all(|site| site.kind == 0)
        {
            // Constant affine forms stay constant through every fold. Bit 7
            // requires an independently validated XOR prefix or four exact
            // constant numerators, never just values seen on the raw rows.
            if batch.count == 4
                && (first + 4 <= minus_one_prefix
                    || local_forms.is_some_and(|forms| {
                        sites[first..first + 4].iter().all(|site| {
                            let form = &forms[site.offset as usize];
                            form.terms.is_empty() && form.constant == -E::one()
                        })
                    }))
            {
                0x84
            } else {
                batch.count as u8
            }
        } else {
            0
        };
        if let Some((range, _)) = bands.last_mut().filter(|(_, previous)| *previous == affine) {
            range.end += 1;
        } else {
            bands.push((index as u32..index as u32 + 1, affine));
        }
    }
    bands
}

/// Committed data may borrow a resident coefficient view. Keep this owner
/// until the last PCS query and let sumcheck allocate its own folded inputs.
pub struct AuxiliaryColumns {
    pub(crate) matrix: Arc<MatrixStorage<E>>,
    pub(crate) sums: Vec<E>,
    pub(crate) counts: Vec<u64>,
    pub(crate) host_backing: Option<Arc<Lease>>,
    descriptors: Option<(DeviceAllocation<AuxiliarySite>, DeviceAllocation<AuxiliaryBatch>)>,
    pub(crate) round_bands: Vec<(Range<u32>, u8)>,
    pub(crate) projected: Mutex<Option<ProjectedAuxiliary>>,
}

impl AuxiliaryColumns {
    pub(crate) fn descriptors(&self) -> (*const AuxiliarySite, *const AuxiliaryBatch) {
        let (sites, batches) =
            self.descriptors.as_ref().expect("lookup round descriptors on the assigned device");
        (sites.as_ptr(), batches.as_ptr())
    }

    /// PCS needs the coefficients on both ranks. Only the row owner needs round descriptors.
    pub(crate) fn commitment_replica(
        &self,
        matrix: Arc<MatrixStorage<E>>,
        d: &Terminal<'_>,
        rows: Option<(&SourceLayout, usize)>,
    ) -> Result<Self, &'static str> {
        let mut round_bands = Vec::new();
        let descriptors = rows
            .map(|(layout, forms)| {
                let sites = local_auxiliary_sites(layout, forms);
                let batches = auxiliary_batches(layout, &sites);
                round_bands = auxiliary_round_bands(&sites, &batches, 0, None);
                Ok::<_, &'static str>((d.upload(sites)?, d.upload(batches)?))
            })
            .transpose()?;
        Ok(Self {
            matrix,
            sums: self.sums.clone(),
            counts: self.counts.clone(),
            host_backing: self.host_backing.clone(),
            descriptors,
            round_bands,
            projected: Mutex::new(None),
        })
    }
}

pub(crate) struct ProjectedAuxiliary {
    pub(crate) data: DeviceAllocation<E>,
    pub(crate) columns: Option<Arc<DeviceAllocation<u32>>>,
    pub(crate) width: usize,
    pub(crate) stored: usize,
    pub(crate) stride: usize,
}

pub(crate) struct XorAuxiliary {
    provider_rank: usize,
    domains: [prover_core::ir::air::FiniteLookupNamespace; 3],
    inverses: Vec<E>,
}

struct XorAuxiliaryRows<'a> {
    dictionary: &'a DeviceAllocation<E>,
    compression: Option<XorCompression>,
    stored: usize,
}

struct XorCompression {
    main: Arc<cuda_kernels::matrix::PackedMatrix<F>>,
    addresses: DeviceAllocation<[u32; 3]>,
    bytes: DeviceAllocation<XorByte>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct XorByte {
    columns: [u32; 3],
    shift: u32,
}

struct XorRecipe {
    nodes: Vec<Node<E>>,
    widths: Vec<u8>,
    inputs: Vec<[usize; 3]>,
    addresses: Vec<[u32; 3]>,
    bytes: Vec<XorByte>,
}

impl XorRecipe {
    fn get(program: &Program<E>, widths: &[u8], inputs: Vec<[usize; 3]>) -> Option<Arc<Self>> {
        const AFFINE_BYTE: u32 = 1 << 30;
        static RECIPES: Mutex<Vec<Arc<XorRecipe>>> = Mutex::new(Vec::new());

        let mut cache = RECIPES.lock().unwrap();
        if let Some(recipe) = cache
            .iter()
            .find(|r| r.nodes == program.nodes && r.widths == widths && r.inputs == inputs)
        {
            return Some(Arc::clone(recipe));
        }
        let mut values = Vec::new();
        program.evaluate(|_| E::zero(), |_| E::zero(), &mut values);
        let mut bytes = Vec::new();
        let mut recipes = BTreeMap::new();
        let mut byte = |id: usize| match program.nodes[id] {
            Node::Source(Source::Main(col)) if widths[col] == 1 => Some(col as u32),
            Node::Constant(value) => {
                let limbs: &[F] = value.as_base_slice();
                let low = limbs[0].as_canonical_u32();
                (low <= 255 && limbs[1..].iter().all(|x| x.is_zero())).then_some(BASIS_FACTOR | low)
            }
            _ => {
                if let Some(&code) = recipes.get(&id) {
                    return Some(code);
                }
                let form = program.affine_with_values(&[(id, E::one())], &values).as_base::<F>();
                if form.terms.len() != 3 || !form.constant.is_zero() {
                    return None;
                }
                let (shift, weights) = [4, 7].into_iter().find_map(|shift| {
                    let inv = F::from_canonical_u32(1 << shift).inverse();
                    let weights = [inv, -inv, F::from_canonical_u32(1 << (8 - shift))];
                    form.terms
                        .iter()
                        .all(|&(_, w)| weights.contains(&w))
                        .then_some((shift, weights))
                })?;
                let mut recipe = XorByte { columns: [u32::MAX; 3], shift };
                for &(var, weight) in &form.terms {
                    let RowVar::Source(Source::Main(column)) = var else { return None };
                    if widths[column] != 1 {
                        return None;
                    }
                    recipe.columns[weights.iter().position(|&w| w == weight)?] = column as u32;
                }
                if recipe.columns.contains(&u32::MAX) {
                    return None;
                }
                let code = AFFINE_BYTE | bytes.len() as u32;
                recipes.insert(id, code);
                bytes.push(recipe);
                Some(code)
            }
        };
        let addresses = inputs
            .iter()
            .map(|&[a, b, projection]| Some([byte(a)?, byte(b)?, projection as u32]))
            .collect::<Option<Vec<_>>>()?;
        let recipe = Arc::new(Self {
            nodes: program.nodes.clone(),
            widths: widths.to_vec(),
            inputs,
            addresses,
            bytes,
        });
        cache.push(Arc::clone(&recipe));
        Some(recipe)
    }
}

impl XorAuxiliary {
    pub(crate) fn new(
        writes: &[LocalAuxiliaryWrite<'_, crate::device::CudaResident>],
        programs: &[Program<E>],
    ) -> Result<Option<Self>, &'static str> {
        let Some(&(layout, forms, rows)) =
            writes.iter().find(|(layout, _, _)| programs[layout.rank].provider.is_some())
        else {
            return Ok(None);
        };
        let program = &programs[layout.rank];
        let provider = program.provider.as_ref().unwrap();
        let Ok(domains) = provider.namespaces.as_slice().try_into() else { return Ok(None) };
        if provider.entries != XOR_ENTRIES || forms.len() != 2 * XOR_PROVIDER_WIDTH
            || layout.width() != XOR_PROVIDER_WIDTH / 4 || (1 << layout.log_height) * XOR_PROVIDER_WIDTH != XOR_ENTRIES
            || !program.lookups.iter().zip(&program.finite).enumerate().all(|(site, (lookup, finite))| {
                lookup.send && matches!(program.nodes[lookup.multiplicity], Node::Source(Source::Main(c)) if c == site)
                    && finite.as_ref().is_some_and(|finite| finite.namespace == provider.namespaces[site % 3]
                        && finite.mapping == Some(FiniteLookupMapping { projection: (site % 3) as u8 }))
            })
        { return Ok(None); }
        let mut inverses = (0..XOR_ENTRIES)
            .into_par_iter()
            .map(|index| {
                let form = &forms[2 * (index % XOR_PROVIDER_WIDTH) + 1];
                let row = index / XOR_PROVIDER_WIDTH;
                form.evaluate_base(|var| rows.at(row, var))
            })
            .collect::<Vec<_>>();
        inverses.par_chunks_mut(4096).try_for_each(|chunk| {
            if chunk.iter().any(|x| x.is_zero()) {
                return Err("CUDA XOR lookup pole");
            }
            let reciprocals = p3_field::batch_multiplicative_inverse(chunk);
            chunk.copy_from_slice(&reciprocals);
            Ok(())
        })?;
        Ok(Some(Self { provider_rank: layout.rank, domains, inverses }))
    }

    pub(crate) fn upload(
        &self,
        device: &Terminal<'_>,
    ) -> Result<DeviceAllocation<E>, &'static str> {
        DeviceAllocation::from_host_staged(&self.inverses, device.stream, device.pool)
            .map_err(|_| "upload recursive XOR reciprocals")
    }

    pub(crate) fn writes_locally(&self, layout: &SourceLayout, forms: &[Affine<E>]) -> bool {
        layout.rank == self.provider_rank
            || (forms.len() == 2 * (XOR_SITES + 1) && layout.width() == XOR_SITES / 4 + 1)
    }

    pub(crate) fn write(
        &self,
        device: &Terminal<'_>,
        layout: &SourceLayout,
        forms: &[Affine<E>],
        rows: RowSources<'_, F, crate::device::CudaResident>,
        program: &Program<E>,
        resident_bytes: usize,
        dictionary: &DeviceAllocation<E>,
    ) -> Result<Option<AuxiliaryColumns>, &'static str> {
        let (forms, base, compression, stored) = if layout.rank == self.provider_rank {
            let m = forms.iter().step_by(2).collect::<Vec<_>>();
            let base = m.len();
            (m, base, None, 1 << layout.log_height)
        } else {
            if !self.writes_locally(layout, forms) {
                return Ok(None);
            }
            let Rows::Resident(main) = rows.main() else { return Ok(None) };
            let inputs = program.finite.get(..XOR_SITES).and_then(|sites| {
                sites
                    .iter()
                    .enumerate()
                    .map(|(site, finite)| {
                        let finite = finite.as_ref()?;
                        let FiniteLookupMapping { projection } = finite.mapping?;
                        let m = &forms[2 * site];
                        if m.constant != -E::one()
                            || !m.terms.is_empty()
                            || self.domains.get(projection as usize) != Some(&finite.namespace)
                        {
                            return None;
                        }
                        Some([finite.values[0], finite.values[1], projection as usize])
                    })
                    .collect::<Option<Vec<_>>>()
            });
            let Some(recipe) =
                inputs.and_then(|inputs| XorRecipe::get(program, &main.widths, inputs))
            else {
                return Ok(None);
            };
            let compression = XorCompression {
                main: Terminal::original(main),
                addresses: device.upload(&recipe.addresses)?,
                bytes: device.upload(&recipe.bytes)?,
            };
            (
                forms[2 * XOR_SITES..].iter().collect(),
                0,
                Some(compression),
                rows.main().extent().end,
            )
        };
        let witness = XorAuxiliaryRows { dictionary, compression, stored };
        let projection = Projection::compile(
            device,
            forms.iter().map(|form| (form.constant, form.terms.as_slice())),
            |var| rows.extent(var),
        )?;
        let sites = (0..layout.sites().len())
            .map(|site| AuxiliarySite {
                offset: 2 * site as u32,
                kind: 0,
                activation: 0,
                negative: 0,
                maximum: 0,
            })
            .collect();
        device
            .write_auxiliary(
                layout,
                sites,
                projection,
                |row, var| rows.at(row, var),
                |var| device.packed_column(rows, var),
                resident_bytes,
                false,
                None,
                Some((witness, base)),
                None,
            )
            .map(Some)
    }
}

/// Mutable row state is separate from the backing borrowed by Compact.
pub(crate) fn dense_auxiliary_view(ptr: *const E, rows: usize) -> MatrixRead {
    MatrixRead {
        ptr: ptr.cast(),
        stride: rows as u32,
        row_origin: 0,
        active_rows: rows as u32,
        packed: ptr::null(),
    }
}

impl Terminal<'_> {
    pub(crate) fn write_local_auxiliary(
        &self,
        layout: &SourceLayout,
        forms: &[Affine<E>],
        rows: RowSources<'_, F, crate::device::CudaResident>,
        resident_bytes: usize,
    ) -> Result<AuxiliaryColumns, &'static str> {
        // Only the writer uses this map. Later rounds still consume the
        // original affine forms and the folded basis, without retaining tiles.
        let split =
            if layout.fingerprints() == 1 { NativeProjectionSplit::local(forms) } else { None };
        let count = split.as_ref().map_or(forms.len(), |p| p.order.len());
        let projection = Projection::compile(
            self,
            (0..count).map(|i| {
                let form = &forms[split.as_ref().map_or(i, |p| p.order[i])];
                (form.constant, form.terms.as_slice())
            }),
            |v| rows.extent(v),
        )?;
        let sites = local_auxiliary_sites(layout, forms.len());
        self.write_auxiliary(
            layout,
            sites,
            projection,
            |row, var| rows.at(row, var),
            |var| self.packed_column(rows, var),
            resident_bytes,
            false,
            split,
            None,
            Some(forms),
        )
    }

    pub(crate) fn write_native_auxiliary(
        &self,
        source: &NativeSource<E>,
        rows: RowSources<'_, F, crate::device::CudaResident>,
        resident_bytes: usize,
    ) -> Result<AuxiliaryColumns, &'static str> {
        let retain = retain_native_projection(source);
        let split = retain.then(|| NativeProjectionSplit::new(source)).flatten();
        let projected = split.as_ref().map_or(source.forms.len(), |plan| plan.order.len());
        let projection = Projection::compile(
            self,
            (0..projected).map(|i| {
                let form = &source.forms[split.as_ref().map_or(i, |plan| plan.order[i])];
                (form.constant, form.terms.as_slice())
            }),
            |v| rows.extent(v),
        )?;
        let sites = source
            .sites
            .iter()
            .map(|site| {
                let (kind, activation, negative) = match site.numerator {
                    NativeNumerator::Affine => (0, 0, false),
                    NativeNumerator::Active { activation, negative } => (1, activation, negative),
                    NativeNumerator::Pair => (3, 1, false),
                };
                AuxiliarySite {
                    offset: site.factors.start as u32,
                    kind,
                    activation: activation as u32,
                    negative: u32::from(negative),
                    maximum: site.counted.map_or(0, |(_, maximum)| maximum as u32),
                }
            })
            .collect();
        // These affine forms are projected for the inverse writer anyway.
        // Retain the costly large projections for the row rounds when resident.
        self.write_auxiliary(
            &source.layout,
            sites,
            projection,
            |row, var| rows.at(row, var),
            |var| self.packed_column(rows, var),
            resident_bytes,
            retain,
            split,
            None,
            None,
        )
    }

    fn write_auxiliary<'r, K: Copy + Ord + Send + Sync>(
        &self,
        layout: &SourceLayout,
        plan: Vec<AuxiliarySite>,
        projection: Projection<K>,
        read: impl Fn(usize, K) -> F + Copy + Sync,
        narrow: impl Fn(K) -> Option<PackedColumn<'r>>,
        resident_bytes: usize,
        retain_projection: bool,
        split: Option<NativeProjectionSplit>,
        xor: Option<(XorAuxiliaryRows<'_>, usize)>,
        local_forms: Option<&[Affine<E>]>,
    ) -> Result<AuxiliaryColumns, &'static str> {
        let height = 1 << layout.log_height;
        let width = layout.width();
        let stored =
            xor.as_ref().map_or_else(|| projection.bounds(height).1, |(xor, _)| xor.stored);
        let padding = height - stored;
        let batches = auxiliary_batches(layout, &plan);
        // XorAuxiliary::write checks both the constant and empty term list
        // before constructing a compression recipe. Provider rows are distinct.
        let minus_one_prefix =
            if xor.as_ref().is_some_and(|(x, _)| x.compression.is_some()) { XOR_SITES } else { 0 };
        let round_bands = auxiliary_round_bands(&plan, &batches, minus_one_prefix, local_forms);
        let colors = batches.iter().map(|b| b.fingerprints as usize).max().unwrap();
        let plain = colors == 1
            && plan.iter().all(|site| site.kind == 0)
            && batches.iter().all(|batch| {
                batch.fingerprints == 1 && batch.count_sites == 0 && (1..=4).contains(&batch.count)
            });
        let plan_len = plan.len();
        let count_words = if batches.iter().any(|b| b.count_sites != 0) { plan_len } else { 0 };
        let sites = self.upload(plan)?;
        let device_batches = self.upload(batches)?;
        let available = self
            .pool
            .fast_available_bytes()
            .map_err(|_| "CUDA auxiliary capacity")?
            .min(self.bytes)
            .saturating_sub((count_words + 2) * size_of::<u64>());
        let rows = stored + usize::from(padding != 0);
        let backing = rows * width * size_of::<E>();
        let per_row = projection.bytes_per_row() + width * size_of::<E>();
        let limit = resident_bytes.min(available.saturating_sub(per_row * 512));
        let resident = backing <= limit;
        let base_width = xor
            .as_ref()
            .map_or_else(|| split.as_ref().map_or(0, |plan| plan.base), |(_, base)| *base);
        let projected_width = projection.width() - base_width;
        let projected_bytes = rows * projected_width * size_of::<E>();
        let retain = retain_projection && backing + projected_bytes <= limit;
        let direct = retain
            && backing + projected_bytes + rows * base_width * size_of::<F>() <= available
            && projection.vars.iter().zip(&projection.spans).all(|(&v, span)| {
                span.len() <= 1
                    || matches!(
                        narrow(v),
                        Some(PackedColumn::Device(..) | PackedColumn::IndexLimb(..))
                    )
            });
        let matrix = |values, len| DeviceCompressedMatrixConcrete {
            values,
            log_n: layout.log_height,
            truly_height: len,
            num_poly: projected_width,
            gpu_mem_height: len,
            no_pad: true,
        };
        let full = direct
            .then(|| {
                projection
                    .project_split(self, 0..rows, read, &narrow, base_width)
                    .map(|t| (t.base, matrix(t.ext, rows)))
            })
            .transpose()?;
        let column_map = split.map(|plan| self.upload(plan.columns).map(Arc::new)).transpose()?;
        let projected =
            (retain && !direct).then(|| self.alloc::<E>(rows * projected_width)).transpose()?;
        let host = if resident {
            None
        } else {
            Some(Arc::new(self.reserve(backing, "CUDA auxiliary coefficient backing")?))
        };
        let mut builder = MatrixBuilder::<E>::new(
            height,
            stored,
            width,
            resident,
            self.stream.clone(),
            self.pool,
        );
        let cache_bytes = if retain { projected_bytes } else { 0 };
        let tile = if direct && resident {
            rows
        } else {
            ((available - if resident { backing } else { 0 } - cache_bytes) / per_row).min(1 << 18)
        };
        if tile == 0 {
            return Err("CUDA auxiliary witness tile capacity");
        }
        let lanes = width * colors;
        let sum_len = rows.div_ceil(tile) * lanes;
        let sum_bytes = sum_len * size_of::<E>();
        let sum_words = sum_bytes.div_ceil(size_of::<u64>());
        let feedback = self.alloc::<u64>(1 + count_words + sum_words)?;
        let error = feedback.as_mut_ptr().cast::<u32>();
        let counts = unsafe { feedback.as_mut_ptr().add(1) };
        let sums_start = unsafe { counts.add(count_words) };
        let tile_sums = sums_start.cast::<E>();
        // The kernels initialize the sum elements. Zero the final word as well
        // so the batched download can read any alignment padding.
        cuda_check(unsafe {
            cudaMemsetAsync(
                feedback.as_mut_ptr().cast(),
                0,
                (1 + count_words) * size_of::<u64>(),
                self.stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA auxiliary feedback initialization")?;
        if sum_bytes % size_of::<u64>() != 0 {
            cuda_check(unsafe {
                cudaMemsetAsync(
                    sums_start.add(sum_words - 1).cast(),
                    0,
                    size_of::<u64>(),
                    self.stream.as_raw(),
                )
            })
            .map_err(|_| "CUDA auxiliary feedback alignment")?;
        }
        let mut slabs = PinnedSlabPool::new(self.host, self.stream, self.pool);
        let mut start = 0;
        while start < rows {
            let end = (start + tile).min(rows);
            let includes_padding = padding != 0 && end == rows;
            let live = end - start - usize::from(includes_padding);
            let len = end - start;
            let tile_factors;
            let tile_base;
            let (view, base) = if let Some((base, factors)) = &full {
                let mut view = MatrixView::new(factors).raw;
                view.row_origin = start as u32;
                let mut base = dense_auxiliary_view(base.as_ptr().cast(), rows);
                base.row_origin = start as u32;
                (view, base)
            } else {
                let values = projection.project_columns(
                    self,
                    start..end,
                    read,
                    &narrow,
                    base_width,
                    Some(&mut slabs),
                )?;
                tile_base = values.base;
                tile_factors = matrix(values.ext, len);
                (
                    MatrixView::new(&tile_factors).raw,
                    dense_auxiliary_view(tile_base.as_ptr().cast(), len),
                )
            };
            if let Some(cache) = &projected {
                cuda_check(unsafe {
                    cudaMemcpy2DAsync(
                        cache.as_mut_ptr().add(start).cast(),
                        rows * size_of::<E>(),
                        view.ptr,
                        len * size_of::<E>(),
                        len * size_of::<E>(),
                        projected_width,
                        cudaMemcpyKind_cudaMemcpyDeviceToDevice,
                        self.stream.as_raw(),
                    )
                })
                .map_err(|_| "CUDA retain auxiliary affine rows")?;
            }
            let workers = len.div_ceil(512);
            let partial = self.alloc::<E>(workers * width * colors)?;
            let mut staging = None;
            let output = builder.write_window(
                start,
                live,
                includes_padding,
                &mut staging,
                self.stream.clone(),
                self.pool,
            );
            let padding = if includes_padding { padding as u32 } else { 0 };
            let code = if let Some((xor, _)) = &xor {
                let (mut main, addresses, bytes) = xor.compression.as_ref().map_or(
                    (view, ptr::null(), ptr::null()),
                    |compression| {
                        (
                            compression.main.device_view().unwrap().raw,
                            compression.addresses.as_ptr(),
                            compression.bytes.as_ptr().cast(),
                        )
                    },
                );
                main.row_origin = start as u32;
                unsafe {
                    terminal_xor_auxiliary_witness_cuda(
                        if base_width == 0 { view } else { base },
                        main,
                        addresses,
                        bytes,
                        xor.dictionary.as_ptr().cast(),
                        start as u32,
                        len as u32,
                        padding,
                        width as u32,
                        output.stride as u32,
                        output.ptr.cast(),
                        partial.as_mut_ptr().cast(),
                        error,
                        self.stream.as_raw(),
                    )
                }
            } else {
                unsafe {
                    terminal_auxiliary_witness_cuda(
                        view,
                        base,
                        column_map.as_ref().map_or(ptr::null(), |map| map.as_ptr()),
                        sites.as_ptr(),
                        device_batches.as_ptr(),
                        width as u32,
                        colors as u32,
                        u32::from(plain),
                        len as u32,
                        padding,
                        output.stride as u32,
                        output.ptr.cast(),
                        partial.as_mut_ptr().cast(),
                        if count_words == 0 { ptr::null_mut() } else { counts },
                        error,
                        self.stream.as_raw(),
                    )
                }
            };
            cuda_check(code).map_err(|_| "CUDA auxiliary inverse-product writer")?;
            let blocks = workers.div_ceil(8 * BLOCK);
            let scratch = self.alloc::<E>(if blocks > 1 { blocks * lanes } else { 0 })?;
            cuda_check(unsafe {
                reduce_uniform_lanes(
                    partial.as_ptr().cast(),
                    workers as u32,
                    lanes as u32,
                    blocks as u32,
                    scratch.as_mut_ptr().cast(),
                    tile_sums.add((start / tile) * lanes).cast(),
                    self.stream.as_raw(),
                )
            })
            .map_err(|_| "CUDA auxiliary tile reduction")?;
            if let Some(staging) = staging {
                builder.store(&staging, start, live, includes_padding, self.stream);
            }
            start = end;
        }
        slabs.finish()?;
        let feedback = self.read(&feedback)?;
        match feedback[0] {
            0 => (),
            1 => return Err("CUDA auxiliary lookup pole"),
            4 => return Err("CUDA XOR lookup byte outside its domain"),
            _ => return Err("CUDA auxiliary count exceeds trusted bound"),
        }
        let mut sums = vec![E::zero(); layout.fingerprints()];
        // The aligned suffix contains the extension elements written by the reduction.
        let tile_sums = unsafe {
            std::slice::from_raw_parts(feedback[1 + count_words..].as_ptr().cast::<E>(), sum_len)
        };
        for tile in tile_sums.chunks_exact(lanes) {
            for (values, batch) in tile.chunks_exact(colors).zip(&layout.batches) {
                for (f, &sum) in batch.fingerprints.clone().zip(values) {
                    sums[f] += sum;
                }
            }
        }
        let projected = full.map(|(_, m)| m.values).or(projected).map(|data| {
            if prover_core::diag_enabled() {
                tracing::debug!(target: "zkdtvm::diagnostics",
                    "ZKDTVM_CUDA_AUX_RETAIN h={} width={projected_width} bytes={cache_bytes}",
                    layout.log_height
                );
            }
            ProjectedAuxiliary {
                data,
                columns: column_map,
                width: projected_width,
                stored,
                stride: rows,
            }
        });
        let counts = if count_words == 0 {
            vec![0; plan_len]
        } else {
            feedback[1..1 + count_words].to_vec()
        };
        Ok(AuxiliaryColumns {
            matrix: Arc::new(builder.finish()),
            sums,
            counts,
            host_backing: host,
            descriptors: Some((sites, device_batches)),
            round_bands,
            projected: Mutex::new(projected),
        })
    }
}

struct SourceWindows<'d, 'r> {
    d: &'d Terminal<'d>,
    plan: LookupInputs<'r, F, E, crate::device::CudaResident>,
    ranges: Vec<LeafRun<E>>,
    site: Vec<Option<usize>>,
    dictionary: Option<Arc<DeviceDictionary>>,
    staged: LookupColumns,
    projections: Vec<Option<LookupProjection>>,
    slabs: Option<PinnedSlabPool>,
    columns: Option<DeviceAllocation<AffineColumn>>,
    pending: Vec<LeafProjectionJob>,
    arena: Option<(LeafPlane<E>, LeafPlane<F>, LeafPlane<u32>)>,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LeafProjectionJob {
    columns: *const AffineColumn,
    terms: *const Term,
    offsets: *const u32,
    constants: *const E,
    multiplicity: *mut F,
    ext: *mut E,
    codes: *mut u32,
    start: u32,
    rows: u32,
    forms: u32,
    base: u32,
    tuple: u32,
    projection: u32,
    dictionary: u32,
    end_block: u32,
}

struct LookupProjection {
    columns: Option<usize>,
    affine: Projection,
    mapping: Option<u32>,
    base_width: usize,
    tuple_start: usize,
}

impl SourceWindows<'_, '_> {
    fn reserve_outputs(&mut self, bytes: usize) -> Result<(), &'static str> {
        let mut direct = [0usize; 3];
        let mut live = 0;
        for (run, site) in self.ranges.iter().zip(&self.site) {
            if run.constant.is_some() {
                continue;
            }
            let index = site.unwrap();
            let plan = self.projections[index].as_ref().unwrap();
            let m = &self.plan.sites[index].base_multiplicity;
            let lens = [
                run.len * (plan.affine.width() - plan.base_width),
                run.len * usize::from(m.as_ref().is_some_and(|m| !m.terms.is_empty())),
                run.len * usize::from(plan.mapping.is_some()),
            ];
            live += lens[0] * size_of::<E>() + (lens[1] + lens[2]) * 4;
            if plan.columns.is_some() {
                for (sum, n) in direct.iter_mut().zip(lens) {
                    *sum += n;
                }
            }
        }
        // A shared allocation can retire only after its last window. Keep independent
        // allocations when the tree builder needs to park leaves as they arrive.
        if live <= bytes / 2 && direct.iter().any(|&n| n != 0) {
            self.arena = Some((
                self.d.alloc(direct[0])?.into(),
                self.d.alloc(direct[1])?.into(),
                self.d.alloc(direct[2])?.into(),
            ));
        }
        Ok(())
    }

    fn prepare_reads(&mut self) -> Result<(), &'static str> {
        let d = self.d;
        let mut slabs = PinnedSlabPool::new(d.host, d.stream, d.pool);
        let mut builder = ProjectionBuilder::default();
        let mut columns = Vec::new();
        let mut sites = (0..self.plan.sites.len()).map(|_| None).collect::<Vec<_>>();
        for (run, &index) in self.ranges.iter().zip(&self.site) {
            if run.constant.is_some() {
                continue;
            }
            let index = index.unwrap();
            if sites[index].is_some() {
                continue;
            }
            let site = &self.plan.sites[index];
            let base = site.base_multiplicity.as_ref();
            let tuple_start = usize::from(base.is_some_and(|m| !m.terms.is_empty()));
            let mut forms = Vec::new();
            if tuple_start != 0 {
                forms.push(site.multiplicity.clone());
            }
            let mut mapping = None;
            if let Some((code, inputs)) = self.dictionary.as_ref().and_then(|_| finite_tuple(site))
            {
                mapping = Some(code);
                forms.extend(inputs);
            }
            let base_width = forms.len();
            if base.is_none() {
                forms.push(site.multiplicity.clone());
            }
            if mapping.is_none() {
                forms.push(denominator_for(site));
            }
            let layout = builder
                .append(forms.iter().map(|f| (f.constant, f.terms.as_slice())), |var| {
                    site.rows.extent(var)
                });
            let begin = columns.len();
            let direct = layout.vars.iter().all(|&var| {
                if let Some(column) = self.staged.affine_column(d, site.rows, var) {
                    columns.push(column);
                    true
                } else {
                    false
                }
            });
            if !direct {
                columns.truncate(begin);
            }
            sites[index] =
                Some((layout, mapping, base_width, tuple_start, direct.then_some(begin)));
        }
        let program = Arc::new(ProjectionProgram {
            terms: d.alloc(builder.terms.len())?,
            offsets: d.alloc(builder.offsets.len())?,
            constants: d.alloc(builder.constants.len())?,
        });
        slabs.upload(&program.terms, &builder.terms)?;
        slabs.upload(&program.offsets, &builder.offsets)?;
        slabs.upload(&program.constants, &builder.constants)?;
        let device_columns = d.alloc(columns.len())?;
        slabs.upload(&device_columns, &columns)?;
        self.columns = Some(device_columns);
        self.projections = sites
            .into_iter()
            .map(|site| {
                site.map(|(layout, mapping, base_width, tuple_start, columns)| LookupProjection {
                    affine: layout.bind(Arc::clone(&program)),
                    mapping,
                    base_width,
                    tuple_start,
                    columns,
                })
            })
            .collect();
        self.slabs = Some(slabs);
        Ok(())
    }
}

#[derive(Default)]
struct LookupColumns {
    positions: BTreeMap<(MatrixId, usize), (usize, usize, usize)>,
    data: Vec<DeviceAllocation<u8>>,
}

fn host_lookup_column(
    source: RowSources<'_, F, crate::device::CudaResident>,
    var: RowVar,
) -> Option<(MatrixId, Rows<'_, F, crate::device::CudaResident>, usize)> {
    let (rows, col) = match var {
        RowVar::Source(Source::Main(col)) => (source.main(), col),
        RowVar::Source(Source::Prep(col)) => match source.prep()? {
            PrepRows::Original(matrix) => (Rows::Compressed(matrix), col),
            PrepRows::Virtual(_) => return None,
        },
        _ => return None,
    };
    let id = match rows {
        Rows::Compressed(m) => m.id?,
        Rows::Packed(m) => m.id,
        _ => return None,
    };
    Some((id, rows, col))
}

fn stage_lookup_columns(
    d: &Terminal<'_>,
    plan: &LookupInputs<'_, F, E, crate::device::CudaResident>,
    runs: &[LeafRun<E>],
    sites: &[Option<usize>],
) -> Result<LookupColumns, &'static str> {
    let mut output = LookupColumns::default();
    let mut reads = BTreeMap::<_, (_, usize)>::new();
    let mut largest = 0;
    for (run, index) in runs.iter().zip(sites) {
        if run.constant.is_some() {
            continue;
        }
        let Some(index) = index else { continue };
        let site = &plan.sites[*index];
        largest = largest.max(run.len);
        let start = run.start - site.start;
        let end = start + run.len;
        for var in site.variables() {
            let Some((id, m, col)) = host_lookup_column(site.rows, var) else { continue };
            if matches!(m, Rows::Compressed(matrix) if d.prepared_columns(matrix.id).is_some()) {
                continue;
            }
            let extent = site.rows.extent(var);
            let count = end.min(extent.end).saturating_sub(start.max(extent.start));
            reads.entry((id, col)).or_insert((m, 0)).1 += count;
        }
    }
    let mut reused = reads
        .into_iter()
        .filter(|(_, (m, count))| !m.extent().is_empty() && *count > m.extent().len())
        .collect::<Vec<_>>();
    if reused.is_empty() {
        return Ok(output);
    }
    reused.sort_unstable_by_key(|(key, (m, count))| {
        (std::cmp::Reverse(count - m.extent().len()), *key)
    });
    // Keep room for the active leaf projection and the first parent writer.
    // The extra input backing retires before the immutable pyramid and folds.
    let bytes = d.pool.available_bytes().map_err(|_| "CUDA lookup original capacity")?.min(d.bytes);
    let mut budget = bytes.saturating_sub((bytes / 2).max(largest * (24 * size_of::<E>())));
    let staging = (64 << 20).min(d.host.available());
    let mut groups = BTreeMap::<_, (_, Vec<_>)>::new();
    for ((id, col), (m, _)) in reused {
        let width = match m {
            Rows::Packed(m) => m.widths[col] as usize,
            _ => size_of::<F>(),
        };
        let bytes = prover_core::engine::raw::plane_bytes(width, m.extent().len());
        if bytes > staging {
            continue;
        }
        if let Some(remaining) = budget.checked_sub(bytes) {
            groups.entry((id, width)).or_insert_with(|| (m, Vec::new())).1.push(col);
            budget = remaining;
        }
    }
    for ((id, width), (matrix, mut columns)) in groups {
        columns.sort_unstable();
        let stored = matrix.extent().len();
        let column_bytes = prover_core::engine::raw::plane_bytes(width, stored);
        let per_tile = staging / column_bytes;
        let origin = matrix.extent().start;
        for cols in columns.chunks(per_tile) {
            let n = column_bytes * cols.len();
            let lease = d.reserve(n, "CUDA shared lookup columns")?;
            let mut values = vec![0u8; n];
            values.par_chunks_mut(column_bytes).zip(cols.par_iter()).for_each(|(out, &col)| {
                if let Rows::Packed(packed) = matrix {
                    let begin = packed.offsets[col];
                    out.copy_from_slice(&packed.bytes[begin..begin + out.len()]);
                } else {
                    for (r, out) in out.chunks_exact_mut(size_of::<F>()).enumerate() {
                        let raw = prover_core::engine::raw::val_to_raw(matrix.get(origin + r, col));
                        out.copy_from_slice(&raw);
                    }
                }
            });
            let device = d.alloc::<u8>(n)?;
            let mut upload = HostUpload::new(values, lease, d.stream, d.pool);
            unsafe { device.enqueue_copy_from_host(&upload.source) }
                .map_err(|_| "CUDA shared lookup upload")?;
            upload.record_dma().map_err(|_| "CUDA shared lookup DMA event")?;
            upload.complete().map_err(|_| "CUDA shared lookup upload retirement")?;
            for (i, &c) in cols.iter().enumerate() {
                output.positions.insert((id, c), (output.data.len(), i * column_bytes, width));
            }
            output.data.push(device);
        }
    }
    Ok(output)
}

impl LookupColumns {
    fn affine_column(
        &self,
        d: &Terminal<'_>,
        rows: RowSources<'_, F, crate::device::CudaResident>,
        var: RowVar,
    ) -> Option<AffineColumn> {
        let span = rows.extent(var);
        let (values, stride) = match self.column(d, rows, var) {
            Some(PackedColumn::Device(data, width, origin)) => {
                let row = span.start.saturating_sub(origin);
                (
                    data.wrapping_add(prover_core::engine::raw::plane_start(width, row)) as usize,
                    packed_stride(width, row),
                )
            }
            Some(PackedColumn::IndexLimb(origin, high)) => {
                (origin as usize + span.start, (3 << 30) | u32::from(high))
            }
            _ if span.len() <= 1 => (
                if span.is_empty() {
                    0
                } else {
                    rows.at(span.start, var).as_canonical_u32() as usize
                },
                0,
            ),
            _ => return None,
        };
        let padding = rows.padding(var);
        Some(AffineColumn {
            values,
            first: span.start as u32,
            end: span.end as u32,
            before: padding,
            after: padding,
            stride,
        })
    }

    fn column<'r>(
        &self,
        d: &Terminal<'_>,
        rows: RowSources<'r, F, crate::device::CudaResident>,
        var: RowVar,
    ) -> Option<PackedColumn<'r>> {
        if let Some((id, _, col)) = host_lookup_column(rows, var) {
            if let Some(&(batch, off, width)) = self.positions.get(&(id, col)) {
                return Some(PackedColumn::Device(
                    self.data[batch].as_ptr().wrapping_add(off),
                    width,
                    rows.extent(var).start,
                ));
            }
        }
        d.packed_column(rows, var)
    }
}

impl LeafWindows for SourceWindows<'_, '_> {
    fn runs(&self) -> &[LeafRun<E>] {
        &self.ranges
    }
    fn dictionary(&self) -> Option<&Arc<DeviceDictionary>> {
        self.dictionary.as_ref()
    }

    fn read(
        &mut self,
        run: usize,
        offset: usize,
        limit: usize,
        available: usize,
    ) -> Result<LeafBatch, &'static str> {
        let index = self.site[run].unwrap();
        let site = &self.plan.sites[index];
        let start = self.ranges[run].start + offset - site.start;
        let base = site.base_multiplicity.as_ref();
        let LookupProjection { affine, mapping, base_width, tuple_start, columns } =
            self.projections[index].as_ref().unwrap();
        let n = limit.min(
            available.saturating_sub(16 << 10) / (affine.bytes_per_row() + 8 * size_of::<E>()),
        );
        if n == 0 {
            return Err("CUDA lookup workspace cannot fit a typed source row");
        }
        if let Some(first) = columns {
            let ext_count = n * (affine.width() - base_width);
            let ext = match &mut self.arena {
                Some((ext, _, _)) => ext.take(ext_count),
                None => self.d.alloc(ext_count)?.into(),
            };
            let multiplicity = match base {
                Some(m) if m.terms.is_empty() => {
                    DeviceMultiplicity::Constant(m.constant.as_canonical_u32())
                }
                Some(_) => DeviceMultiplicity::Base(match &mut self.arena {
                    Some((_, base, _)) => base.take(n),
                    None => self.d.alloc(n)?.into(),
                }),
                None => DeviceMultiplicity::Extension,
            };
            let codes = match mapping {
                Some(_) => Some((
                    match &mut self.arena {
                        Some((_, _, codes)) => codes.take(n),
                        None => self.d.alloc(n)?.into(),
                    },
                    Arc::clone(self.dictionary.as_ref().unwrap()),
                )),
                None => None,
            };
            let end_block =
                self.pending.last().map_or(0, |last| last.end_block) + n.div_ceil(256) as u32;
            self.pending.push(LeafProjectionJob {
                columns: self.columns.as_ref().unwrap().as_ptr().wrapping_add(*first),
                terms: affine.program.terms.as_ptr().wrapping_add(affine.term_start),
                offsets: affine.program.offsets.as_ptr().wrapping_add(affine.offset_start),
                constants: affine.program.constants.as_ptr().wrapping_add(affine.constant_start),
                multiplicity: match &multiplicity {
                    DeviceMultiplicity::Base(v) => v.as_mut_ptr(),
                    _ => ptr::null_mut(),
                },
                ext: ext.as_mut_ptr(),
                codes: codes.as_ref().map_or(ptr::null_mut(), |v| v.0.as_mut_ptr()),
                start: start as u32,
                rows: n as u32,
                forms: affine.width() as u32,
                base: *base_width as u32,
                tuple: *tuple_start as u32,
                projection: mapping.unwrap_or(0),
                dictionary: codes.as_ref().map_or(0, |v| v.1.host.len() as u32),
                end_block,
            });
            return Ok(LeafBatch::Device(DeviceLeaves {
                len: n,
                multiplicity,
                ext,
                codes,
                literals: None,
            }));
        }
        let read = |row, var| site.rows.at(row, var);
        let column = |var| self.staged.column(self.d, site.rows, var);
        let projected = affine.project_columns(
            self.d,
            start..start + n,
            read,
            column,
            *base_width,
            self.slabs.as_mut(),
        )?;
        let codes = if let (Some(dictionary), Some(mapping)) = (&self.dictionary, mapping) {
            let codes = self.d.alloc::<u32>(n)?;
            cuda_check(unsafe {
                terminal_native_xor_address_cuda(
                    projected.base.as_ptr().add(tuple_start * n).cast(),
                    n as u32,
                    *mapping,
                    codes.as_mut_ptr(),
                    dictionary.host.len() as u32,
                    self.d.stream.as_raw(),
                )
            })
            .map_err(|_| "CUDA GKR typed dictionary address")?;
            Some((codes.into(), Arc::clone(dictionary)))
        } else {
            None
        };
        let multiplicity = match base {
            Some(m) if m.terms.is_empty() => {
                DeviceMultiplicity::Constant(m.constant.as_canonical_u32())
            }
            Some(_) if *base_width == 1 => DeviceMultiplicity::Base(projected.base.into()),
            Some(_) => {
                let values = self.d.alloc::<F>(n)?;
                cuda_check(unsafe {
                    cudaMemcpy2DAsync(
                        values.as_mut_ptr().cast(),
                        n * size_of::<F>(),
                        projected.base.as_ptr().cast(),
                        n * size_of::<F>(),
                        n * size_of::<F>(),
                        1,
                        cudaMemcpyKind_cudaMemcpyDeviceToDevice,
                        self.d.stream.as_raw(),
                    )
                })
                .map_err(|_| "CUDA GKR narrow multiplicity")?;
                DeviceMultiplicity::Base(values.into())
            }
            None => DeviceMultiplicity::Extension,
        };
        Ok(LeafBatch::Device(DeviceLeaves {
            len: n,
            multiplicity,
            ext: projected.ext.into(),
            codes,
            literals: None,
        }))
    }

    fn flush_reads(&mut self) -> Result<(), &'static str> {
        let Some(last) = self.pending.last() else { return Ok(()) };
        let jobs = self.d.alloc(self.pending.len())?;
        self.slabs.as_mut().unwrap().upload(&jobs, &self.pending)?;
        cuda_check(unsafe {
            cuda_kernels::ops::terminal::gkr_project_windows_cuda(
                jobs.as_ptr().cast(),
                jobs.len() as u32,
                last.end_block,
                self.d.stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA GKR window projections")?;
        self.pending.clear();
        Ok(())
    }

    fn finish_reads(&mut self) -> Result<(), &'static str> {
        self.arena.take();
        self.columns.take();
        self.slabs.take().unwrap().finish()?;
        self.projections.clear();
        self.staged = LookupColumns::default();
        Ok(())
    }

    fn exact_exceptions(
        &mut self,
        run: usize,
        offset: usize,
        rows: &[u32],
        indices: &DeviceAllocation<u32>,
    ) -> Result<DeviceAllocation<E>, &'static str> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SparseTerm {
            column: AffineColumn,
            weight: E,
        }

        let site = &self.plan.sites[self.site[run].unwrap()];
        let start = self.ranges[run].start + offset - site.start;
        let form = denominator_for(site);
        let mut host = Vec::new();
        let mut device = Vec::new();
        for (var, weight) in form.terms {
            let Some(column) = self.staged.affine_column(self.d, site.rows, var) else {
                host.push((var, weight));
                continue;
            };
            device.push(SparseTerm { column, weight });
        }
        // Every leaf, including a zero-multiplicity leaf, retains its exact denominator.
        let result = self.d.alloc::<E>(rows.len())?;
        let slabs = self.slabs.as_mut().unwrap();
        if !host.is_empty() {
            let base = rows
                .par_iter()
                .map(|&row| {
                    host.iter().fold(E::zero(), |sum, &(var, weight)| {
                        sum + weight * site.rows.at(start + row as usize, var)
                    })
                })
                .collect::<Vec<_>>();
            slabs.upload(&result, &base)?;
        }
        let terms = self.d.alloc(device.len())?;
        slabs.upload(&terms, &device)?;
        cuda_check(unsafe {
            cuda_kernels::ops::terminal::gkr_sparse_denominators_cuda(
                terms.as_ptr().cast(),
                terms.len() as u32,
                (&form.constant as *const E).cast(),
                !host.is_empty(),
                start as u32,
                indices.as_ptr(),
                rows.len() as u32,
                result.as_mut_ptr().cast(),
                self.d.stream.as_raw(),
            )
        })
        .map_err(|_| "CUDA sparse lookup denominators")?;
        Ok(result)
    }

    fn retire(&mut self) {
        self.plan.sites.clear();
        self.dictionary = None;
    }
}

impl Terminal<'_> {
    fn representatives(
        &self,
        input: &LookupInputs<'_, F, E, crate::device::CudaResident>,
    ) -> Result<BTreeMap<(usize, usize, usize), F>, &'static str> {
        let mut requested = BTreeMap::<_, (_, BTreeSet<(usize, usize)>)>::new();
        for site in &input.sites {
            let Rows::Resident(m) = site.rows.main() else { continue };
            let (_, cells) =
                requested.entry(m as *const _ as usize).or_insert_with(|| (m, BTreeSet::new()));
            for (row, _, constant) in site.intervals() {
                if constant && row < m.stored {
                    cells.extend(site.variables().into_iter().filter_map(|var| match var {
                        RowVar::Source(Source::Main(c)) => Some((row, c)),
                        _ => None,
                    }));
                }
            }
        }
        let mut result = BTreeMap::new();
        for (source, (rows, cells)) in requested {
            if cells.is_empty() {
                continue;
            }
            let original = Self::original(rows);
            let requests = self.upload(
                cells.iter().map(|&(row, col)| [row as u32, col as u32]).collect::<Vec<_>>(),
            )?;
            let out = self.alloc::<F>(cells.len())?;
            cuda_check(unsafe {
                terminal_read_cells_cuda(
                    original.device_view().unwrap().raw,
                    requests.as_ptr().cast(),
                    out.as_mut_ptr().cast(),
                    cells.len() as u32,
                    self.stream.as_raw(),
                )
            })
            .map_err(|_| "CUDA lookup representative rows")?;
            result.extend(
                cells.into_iter().zip(self.read(&out)?).map(|((r, c), x)| ((source, r, c), x)),
            );
        }
        Ok(result)
    }

    fn dictionary(
        &self,
        input: &LookupInputs<'_, F, E, crate::device::CudaResident>,
    ) -> Result<Option<Arc<DeviceDictionary>>, &'static str> {
        let Some(&first) = input.provider.first() else {
            return Ok(None);
        };
        let width = input.provider.len();
        let rows = input.sites[first].height;
        let lease =
            self.reserve(rows * width * size_of::<E>(), "CUDA finite provider host budget")?;
        let device = self.alloc::<E>(rows * width)?;
        for (ordinal, &i) in input.provider.iter().enumerate() {
            let site = &input.sites[i];
            let projection = Projection::new(self, site.rows, &[denominator_for(site)])?;
            let tile = self.tile(rows, projection.bytes_per_row(), 1)?;
            for start in (0..rows).step_by(tile) {
                let data = projection.project_split(
                    self,
                    start..start + tile,
                    |row, var| site.rows.at(row, var),
                    |var| self.packed_column(site.rows, var),
                    0,
                )?;
                cuda_check(unsafe {
                    terminal_finite_dictionary_cuda(
                        data.ext.as_ptr().cast(),
                        device.as_mut_ptr().cast(),
                        tile as u32,
                        (start * width + ordinal) as u32,
                        width as u32,
                        self.stream.as_raw(),
                    )
                })
                .map_err(|_| "CUDA finite dictionary projection")?;
            }
        }
        let host = Arc::new(self.read(&device)?);
        Ok(Some(Arc::new(DeviceDictionary { host, device, _lease: lease })))
    }
}

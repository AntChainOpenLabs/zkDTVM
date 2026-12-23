//! Terminal matrix commitments and Seal opening.

use super::*;
use p3_field::AbstractField;

pub struct SealOriginal {
    stacked_tree: crate::staged_backend::GpuMerkleStacked<F>,
    columns: Arc<PreparedPreprocessing>,
    peer_columns: Option<Arc<PreparedPreprocessing>>,
}

fn seal_sources(
    d: &Terminal<'_>,
    raw: &[BackendTrace<crate::device::CudaResident>],
    rows: usize,
) -> Result<(Vec<CompactSource>, Arc<PreparedPreprocessing>), &'static str> {
    let mut columns = d.prepared.cloned().unwrap_or_default();
    let available =
        d.pool.available_bytes().map_err(|_| "Seal original column capacity")?.min(d.bytes);
    // Preserve the minimum BLAKE3 tile and space for transposing the next original.
    let state_per_row = prover_core::protocol::blake3::Geometry::new(1200 * 4).row_state_bytes();
    let mut credit = available.saturating_sub(rows * (64 + state_per_row + 12) + (256 << 20)) / 2;
    let mut sources = compact_sources(d, raw);
    for (trace, source) in raw.iter().zip(&mut sources) {
        let BackendTrace::Compressed(m) = trace else {
            continue;
        };
        let id = m.id();
        if !columns.contains_key(&id) {
            let height =
                if matches!(m.padding_position, p3_matrix::compressed::PaddingPosition::Front) {
                    m.total_height
                } else {
                    m.stored_height() + usize::from(m.stored_height() < m.total_height)
                };
            let bytes = height * m.width() * size_of::<F>();
            if bytes > credit {
                continue;
            }
            let data = crate::row_eval::basis::upload_compressed_col_major(d, m)?;
            Arc::make_mut(&mut columns).insert(id, Arc::new(data));
            credit -= bytes;
        }
        *source = columns[&id].compact_source(m);
    }
    Ok((sources, columns))
}

impl MatrixBackend<TerminalSuite> for Device {
    type Data = SealOriginal;

    fn commit_traces(
        &self,
        suite: &TerminalSuite,
        raw: &[BackendTrace<crate::device::CudaResident>],
        stack: Option<usize>,
    ) -> Result<(ByteDigest, SealOriginal), &'static str> {
        self.run(|d| ReadyMain::new(d).commit_traces(suite, raw, stack))
    }
    fn evaluate(&self, raw: &CompressedMatrix<F>, point: &[E]) -> Result<Vec<E>, &'static str> {
        self.run(|d| d.dot_columns(RowSources::new(raw, None), 0..raw.width(), false, point))
    }
}

impl SealBackend for Device {
    type ReadySeal = ReadyMain;
    fn grind_seal_lookup(
        &self,
        challenger: &prover_core::protocol::SealChallenger,
    ) -> Result<F, &'static str> {
        self.run(|d| crate::pcs_config::grind_lookup_seal_blake3(challenger, d.stream, d.pool))
    }
    fn seal_algebra<'a>(
        &'a self,
        original: &'a SealOriginal,
        workspace: Option<&'a LocalWorkspace>,
    ) -> Result<impl TerminalNumerics<F, E, crate::device::CudaResident> + 'a, &'static str> {
        Ok(Algebra(self, workspace.and_then(|w| w.cuda_backing(None)), &original.columns))
    }
    fn with_ready_seal<R>(
        &self,
        raw_bytes: usize,
        workspace: Option<&LocalWorkspace>,
        run: impl FnOnce(&ReadyMain, Option<&LocalWorkspace>) -> Result<R, &'static str>,
    ) -> Result<R, &'static str> {
        let backing = workspace.and_then(|w| w.cuda_backing(Some(raw_bytes)));
        let mut run = Some(run);
        if let Some(value) =
            self.with_pair(backing.clone(), |ready| run.take().unwrap()(ready, None))?
        {
            return Ok(value);
        }
        self.run(|d| {
            let mut ready = ReadyMain::new(d);
            if let Some(backing) = backing {
                ready.host = backing;
            }
            run.take().unwrap()(&ready, None)
        })
    }
    fn open_functional(
        &self,
        suite: &TerminalSuite,
        tape: &mut ProtocolDriver<TerminalSuite>,
        batches: Vec<Batch<'_, TerminalSuite, Self>>,
        point: &[E],
        coefficients: &[Vec<Vec<E>>],
        target: E,
        storage: OpeningStorage,
    ) -> Result<OpeningProof<TerminalSuite>, &'static str> {
        self.run(|d| {
            ReadyMain::new(d).open_functional(
                suite,
                tape,
                batches.into_iter().map(Batch::rebind).collect(),
                point,
                coefficients,
                target,
                storage,
            )
        })
    }
}

impl MatrixBackend<TerminalSuite> for ReadyMain {
    type Data = SealOriginal;

    fn commit_traces(
        &self,
        _: &TerminalSuite,
        raw: &[BackendTrace<crate::device::CudaResident>],
        stack: Option<usize>,
    ) -> Result<(ByteDigest, SealOriginal), &'static str> {
        use crate::staged_backend::{
            commit_device_group, DeviceCommitDescriptor, DeviceCommitMode, GpuMerkleStacked,
            StackedBudget,
        };
        use cuda_kernels::{blake3::Blake3Rows, ntt_mle::NttBranch};
        let d = self.terminal();
        let phase = protocol_config().stage(ConfigClass::Seal);
        let log = stack.ok_or("missing native Seal stack height")?;
        let rows = 1usize << (log + phase.log_blowup);
        let replica = self.peer.as_ref().map(|_| self.replicated_main(raw)).transpose()?;
        let ((sources, resident), remote) = self.generate_pair(
            |ready| seal_sources(&ready.terminal(), raw, rows),
            |ready| seal_sources(&ready.terminal(), replica.as_deref().unwrap(), rows),
        )?;
        if let (Some(peer), Some((replica, peer_columns))) = (self.peer.as_deref(), remote) {
            let lanes = [self.lane.clone().unwrap(), peer.lane.clone().unwrap()];
            let dims = sources.iter().map(CompactSource::dimensions).collect::<Vec<_>>();
            let width = pcs::whir::whir_helpers::StackedBatchLayout::physical_width(
                &dims,
                log,
                prover_core::protocol::SEAL_COLUMN_ALIGNMENT,
            )
            .map_err(|_| "Seal branch source layout")?;
            let base_bytes = (1usize << log) * width * size_of::<F>();
            let branch_log = log + phase.log_blowup - 1;
            let branch_rows = 1usize << branch_log;
            let state_bytes = Blake3Rows::storage_bytes(branch_log, width as u64);
            let col_bytes = ((1usize << log) + branch_rows) * 4;
            let whole_bytes = width * col_bytes;
            let descriptors = [&self.pool, &peer.pool].into_iter().enumerate().map(|(rank, pool)| {
                    let _device = CudaDeviceScope::new(pool.device_id() as usize)
                        .map_err(|_| "bind Seal branch capacity")?;
                    let bytes = pool.available_bytes().map_err(|_| "Seal branch capacity")?;
                    let single_tile_budget = bytes.saturating_sub(branch_rows * 64 + (256 << 20)) / 3;
                    let encoding_bytes = if Blake3Rows::single_tile_fast_path(width as u64)
                        && single_tile_budget >= whole_bytes
                    {
                        single_tile_budget
                    } else {
                        bytes.saturating_sub(branch_rows * 64 + state_bytes + (256 << 20)) / 3
                    };
                    // Each rank keeps room for the encoding tile and its
                    // subsequent functional projection alongside the cached base.
                    let retain_base = base_bytes <= encoding_bytes;
                    if prover_core::diag_enabled() {
                        tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_SEAL_BRANCH_BASE rank={rank} base_bytes={base_bytes} encode_bytes={encoding_bytes} retained={retain_base}");
                    }
                    let budget = StackedBudget {
                        encoding_bytes,
                        retain_base,
                    };
                    Ok(DeviceCommitDescriptor {
                        log_blowup: phase.log_blowup, branch: NttBranch::FULL,
                        mode: DeviceCommitMode::Stacked {
                            log_height: log, column_alignment: prover_core::protocol::SEAL_COLUMN_ALIGNMENT, budget: Some(budget),
                        },
                    })
                }).collect::<Result<Vec<_>, &'static str>>()?;
            let stacked_tree = commit_device_group(vec![sources, replica], &lanes, descriptors)?;
            let root = ByteDigest::from(prover_core::protocol::blake3::bytes(stacked_tree.root()));
            return Ok((
                root,
                SealOriginal { stacked_tree, columns: resident, peer_columns: Some(peer_columns) },
            ));
        }
        let mut source = StackedMatrix::from_originals(
            sources,
            log,
            prover_core::protocol::SEAL_COLUMN_ALIGNMENT,
            phase.log_blowup,
        )?;
        let bytes = d
            .pool
            .available_bytes()
            .map_err(|_| "native Seal capacity after writing originals")?
            .min(d.bytes);
        let width = source.layout.width;
        let base = (1usize << log) * width * size_of::<F>();
        let scratch = bytes.saturating_sub(64 * rows + (256 << 20));
        let tile_column_bytes = 12 * rows;
        let whole_tile = width * tile_column_bytes;
        let (retain, columns) =
            if Blake3Rows::single_tile_fast_path(width as u64) && scratch >= whole_tile {
                (scratch >= base + whole_tile, width)
            } else {
                let state_bytes = Blake3Rows::storage_bytes(log + phase.log_blowup, width as u64);
                let scratch = scratch.saturating_sub(state_bytes);
                let retain = scratch >= base + tile_column_bytes;
                let available = if retain { scratch - base } else { scratch };
                let mut batch = (available / tile_column_bytes).min(width);
                if batch >= 16 && batch < width {
                    batch &= !15;
                }
                (retain, batch)
            };
        source.column_batch = columns;
        if source.column_batch == 0 {
            return Err("native Seal Main tree and tile exceed device budget");
        }
        if retain {
            source.retain_base(d.stream, d.pool)?;
        }
        let tree = source.commit(d.stream, d.pool)?;
        let root = ByteDigest::from(prover_core::protocol::blake3::bytes(tree.merkle_root));
        Ok((
            root,
            SealOriginal {
                stacked_tree: GpuMerkleStacked::local(tree, Some(source), None),
                columns: resident,
                peer_columns: None,
            },
        ))
    }
    fn evaluate(&self, raw: &CompressedMatrix<F>, point: &[E]) -> Result<Vec<E>, &'static str> {
        self.terminal().dot_columns(RowSources::new(raw, None), 0..raw.width(), false, point)
    }
}

impl SealBackend for ReadyMain {
    type ReadySeal = Self;
    fn grind_seal_lookup(
        &self,
        challenger: &prover_core::protocol::SealChallenger,
    ) -> Result<F, &'static str> {
        let device = self.terminal();
        crate::pcs_config::grind_lookup_seal_blake3(challenger, device.stream, device.pool)
    }
    fn seal_algebra<'a>(
        &'a self,
        original: &'a SealOriginal,
        _: Option<&'a LocalWorkspace>,
    ) -> Result<impl TerminalNumerics<F, E, crate::device::CudaResident> + 'a, &'static str> {
        Ok(SealAlgebra { ready: self, original })
    }
    fn with_ready_seal<R>(
        &self,
        _: usize,
        workspace: Option<&LocalWorkspace>,
        run: impl FnOnce(&Self, Option<&LocalWorkspace>) -> Result<R, &'static str>,
    ) -> Result<R, &'static str> {
        run(self, workspace)
    }

    fn open_functional(
        &self,
        suite: &TerminalSuite,
        tape: &mut ProtocolDriver<TerminalSuite>,
        batches: Vec<Batch<'_, TerminalSuite, Self>>,
        point: &[E],
        coefficients: &[Vec<Vec<E>>],
        target: E,
        _storage: OpeningStorage,
    ) -> Result<OpeningProof<TerminalSuite>, &'static str> {
        let d = self.terminal();
        let phase = protocol_config().stage(ConfigClass::Seal);
        let stack = phase.stacking.as_ref().ok_or("missing native Seal layout")?;
        let mut it = batches.into_iter();
        let prep = it.next().ok_or("missing native Seal Prep")?;
        let main = it.next().ok_or("missing native Seal Main")?;
        let (Original::Prepared(prepared), Original::Request(main)) =
            (prep.original, main.original)
        else {
            return Err("native Seal original order");
        };
        let main_source = main.stacked_tree.stacked.as_ref().ok_or("native Seal Main source")?;
        let log = main_source.layout.log_height;
        let prep_layout = prepared.stacked_layout().ok_or("native Seal prepared layout")?;
        let mut sources = compact_sources(&d, &prep.raw);
        for (trace, source) in prep.raw.iter().zip(&mut sources) {
            if let BackendTrace::Compressed(m) = trace {
                if let Some(columns) = main.columns.get(&m.id()) {
                    *source = columns.compact_source(m);
                }
            }
        }
        let prep_source = StackedMatrix::from_originals(
            sources,
            log,
            prover_core::protocol::SEAL_COLUMN_ALIGNMENT,
            phase.log_blowup,
        )?;
        let input = vec![
            GpuMerkleStackedRef {
                tree: OriginalTree::Prepared(PreparedQuery::new(
                    suite.pcs().input_mmcs(),
                    prepared.resident_data().ok_or("native Seal prepared tree")?,
                )),
                owner: None,
                source: Some(&prep_source),
                layout: prep_layout,
            },
            GpuMerkleStackedRef::from(&main.stacked_tree),
        ];
        let physical_width = input.iter().map(|b| b.layout.width).sum();
        let peer_prep = self
            .peer
            .as_deref()
            .map(|peer| {
                let _device = CudaDeviceScope::new(peer.pool.device_id() as usize)
                    .map_err(|_| "bind Seal functional replica")?;
                let d = peer.terminal();
                let sources = compact_sources(&d, &prep.raw);
                let prep = StackedMatrix::from_originals(
                    sources,
                    log,
                    prover_core::protocol::SEAL_COLUMN_ALIGNMENT,
                    phase.log_blowup,
                )?;
                Ok::<_, &'static str>((prep, d.bytes))
            })
            .transpose()?;
        let replicas = if let Some((prep, bytes)) = &peer_prep {
            let helper =
                main.stacked_tree.helpers.first().ok_or("missing Seal functional replica")?;
            let source = helper.stacked.as_ref().ok_or("missing Seal replica source")?;
            vec![FunctionalReplica {
                lane: helper.lane.clone().ok_or("missing Seal replica admission")?,
                sources: vec![prep, source],
                workspace_bytes: *bytes,
            }]
        } else {
            Vec::new()
        };
        let round_schedule = suite
            .pcs()
            .whir_round_schedule(log, phase.log_final_poly_len)
            .ok_or("invalid Seal WHIR round schedule")?;
        let schedule = PcsSchedule::stacked(
            physical_width,
            log,
            &round_schedule,
            phase.grinding_bits_batching,
            phase.grinding_bits_folding,
            phase.grinding_bits_query,
            stack.round_query_counts,
            stack.ood_samples,
        );
        let mut tape =
            tape.pcs_rounds(schedule, |c, bits| grind_seal_blake3(c, bits, d.stream, d.pool));
        let result = pcs_open_functional_cuda::<_>(
            input,
            point,
            coefficients,
            &replicas,
            target,
            WhirOpenParams {
                stack_log_height: log,
                grinding_bits_batching: phase.grinding_bits_batching,
                grinding_bits_query: phase.grinding_bits_query,
                grinding_bits_folding: phase.grinding_bits_folding,
                log_blowup: phase.log_blowup,
                round_query_counts: stack.round_query_counts,
                round_ood_samples: stack.ood_samples,
                round_schedule: &round_schedule,
            },
            d.bytes,
            Some(d.host),
            d.stream,
            d.pool,
            &mut tape,
        )
        .map_err(|error| error.phase())?;
        tape.complete();
        Ok(result)
    }
}

struct SealAlgebra<'a> {
    ready: &'a ReadyMain,
    original: &'a SealOriginal,
}

impl TerminalNumerics<F, E, crate::device::CudaResident> for SealAlgebra<'_> {
    fn gkr(
        &mut self,
        input: LookupInputs<'_, F, E, crate::device::CudaResident>,
        tape: &mut impl SumcheckTranscript<E>,
    ) -> Result<(GkrProof<E>, InputClaim<E>), &'static str> {
        Terminal { prepared: Some(&self.original.columns), ..self.ready.terminal() }
            .gkr(input, tape)
    }

    fn joint_many(
        &mut self,
        inputs: &[JointInputs<'_, '_, F, E, crate::device::CudaResident>],
        tape: &mut impl SumcheckTranscript<E>,
    ) -> Result<Vec<prover_core::engine::row_protocol::JointResult<E>>, &'static str> {
        let mut terminal =
            Terminal { prepared: Some(&self.original.columns), ..self.ready.terminal() };
        if let (Some(peer), [input]) = (self.ready.peer.as_deref(), inputs) {
            let assigned = ReadyMain::assign_local_auxiliary(input.sources, input.programs);
            if assigned.iter().any(|&remote| remote) {
                let replicas = self.ready.replica_rows(input.sources)?;
                let terminal_peer =
                    Terminal { prepared: self.original.peer_columns.as_ref(), ..peer.terminal() };
                return terminal.joint_pair(
                    input,
                    &terminal_peer,
                    peer.lane.as_ref().unwrap(),
                    &assigned,
                    &replicas,
                    tape,
                );
            }
        }
        terminal.joint_many(inputs, tape)
    }
}

impl blake3_air::blake3::NativeWitnessWriter for ReadyMain {
    fn placed_merkle_path(
        &self,
        source: prover_core::schema::virtual_prep::PlacedRows<'_, F>,
    ) -> Result<BackendTrace<crate::device::CudaResident>, &'static str> {
        use cuda_kernels::{
            cudart::allocation::STAGING_TILE_BYTES,
            matrix::{PackedBacking, PackedMatrix},
        };
        let stored = source.stored_rows();
        let width = source.width();
        let height = 1 << source.placement().log_height();
        let bytes = (stored + 1) * width * size_of::<F>();
        let needed = bytes + bytes.min(STAGING_TILE_BYTES);
        if needed > self.witness_capacity()?.1 {
            return Ok(source.materialize_main().into());
        }
        let write = |ready: &ReadyMain, local: bool| {
            if !local && needed > ready.witness_capacity()?.1 {
                return Ok(source.materialize_main().into());
            }
            let d = ready.terminal();
            let started = std::time::Instant::now();
            let output = d.alloc::<u8>(bytes)?;
            crate::row_eval::basis::upload_placed_rows(&d, source, &output)?;
            let matrix = PackedMatrix::new(
                PackedBacking::Device(output),
                height,
                stored,
                vec![size_of::<F>() as u8; width],
                d.stream,
                d.pool,
            );
            if prover_core::diag_enabled() {
                tracing::debug!(target: "zkdtvm::diagnostics",
                    "ZKDTVM_CUDA_BRIDGE_MERKLE_PATH original_bytes={bytes} enqueue_seconds={:.6}",
                    started.elapsed().as_secs_f64()
                );
            }
            Ok(device_original(matrix, source.padding_row().to_vec()))
        };
        let (trace, replica) = self.generate_pair(|r| write(r, true), |r| write(r, false))?;
        self.keep_main_replicas([&trace], replica);
        Ok(trace)
    }

    fn placed_quintic(
        &self,
        source: blake3_air::blake3::PlacedQuintic<'_>,
    ) -> Result<BackendTrace<crate::device::CudaResident>, &'static str> {
        use cuda_kernels::{
            cudart::{allocation::DeviceAllocation, binding::cudaMemsetAsync, error::cuda_check},
            matrix::{PackedBacking, PackedMatrix},
            ops::terminal::terminal_place_columns_cuda,
        };
        let pitch = source.stored + 1;
        let bytes = pitch * source.width * size_of::<F>();
        let input = source.pieces.iter().map(|p| std::mem::size_of_val(*p)).max().unwrap_or(0);
        let needed = bytes + input;
        if needed > self.witness_capacity()?.1 {
            return Ok(source.materialize().into());
        }
        let write = |ready: &ReadyMain, local: bool| {
            if !local && needed > ready.witness_capacity()?.1 {
                return Ok(source.materialize().into());
            }
            let d = ready.terminal();
            let original = d.alloc::<u8>(bytes)?;
            cuda_check(unsafe {
                cudaMemsetAsync(original.as_mut_ptr().cast(), 0, bytes, d.stream.as_raw())
            })
            .map_err(|_| "CUDA placed Main initialization")?;
            let log_height = source.placement.log_height();
            for piece in source.placement.pieces() {
                let words = source.pieces[piece.slot];
                let fields = DeviceAllocation::from_host_staged(words, d.stream, d.pool)
                    .map_err(|_| "CUDA placed Main field upload")?;
                cuda_check(unsafe {
                    terminal_place_columns_cuda(
                        fields.as_ptr().cast(),
                        original.as_mut_ptr().cast(),
                        fields.byte_len() / size_of::<F>(),
                        source.width as u32,
                        pitch as u32,
                        piece.tag as u32,
                        (log_height - piece.log_height) as u32,
                        d.stream.as_raw(),
                    )
                })
                .map_err(|_| "CUDA placed Main column write")?;
            }
            if prover_core::diag_enabled() {
                tracing::debug!(target: "zkdtvm::diagnostics",
                    "ZKDTVM_CUDA_BRIDGE_AFFINE original_bytes={bytes} host_piece_bytes={}",
                    source.pieces.iter().map(|p| std::mem::size_of_val(*p)).sum::<usize>()
                );
            }
            let matrix = PackedMatrix::new(
                PackedBacking::Device(original),
                1 << log_height,
                source.stored,
                vec![size_of::<F>() as u8; source.width],
                d.stream,
                d.pool,
            );
            // The peer's submit waits for this same consumer stream before handoff.
            if local {
                d.stream.synchronize().map_err(|_| "CUDA placed Main completion")?;
            }
            Ok(device_original(matrix, vec![F::zero(); source.width]))
        };
        let (trace, replica) = self.generate_pair(|r| write(r, true), |r| write(r, false))?;
        self.keep_main_replicas([&trace], replica);
        Ok(trace)
    }

    fn controllers(
        &self,
        sources: Vec<blake3_air::blake3::controllers::Sources<'_>>,
        placement: Option<blake3_air::blake3::controllers::Placement<'_>>,
        demand: &mut blake3_air::blake3::controllers::Demand,
    ) -> Result<[BackendTrace<crate::device::CudaResident>; 4], &'static str> {
        let write =
            |ready: &ReadyMain, demand: Option<&mut blake3_air::blake3::controllers::Demand>| {
                let d = ready.terminal();
                let (bytes, resident) = ready.witness_capacity()?;
                let rows = cuda_kernels::blake3_witness::write_controllers(
                    &sources, placement, demand, d.host, bytes, resident, d.stream, d.pool,
                )?;
                Ok(rows.map(Self::known_trace))
            };
        let (traces, replicas) =
            self.generate_pair(|ready| write(ready, Some(demand)), |ready| write(ready, None))?;
        if let Some(replicas) = replicas {
            self.keep_main_replicas(&traces, replicas);
        }
        Ok(traces)
    }
    fn providers(
        &self,
        demand: blake3_air::blake3::controllers::Demand,
    ) -> Result<[BackendTrace<crate::device::CudaResident>; 3], &'static str> {
        if self.peer.is_some() {
            return Ok(demand.providers().map(Into::into));
        }
        let d = self.terminal();
        let (_, resident) = self.witness_capacity()?;
        let rows = cuda_kernels::blake3_witness::write_providers(
            demand, d.host, resident, d.stream, d.pool,
        )?;
        Ok(rows.map(Self::known_trace))
    }
    fn compressions(
        &self,
        tuples: &[(blake3_air::blake3::CompressionInput, u32)],
        layout: prover_core::schema::compression::Layout,
        xor: &mut blake3_air::byte::XorByteCounts,
    ) -> Result<Vec<(&'static str, BackendTrace<crate::device::CudaResident>)>, &'static str> {
        let write = |ready: &ReadyMain, xor: Option<&mut blake3_air::byte::XorByteCounts>| {
            let d = ready.terminal();
            let (bytes, resident) = ready.witness_capacity()?;
            let spans = cuda_kernels::blake3_witness::write_compressions(
                tuples, layout, xor, d.host, bytes, resident, d.stream, d.pool,
            )?;
            spans
                .into_iter()
                .map(|(name, source)| ready.witness_trace(source).map(|trace| (name, trace)))
                .collect::<Result<Vec<_>, _>>()
        };
        let (traces, replicas) =
            self.generate_pair(|ready| write(ready, Some(xor)), |ready| write(ready, None))?;
        if let Some(replicas) = replicas {
            self.keep_main_replicas(
                traces.iter().map(|(_, trace)| trace),
                replicas.into_iter().map(|(_, trace)| trace),
            );
        }
        Ok(traces)
    }
}

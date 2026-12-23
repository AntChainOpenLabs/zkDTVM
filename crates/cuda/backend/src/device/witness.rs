//! Guest witness creation and device-to-device transfer.

use super::*;
use cuda_kernels::{
    cpu_witness,
    cudart::allocation::{DeviceInterval, PinnedSlabPool, STAGING_TILE_BYTES},
    ram_witness,
};
use rv64::{
    native_record::CpuStepRecord,
    semantics::decoded::valid_pc,
    witness::{CpuWitnessSpec, DeviceWitness, ReplayBuffer},
};

fn validate_fetches(
    records: &[CpuStepRecord],
    spec: &CpuWitnessSpec,
    rows: usize,
) -> Result<(), &'static str> {
    let base = spec.pc_base;
    if !valid_pc(u64::from(base))
        || (spec.end_pc != 0 && !valid_pc(u64::from(spec.end_pc)))
        || rows == 0
        || rows > 1 << 23
        || u64::from(base) + rows as u64 * 4 > 1 << 32
        || records.iter().any(|record| {
            let pc = record.pc_and_micro;
            pc & 2 != 0
                || (spec.full != 0 && pc & 1 != 0)
                || pc < base
                || ((pc - base) >> 2) as usize >= rows
        })
    {
        return Err("invalid RV64 CPU ROM index");
    }
    Ok(())
}

impl DeviceWitness for Device {
    type CpuRom = (Arc<Vec<cpu_witness::Rom>>, Arc<PinnedParkPool<u8>>);
    type ProgramCounts = Arc<Vec<cpu_witness::Counts>>;
    type ImageCounts = Arc<cpu_witness::Counts>;
    type ByteCounts = Arc<cpu_witness::Counts>;
    type RamImage = Arc<ram_witness::Image>;
    type RamBatches = Arc<ram_witness::ReplayUploads>;
    type RamSource = Arc<ram_witness::Rows>;

    fn replay_buffer(rom: &Self::CpuRom, capacity: usize) -> ReplayBuffer<CpuStepRecord> {
        rom.1.try_replay(capacity).unwrap_or_else(|| ReplayBuffer::new(capacity))
    }
}

impl Device {
    #[doc(hidden)]
    pub fn blake2f_witness_to_host_for_test(
        &self,
        segments: &[rv64::witness::Blake2fSegment],
        rows: usize,
        widths: Vec<u8>,
        collect_bytes: bool,
    ) -> Result<(Vec<u8>, Option<Vec<u32>>), &'static str> {
        self.run_witness(collect_bytes, |d, uploads| {
            let counts = collect_bytes
                .then(|| cpu_witness::counts(rv64::witness::NATIVE_BYTE_BINS, d.stream, d.pool))
                .transpose()?;
            let matrix = cuda_kernels::blake2f_witness::write(
                segments,
                rows,
                widths,
                counts.as_ref(),
                d.stream,
                d.pool,
                uploads,
            )?;
            let cuda_kernels::matrix::PackedBacking::Device(bytes) = &matrix.backing else {
                return Err("expected CUDA BLAKE2F witness");
            };
            let bytes =
                bytes.to_host_vec_on(d.stream).map_err(|_| "CUDA BLAKE2F witness download")?;
            let bins = counts
                .map(|counts| counts.to_host_vec_on(d.stream))
                .transpose()
                .map_err(|_| "CUDA BLAKE2F byte count download")?;
            Ok((bytes, bins))
        })
    }

    fn cpu_replay<T: Copy + 'static>(
        &self,
        records: &[T],
        replay: Option<&ReplayBuffer<T>>,
        facts: bool,
        kind: &str,
        writer: impl FnOnce(
            Terminal<'_>,
            &mut PinnedSlabPool,
            &DeviceAllocation<T>,
            Option<&mut cpu_witness::Timings>,
        ) -> Result<BackendTrace<CudaResident>, &'static str>,
    ) -> Result<BackendTrace<CudaResident>, &'static str> {
        let mut timing = cpu_witness::Timings::enabled();
        let begin = std::time::Instant::now();
        let upload = |slabs: &mut PinnedSlabPool, timer: Option<&mut cpu_witness::Timings>| {
            let timing = timer.map(|t| &mut t.upload);
            match replay {
                Some(buffer) => slabs.allocate_replay(buffer, timing),
                None => slabs.allocate_timed(records, timing),
            }
        };
        // Large CPU replay buffers can be copied while the prior Main uses
        // the compute permit. The native ingress bounds the waiting owners.
        let mut staged = if !self.role.in_pair() && size_of_val(records) >= STAGING_TILE_BYTES {
            let pool = self.session.pool();
            let reservation = {
                let _scope = CudaDeviceScope::new(self.session.device_id())
                    .map_err(|_| "select CUDA CPU replay upload device")?;
                let capacity =
                    pool.fast_available_bytes().map_err(|_| "CUDA CPU replay upload capacity")?;
                let upload_bytes = size_of_val(records);
                self.reserve_prefetch(capacity / PREFETCH_SHARE, false, |_| upload_bytes)
            };
            if let Some(reservation) = reservation {
                let flight = CudaInFlightScope::with_reporter(
                    self.session.recovery_handle(),
                    Some(Self::error_reporter(Arc::clone(&self.failure))),
                );
                let stream = self.session.producer_stream();
                let mut slabs = PinnedSlabPool::new(&self.host, stream, pool);
                let device_records = upload(&mut slabs, timing.as_mut())?;
                let ready = CudaEvent::new().map_err(|_| "CUDA CPU replay upload event")?;
                ready.record(stream).map_err(|_| "CUDA CPU replay upload completion")?;
                Some((slabs, Some(device_records), ready, flight, reservation))
            } else {
                None
            }
        } else {
            None
        };
        let ready_at = begin.elapsed();
        let prefetched = staged.is_some();
        let mut entered = std::time::Duration::ZERO;
        let trace = self.run_witness(facts, |d, uploads| {
            entered = begin.elapsed();
            let mut on_compute;
            let records = if let Some((_, pending, ready, _, _)) = staged.as_mut() {
                let wait = timing.as_ref().map(|_| DeviceInterval::begin(d.stream)).transpose()?;
                d.stream.wait_event(ready).map_err(|_| "CUDA CPU replay upload dependency")?;
                if let (Some(timing), Some(wait)) = (&mut timing, wait) {
                    wait.end(d.stream)?;
                    timing.wait = Some(wait);
                }
                on_compute = pending.take().unwrap();
                on_compute.rebind_drop_stream(d.stream);
                &on_compute
            } else {
                on_compute = upload(uploads, timing.as_mut())?;
                &on_compute
            };
            writer(d, uploads, records, timing.as_mut())
        })?;
        if let Some((slabs, _, _ready, mut flight, reservation)) = staged {
            // The consumer retirement followed the upload-completion event.
            unsafe { slabs.retire_completed() };
            flight.complete();
            drop(flight);
            drop(reservation);
        }
        if let Some(timing) = timing {
            tracing::debug!(target: "zkdtvm::diagnostics",
                "CPU_DMA bytes={} prefetch={} stage_ns={} admission_ns={} consumer_ns={}",
                size_of_val(records),
                prefetched,
                ready_at.as_nanos(),
                (entered - ready_at).as_nanos(),
                (begin.elapsed() - entered).as_nanos()
            );
            timing.report(kind, records.len(), size_of_val(records))?;
        }
        Ok(trace)
    }

    fn static_columns(
        &self,
        source: &cpu_witness::Counts,
        capacity: usize,
        image: bool,
    ) -> Result<Vec<Option<BackendTrace<CudaResident>>>, &'static str> {
        use p3_field::AbstractField;
        self.run_phase(true, |d| {
            let blocks = cpu_witness::static_columns(source, capacity, image, d.stream, d.pool)?;
            Ok(blocks
                .into_iter()
                .map(|block| block.map(|trace| device_original(trace, vec![F::zero()])))
                .collect())
        })
    }

    fn run_witness<T>(
        &self,
        facts: bool,
        prepare: impl FnOnce(Terminal<'_>, &mut PinnedSlabPool) -> Result<T, &'static str>,
    ) -> Result<T, &'static str> {
        let mut uploads = None;
        let result = self.run_phase(facts, |d| {
            let uploads = uploads.insert(PinnedSlabPool::new(d.host, d.stream, d.pool));
            prepare(d, uploads)
        });
        if result.is_ok() {
            // run_phase joins the consumer stream before releasing its permit.
            unsafe { uploads.unwrap().retire_completed() };
        }
        result
    }
}

impl<P: Send + Sync + 'static> rv64::witness::MachineBackend<F, BackendTrace<CudaResident>, P>
    for Device
{
    type Witness = Self;

    fn uses_call_writer(&self) -> bool {
        true
    }

    fn call_witness(
        &self,
        records: rv64::witness::CallRecords<'_>,
        widths: Vec<u8>,
        byte_counts: Option<&Arc<cpu_witness::Counts>>,
    ) -> Result<Option<BackendTrace<CudaResident>>, &'static str> {
        use p3_field::AbstractField;
        let bytes = byte_counts.map(Arc::as_ref);
        let mut timing = cpu_witness::Timings::enabled();
        let plan = cpu_witness::CallUpload::new(records)?;
        let pool = self.session.pool();
        // Call generation is CPU intensive even for small inputs. As in
        // CPU replay, charge only the pending DMA buffer to prefetch.
        let reservation = if self.role.in_pair() {
            None
        } else {
            let _scope = CudaDeviceScope::new(self.session.device_id())
                .map_err(|_| "select CUDA call upload device")?;
            let capacity = pool.fast_available_bytes().map_err(|_| "CUDA call upload capacity")?;
            let upload_bytes = plan.bytes();
            self.reserve_prefetch(capacity / PREFETCH_SHARE, false, |_| upload_bytes)
        };
        let mut plan = Some(plan);
        let mut staged = if let Some(reservation) = reservation {
            let flight = CudaInFlightScope::with_reporter(
                self.session.recovery_handle(),
                Some(Self::error_reporter(Arc::clone(&self.failure))),
            );
            let stream = self.session.producer_stream();
            let mut slabs = PinnedSlabPool::new(&self.host, stream, pool);
            let input = plan.take().unwrap().submit(&mut slabs, timing.as_mut())?;
            Some((slabs, Some(input), flight, reservation))
        } else {
            None
        };
        let padding = vec![F::zero(); widths.len()];
        let (trace, kind, n, size) = self.run_witness(bytes.is_some(), |d, uploads| {
            let records = if let Some((_, input, _, _)) = staged.as_mut() {
                input.take().unwrap()
            } else {
                plan.unwrap().submit(uploads, timing.as_mut())?
            };
            let (packed, kind, n, size) = cpu_witness::write_calls(
                records,
                widths,
                bytes,
                d.stream,
                d.pool,
                uploads,
                timing.as_mut(),
            )?;
            Ok((device_original(packed, padding), kind, n, size))
        })?;
        if let Some((slabs, _, mut flight, reservation)) = staged {
            // The compute stream waited on ready and has now retired.
            unsafe { slabs.retire_completed() };
            flight.complete();
            drop(flight);
            drop(reservation);
        }
        if let Some(timing) = timing {
            tracing::debug!(target: "zkdtvm::diagnostics", "CALL_DMA kind={} prefetch={}", kind, timing.wait.is_some());
            timing.report(kind, n, size)?;
        }
        Ok(Some(trace))
    }

    fn prepare_cpu_rom(
        &self,
        entries: &[rv64::native_record::CpuRomRecord],
    ) -> Result<Option<<Self as DeviceWitness>::CpuRom>, &'static str> {
        let mirrors = (0..self.worker_count())
            .map(|i| self.worker(i).run_witness(true, |_, uploads| uploads.allocate(entries)))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Some((Arc::new(mirrors), Arc::clone(&self.main_park))))
    }

    fn ram_owner(&self, source: &<Self as DeviceWitness>::RamSource) -> usize {
        let device = source.device_id();
        (0..self.worker_count())
            .find(|&rank| Some(self.worker(rank).session.device_id()) == device)
            .expect("CUDA RAM source belongs to a worker")
    }

    fn copy_ram_access_tail(
        &self,
        source: &<Self as DeviceWitness>::RamSource,
        start: rv64::witness::RamCut,
    ) -> Result<Option<<Self as DeviceWitness>::RamSource>, &'static str> {
        let Some(peer) = self.peer.as_deref() else { return Ok(None) };
        peer.run_phase(true, |d| {
            source.copy_access_tail(
                start,
                self.session.transfer_stream(),
                self.session.pool(),
                d.stream,
                d.pool,
                &self.main_park,
            )
        })
        .map(|replica| Some(Arc::new(replica)))
    }

    fn allocate_program_counts(
        &self,
        size: usize,
    ) -> Result<<Self as DeviceWitness>::ProgramCounts, &'static str> {
        let mirrors = (0..self.worker_count())
            .map(|i| {
                self.worker(i).run_phase(true, |d| cpu_witness::counts(size, d.stream, d.pool))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Arc::new(mirrors))
    }

    fn program_witness(
        &self,
        mirrors: &<Self as DeviceWitness>::ProgramCounts,
        capacity: usize,
    ) -> Result<Vec<Option<BackendTrace<CudaResident>>>, &'static str> {
        if mirrors.len() == 1 {
            return self.static_columns(&mirrors[0], capacity, false);
        }
        let mut sums = self.run_phase(true, |d| d.read(&mirrors[0]))?;
        for (i, mirror) in mirrors.iter().enumerate().skip(1) {
            let bins = self.worker(i).run_phase(true, |d| d.read(mirror))?;
            for (sum, value) in sums.iter_mut().zip(bins) {
                *sum = sum.checked_add(value).ok_or("CUDA Program multiplicity overflow")?;
            }
        }
        let counts = self.run_phase(true, |d| d.upload(sums))?;
        self.static_columns(&counts, capacity, false)
    }

    fn image_witness(
        &self,
        source: &<Self as DeviceWitness>::ImageCounts,
        capacity: usize,
    ) -> Result<Vec<Option<BackendTrace<CudaResident>>>, &'static str> {
        self.static_columns(source, capacity, true)
    }

    fn allocate_byte_counts(
        &self,
    ) -> Result<Option<<Self as DeviceWitness>::ByteCounts>, &'static str> {
        self.run_phase(true, |d| {
            let counts = cpu_witness::counts(rv64::witness::NATIVE_BYTE_BINS, d.stream, d.pool)?;
            Ok(Some(Arc::new(counts)))
        })
    }

    fn read_byte_counts(
        &self,
        counts: &<Self as DeviceWitness>::ByteCounts,
    ) -> Result<Vec<u32>, &'static str> {
        let trace = prover_core::witness_diagnostics();
        let start = trace.then(std::time::Instant::now);
        let mut download = None;
        let bins = self.run_phase(true, |d| {
            let entered = start.map(|t| t.elapsed());
            let result = counts.to_host_vec_on(d.stream).map_err(|_| "CUDA Byte demand download");
            download = entered.zip(start.map(|t| t.elapsed()));
            result
        })?;
        if let (Some(start), Some((entered, done))) = (start, download) {
            tracing::debug!(target: "zkdtvm::diagnostics",
                "BYTE_CUDA device={} bins={} admit_ns={} download_sync_ns={} retire_ns={}",
                self.session.device_id(), bins.len(), entered.as_nanos(),
                (done - entered).as_nanos(), (start.elapsed() - done).as_nanos());
        }
        Ok(bins)
    }

    fn cpu_witness(
        &self,
        rom: &<Self as DeviceWitness>::CpuRom,
        records: &ReplayBuffer<CpuStepRecord>,
        spec: &CpuWitnessSpec,
        widths: Vec<u8>,
        padding: Vec<F>,
        counts: Option<&<Self as DeviceWitness>::ProgramCounts>,
        byte_counts: Option<&<Self as DeviceWitness>::ByteCounts>,
    ) -> Result<BackendTrace<CudaResident>, &'static str> {
        let device = Some(self.session.device_id());
        let rom = rom.0.iter().find(|m| m.device_id() == device).ok_or("CUDA ROM table owner")?;
        let counts = counts
            .map(|source| {
                source.iter().find(|m| m.device_id() == device).ok_or("CUDA Program demand owner")
            })
            .transpose()?;
        let bytes = byte_counts.map(Arc::as_ref);
        validate_fetches(records, spec, rom.len())?;
        let kind = if spec.full != 0 { "CpuFull64" } else { "Cpu64" };
        self.cpu_replay(
            records,
            Some(records),
            bytes.is_some(),
            kind,
            |d, uploads, records, timing| {
                // SAFETY: cpu_replay uploads the checked immutable slice and waits
                // for its transfer. The ROM and demand buffers belong to this worker.
                let matrix = unsafe {
                    cpu_witness::write(
                        rom, records, spec, widths, counts, bytes, d.stream, d.pool, uploads,
                        timing,
                    )?
                };
                Ok(device_original(matrix, padding))
            },
        )
    }

    fn high_witness(
        &self,
        records: &Arc<[rv64::witness::AluSpan<P, u64>]>,
        widths: Vec<u8>,
        byte_counts: Option<&<Self as DeviceWitness>::ByteCounts>,
    ) -> Result<Option<BackendTrace<CudaResident>>, &'static str> {
        use p3_field::AbstractField;
        let bytes = byte_counts.map(Arc::as_ref);
        let mut timing = cpu_witness::Timings::enabled();
        let trace = self.run_witness(bytes.is_some(), |d, uploads| {
            let padding = vec![F::zero(); widths.len()];
            let matrix = cpu_witness::wide_high(
                Arc::clone(records),
                widths,
                bytes,
                d.stream,
                d.pool,
                uploads,
                timing.as_mut(),
            )?;
            Ok(Some(device_original(matrix, padding)))
        })?;
        if let Some(timing) = timing {
            let n: usize = records.iter().map(|s| s.range.len()).sum();
            timing.report("WideHigh", n.div_ceil(8), n * size_of::<u64>())?;
        }
        Ok(trace)
    }

    fn byte_mem_witness(
        &self,
        records: &Arc<[rv64::witness::AluSpan<P, [u64; 4]>]>,
        widths: Vec<u8>,
        byte_counts: Option<&<Self as DeviceWitness>::ByteCounts>,
    ) -> Result<Option<BackendTrace<CudaResident>>, &'static str> {
        use p3_field::AbstractField;
        let bytes = byte_counts.map(Arc::as_ref);
        let mut timing = cpu_witness::Timings::enabled();
        let trace = self.run_witness(bytes.is_some(), |d, uploads| {
            let padding = vec![F::zero(); widths.len()];
            let matrix = cpu_witness::byte_mem(
                Arc::clone(records),
                widths,
                bytes,
                d.stream,
                d.pool,
                uploads,
                timing.as_mut(),
            )?;
            Ok(Some(device_original(matrix, padding)))
        })?;
        if let Some(timing) = timing {
            let n: usize = records.iter().map(|s| s.range.len()).sum();
            timing.report("ByteMem", n.div_ceil(2), n * size_of::<[u64; 4]>())?;
        }
        Ok(trace)
    }

    fn alu_witness(
        &self,
        family: rv64::witness::AluFamily,
        records: &Arc<[rv64::witness::AluSpan<P, rv64::witness::AluRecord>]>,
        widths: Vec<u8>,
        byte_counts: Option<&<Self as DeviceWitness>::ByteCounts>,
    ) -> Result<Option<BackendTrace<CudaResident>>, &'static str> {
        use p3_field::AbstractField;
        let bytes = byte_counts.map(Arc::as_ref);
        let mut timing = cpu_witness::Timings::enabled();
        let trace = self.run_witness(bytes.is_some(), |d, uploads| {
            let padding = vec![F::zero(); widths.len()];
            let matrix = cpu_witness::alu(
                family,
                Arc::clone(records),
                widths,
                bytes,
                d.stream,
                d.pool,
                uploads,
                timing.as_mut(),
            )?;
            Ok(Some(device_original(matrix, padding)))
        })?;
        if let Some(timing) = timing {
            use rv64::witness::{AluFamily, AluRecord};
            let (kind, lanes) = match family {
                AluFamily::Bitwise => ("Bitwise", 4),
                AluFamily::Shift => ("Shift", 4),
                AluFamily::Mul => ("Mul", 4),
                AluFamily::DivRem => ("DivRem", 1),
            };
            let n: usize = records.iter().map(|span| span.range.len()).sum();
            timing.report(kind, n.div_ceil(lanes), n * size_of::<AluRecord>())?;
        }
        Ok(trace)
    }

    fn prepare_ram_image(
        &self,
        entries: &[rv64::witness::RamImageEntry],
    ) -> Result<Option<<Self as DeviceWitness>::RamImage>, &'static str> {
        self.run_witness(true, |_, uploads| {
            let image = cuda_kernels::ram_witness::image(entries, uploads)?;
            Ok(Some(Arc::new(image)))
        })
    }

    fn stage_ram(
        &self,
        replayed: std::sync::mpsc::Receiver<rv64::witness::RamReplay<P>>,
    ) -> Result<rv64::witness::RamInput<P, <Self as DeviceWitness>::RamBatches>, &'static str> {
        use rv64::witness::RamInput;
        let _device = CudaDeviceScope::new(self.session.device_id())
            .map_err(|_| "select native CUDA RAM staging device")?;
        let mut flight = CudaInFlightScope::with_reporter(
            self.session.recovery_handle(),
            Some(Self::error_reporter(Arc::clone(&self.failure))),
        );
        let stream = self.session.transfer_stream();
        let started = std::time::Instant::now();
        let mut uploads = cuda_kernels::ram_witness::ReplayUploads::default();
        let mut events = 0;
        for (ordinal, effects) in replayed {
            self.record_ram_events(
                effects.iter().flat_map(|group| &group.buckets).map(Vec::len).sum(),
            );
            events += uploads.push(ordinal, effects, stream, self.session.pool())?;
            self.staged_ram_events.store(events, Ordering::Release);
        }
        uploads.finish(stream)?;
        flight.complete();
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics",
                "ZKDTVM_CUDA_RAM_STAGED events={events} seconds={:.6}",
                started.elapsed().as_secs_f64()
            );
        }
        Ok(RamInput::Device { batches: Arc::new(uploads), events })
    }

    fn prepare_ram(
        &self,
        image: &<Self as DeviceWitness>::RamImage,
        effects: rv64::witness::RamInput<P, <Self as DeviceWitness>::RamBatches>,
        capacity: usize,
    ) -> Result<rv64::witness::RamPlan<Self>, &'static str> {
        use rv64::witness::RamPlan;
        let image = Arc::clone(image);
        let result = self.run_witness(true, |d, uploads| {
            if let Some(done) = self.park_completion.lock().unwrap().take() {
                done.synchronize().map_err(|_| "Main park before RAM sort")?;
            }
            let (source, [access, origin], image_used) = cuda_kernels::ram_witness::prepare(
                image, effects, capacity, d.stream, d.pool, uploads,
            )?;
            Ok(RamPlan {
                source: Arc::new(source),
                access,
                origin,
                image_used: Arc::new(image_used),
            })
        });
        self.ram_sort_pending.store(false, Ordering::Release);
        result
    }

    fn ram_witness(
        &self,
        source: &<Self as DeviceWitness>::RamSource,
        origin: bool,
        first: usize,
        count: usize,
        start: Option<rv64::witness::RamCut>,
        end: rv64::witness::RamCut,
        widths: Vec<u8>,
        padding: Vec<F>,
        byte_counts: Option<&<Self as DeviceWitness>::ByteCounts>,
    ) -> Result<BackendTrace<CudaResident>, &'static str> {
        let bytes = byte_counts.map(Arc::as_ref);
        let mut timing = cpu_witness::Timings::enabled();
        let trace = self.run_witness(bytes.is_some(), |d, uploads| {
            let timer = timing.as_ref().map(|_| DeviceInterval::begin(d.stream)).transpose()?;
            let matrix = source.write(
                origin, first, count, start, end, widths, bytes, d.stream, d.pool, uploads,
            )?;
            if let (Some(timing), Some(timer)) = (&mut timing, timer) {
                timer.end(d.stream)?;
                timing.writer = Some(timer);
            }
            Ok(device_original(matrix, padding))
        })?;
        if let Some(timing) = timing {
            timing.report(if origin { "RamOrigin" } else { "RamAccess" }, count, 0)?;
        }
        Ok(trace)
    }

    fn keccak_witness(
        &self,
        records: &[&[rv64::witness::KeccakPermRecord]],
        layout: &rv64::witness::KeccakWitnessLayout,
        widths: Vec<u8>,
        byte_counts: Option<&<Self as DeviceWitness>::ByteCounts>,
    ) -> Result<Option<BackendTrace<CudaResident>>, &'static str> {
        use p3_field::AbstractField;
        let bytes = byte_counts.map(Arc::as_ref);
        self.run_witness(bytes.is_some(), |d, uploads| {
            let padding = vec![F::zero(); widths.len()];
            let matrix = cuda_kernels::keccak_witness::write(
                records, layout, widths, bytes, d.stream, d.pool, uploads,
            )?;
            Ok(Some(device_original(matrix, padding)))
        })
    }

    fn blake2f_witness(
        &self,
        segments: &[rv64::witness::Blake2fSegment],
        rows: usize,
        widths: Vec<u8>,
        byte_counts: Option<&<Self as DeviceWitness>::ByteCounts>,
    ) -> Result<Option<BackendTrace<CudaResident>>, &'static str> {
        use p3_field::AbstractField;
        let counts = byte_counts.map(Arc::as_ref);
        self.run_witness(counts.is_some(), |d, uploads| {
            let padding = vec![F::zero(); widths.len()];
            let matrix = cuda_kernels::blake2f_witness::write(
                segments, rows, widths, counts, d.stream, d.pool, uploads,
            )?;
            Ok(Some(device_original(matrix, padding)))
        })
    }
}

#[cfg(test)]
#[path = "cpu_tests.rs"]
mod cpu_tests;

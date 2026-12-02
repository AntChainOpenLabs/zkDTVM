//! RV32 witness creation and device-to-device transfer.

use super::*;
use cuda_kernels::{
    cpu_witness,
    cudart::allocation::{PinnedSlabPool, STAGING_TILE_BYTES},
    ram_witness,
};
use rv32::witness::Rv32DeviceWitness;

impl Rv32DeviceWitness for Device {
    type CpuRom = Arc<Vec<cpu_witness::Rom>>;
    type ProgramCounts = Arc<Vec<cpu_witness::Counts>>;
    type ImageCounts = Arc<cpu_witness::Counts>;
    type ByteCounts = Arc<cpu_witness::Counts>;
    type RamImage = Arc<ram_witness::Image>;
    type RamBatches = Arc<ram_witness::ReplayUploads>;
    type RamSource = Arc<ram_witness::Rows>;
}

impl Device {
    fn static_columns(
        &self,
        source: &cpu_witness::Counts,
        capacity: usize,
        image: bool,
    ) -> Result<Vec<Option<BackendTrace<crate::device::CudaResident>>>, &'static str> {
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

impl<P: Send + Sync + 'static>
    rv32::witness::Rv32CoreBackend<F, BackendTrace<crate::device::CudaResident>, P> for Device
{
    type Witness = Self;

    fn ram_owner(&self, source: &<Self as Rv32DeviceWitness>::RamSource) -> usize {
        let device = source.device_id();
        (0..self.worker_count())
            .find(|&rank| Some(self.worker(rank).session.device_id()) == device)
            .expect("CUDA RAM source belongs to a worker")
    }

    fn copy_ram_access_tail(
        &self,
        source: &<Self as Rv32DeviceWitness>::RamSource,
        start: rv32::witness::RamCut,
    ) -> Result<Option<<Self as Rv32DeviceWitness>::RamSource>, &'static str> {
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

    fn prepare_cpu_rom(
        &self,
        entries: &[rv32::witness::CpuRomRecord],
    ) -> Result<Option<<Self as Rv32DeviceWitness>::CpuRom>, &'static str> {
        let mirrors = (0..self.worker_count())
            .map(|i| {
                self.worker(i).run_witness(true, |_, uploads| {
                    cuda_kernels::cpu_witness::rom(entries, uploads)
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Some(Arc::new(mirrors)))
    }

    fn allocate_program_counts(
        &self,
        size: usize,
    ) -> Result<<Self as Rv32DeviceWitness>::ProgramCounts, &'static str> {
        let mirrors = (0..self.worker_count())
            .map(|i| {
                self.worker(i)
                    .run_phase(true, |d| cuda_kernels::cpu_witness::counts(size, d.stream, d.pool))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Arc::new(mirrors))
    }

    fn program_witness(
        &self,
        mirrors: &<Self as Rv32DeviceWitness>::ProgramCounts,
        capacity: usize,
    ) -> Result<Vec<Option<BackendTrace<crate::device::CudaResident>>>, &'static str> {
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
        source: &<Self as Rv32DeviceWitness>::ImageCounts,
        capacity: usize,
    ) -> Result<Vec<Option<BackendTrace<crate::device::CudaResident>>>, &'static str> {
        self.static_columns(source, capacity, true)
    }

    fn allocate_byte_counts(
        &self,
    ) -> Result<Option<<Self as Rv32DeviceWitness>::ByteCounts>, &'static str> {
        self.run_phase(true, |d| {
            let counts = cuda_kernels::cpu_witness::counts(
                rv32::witness::NATIVE_BYTE_BINS,
                d.stream,
                d.pool,
            )?;
            Ok(Some(Arc::new(counts)))
        })
    }

    fn read_byte_counts(
        &self,
        counts: &<Self as Rv32DeviceWitness>::ByteCounts,
    ) -> Result<Vec<u32>, &'static str> {
        self.run_phase(true, |d| {
            counts.to_host_vec_on(d.stream).map_err(|_| "CUDA Byte demand download")
        })
    }

    fn cpu_witness(
        &self,
        rom: &<Self as Rv32DeviceWitness>::CpuRom,
        records: &[rv32::witness::CpuStepRecord],
        spec: &rv32::witness::CpuWitnessSpec,
        widths: Vec<u8>,
        padding: Vec<F>,
        counts: Option<&<Self as Rv32DeviceWitness>::ProgramCounts>,
        byte_counts: Option<&<Self as Rv32DeviceWitness>::ByteCounts>,
    ) -> Result<BackendTrace<crate::device::CudaResident>, &'static str> {
        let device = Some(self.session.device_id());
        let rom = rom.iter().find(|m| m.device_id() == device).ok_or("CUDA ROM table owner")?;
        let counts = counts
            .map(|source| {
                source.iter().find(|m| m.device_id() == device).ok_or("CUDA Program demand owner")
            })
            .transpose()?;
        let bytes = byte_counts.map(Arc::as_ref);
        // Large CPU replay buffers can be copied while the prior Main uses
        // the compute permit. The native ingress bounds the waiting owners.
        let mut staged = if !self.role.in_pair() && size_of_val(records) >= STAGING_TILE_BYTES {
            let pool = self.session.pool();
            let reservation = {
                let _scope = CudaDeviceScope::new(self.session.device_id())
                    .map_err(|_| "select CUDA CPU replay upload device")?;
                let capacity =
                    pool.fast_available_bytes().map_err(|_| "CUDA CPU replay upload capacity")?;
                self.reserve_prefetch(size_of_val(records), capacity / PREFETCH_SHARE, false)
            };
            if let Some(reservation) = reservation {
                let flight = CudaInFlightScope::with_reporter(
                    self.session.recovery_handle(),
                    Some(Self::error_reporter(Arc::clone(&self.failure))),
                );
                let stream = self.session.producer_stream();
                let mut slabs = PinnedSlabPool::new(&self.host, stream, pool);
                let device_records = slabs.allocate(records)?;
                let ready = CudaEvent::new().map_err(|_| "CUDA CPU replay upload event")?;
                ready.record(stream).map_err(|_| "CUDA CPU replay upload completion")?;
                Some((slabs, Some(device_records), ready, flight, reservation))
            } else {
                None
            }
        } else {
            None
        };
        let trace = self.run_witness(bytes.is_some(), |d, uploads| {
            let mut on_compute;
            let records = if let Some((_, pending, ready, _, _)) = staged.as_mut() {
                d.stream.wait_event(ready).map_err(|_| "CUDA CPU replay upload dependency")?;
                on_compute = pending.take().unwrap();
                on_compute.rebind_drop_stream(d.stream);
                &on_compute
            } else {
                on_compute = uploads.allocate(records)?;
                &on_compute
            };
            let matrix = cuda_kernels::cpu_witness::write(
                rom, records, spec, widths, counts, bytes, d.stream, d.pool, uploads,
            )?;
            Ok(device_original(matrix, padding))
        })?;
        if let Some((slabs, _, _ready, mut flight, reservation)) = staged {
            // The consumer retirement followed the upload-completion event.
            unsafe { slabs.retire_completed() };
            flight.complete();
            drop(flight);
            drop(reservation);
        }
        Ok(trace)
    }

    fn alu_witness(
        &self,
        family: rv32::witness::AluWitness,
        records: &Arc<[rv32::witness::AluSpan<P>]>,
        widths: Vec<u8>,
        byte_counts: Option<&<Self as Rv32DeviceWitness>::ByteCounts>,
    ) -> Result<Option<BackendTrace<crate::device::CudaResident>>, &'static str> {
        use p3_field::AbstractField;
        let bytes = byte_counts.map(Arc::as_ref);
        self.run_witness(bytes.is_some(), |d, uploads| {
            let padding = vec![F::zero(); widths.len()];
            let matrix = cuda_kernels::cpu_witness::alu(
                family,
                Arc::clone(records),
                widths,
                bytes,
                d.stream,
                d.pool,
                uploads,
            )?;
            Ok(Some(device_original(matrix, padding)))
        })
    }

    fn fixed256_witness(
        &self,
        code: u32,
        records: &[&[rv32::witness::Fixed256Record]],
        widths: Vec<u8>,
        byte_counts: Option<&<Self as Rv32DeviceWitness>::ByteCounts>,
    ) -> Result<Option<BackendTrace<crate::device::CudaResident>>, &'static str> {
        let bytes = byte_counts.map(Arc::as_ref);
        self.run_witness(bytes.is_some(), |d, uploads| {
            use p3_field::AbstractField;
            let padding = vec![F::zero(); widths.len()];
            let matrix = cuda_kernels::cpu_witness::fixed256(
                code, records, widths, bytes, d.stream, d.pool, uploads,
            )?;
            Ok(Some(device_original(matrix, padding)))
        })
    }

    fn divrem256_witness(
        &self,
        records: &[&[rv32::witness::DivRem256Record]],
        widths: Vec<u8>,
        byte_counts: Option<&<Self as Rv32DeviceWitness>::ByteCounts>,
    ) -> Result<Option<BackendTrace<crate::device::CudaResident>>, &'static str> {
        use p3_field::AbstractField;
        let bytes = byte_counts.map(Arc::as_ref);
        self.run_witness(bytes.is_some(), |d, uploads| {
            let padding = vec![F::zero(); widths.len()];
            let matrix = cuda_kernels::cpu_witness::divrem256(
                records, widths, bytes, d.stream, d.pool, uploads,
            )?;
            Ok(Some(device_original(matrix, padding)))
        })
    }

    fn prepare_ram_image(
        &self,
        entries: &[rv32::witness::RamImageEntry],
    ) -> Result<Option<<Self as Rv32DeviceWitness>::RamImage>, &'static str> {
        self.run_witness(true, |_, uploads| {
            let image = cuda_kernels::ram_witness::image(entries, uploads)?;
            Ok(Some(Arc::new(image)))
        })
    }

    fn stage_ram(
        &self,
        replayed: std::sync::mpsc::Receiver<rv32::witness::RamReplay<P>>,
    ) -> Result<rv32::witness::RamInput<P, <Self as Rv32DeviceWitness>::RamBatches>, &'static str>
    {
        use rv32::witness::RamInput;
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
        image: &<Self as Rv32DeviceWitness>::RamImage,
        effects: rv32::witness::RamInput<P, <Self as Rv32DeviceWitness>::RamBatches>,
        imports: &[rv32::witness::HintImportRecord],
        capacity: usize,
    ) -> Result<rv32::witness::RamPlan<Self>, &'static str> {
        use rv32::witness::RamPlan;
        let image = Arc::clone(image);
        let result = self.run_witness(true, |d, uploads| {
            if let Some(done) = self.park_completion.lock().unwrap().take() {
                done.synchronize().map_err(|_| "Main park before RAM sort")?;
            }
            let (source, [access, origin], image_used) = cuda_kernels::ram_witness::prepare(
                image, effects, imports, capacity, d.stream, d.pool, uploads,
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
        source: &<Self as Rv32DeviceWitness>::RamSource,
        origin: bool,
        first: usize,
        count: usize,
        start: Option<rv32::witness::RamCut>,
        end: rv32::witness::RamCut,
        widths: Vec<u8>,
        padding: Vec<F>,
        byte_counts: Option<&<Self as Rv32DeviceWitness>::ByteCounts>,
    ) -> Result<BackendTrace<crate::device::CudaResident>, &'static str> {
        let bytes = byte_counts.map(Arc::as_ref);
        self.run_witness(bytes.is_some(), |d, uploads| {
            let matrix = source.write(
                origin, first, count, start, end, widths, bytes, d.stream, d.pool, uploads,
            )?;
            Ok(device_original(matrix, padding))
        })
    }

    fn keccak_witness(
        &self,
        records: &[&[rv32::witness::KeccakPermRecord]],
        layout: &rv32::witness::KeccakWitnessLayout,
        widths: Vec<u8>,
        byte_counts: Option<&<Self as Rv32DeviceWitness>::ByteCounts>,
    ) -> Result<Option<BackendTrace<crate::device::CudaResident>>, &'static str> {
        use p3_field::AbstractField;
        let bytes = byte_counts.map(Arc::as_ref);
        self.run_witness(true, |d, uploads| {
            let padding = vec![F::zero(); widths.len()];
            let matrix = cuda_kernels::keccak_witness::write(
                records, layout, widths, bytes, d.stream, d.pool, uploads,
            )?;
            Ok(Some(device_original(matrix, padding)))
        })
    }
}

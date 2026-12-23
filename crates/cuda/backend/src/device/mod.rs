//! Native CUDA request capacity, with setup material kept on the host.
use crate::{
    pcs_commit::compact::{CompactCommitData, CompactSource, EncodingBudget},
    pcs_config::{grind_seal_blake3, BackendChallenge as E, BackendVal as F},
    pcs_open::{
        pcs_open_functional_cuda, CompactInput, CompactReplica, FunctionalReplica,
        GpuMerkleStackedRef, OriginalTree, PreparedQuery, WhirOpenParams,
    },
    reduction::{self, CudaOriginal, OriginalStorage},
    row_eval::numerics::{AuxiliaryColumns, PreparedPreprocessing, Terminal},
    staged_backend::StackedMatrix,
};
pub type CudaResident = Arc<cuda_kernels::matrix::PackedMatrix<F>>;

impl prover_core::engine::backend::TraceBackend for Device {
    type Resident = CudaResident;

    fn execution_topology(&self) -> ExecutionTopology {
        // Both single-GPU and paired CUDA paths stream encoded codewords through
        // VRAM and only park compact digests/leaves on host memory.
        ExecutionTopology::cuda(if self.role == DeviceRole::PairPrimary { 2 } else { 1 }, true)
    }

    fn device_rates(&self) -> prover_core::engine::cost::DeviceRates {
        prover_core::engine::cost::DeviceRates::cuda(self.hardware.multiprocessors as usize)
    }
}

impl prover_core::engine::backend::TraceBackend for ReadyMain {
    type Resident = CudaResident;

    fn execution_topology(&self) -> ExecutionTopology {
        ExecutionTopology::cuda(if self.peer.is_some() { 2 } else { 1 }, true)
    }

    fn device_rates(&self) -> prover_core::engine::cost::DeviceRates {
        prover_core::engine::cost::DeviceRates::cuda(self.multiprocessors)
    }
}

pub use cuda_kernels::cudart::error::CudaError as RuntimeError;
use cuda_kernels::{
    cudart::{
        allocation::{DeviceAllocation, HostUpload, ParkRange, PinnedParkPool},
        hardware::DeviceHardwareInfo,
        memory_pool::{CudaMemPool, CudaMemPoolUsage},
        resource::{
            CudaContext, CudaDeviceScope, CudaGroupAdmission, CudaInFlightScope, CudaPermit,
            CudaSession, RetirementOrder,
        },
        stream::{CudaEvent, CudaStream},
    },
    jit::GateModules,
    matrix::{DeviceCompressedMatrixConcrete, MatrixStorage},
};
use p3_matrix::compressed::CompressedMatrix;
use pcs::whir::{
    mlpcs::{MlOpeningContext, OpeningStorage},
    paired::CompactGeometry,
};
use prover_core::{
    engine::{
        auxiliary::{NativeSource, SourceLayout},
        backend::{
            Backend, Batch, CoreBackend, LocalAuxiliaryWrite, LocalRows, MatrixBackend,
            NativeGroupRows, Original, OriginalUse, ReadyMainShape, SealBackend,
        },
        cost::ExecutionTopology,
        gkr::{GkrProof, InputClaim},
        hart_rows::NativePacking,
        raw::{BackendTrace, MatrixId, PackedBytes, Rows},
        row_protocol::{JointInputs, LookupInputs, TerminalNumerics},
        rows::{LocalAuxiliaryInput, RowSources},
        sumcheck::SumcheckTranscript,
        working_set::{LocalWorkspace, WorkingSet},
    },
    ir::program::Affine,
    protocol::{
        hash::ByteDigest,
        protocol_config,
        staged::{PcsSchedule, ProtocolDriver},
        traits::OpeningProof,
        ByteHashStage, CompactProtocol, ConfigClass, HartSuite, TerminalSuite,
    },
    schema::manifest::profile::Profile,
    ProofProtocol,
};
use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering},
    Arc, Mutex,
};

pub(super) const PREFETCH_SHARE: usize = 7;
type PhaseIntervals = Arc<std::sync::Mutex<Vec<(std::time::Instant, std::time::Instant)>>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DeviceRole {
    Single,
    PairPrimary,
    PairPeer,
}

impl DeviceRole {
    const fn in_pair(self) -> bool {
        !matches!(self, Self::Single)
    }
}

#[derive(Clone)]
pub struct Device {
    role: DeviceRole,
    hardware: DeviceHardwareInfo,
    intervals: Option<PhaseIntervals>,
    peer: Option<Box<Device>>,
    gates: Arc<GateModules>,
    session: CudaSession,
    host: Arc<WorkingSet>,
    main_park: Arc<PinnedParkPool<u8>>,
    live_ram_events: Arc<AtomicUsize>,
    staged_ram_events: Arc<AtomicUsize>,
    ram_sort_pending: Arc<AtomicBool>,

    native_cpu_group_width: Arc<AtomicUsize>,
    prefetch: Arc<Mutex<PrefetchLedger>>,
    pending_main: Arc<PendingMain>,
    park_completion: Arc<Mutex<Option<CudaEvent>>>,
    bytes: usize,
    failure: Arc<Mutex<Option<RuntimeError>>>,
    prepared: Option<Arc<PreparedPreprocessing>>,
}

impl Device {
    // Choose and charge the same set under the ledger lock. No CUDA operations
    // or allocation of device memory may run inside the selector.
    fn reserve_prefetch(
        &self,
        limit: usize,
        is_main: bool,
        select: impl FnOnce(usize) -> usize,
    ) -> Option<PrefetchReservation> {
        let mut ledger = self.prefetch.lock().unwrap();
        let bytes = select(limit.saturating_sub(ledger.used_bytes));
        let used = ledger.used_bytes.checked_add(bytes)?;
        if used > limit || (is_main && (ledger.main_active || bytes == 0)) {
            return None;
        }
        ledger.used_bytes = used;
        ledger.main_active |= is_main;
        Some(PrefetchReservation { ledger: Arc::clone(&self.prefetch), bytes, is_main })
    }

    fn error_reporter(
        failure: Arc<Mutex<Option<RuntimeError>>>,
    ) -> Arc<dyn Fn(Option<RuntimeError>, String) + Send + Sync> {
        Arc::new(move |code, cause| {
            if let Some(code) = code {
                failure.lock().unwrap().get_or_insert(code);
            }
            tracing::error!("ZKDTVM_CUDA_ERROR {cause}");
        })
    }

    pub fn take_runtime_error(&self) -> Option<RuntimeError> {
        self.failure.lock().unwrap().take()
    }

    pub fn new(device: usize, host: Arc<WorkingSet>) -> Result<Self, &'static str> {
        Self::open(device, host, None, 104usize << 30, DeviceRole::Single)
    }

    pub fn pair(first: usize, second: usize, host: Arc<WorkingSet>) -> Result<Self, &'static str> {
        if first == second {
            return Err("two distinct CUDA devices required");
        }
        let mut primary =
            Self::open(first, host.clone(), None, 32usize << 30, DeviceRole::PairPrimary)?;
        let mut peer = Self::open(second, host, Some(&primary), 0, DeviceRole::PairPeer)?;
        peer.failure = Arc::clone(&primary.failure);
        primary.peer = Some(Box::new(peer));
        Ok(primary)
    }

    fn open(
        device: usize,
        host: Arc<WorkingSet>,
        primary: Option<&Self>,
        initial_park: usize,
        role: DeviceRole,
    ) -> Result<Self, &'static str> {
        let _scope = CudaDeviceScope::new(device).map_err(|_| "select native CUDA device")?;
        let hardware =
            DeviceHardwareInfo::query(device).map_err(|_| "query CUDA device hardware")?;
        let session = CudaContext::new(device)
            .and_then(|c| c.session())
            .map_err(|_| "initialize native CUDA session")?;
        let bytes = session
            .pool()
            .available_bytes()
            .map_err(|_| "query native CUDA budget")?
            .saturating_sub(256 << 20);
        if bytes == 0 {
            return Err("native CUDA session has no proving capacity");
        }
        session.pool().prepare_staging(&host)?;
        let main_park = if let Some(primary) = primary {
            session.pool().share_digest_park(primary.session.pool())?;
            Arc::clone(&primary.main_park)
        } else {
            session.pool().prepare_digest_park(&host)?;
            let park =
                Arc::new(PinnedParkPool::new(&host, device, 4 << 30, "CUDA native Main park"));
            let preallocate = if host.limit() >= 320usize << 30 {
                initial_park
            } else if role == DeviceRole::Single && host.limit() == 168usize << 30 {
                // Reserve eight 4 GiB Main slabs within the same host limit.
                (32usize << 30).min(initial_park)
            } else if host.limit() >= 96usize << 30 {
                let step = 4usize << 30;
                (((host.limit() - (64usize << 30)) / 4) / step * step).min(initial_park)
            } else {
                0
            };
            if preallocate != 0 {
                park.preallocate(preallocate)?;
            }
            park
        };
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics",
                "ZKDTVM_CUDA_SESSION rayon_threads={} device={device} role={role:?} sm_count={} capability={:?}",
                rayon::current_num_threads(), hardware.multiprocessors, hardware.compute_capability
            );
        }
        let cubins =
            primary.map_or_else(Default::default, |device| Arc::clone(device.gates.cubin_cache()));
        let gates =
            Arc::new(GateModules::new(device, Arc::clone(session.consumer_stream()), cubins));
        Ok(Self {
            role,
            hardware,
            peer: None,
            intervals: (role.in_pair() && prover_core::diag_enabled())
                .then(PhaseIntervals::default),
            gates,
            session,
            host,
            main_park,
            live_ram_events: Default::default(),
            staged_ram_events: Default::default(),
            ram_sort_pending: Default::default(),
            native_cpu_group_width: Default::default(),
            prefetch: Default::default(),
            pending_main: Default::default(),
            park_completion: Default::default(),
            bytes,
            failure: Default::default(),
            prepared: None,
        })
    }

    /// Measure the union of admitted phases on each worker. Facts and compute may overlap.
    pub fn report_pair(&self, started: std::time::Instant) -> Result<(), &'static str> {
        if !prover_core::diag_enabled() {
            return Ok(());
        }
        let Some(peer) = &self.peer else {
            return Ok(());
        };
        let end = std::time::Instant::now();
        let mut edges = Vec::new();
        for (rank, worker) in [self, peer.as_ref()].into_iter().enumerate() {
            let Some(intervals) = &worker.intervals else { continue };
            let intervals = intervals.lock().unwrap();
            for &(begin, finish) in intervals.iter() {
                edges.push((begin, rank, 1i32));
                edges.push((finish, rank, -1i32));
            }
            let usage = worker.usage()?;
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_GPU_WORKER rank={rank} phases={} cuda_used_peak={} cuda_reserved_peak={} cuda_sampled_outside_peak={}",
                intervals.len(), usage.peak_used, usage.peak_reserved, usage.sampled_outside_peak);
        }
        edges.sort_unstable_by_key(|e| e.0);
        let mut counts = [0i32; 2];
        let mut seconds = [0.0f64; 4];
        let mut cursor = started;
        for (when, rank, delta) in edges {
            let mask = usize::from(counts[0] > 0) + 2 * usize::from(counts[1] > 0);
            seconds[mask] += when.duration_since(cursor).as_secs_f64();
            counts[rank] += delta;
            cursor = when;
        }
        seconds[0] += end.duration_since(cursor).as_secs_f64();
        tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_GPU_PHASE_LEDGER no_permit_s={:.6} primary_only_s={:.6} peer_only_s={:.6} concurrent_s={:.6}",
            seconds[0], seconds[1], seconds[2], seconds[3]);
        Ok(())
    }

    pub fn usage(&self) -> Result<CudaMemPoolUsage, &'static str> {
        let _scope = CudaDeviceScope::new(self.session.device_id())
            .map_err(|_| "select native CUDA usage device")?;
        self.session.pool().usage().map_err(|_| "read native CUDA peaks")
    }

    pub fn begin_request(&self) -> Result<(), RuntimeError> {
        self.take_runtime_error();
        if let Some(peer) = &self.peer {
            peer.begin_request()?;
        }
        let _scope = CudaDeviceScope::new(self.session.device_id())?;
        if let Some(intervals) = &self.intervals {
            intervals.lock().unwrap().clear();
        }
        self.host.reset_peak();
        self.live_ram_events.store(0, Ordering::Relaxed);
        self.staged_ram_events.store(0, Ordering::Relaxed);
        self.ram_sort_pending.store(self.role != DeviceRole::PairPeer, Ordering::Relaxed);
        self.session.pool().reset_usage_peaks()
    }

    pub(crate) fn run<T>(
        &self,
        op: impl FnOnce(Terminal<'_>) -> Result<T, &'static str>,
    ) -> Result<T, &'static str> {
        self.run_phase(false, op)
    }

    fn run_phase<T>(
        &self,
        facts: bool,
        op: impl FnOnce(Terminal<'_>) -> Result<T, &'static str>,
    ) -> Result<T, &'static str> {
        let mut phase = self.admit_phase(facts)?;
        let result = op(phase.terminal());
        if let Err(error) = result.as_ref() {
            tracing::error!("ZKDTVM_CUDA_PHASE_FAILED error={error}");
        }
        let retired = phase.retire(if result.is_ok() {
            RetirementOrder::ConsumerOrdered
        } else {
            RetirementOrder::RecoverProducer
        });
        match result {
            Ok(value) => retired.map(|()| value),
            Err(error) => Err(error),
        }
    }

    fn admit_phase(&self, facts: bool) -> Result<Phase<'_>, &'static str> {
        let scope = CudaDeviceScope::new(self.session.device_id())
            .map_err(|_| "select native CUDA phase device")?;
        let queued = std::time::Instant::now();
        let permit = if facts { self.session.acquire_facts() } else { self.session.acquire() }
            .map_err(|_| "admit native CUDA phase")?;
        self.phase(permit, scope, queued)
    }

    fn phase(
        &self,
        permit: CudaPermit,
        scope: CudaDeviceScope,
        queued: std::time::Instant,
    ) -> Result<Phase<'_>, &'static str> {
        let flight = CudaInFlightScope::with_reporter(
            permit.recovery_handle(),
            Some(Self::error_reporter(Arc::clone(&self.failure))),
        );
        let admitted = std::time::Instant::now();
        let bytes = permit
            .pool()
            .available_bytes()
            .map_err(|_| "query native CUDA phase capacity")?
            .min(self.bytes);
        Ok(Phase {
            device: self,
            bytes,
            queued,
            admitted,
            resources: Some((permit, flight)),
            _scope: scope,
        })
    }

    fn run_recursive<T>(
        &self,
        op: impl FnOnce(Terminal<'_>) -> Result<T, &'static str>,
    ) -> Result<T, &'static str> {
        let Some(peer) = self.peer.as_deref() else { return self.run(op) };
        let workers = [self, peer];
        let sessions = [self.session.clone(), peer.session.clone()];
        let queued = std::time::Instant::now();
        let (rank, reservation) =
            CudaSession::reserve_first(&sessions).map_err(|_| "reserve recursive CUDA worker")?;
        let worker = workers[rank];
        let scope = CudaDeviceScope::new(worker.session.device_id())
            .map_err(|_| "bind recursive CUDA worker")?;
        let mut phase = worker.phase(reservation.activate(), scope, queued)?;
        let result = op(phase.terminal());
        let retired = phase.retire(if result.is_ok() {
            RetirementOrder::ConsumerOrdered
        } else {
            RetirementOrder::RecoverProducer
        });
        result.and_then(|value| retired.map(|()| value))
    }

    fn with_pair<T>(
        &self,
        host: Option<Arc<WorkingSet>>,
        run: impl FnOnce(&mut ReadyMain) -> Result<T, &'static str>,
    ) -> Result<Option<T>, &'static str> {
        use crate::staged_backend::DeviceLane;
        let Some(peer) = self.peer.as_deref() else { return Ok(None) };
        let devices = [self, peer];
        let sessions = [self.session.clone(), peer.session.clone()];
        let queued = std::time::Instant::now();
        // Final stages already own their host workspace. In-flight CUDA phases
        // retire with admitted backing and nonblocking host reservations.
        let reservations =
            CudaSession::reserve_set(&sessions).map_err(|_| "reserve native CUDA pair")?;
        let (admission, mut permits) = CudaGroupAdmission::activate(
            reservations,
            Self::error_reporter(Arc::clone(&self.failure)),
        );
        let began = std::time::Instant::now();
        let ready = |rank: usize| -> Result<ReadyMain, &'static str> {
            let worker = devices[rank];
            let permit = &permits[rank];
            let _device =
                CudaDeviceScope::new(permit.device_id()).map_err(|_| "bind native CUDA group")?;
            let bytes = permit
                .pool()
                .available_bytes()
                .map_err(|_| "query native CUDA group capacity")?
                .min(worker.bytes);
            let mut ready = ReadyMain::new(Terminal {
                host: host.as_ref().unwrap_or(&worker.host),
                bytes,
                multiprocessors: worker.hardware.multiprocessors as usize,
                stream: permit.consumer_stream(),
                companion: Some(permit.producer_stream()),
                pool: permit.pool(),
                gates: Some(&worker.gates),
                prepared: worker.prepared.as_ref(),
            });
            ready.lane = Some(DeviceLane { group: Arc::clone(admission.scope()), rank });
            ready.park = Some(Arc::clone(&worker.main_park));
            Ok(ready)
        };
        let mut flight = CudaInFlightScope::new(admission.scope().recovery_handle(0));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut leader = ready(0)?;
            leader.peer = Some(Box::new(ready(1)?));
            run(&mut leader)
        }));
        let order = if matches!(&result, Ok(Ok(_))) && !admission.scope().failed() {
            RetirementOrder::ConsumerOrdered
        } else {
            RetirementOrder::RecoverProducer
        };
        let mut retired = true;
        for permit in &mut permits {
            retired &= permit.retire_resources(order).is_ok();
        }
        drop(permits);
        retired &= admission.finish_after_join();
        if retired && !flight.was_recovered() {
            flight.complete();
        }
        drop(flight);
        let end = std::time::Instant::now();
        for worker in devices {
            if let Some(intervals) = &worker.intervals {
                intervals.lock().unwrap().push((began, end));
            }
        }
        pcs::whir::profile::add_ms("cuda.wait_ms", (began - queued).as_millis());
        pcs::whir::profile::add_ms("cuda.service_ms", (end - began).as_millis());
        let value = match result {
            Ok(value) => value?,
            Err(payload) => std::panic::resume_unwind(payload),
        };
        if !retired {
            return Err("retire native CUDA pair");
        }
        Ok(Some(value))
    }
}

pub(crate) struct Phase<'a> {
    device: &'a Device,
    bytes: usize,
    queued: std::time::Instant,
    admitted: std::time::Instant,
    resources: Option<(CudaPermit, CudaInFlightScope)>,
    _scope: CudaDeviceScope,
}

impl Phase<'_> {
    pub(crate) fn terminal(&self) -> Terminal<'_> {
        let (permit, _) = self.resources.as_ref().unwrap();
        Terminal {
            host: &self.device.host,
            bytes: self.bytes,
            multiprocessors: self.device.hardware.multiprocessors as usize,
            stream: permit.consumer_stream(),
            companion: Some(permit.producer_stream()),
            pool: permit.pool(),
            gates: Some(&self.device.gates),
            prepared: self.device.prepared.as_ref(),
        }
    }

    fn retire(&mut self, order: RetirementOrder) -> Result<(), &'static str> {
        let Some((mut permit, mut flight)) = self.resources.take() else {
            return Ok(());
        };
        let retired = permit.retire_resources(order).map_err(|_| "retire native CUDA phase");
        if retired.is_ok() && !flight.was_recovered() {
            flight.complete();
        }
        if let Some(intervals) = &self.device.intervals {
            intervals.lock().unwrap().push((self.admitted, std::time::Instant::now()));
        }
        pcs::whir::profile::add_ms("cuda.wait_ms", (self.admitted - self.queued).as_millis());
        pcs::whir::profile::add_ms("cuda.service_ms", self.admitted.elapsed().as_millis());
        tracing::debug!(
            wait_s = (self.admitted - self.queued).as_secs_f64(),
            service_s = self.admitted.elapsed().as_secs_f64(),
            bytes = self.bytes,
            "Native CUDA phase"
        );
        retired
    }
}
impl Drop for Phase<'_> {
    fn drop(&mut self) {
        let _ = self.retire(RetirementOrder::RecoverProducer);
    }
}

struct Algebra<'a>(&'a Device, Option<Arc<WorkingSet>>, &'a Arc<PreparedPreprocessing>);

fn compact_sources(
    d: &Terminal<'_>,
    raw: &[BackendTrace<crate::device::CudaResident>],
) -> Vec<CompactSource> {
    raw.iter()
        .map(|trace| match trace {
            BackendTrace::Compressed(m) => d.prepared_columns(Some(m.id())).map_or_else(
                || CompactSource::Compressed(m.original()),
                |columns| columns.compact_source(m),
            ),
            BackendTrace::Packed(m) => CompactSource::Packed(Arc::new(
                cuda_kernels::matrix::PackedMatrix::from_native(m, d.stream, d.pool),
            )),
            BackendTrace::Resident(m) => CompactSource::Packed(Terminal::original(m)),
        })
        .collect()
}

fn device_original(
    matrix: cuda_kernels::matrix::PackedMatrix<F>,
    padding: Vec<F>,
) -> BackendTrace<crate::device::CudaResident> {
    BackendTrace::Resident(Arc::new(prover_core::engine::raw::Resident {
        id: MatrixId::fresh(),
        widths: matrix.element_bytes.clone(),
        stored: matrix.rows,
        height: matrix.total_height,
        padding,
        backing: Arc::new(matrix),
    }))
}

impl TerminalNumerics<F, E, crate::device::CudaResident> for Algebra<'_> {
    fn gkr(
        &mut self,
        input: LookupInputs<'_, F, E, crate::device::CudaResident>,
        tape: &mut impl SumcheckTranscript<E>,
    ) -> Result<(GkrProof<E>, InputClaim<E>), &'static str> {
        self.0.run(|n| {
            let host = self.1.as_ref().unwrap_or(n.host);
            Terminal { host, prepared: Some(self.2), ..n }.gkr(input, tape)
        })
    }

    fn joint_many(
        &mut self,
        inputs: &[JointInputs<'_, '_, F, E, crate::device::CudaResident>],
        tape: &mut impl SumcheckTranscript<E>,
    ) -> Result<Vec<prover_core::engine::row_protocol::JointResult<E>>, &'static str> {
        self.0.run(|n| {
            let host = self.1.as_ref().unwrap_or(n.host);
            Terminal { host, prepared: Some(self.2), ..n }.joint_many(inputs, tape)
        })
    }
}

impl<T: ByteHashStage, const RECORD: bool> MatrixBackend<CompactProtocol<T, RECORD>> for Device {
    type Data = CudaOriginal;

    fn commit_traces(
        &self,
        suite: &CompactProtocol<T, RECORD>,
        raw: &[BackendTrace<crate::device::CudaResident>],
        _stack: Option<usize>,
    ) -> Result<(ByteDigest, Self::Data), &'static str> {
        self.run(|d| {
            reduction::commit_original_sources(
                suite,
                compact_sources(&d, raw),
                d.host,
                d.bytes,
                d.stream,
                d.companion,
                d.pool,
                OriginalStorage::Parked,
                None,
            )
        })
    }

    fn evaluate(&self, raw: &CompressedMatrix<F>, point: &[E]) -> Result<Vec<E>, &'static str> {
        self.run(|d| d.dot_columns(RowSources::new(raw, None), 0..raw.width(), false, point))
    }
}

impl<T: ByteHashStage, const RECORD: bool> Backend<CompactProtocol<T, RECORD>> for Device {
    type Aux = AuxiliaryColumns;
    type Ready = ReadyMain;

    fn grind_lookup(
        &self,
        challenger: &prover_core::protocol::transcript::BlakeChallenger<RECORD>,
        bits: usize,
    ) -> Result<F, &'static str> {
        self.run(|d| crate::pcs_config::grind_lookup_blake3(challenger, bits, d.stream, d.pool))
    }

    fn with_auxiliary_phase<R>(
        &self,
        workspace: Option<&LocalWorkspace>,
        profile: Option<Profile>,
        run: impl FnOnce(&ReadyMain) -> Result<R, &'static str>,
    ) -> Result<R, &'static str> {
        let backing = workspace.and_then(|workspace| workspace.cuda_backing(None));
        self.run_phase(backing.is_some(), |d| {
            let mut ready = ReadyMain::new(d);
            if let Some(backing) = backing {
                ready.host = backing;
            }
            ready.retain_native_p = profile == Some(Profile::Cpu)
                || (profile == Some(Profile::SortedRam) && !self.role.in_pair());
            if profile != Some(Profile::Cpu) || self.role.in_pair() {
                return run(&ready);
            }
            ready.pending_main = Some(self.pending_main.clone());
            let _window = self.pending_main.open();
            run(&ready)
        })
    }

    fn write_local_auxiliary(
        &self,
        layout: &SourceLayout,
        forms: &[Affine<E>],
        rows: RowSources<'_, F, crate::device::CudaResident>,
    ) -> Result<AuxiliaryColumns, &'static str> {
        self.run(|d| d.write_local_auxiliary(layout, forms, rows, d.bytes / 4))
    }

    fn write_native_auxiliary(
        &self,
        source: &NativeSource<E>,
        rows: RowSources<'_, F, crate::device::CudaResident>,
    ) -> Result<AuxiliaryColumns, &'static str> {
        self.run(|d| d.write_native_auxiliary(source, rows, d.bytes / 4))
    }

    fn auxiliary_totals(auxiliary: &Self::Aux) -> (&[E], &[u64]) {
        (&auxiliary.sums, &auxiliary.counts)
    }

    fn prove_local_auxiliary(
        &self,
        inputs: &mut [LocalAuxiliaryInput<
            '_,
            F,
            E,
            AuxiliaryColumns,
            crate::device::CudaResident,
        >],
        tape: &mut ProtocolDriver<CompactProtocol<T, RECORD>>,
    ) -> Result<Vec<LocalRows>, &'static str> {
        self.run(|d| d.prove_local_auxiliary(inputs, tape, None))
    }

    fn evaluate_rows(
        &self,
        rows: RowSources<'_, F, crate::device::CudaResident>,
        width: usize,
        prep: bool,
        point: &[E],
    ) -> Result<Vec<E>, &'static str> {
        if width == 0 {
            return Ok(Vec::new());
        }
        self.run(|d| d.dot_columns(rows, 0..width, prep, point))
    }

    fn commit_auxiliary<'a>(
        &self,
        suite: &CompactProtocol<T, RECORD>,
        columns: &[&Self::Aux],
        native: Option<NativePacking>,
    ) -> Result<(ByteDigest, Batch<'a, CompactProtocol<T, RECORD>, Self>), &'static str> {
        self.run(|d| {
            let (root, original) =
                reduction::commit_auxiliary(suite, columns, native, &d, None, None)?;
            Ok((root, Batch { raw: Vec::new(), original: Original::Request(original) }))
        })
    }

    fn native_stride_claims(
        &self,
        batch: &Batch<'_, CompactProtocol<T, RECORD>, Self>,
        _: &[p3_matrix::Dimensions],
        _: usize,
        point: &[E],
        _: NativePacking,
    ) -> Result<Vec<Vec<E>>, &'static str> {
        let Original::Request(original) = &batch.original else {
            return Err("native strided original");
        };
        self.run(|d| original.compact().stride_claims(point, &d))
    }

    fn with_ready_main<R>(
        &self,
        suite: &CompactProtocol<T, RECORD>,
        shape: ReadyMainShape<'_>,
        workspace: Option<&LocalWorkspace>,
        run: impl FnOnce(
            &<Self as Backend<CompactProtocol<T, RECORD>>>::Ready,
            Option<&LocalWorkspace>,
        ) -> Result<R, &'static str>,
    ) -> Result<R, &'static str> {
        let backing = workspace.and_then(|w| w.cuda_backing(Some(shape.raw_bytes)));
        let algebra = workspace.map_or(0, LocalWorkspace::algebra_bytes);
        let mut run = Some(run);
        if shape.cooperate {
            if let Some(value) = self.with_pair(backing.clone(), |ready| {
                ready.encoding = reduction::ready_encoding(suite, shape, ready.bytes, algebra)?;
                if let Some(encoding) = &ready.encoding {
                    let peer = ready.peer.as_deref_mut().unwrap();
                    ready.group_encoding = Some(encoding.group_budget(ready.bytes));
                    peer.group_encoding = Some(encoding.group_budget(peer.bytes));
                }
                run.take().unwrap()(ready, None)
            })? {
                return Ok(value);
            }
        }
        self.run_recursive(|d| {
            let mut view = ReadyMain::new(d);
            if let Some(backing) = backing {
                view.host = backing;
            }
            view.encoding = reduction::ready_encoding(suite, shape, d.bytes, algebra)?;
            run.take().unwrap()(&view, None)
        })
    }

    fn open(
        &self,
        suite: &CompactProtocol<T, RECORD>,
        tape: &mut ProtocolDriver<CompactProtocol<T, RECORD>>,
        batches: Vec<Batch<'_, CompactProtocol<T, RECORD>, Self>>,
        point: &[E],
        values: &[Vec<Vec<E>>],
        context: &MlOpeningContext,
        _storage: OpeningStorage,
    ) -> Result<OpeningProof<CompactProtocol<T, RECORD>>, &'static str> {
        self.run(|d| {
            ReadyMain::new(d).open(
                suite,
                tape,
                batches.into_iter().map(Batch::rebind).collect(),
                point,
                values,
                context,
                _storage,
            )
        })
    }

    fn prove_twist(
        &self,
        main: Rows<'_, F, crate::device::CudaResident>,
        first_column: usize,
        initial: &[[F; prover_core::engine::twist::WORD_LIMBS];
             prover_core::engine::twist::REGISTERS],
        final_: &[[F; prover_core::engine::twist::WORD_LIMBS];
             prover_core::engine::twist::REGISTERS],
        tape: &mut ProtocolDriver<CompactProtocol<T, RECORD>>,
    ) -> Result<
        (
            prover_core::engine::twist::Proof<E>,
            [prover_core::engine::global_rows::LinearClaim<E>; 2],
        ),
        &'static str,
    > {
        self.run(|d| {
            let (proof, claims) = d.prove_twist(main, first_column, initial, final_, tape)?;
            Ok((proof, claims.main_openings(0, first_column)))
        })
    }
}

pub struct ReadyMain {
    gates: Option<Arc<GateModules>>,
    prepared: Option<Arc<PreparedPreprocessing>>,
    host: Arc<WorkingSet>,
    bytes: usize,
    multiprocessors: usize,
    stream: Arc<CudaStream>,
    companion: Option<Arc<CudaStream>>,
    pool: CudaMemPool,
    encoding: Option<reduction::ReadyEncoding>,
    group_encoding: Option<EncodingBudget>,
    retain_native_p: bool,
    pending_main: Option<Arc<PendingMain>>,
    local_aux_bytes: AtomicUsize,
    // Pending compute-stream uploads retain the parked pages through this
    // phase, including errors. HostUpload waits for its DMA event on drop.
    direct_main: Mutex<Vec<HostUpload<PackedBytes>>>,
    local_replica: Mutex<Option<(Vec<bool>, crate::row_eval::numerics::LocalAuxiliaryReplica)>>,
    main_replicas:
        Mutex<std::collections::BTreeMap<MatrixId, BackendTrace<crate::device::CudaResident>>>,
    park: Option<Arc<PinnedParkPool<u8>>>,
    lane: Option<crate::staged_backend::DeviceLane>,
    peer: Option<Box<ReadyMain>>,
}

type UploadSlot = Mutex<Option<Upload>>;
pub(crate) type MainUpload = Arc<UploadSlot>;

pub(crate) struct Upload {
    // Wait for the DMA before releasing the destination allocation.
    host: Option<HostUpload<PackedBytes>>,
    allocation: DeviceAllocation<u8>,
    _reservation: Arc<PrefetchReservation>,
    source: Option<(PackedBytes, Arc<CudaStream>, CudaMemPool)>,
    recorded: bool,
}

impl Upload {
    fn submit(&mut self, at: &'static str) -> Result<(), &'static str> {
        if let Some((source, stream, pool)) = self.source.take() {
            let host = self.host.insert(HostUpload::new(source, (), &stream, &pool));
            // SAFETY: matching immutable pinned source and allocation.
            // HostUpload protects the source through the recorded event.
            unsafe { self.allocation.enqueue_copy_from_host(host.source.as_slice()) }
                .map_err(|_| "CUDA Main prefetch upload")?;
            host.record_dma().map_err(|_| "CUDA Main prefetch event")?;
            self.recorded = true;
            if prover_core::diag_enabled() {
                tracing::debug!(target: "zkdtvm::diagnostics","CUDA_MAIN_SUBMIT at={at} bytes={}",self.allocation.byte_len());
            }
        }
        self.recorded.then_some(()).ok_or("previous CUDA Main prefetch failed")
    }
}

// Only the original owns its allocation. Cancellation can retire a queued
// group without any future call into the row engine.
#[derive(Default)]
pub(crate) struct PendingMain {
    queue: Mutex<Option<Vec<std::sync::Weak<UploadSlot>>>>,
}

struct Window<'a>(&'a PendingMain);

impl Drop for Window<'_> {
    fn drop(&mut self) {
        self.0.queue.lock().unwrap_or_else(|e| e.into_inner()).take();
    }
}

impl PendingMain {
    fn open(&self) -> Window<'_> {
        *self.queue.lock().unwrap() = Some(Vec::new());
        Window(self)
    }

    pub(crate) fn issue(&self) -> Result<(), &'static str> {
        let Some(list) = self.queue.lock().unwrap().take() else { return Ok(()) };
        for weak in list {
            if let Some(slot) = weak.upgrade() {
                if let Some(upload) = slot.lock().unwrap().as_mut() {
                    upload.submit("replay")?;
                }
            }
        }
        Ok(())
    }
}

type AuxiliaryDownload = HostUpload<ParkRange<u8>>;

#[derive(Default)]
struct PrefetchLedger {
    used_bytes: usize,
    main_active: bool,
}

struct PrefetchReservation {
    ledger: Arc<Mutex<PrefetchLedger>>,
    bytes: usize,
    is_main: bool,
}

impl Drop for PrefetchReservation {
    fn drop(&mut self) {
        let mut ledger = self.ledger.lock().unwrap_or_else(|error| error.into_inner());
        ledger.used_bytes -= self.bytes;
        if self.is_main {
            ledger.main_active = false;
        }
    }
}

impl ReadyMain {
    fn new(d: Terminal<'_>) -> Self {
        Self {
            gates: d.gates.cloned(),
            prepared: d.prepared.cloned(),
            host: Arc::clone(d.host),
            bytes: d.bytes,
            multiprocessors: d.multiprocessors,
            stream: Arc::clone(d.stream),
            pool: d.pool.clone(),
            companion: d.companion.cloned(),
            encoding: None,
            group_encoding: None,
            retain_native_p: false,
            pending_main: None,
            local_aux_bytes: AtomicUsize::new(0),
            direct_main: Mutex::new(Vec::new()),
            local_replica: Mutex::new(None),
            main_replicas: Default::default(),
            park: None,
            lane: None,
            peer: None,
        }
    }

    fn terminal(&self) -> Terminal<'_> {
        Terminal {
            host: &self.host,
            bytes: self.bytes,
            multiprocessors: self.multiprocessors,
            stream: &self.stream,
            companion: self.companion.as_ref(),
            pool: &self.pool,
            gates: self.gates.as_ref(),
            prepared: self.prepared.as_ref(),
        }
    }

    fn known_trace(
        source: cuda_kernels::blake3_witness::WitnessRows<Vec<F>>,
    ) -> BackendTrace<CudaResident> {
        use cuda_kernels::blake3_witness::WitnessRows;
        match source {
            WitnessRows::Host(source) => BackendTrace::Packed(source),
            WitnessRows::Resident(matrix, padding) => device_original(matrix, padding),
        }
    }

    fn witness_capacity(&self) -> Result<(usize, usize), &'static str> {
        let bytes = self
            .pool
            .available_bytes()
            .map_err(|_| "native BLAKE original capacity")?
            .min(self.bytes);
        let resident = self
            .encoding
            .as_ref()
            .map_or(bytes / 4, |e| bytes.saturating_sub(e.required + e.tree + (256 << 20)));
        Ok((bytes, resident))
    }

    fn witness_trace(
        &self,
        source: cuda_kernels::blake3_witness::WitnessRows,
    ) -> Result<BackendTrace<crate::device::CudaResident>, &'static str> {
        use cuda_kernels::blake3_witness::WitnessRows;
        match source {
            WitnessRows::Host(source) => Ok(BackendTrace::Packed(source)),
            WitnessRows::Resident(matrix, ()) => {
                // Only the compression writer produces its dummy row on device.
                let pad = matrix.row_window(matrix.rows, 0, true, self.stream.clone(), &self.pool);
                let padding = pad
                    .values
                    .to_host_vec_on(&self.stream)
                    .map_err(|_| "native original padding read")?;
                Ok(device_original(matrix, padding))
            }
        }
    }

    fn on_peer<T>(
        &self,
        run: impl FnOnce(&ReadyMain) -> Result<T, &'static str>,
    ) -> Result<T, &'static str> {
        let peer = self.peer.as_deref().expect("paired CUDA witness owner");
        let lane = peer.lane.as_ref().unwrap();
        lane.group.submit(lane.rank, || run(peer))
    }

    fn generate_pair<T: Send>(
        &self,
        local: impl FnOnce(&ReadyMain) -> Result<T, &'static str>,
        remote: impl FnOnce(&ReadyMain) -> Result<T, &'static str> + Send,
    ) -> Result<(T, Option<T>), &'static str> {
        if self.peer.is_none() {
            return Ok((local(self)?, None));
        }
        std::thread::scope(|scope| {
            let peer = scope.spawn(move || self.on_peer(remote));
            let local = local(self);
            let peer = peer.join().map_err(|_| "recursive witness replica panicked")?;
            Ok((local?, Some(peer?)))
        })
    }

    fn keep_main_replicas<'a>(
        &self,
        traces: impl IntoIterator<Item = &'a BackendTrace<crate::device::CudaResident>>,
        replicas: impl IntoIterator<Item = BackendTrace<crate::device::CudaResident>>,
    ) {
        let mut stored = self.main_replicas.lock().unwrap();
        for (trace, replica) in traces.into_iter().zip(replicas) {
            if let BackendTrace::Resident(source) = trace {
                stored.insert(source.id, replica);
            }
        }
    }

    fn replicated_main(
        &self,
        raw: &[BackendTrace<crate::device::CudaResident>],
    ) -> Result<Vec<BackendTrace<crate::device::CudaResident>>, &'static str> {
        let stored = self.main_replicas.lock().unwrap();
        raw.iter()
            .map(|source| match source {
                BackendTrace::Resident(row) => {
                    stored.get(&row.id).cloned().ok_or("missing recursive Main replica")
                }
                _ => Ok(source.clone()),
            })
            .collect()
    }

    fn replica_rows(
        &self,
        rows: &[RowSources<'_, F, crate::device::CudaResident>],
    ) -> Result<Vec<Option<BackendTrace<crate::device::CudaResident>>>, &'static str> {
        let stored = self.main_replicas.lock().unwrap();
        rows.iter()
            .map(|rows| match rows.main() {
                Rows::Resident(row) => {
                    stored.get(&row.id).cloned().map(Some).ok_or("missing recursive row replica")
                }
                _ => Ok(None),
            })
            .collect()
    }

    fn assign_local_auxiliary(
        rows: &[RowSources<'_, F, crate::device::CudaResident>],
        programs: &[prover_core::ir::program::Program<E>],
    ) -> Vec<bool> {
        let work = programs
            .iter()
            .zip(rows)
            .map(|(program, source)| {
                source.main().height()
                    * (program.main_width + 4 * program.gates.len() + 4 * program.lookups.len())
            })
            .collect::<Vec<_>>();
        let mut ranks = (0..work.len()).collect::<Vec<_>>();
        ranks.sort_by_key(|&rank| std::cmp::Reverse(work[rank]));
        let mut assigned = vec![false; work.len()];
        let mut local = work.iter().sum::<usize>();
        let mut remote = 0;
        for rank in ranks {
            let next = work[rank];
            if local.max(remote) > (local - next).max(remote + next) {
                assigned[rank] = true;
                local -= next;
                remote += next;
            }
        }
        assigned
    }

    fn mirror_local_auxiliary(
        &self,
        sources: &[Option<AuxiliaryColumns>],
        downloads: Vec<Option<AuxiliaryDownload>>,
        writes: &[LocalAuxiliaryWrite<'_, crate::device::CudaResident>],
        writers: &[Option<bool>],
        assigned: &[bool],
    ) -> Result<Vec<Option<AuxiliaryColumns>>, &'static str> {
        let transfer = self.lane.as_ref().unwrap().session().transfer_stream();
        let remote = self.lane.as_ref().unwrap().rank != 0;
        let d = self.terminal();
        let mut uploads = Vec::new();
        let mut replicas = sources
            .iter()
            .zip(downloads)
            .zip(writes)
            .map(|((source, download), &(layout, forms, _))| {
                let Some(source) = source.as_ref().filter(|_| writers[layout.rank].is_some())
                else {
                    return Ok(None);
                };
                let matrix = if let Some(download) = download {
                    let m =
                        source.matrix.resident().expect("downloaded resident auxiliary columns");
                    let values = DeviceAllocation::alloc_async_from_pool(
                        m.values.len(),
                        transfer.clone(),
                        &self.pool,
                    )
                    .map_err(|_| "allocate mirrored recursive auxiliary columns")?;
                    uploads.push(
                        download
                            .upload_into(&values, 0, transfer, &self.pool)
                            .map_err(|_| "upload mirrored recursive auxiliary columns")?,
                    );
                    Arc::new(MatrixStorage::Resident(DeviceCompressedMatrixConcrete {
                        values,
                        log_n: m.log_n,
                        num_poly: m.num_poly,
                        truly_height: m.truly_height,
                        gpu_mem_height: m.gpu_mem_height,
                        no_pad: m.no_pad,
                    }))
                } else {
                    Arc::clone(&source.matrix)
                };
                let rows = (remote == assigned[layout.rank]).then_some((layout, forms.len()));
                source.commitment_replica(matrix, &d, rows).map(Some)
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        for upload in uploads {
            upload.wait().map_err(|_| "retire recursive auxiliary transfer")?;
        }
        for replica in replicas.iter_mut().flatten() {
            if let Some(MatrixStorage::Resident(matrix)) = Arc::get_mut(&mut replica.matrix) {
                matrix.values.rebind_drop_stream(&self.stream);
            }
        }
        Ok(replicas)
    }
}

impl<T: ByteHashStage, const RECORD: bool> MatrixBackend<CompactProtocol<T, RECORD>> for ReadyMain {
    type Data = CudaOriginal;

    fn commit_traces(
        &self,
        suite: &CompactProtocol<T, RECORD>,
        raw: &[BackendTrace<crate::device::CudaResident>],
        _stack: Option<usize>,
    ) -> Result<(ByteDigest, Self::Data), &'static str> {
        let d = self.terminal();
        if let (Some(peer), Some(budget)) = (self.peer.as_deref(), &self.group_encoding) {
            use crate::staged_backend::{
                commit_device_group, DeviceCommitDescriptor, DeviceCommitMode,
            };
            let sources = compact_sources(&d, raw);
            let replica = self.replicated_main(raw)?;
            let replica = self.on_peer(|peer| Ok(compact_sources(&peer.terminal(), &replica)))?;
            let dims = sources.iter().map(CompactSource::dimensions).collect::<Vec<_>>();
            let layout = pcs::whir::PairedBatchLayout::with_geometry(
                pcs::whir::PairedBatchKind::Main,
                &dims,
                <CompactProtocol<T, RECORD> as ProofProtocol>::compact_geometry(),
            )
            .map_err(|_| "recursive Compact Main layout")?;
            let descriptors = [budget, peer.group_encoding.as_ref().unwrap()]
                .into_iter()
                .map(|budget| DeviceCommitDescriptor {
                    log_blowup: suite.pcs().config.fri.log_blowup,
                    branch: cuda_kernels::ntt_mle::NttBranch::FULL,
                    mode: DeviceCommitMode::Compact {
                        layout: layout.clone(),
                        encoding_budget: Some(budget.clone()),
                    },
                })
                .collect();
            let lanes = [self.lane.clone().unwrap(), peer.lane.clone().unwrap()];
            let tree = commit_device_group(vec![sources, replica], &lanes, descriptors)?;
            let root = prover_core::protocol::blake3::bytes(tree.root()).into();
            return Ok((root, CudaOriginal::from_tree(tree)));
        }
        let bytes = d
            .pool
            .available_bytes()
            .map_err(|_| "native Main capacity after writing originals")?
            .min(d.bytes);
        let storage =
            self.encoding.as_ref().map_or(OriginalStorage::Parked, OriginalStorage::Ready);
        reduction::commit_original_sources(
            suite,
            compact_sources(&d, raw),
            d.host,
            bytes,
            d.stream,
            d.companion,
            d.pool,
            storage,
            None,
        )
    }

    fn evaluate(&self, raw: &CompressedMatrix<F>, point: &[E]) -> Result<Vec<E>, &'static str> {
        self.terminal().dot_columns(RowSources::new(raw, None), 0..raw.width(), false, point)
    }
}

impl<T: ByteHashStage, const RECORD: bool> Backend<CompactProtocol<T, RECORD>> for ReadyMain {
    type Aux = AuxiliaryColumns;
    type Ready = Self;

    fn grind_lookup(
        &self,
        challenger: &prover_core::protocol::transcript::BlakeChallenger<RECORD>,
        bits: usize,
    ) -> Result<F, &'static str> {
        let device = self.terminal();
        crate::pcs_config::grind_lookup_blake3(challenger, bits, device.stream, device.pool)
    }

    fn with_auxiliary_phase<R>(
        &self,
        _: Option<&LocalWorkspace>,
        _: Option<Profile>,
        run: impl FnOnce(&Self) -> Result<R, &'static str>,
    ) -> Result<R, &'static str> {
        run(self)
    }

    fn stage_native_main(
        &self,
        batch: &mut Batch<'_, CompactProtocol<T, RECORD>, Self>,
    ) -> Result<Vec<(usize, BackendTrace<crate::device::CudaResident>)>, &'static str> {
        use cuda_kernels::matrix::{PackedBacking, PackedMatrix};
        let Original::Request(original) = &mut batch.original else { return Ok(Vec::new()) };
        if !original.tree.helpers.is_empty() {
            return Ok(Vec::new());
        }
        let sources = &mut original.tree.compact.as_mut().unwrap().sources;
        let bytes = sources
            .iter()
            .filter_map(|source| match source {
                CompactSource::Packed(matrix) => match &matrix.backing {
                    PackedBacking::Host(bytes) => Some(bytes.len()),
                    PackedBacking::Device(_) => None,
                },
                _ => None,
            })
            .sum::<usize>();
        if bytes == 0 {
            return Ok(Vec::new());
        }
        let available = self
            .pool
            .available_bytes()
            .map_err(|_| "CUDA native original capacity")?
            .min(self.bytes);
        // Main and Aux share the existing optional residency allowance.
        let stage_others = bytes <= available / 4;
        let mut resident = Vec::new();
        let mut parked = 0;
        let mut early = 0;
        for (rank, source) in sources.iter_mut().enumerate() {
            let CompactSource::Packed(matrix) = source else { continue };
            let PackedBacking::Host(bytes) = &matrix.backing else { continue };
            let BackendTrace::Packed(old) = &batch.raw[rank] else {
                return Err("CUDA packed Main owner");
            };
            if matches!(bytes, PackedBytes::Parked(_)) {
                parked += bytes.len();
            }
            let allocation = if let Some(upload) = original.prefetched.remove(&rank) {
                let mut upload = upload.lock().unwrap().take().ok_or("missing Main upload")?;
                if upload.recorded {
                    early += bytes.len();
                }
                // Late reservation or no previous CPU round.
                upload.submit("late")?;
                upload
                    .host
                    .as_ref()
                    .ok_or("missing CUDA Main DMA")?
                    .order_on(&self.stream)
                    .map_err(|_| "CUDA native Main prefetch dependency")?;
                let mut allocation = upload.allocation;
                allocation.rebind_drop_stream(&self.stream);
                allocation
            } else if stage_others && matches!(bytes, PackedBytes::Parked(_)) {
                // The original resides on pinned pages. Keep the allocation on
                // the consumer stream, avoiding an extra host staging pass.
                let allocation = DeviceAllocation::alloc_async_from_pool(
                    bytes.len(),
                    self.stream.clone(),
                    &self.pool,
                )
                .map_err(|_| "CUDA native parked allocation")?;
                let mut host = HostUpload::new(bytes.clone(), (), &self.stream, &self.pool);
                let source = host.source.as_slice();
                // SAFETY: source is immutable and held until the recorded event.
                // The fresh destination and all consumers use the same stream.
                unsafe { allocation.enqueue_copy_from_host(source) }
                    .map_err(|_| "CUDA native parked upload")?;
                host.record_dma().map_err(|_| "CUDA native parked DMA event")?;
                self.direct_main.lock().unwrap().push(host);
                allocation
            } else if stage_others {
                DeviceAllocation::from_host_staged(bytes.as_slice(), &self.stream, &self.pool)
                    .map_err(|_| "CUDA native original upload")?
            } else {
                if matrix.formats.device_id() != Some(self.pool.device_id() as usize) {
                    *matrix = Arc::new(PackedMatrix::from_native(old, &self.stream, &self.pool));
                }
                continue;
            };
            let device = PackedMatrix::new(
                PackedBacking::Device(allocation),
                matrix.total_height,
                matrix.rows,
                matrix.element_bytes.clone(),
                &self.stream,
                &self.pool,
            );
            let padding = (0..old.widths.len()).map(|column| old.get(old.stored, column)).collect();
            let trace = device_original(device, padding);
            let BackendTrace::Resident(handle) = &trace else { unreachable!() };
            *matrix = Terminal::original(handle);
            batch.raw[rank] = trace.clone();
            resident.push((rank, trace));
        }
        if parked != 0 && prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics",
                "ZKDTVM_CUDA_MAIN_PREFETCH_CONSUME parked={parked} early={early}");
        }
        if !resident.is_empty() && prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_PACKED_REUSE sources={} bytes={bytes}", resident.len());
        }
        Ok(resident)
    }

    fn write_local_auxiliary(
        &self,
        layout: &SourceLayout,
        forms: &[Affine<E>],
        rows: RowSources<'_, F, crate::device::CudaResident>,
    ) -> Result<AuxiliaryColumns, &'static str> {
        let d = self.terminal();
        let retained = self.local_aux_bytes.load(Ordering::Relaxed);
        let available = d.pool.available_bytes().map_err(|_| "CUDA ready Aux capacity")?;
        // All these originals remain live through opening. The residency
        // allowance covers the whole proof so its row folds have room.
        let limit = ((available + retained).min(d.bytes) / 4).saturating_sub(retained);
        let columns = d.write_local_auxiliary(layout, forms, rows, limit)?;
        if let Some(matrix) = columns.matrix.resident() {
            self.local_aux_bytes.fetch_add(matrix.values.byte_len(), Ordering::Relaxed);
        }
        Ok(columns)
    }

    fn write_native_auxiliary(
        &self,
        source: &NativeSource<E>,
        rows: RowSources<'_, F, crate::device::CudaResident>,
    ) -> Result<AuxiliaryColumns, &'static str> {
        let d = self.terminal();
        let available =
            d.pool.available_bytes().map_err(|_| "CUDA ready Aux capacity")?.min(d.bytes);
        d.write_native_auxiliary(source, rows, available / 4)
    }

    fn auxiliary_totals(auxiliary: &Self::Aux) -> (&[E], &[u64]) {
        (&auxiliary.sums, &auxiliary.counts)
    }

    fn prove_local_auxiliary(
        &self,
        inputs: &mut [LocalAuxiliaryInput<
            '_,
            F,
            E,
            AuxiliaryColumns,
            crate::device::CudaResident,
        >],
        tape: &mut ProtocolDriver<CompactProtocol<T, RECORD>>,
    ) -> Result<Vec<LocalRows>, &'static str> {
        if let (Some(peer), [input]) = (self.peer.as_deref(), &*inputs) {
            if let Some((assigned, replica)) = self.local_replica.lock().unwrap().take() {
                return self.terminal().prove_local_auxiliary_pair(
                    &peer.terminal(),
                    peer.lane.as_ref().unwrap(),
                    input,
                    &assigned,
                    &replica,
                    tape,
                );
            }
        }
        self.terminal().prove_local_auxiliary(inputs, tape, self.pending_main.as_deref())
    }

    fn evaluate_rows(
        &self,
        rows: RowSources<'_, F, crate::device::CudaResident>,
        width: usize,
        prep: bool,
        point: &[E],
    ) -> Result<Vec<E>, &'static str> {
        if width == 0 {
            return Ok(Vec::new());
        }
        self.terminal().dot_columns(rows, 0..width, prep, point)
    }

    fn commit_auxiliary<'a>(
        &self,
        suite: &CompactProtocol<T, RECORD>,
        columns: &[&Self::Aux],
        native: Option<NativePacking>,
    ) -> Result<(ByteDigest, Batch<'a, CompactProtocol<T, RECORD>, Self>), &'static str> {
        let d = self.terminal();
        let local = self.local_replica.lock().unwrap();
        let (root, original) = if let (Some((_, replica)), Some(peer), Some(budget)) =
            (&*local, self.peer.as_deref(), &self.group_encoding)
        {
            let peer_columns = replica.columns.iter().collect::<Vec<_>>();
            let lanes = [self.lane.clone().unwrap(), peer.lane.clone().unwrap()];
            let budgets = vec![budget.clone(), peer.group_encoding.as_ref().unwrap().clone()];
            reduction::commit_auxiliary(
                suite,
                columns,
                native,
                &d,
                None,
                Some((&lanes, &peer_columns, budgets)),
            )?
        } else {
            let budget = if native.is_some() && self.retain_native_p {
                let rows =
                    columns.iter().map(|column| 1usize << column.matrix.log_n()).sum::<usize>();
                let available = d
                    .pool
                    .available_bytes()
                    .map_err(|_| "native P encoding capacity")?
                    .min(d.bytes);
                // Leave the quarter-folded Main basis, inverse folds, and
                // opening scratch before retaining any commitment codewords.
                let spare = available.saturating_sub(400 * rows + (2 << 30)).min(2 << 30);
                (spare >= 128 << 20).then(|| EncodingBudget::prefer_p(spare, 512 << 20, spare))
            } else {
                None
            };
            reduction::commit_auxiliary(suite, columns, native, &d, budget, None)?
        };
        Ok((root, Batch { raw: Vec::new(), original: Original::Request(original) }))
    }

    fn write_local_auxiliary_batch(
        &self,
        writes: &[LocalAuxiliaryWrite<'_, crate::device::CudaResident>],
        member: Option<(
            &[RowSources<'_, F, crate::device::CudaResident>],
            &[prover_core::ir::program::Program<E>],
        )>,
    ) -> Result<Vec<AuxiliaryColumns>, &'static str> {
        use crate::row_eval::numerics::{LocalAuxiliaryReplica, XorAuxiliary};
        use prover_core::engine::raw::RowBacking;
        let write = <Self as Backend<CompactProtocol<T, RECORD>>>::write_local_auxiliary;
        let started = std::time::Instant::now();
        let xor =
            member.map(|(_, programs)| XorAuxiliary::new(writes, programs)).transpose()?.flatten();
        let xor_ms = started.elapsed().as_secs_f64() * 1000.0;
        let write_batch = |ready: &Self,
                           writes: &[LocalAuxiliaryWrite<'_, crate::device::CudaResident>],
                           remote: Option<bool>,
                           writers: &[Option<bool>]| {
            let d = ready.terminal();
            let dictionary = xor.as_ref().map(|xor| xor.upload(&d)).transpose()?;
            let mut columns = Vec::with_capacity(writes.len());
            let mut downloads = Vec::with_capacity(writes.len());
            let transfer = remote.map(|_| ready.lane.as_ref().unwrap().session().transfer_stream());
            let result = (|| {
                for &(layout, forms, rows) in writes {
                    let writer = remote.and_then(|_| writers[layout.rank]);
                    if writer.is_some_and(|rank| Some(rank) != remote) {
                        columns.push(None);
                        downloads.push(None);
                        continue;
                    }
                    let mut specialized = None;
                    if let (Some(xor), Some(dictionary), Some((_, programs))) =
                        (&xor, &dictionary, member)
                    {
                        let retained = ready.local_aux_bytes.load(Ordering::Relaxed);
                        let available =
                            d.pool.available_bytes().map_err(|_| "CUDA ready Aux capacity")?;
                        let limit =
                            ((available + retained).min(d.bytes) / 4).saturating_sub(retained);
                        specialized = xor.write(
                            &d,
                            layout,
                            forms,
                            rows,
                            &programs[layout.rank],
                            limit,
                            dictionary,
                        )?;
                        if let Some(result) = &specialized {
                            if let Some(matrix) = result.matrix.resident() {
                                ready
                                    .local_aux_bytes
                                    .fetch_add(matrix.values.byte_len(), Ordering::Relaxed);
                            }
                            if prover_core::diag_enabled() {
                                tracing::debug!(target: "zkdtvm::diagnostics",
                                    "ZKDTVM_CUDA_RECURSIVE_XOR rank={} h={} columns={}",
                                    layout.rank,
                                    layout.log_height,
                                    layout.width()
                                );
                            }
                        }
                    }
                    let result = match specialized {
                        Some(result) => result,
                        None => write(ready, layout, forms, rows)?,
                    };
                    columns.push(Some(result));
                    let result = columns.last().unwrap().as_ref().unwrap();
                    let download = if let Some(matrix) =
                        result.matrix.resident().filter(|_| writer.is_some())
                    {
                        let transfer = transfer.unwrap();
                        let slot =
                            ready.park.as_ref().unwrap().checkout(matrix.values.byte_len())?;
                        // The writer has already read the totals on its consumer stream.
                        Some(
                            unsafe {
                                HostUpload::download(slot, &matrix.values, transfer, &ready.pool)
                            }
                            .map_err(|_| "download recursive auxiliary coefficients")?,
                        )
                    } else {
                        None
                    };
                    downloads.push(download);
                }
                Ok::<_, &'static str>(())
            })();
            if let Err(error) = result {
                if let Some(transfer) = transfer {
                    transfer.synchronize().map_err(|_| "retire recursive auxiliary downloads")?;
                }
                return Err(error);
            }
            Ok((downloads, columns))
        };
        let (Some(_), Some((rows, programs))) = (self.peer.as_deref(), member) else {
            return Ok(write_batch(self, writes, None, &[])?
                .1
                .into_iter()
                .map(Option::unwrap)
                .collect());
        };
        if writes.is_empty() {
            return Ok(Vec::new());
        }
        let mut weights = vec![0; programs.len()];
        for &(layout, forms, _) in writes {
            if xor.as_ref().is_none_or(|xor| !xor.writes_locally(layout, forms)) {
                weights[layout.rank] += (1 << layout.log_height) * forms.len();
            }
        }
        let mut order = (0..weights.len()).filter(|&rank| weights[rank] != 0).collect::<Vec<_>>();
        order.sort_by_key(|&rank| std::cmp::Reverse(weights[rank]));
        let mut writers = vec![None; programs.len()];
        let mut assigned_work = [0, 0];
        for rank in order {
            let peer = assigned_work[1] < assigned_work[0];
            writers[rank] = Some(peer);
            assigned_work[usize::from(peer)] += weights[rank];
        }
        let sources = self.replica_rows(rows)?;
        let replica_writes = writes
            .iter()
            .map(|&(layout, forms, rows)| {
                let rows = sources[layout.rank]
                    .as_ref()
                    .map_or(rows, |source| rows.replace_main(source.rows()));
                (layout, forms, rows)
            })
            .collect::<Vec<_>>();
        let ((local_downloads, local), remote) = self.generate_pair(
            |ready| write_batch(ready, writes, Some(false), &writers),
            |ready| write_batch(ready, &replica_writes, Some(true), &writers),
        )?;
        let (remote_downloads, remote) = remote.unwrap();
        let copied_bytes = local
            .iter()
            .zip(&remote)
            .zip(writes)
            .filter_map(|((local, remote), (layout, _, _))| {
                local
                    .as_ref()
                    .or(remote.as_ref())
                    .filter(|_| writers[layout.rank].is_some())?
                    .matrix
                    .resident()
                    .map(|m| m.values.byte_len())
            })
            .sum::<usize>();
        let assigned = Self::assign_local_auxiliary(rows, programs);
        let (local_replicas, remote_replicas) = self.generate_pair(
            |ready| {
                ready.mirror_local_auxiliary(&remote, remote_downloads, writes, &writers, &assigned)
            },
            |ready| {
                ready.mirror_local_auxiliary(&local, local_downloads, writes, &writers, &assigned)
            },
        )?;
        let merge = |written: Vec<Option<AuxiliaryColumns>>, replicas| {
            written
                .into_iter()
                .zip(replicas)
                .map(|(own, copy)| own.or(copy).expect("recursive auxiliary writer"))
                .collect::<Vec<_>>()
        };
        let local = merge(local, local_replicas);
        let remote = merge(remote, remote_replicas.unwrap());
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_CUDA_RECURSIVE_PAIR chips={} witness_ms={:.3} xor_host_ms={xor_ms:.3} p_mirror_bytes={copied_bytes}",
                assigned.iter().filter(|&&remote| remote).count(), started.elapsed().as_secs_f64() * 1000.0);
        }
        *self.local_replica.lock().unwrap() =
            Some((assigned, LocalAuxiliaryReplica { sources, columns: remote }));
        Ok(local)
    }

    fn native_stride_claims(
        &self,
        batch: &Batch<'_, CompactProtocol<T, RECORD>, Self>,
        _: &[p3_matrix::Dimensions],
        _: usize,
        point: &[E],
        _: NativePacking,
    ) -> Result<Vec<Vec<E>>, &'static str> {
        let Original::Request(original) = &batch.original else {
            return Err("native strided original");
        };
        original.compact().stride_claims(point, &self.terminal())
    }

    fn with_ready_main<R>(
        &self,
        _: &CompactProtocol<T, RECORD>,
        _: ReadyMainShape<'_>,
        workspace: Option<&LocalWorkspace>,
        run: impl FnOnce(
            &<Self as Backend<CompactProtocol<T, RECORD>>>::Ready,
            Option<&LocalWorkspace>,
        ) -> Result<R, &'static str>,
    ) -> Result<R, &'static str> {
        run(self, workspace)
    }

    fn open(
        &self,
        suite: &CompactProtocol<T, RECORD>,
        tape: &mut ProtocolDriver<CompactProtocol<T, RECORD>>,
        batches: Vec<Batch<'_, CompactProtocol<T, RECORD>, Self>>,
        point: &[E],
        values: &[Vec<Vec<E>>],
        context: &MlOpeningContext,
        _storage: OpeningStorage,
    ) -> Result<OpeningProof<CompactProtocol<T, RECORD>>, &'static str> {
        let d = self.terminal();
        let layouts = &context.layouts;
        enum Input<'a> {
            Prepared(
                PreparedQuery<'a>,
                CompactCommitData,
                Vec<BackendTrace<crate::device::CudaResident>>,
            ),
            Request(CudaOriginal),
        }
        if batches.len() != layouts.len() {
            return Err("native CUDA PCS batch inventory");
        }
        let encoded = batches
            .into_iter()
            .zip(layouts)
            .map(|(batch, layout)| match batch.original {
                Original::Prepared(storage) => {
                    // Same encoded leaves and Merkle digests from the formal key.
                    let tree =
                        storage.resident_data().ok_or("native CUDA prepared Compact tree")?;
                    let columns = compact_sources(&d, &batch.raw);
                    let data = CompactCommitData::new(
                        layout.clone(),
                        columns,
                        suite.pcs().config.fri.log_blowup,
                        d.bytes / 4,
                    )?;
                    Ok(Input::Prepared(
                        PreparedQuery::new(suite.pcs().input_mmcs(), tree),
                        data,
                        batch.raw,
                    ))
                }
                Original::Request(storage) => Ok(Input::Request(storage)),
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        let inputs = encoded
            .iter()
            .map(|input| match input {
                Input::Prepared(tree, data, _) => {
                    CompactInput { tree: OriginalTree::Prepared(*tree), data, owner: None }
                }
                Input::Request(data) => data.input(),
            })
            .collect::<Vec<_>>();
        let replicas = if self.group_encoding.is_some() {
            let replica = self.on_peer(|peer| {
                let d = peer.terminal();
                let sources = encoded
                    .iter()
                    .map(|input| match input {
                        Input::Prepared(_, _, raw) => Ok(compact_sources(&d, raw)),
                        Input::Request(data) => data
                            .tree
                            .helpers
                            .first()
                            .and_then(|helper| helper.compact.as_ref())
                            .map(|compact| compact.sources.clone())
                            .ok_or("missing recursive PCS replica batch"),
                    })
                    .collect::<Result<Vec<_>, &'static str>>()?;
                Ok(CompactReplica { lane: peer.lane.clone().unwrap(), sources })
            })?;
            vec![replica]
        } else {
            Vec::new()
        };
        reduction::open_paired(
            suite, tape, &inputs, &replicas, point, values, context, d.stream, d.pool,
        )
    }

    fn prove_twist(
        &self,
        main: Rows<'_, F, crate::device::CudaResident>,
        first_column: usize,
        initial: &[[F; prover_core::engine::twist::WORD_LIMBS];
             prover_core::engine::twist::REGISTERS],
        final_: &[[F; prover_core::engine::twist::WORD_LIMBS];
             prover_core::engine::twist::REGISTERS],
        tape: &mut ProtocolDriver<CompactProtocol<T, RECORD>>,
    ) -> Result<
        (
            prover_core::engine::twist::Proof<E>,
            [prover_core::engine::global_rows::LinearClaim<E>; 2],
        ),
        &'static str,
    > {
        let (proof, claims) =
            self.terminal().prove_twist(main, first_column, initial, final_, tape)?;
        Ok((proof, claims.main_openings(0, first_column)))
    }

    fn prove_twists(
        &self,
        group: &[prover_core::engine::backend::TwistInput<'_, crate::device::CudaResident>],
        first: usize,
        tapes: &mut [ProtocolDriver<CompactProtocol<T, RECORD>>],
    ) -> Result<Vec<prover_core::engine::backend::TwistResult>, &'static str> {
        Ok(self
            .terminal()
            .prove_twist_batch(group, first, tapes)?
            .into_iter()
            .map(|(proof, claims)| (proof, claims.main_openings(0, first)))
            .collect())
    }
}

mod originals;
mod seal;
mod witness;

pub use seal::SealOriginal;

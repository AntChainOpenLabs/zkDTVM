//! Capacity-one CUDA proving resources and the production retirement barrier.

use std::{
    cell::{Cell, RefCell},
    marker::PhantomData,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Condvar, Mutex, OnceLock, Weak,
    },
};

use super::{
    allocation::PinnedSlabPool,
    binding::{cudaError_cudaErrorUnknown, cudaGetDevice, cudaSetDevice},
    error::{cuda_check, CudaResult},
    memory_pool::CudaMemPool,
    stream::{CudaEvent, CudaStream},
};

/// Thread-bound CUDA selection. Nested Rayon work restores its suspended caller.
#[derive(Debug)]
pub struct CudaDeviceScope {
    previous: i32,
    changed: bool,
    not_send: PhantomData<Rc<()>>,
}

impl CudaDeviceScope {
    pub fn new(device: usize) -> CudaResult<Self> {
        let mut previous = 0;
        cuda_check(unsafe { cudaGetDevice(&mut previous) })?;
        let changed = previous != device as i32;
        if changed {
            cuda_check(unsafe { cudaSetDevice(device as i32) })?;
        }
        Ok(Self { previous, changed, not_send: PhantomData })
    }
}

impl Drop for CudaDeviceScope {
    fn drop(&mut self) {
        if self.changed {
            // Restoration cannot be reported by Drop. Never continue on an unknown device.
            if cuda_check(unsafe { cudaSetDevice(self.previous) }).is_err() {
                std::process::abort();
            }
        }
    }
}

type CudaReporter = Arc<dyn Fn(Option<super::error::CudaError>, String) + Send + Sync>;

const CUDA_PERMIT_CAPACITY: usize = 1;

struct InFlightRecoveryFrame {
    token: u64,
    recovery: CudaRecoveryHandle,
    outcome: Option<bool>,
    completed: bool,
    report: Option<CudaReporter>,
    uploads: Option<PinnedSlabPool>,
}

thread_local! {
    static IN_FLIGHT_RECOVERY: RefCell<Vec<InFlightRecoveryFrame>> = const { RefCell::new(Vec::new()) };
    // Guards cannot leave this thread; frame identity needs no shared atomic write.
    static NEXT_IN_FLIGHT_TOKEN: Cell<u64> = const { Cell::new(1) };
}

/// Thread-local guard joining product evaluator allocations to the same
/// poison-and-session-synchronize semantics used by permit retirement.
/// It owns no persistent storage and cannot retire or consume the permit.
/// Device allocations dropped while this scope is active use checked frees;
/// an unconfirmed recovery retains their complete device/allocator owners.
pub struct CudaInFlightScope {
    token: u64,
    _device: CudaDeviceScope,
    not_send: PhantomData<Rc<()>>,
}

impl CudaInFlightScope {
    pub fn current_recovery_handle(device: usize) -> Option<CudaRecoveryHandle> {
        active_in_flight_recovery(device)
    }

    pub fn new(recovery: CudaRecoveryHandle) -> Self {
        let inherited = IN_FLIGHT_RECOVERY.with(|frames| {
            frames
                .borrow()
                .iter()
                .rev()
                .find(|f| f.recovery.session.device_id() == recovery.session.device_id())
                .and_then(|f| f.report.clone())
        });
        let report = recovery.report.clone().or(inherited);
        Self::with_reporter(recovery, report)
    }
    pub fn with_reporter(mut recovery: CudaRecoveryHandle, report: Option<CudaReporter>) -> Self {
        recovery.report = report.clone();
        let device_id = recovery.session.device_id();
        let device = CudaDeviceScope::new(device_id).expect("bind CUDA in-flight thread");
        let token = NEXT_IN_FLIGHT_TOKEN.with(|next| {
            let token = next.get();
            next.set(token.wrapping_add(1));
            token
        });
        IN_FLIGHT_RECOVERY.with(|frames| {
            frames.borrow_mut().push(InFlightRecoveryFrame {
                token,
                recovery,
                outcome: None,
                completed: false,
                report,
                uploads: None,
            });
        });
        Self { token, _device: device, not_send: PhantomData }
    }

    /// Poison admission and synchronize all session streams without
    /// touching persistent typed storage or consuming its permit.
    pub fn recover_now(&self) -> bool {
        recover_in_flight(self.token)
    }

    pub fn was_recovered(&self) -> bool {
        in_flight_outcome(self.token).is_some()
    }

    /// Mark the successful terminal barrier. No recovery may have fired.
    pub fn complete(&mut self) {
        IN_FLIGHT_RECOVERY.with(|frames| {
            let mut frames = frames.borrow_mut();
            let frame = frames.last_mut().expect("missing CUDA in-flight frame");
            assert_eq!(frame.token, self.token, "CUDA in-flight scope nesting mismatch");
            assert!(frame.outcome.is_none(), "recovered CUDA scope cannot complete");
            frame.completed = true;
        });
    }
}

impl Drop for CudaInFlightScope {
    fn drop(&mut self) {
        let needs_recovery = IN_FLIGHT_RECOVERY.with(|frames| {
            let frames = frames.borrow();
            let frame = frames.last().expect("missing CUDA in-flight frame");
            assert_eq!(frame.token, self.token, "CUDA in-flight scope nesting mismatch");
            !frame.completed && frame.outcome.is_none()
        });
        // An incomplete scope is a real cancellation even when it exits through
        // an ordinary Result error instead of a panic. Establish the same
        // poison-aware barrier before any persistent typed stage can retire.
        if needs_recovery {
            let _ = self.recover_now();
        }
        let frame = IN_FLIGHT_RECOVERY.with(|frames| {
            let frame = frames.borrow_mut().pop().expect("missing CUDA in-flight frame");
            assert_eq!(frame.token, self.token, "CUDA in-flight scope nesting mismatch");
            debug_assert!(frame.completed || frame.outcome.is_some());
            frame
        });
        if let Some(uploads) = frame.uploads {
            if frame.completed || frame.outcome == Some(true) {
                // A consumer-stream barrier or session recovery has completed all reads.
                unsafe { uploads.retire_completed() };
            }
        }
    }
}

/// Use the current phase's descriptor batch when its barrier joins this stream.
pub(crate) fn with_consumer_uploads<T>(
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    upload: impl FnOnce(&mut PinnedSlabPool) -> T,
) -> Option<T> {
    let (token, batch) = IN_FLIGHT_RECOVERY.with(|frames| {
        let mut frames = frames.borrow_mut();
        let frame = frames.last_mut()?;
        let session = &frame.recovery.session;
        if frame.outcome.is_some()
            || frame.completed
            || session.pool().as_raw() != pool.as_raw()
            || !Arc::ptr_eq(session.consumer_stream(), stream)
        {
            return None;
        }
        Some((frame.token, frame.uploads.take()))
    })?;
    // CUDA can report a failure through this same frame, so release the borrow before enqueue.
    let mut batch = batch.unwrap_or_else(|| PinnedSlabPool::from_prepared(stream, pool));
    let result = upload(&mut batch);
    IN_FLIGHT_RECOVERY.with(|frames| {
        let mut frames = frames.borrow_mut();
        let frame = frames.last_mut().expect("missing CUDA upload phase");
        assert_eq!(frame.token, token);
        frame.uploads = Some(batch);
    });
    Some(result)
}

fn in_flight_outcome(token: u64) -> Option<bool> {
    IN_FLIGHT_RECOVERY.with(|frames| {
        let frames = frames.borrow();
        let frame = frames.last().expect("missing CUDA in-flight frame");
        assert_eq!(frame.token, token, "CUDA in-flight scope nesting mismatch");
        frame.outcome
    })
}

fn recover_in_flight(token: u64) -> bool {
    let (recovery, previous) = IN_FLIGHT_RECOVERY.with(|frames| {
        let frames = frames.borrow();
        let frame = frames.last().expect("missing CUDA in-flight frame");
        assert_eq!(frame.token, token, "CUDA in-flight scope nesting mismatch");
        (frame.recovery.clone(), frame.outcome)
    });
    if let Some(outcome) = previous {
        return outcome;
    }
    let outcome = recovery.poison_and_recover();
    IN_FLIGHT_RECOVERY.with(|frames| {
        let mut frames = frames.borrow_mut();
        let frame = frames.last_mut().expect("missing CUDA in-flight frame");
        assert_eq!(frame.token, token, "CUDA in-flight scope nesting mismatch");
        frame.outcome = Some(outcome);
    });
    outcome
}

pub(crate) fn active_in_flight_recovery(device: usize) -> Option<CudaRecoveryHandle> {
    IN_FLIGHT_RECOVERY.with(|frames| {
        frames
            .borrow()
            .last()
            .filter(|frame| frame.recovery.session.device_id() == device)
            .map(|frame| frame.recovery.clone())
    })
}

pub(crate) fn active_in_flight_outcome(device: usize) -> Option<Option<bool>> {
    IN_FLIGHT_RECOVERY.with(|frames| {
        frames
            .borrow()
            .last()
            .filter(|frame| frame.recovery.session.device_id() == device)
            .map(|frame| frame.outcome)
    })
}

/// Report the CUDA cause before Result propagation can retire or wake a
/// member. Nested trace/PCS scopes inherit their enclosing group reporter.
#[track_caller]
pub(crate) fn report_active_error(error: &super::error::CudaError) {
    let report =
        IN_FLIGHT_RECOVERY.with(|frames| frames.borrow().last().and_then(|f| f.report.clone()));
    if let Some(report) = report {
        report(Some(*error), format!("{error} at {}", std::panic::Location::caller()));
    }
}

/// Recover the active thread's input/scratch transition without retiring its permit.
pub fn recover_active_in_flight() -> Option<bool> {
    let token = IN_FLIGHT_RECOVERY.with(|frames| frames.borrow().last().map(|frame| frame.token));
    token.map(recover_in_flight)
}

#[derive(Debug)]
struct AdmissionState {
    available: usize,
    waiting_facts: usize,
    poisoned: bool,
}

#[derive(Debug)]
struct ContextInner {
    device_id: usize,
    admission: Mutex<AdmissionState>,
    capacity_changed: Condvar,
    watchers: Mutex<Vec<Weak<dyn Fn() + Send + Sync>>>,
}

impl ContextInner {
    fn notify_capacity(&self) {
        self.capacity_changed.notify_all();
        let callbacks = {
            let mut watchers = self.watchers.lock().expect("CUDA admission watcher lock poisoned");
            watchers.retain(|w| w.strong_count() > 0);
            watchers.iter().filter_map(Weak::upgrade).collect::<Vec<_>>()
        };
        for callback in callbacks {
            callback();
        }
    }
}

/// Device identity and admission control for one proving context.
#[derive(Clone, Debug)]
pub struct CudaContext {
    inner: Arc<ContextInner>,
}

impl CudaContext {
    pub fn new(device_id: usize) -> CudaResult<Self> {
        let _device = CudaDeviceScope::new(device_id)?;
        // Strong entries preserve poison even after the last session is dropped.
        static CONTEXTS: OnceLock<Mutex<std::collections::HashMap<usize, Arc<ContextInner>>>> =
            OnceLock::new();
        let mut contexts =
            CONTEXTS.get_or_init(Default::default).lock().expect("CUDA contexts lock poisoned");
        let inner = contexts
            .entry(device_id)
            .or_insert_with(|| {
                Arc::new(ContextInner {
                    device_id,
                    admission: Mutex::new(AdmissionState {
                        available: CUDA_PERMIT_CAPACITY,
                        waiting_facts: 0,
                        poisoned: false,
                    }),
                    capacity_changed: Condvar::new(),
                    watchers: Mutex::new(Vec::new()),
                })
            })
            .clone();
        Ok(Self { inner })
    }

    pub fn device_id(&self) -> usize {
        self.inner.device_id
    }

    pub fn is_poisoned(&self) -> bool {
        self.inner.admission.lock().expect("CUDA admission lock poisoned").poisoned
    }

    fn acquire_capacity(&self, facts: bool) -> CudaResult<ContextCapacity> {
        let mut admission = self.inner.admission.lock().expect("CUDA admission lock poisoned");
        admission.waiting_facts += usize::from(facts);
        while (admission.available == 0 || (!facts && admission.waiting_facts != 0))
            && !admission.poisoned
        {
            admission =
                self.inner.capacity_changed.wait(admission).expect("CUDA admission lock poisoned");
        }
        admission.waiting_facts -= usize::from(facts);
        if admission.poisoned {
            return Err(super::error::CudaError::new(cudaError_cudaErrorUnknown));
        }
        admission.available -= 1;
        Ok(ContextCapacity { context: self.clone(), returned: false, group: None })
    }

    pub fn session(&self) -> CudaResult<CudaSession> {
        let _device = CudaDeviceScope::new(self.device_id())?;
        let mut capacity = self.acquire_capacity(false)?;
        let session = CudaSession {
            context: self.clone(),
            pool: CudaMemPool::create_perf()?,
            producer: Arc::new(CudaStream::new()?),
            consumer: Arc::new(CudaStream::new()?),
            transfer: Arc::new(CudaStream::new()?),
            download: Arc::new(CudaStream::new()?),
            free: Arc::new(CudaStream::new()?),
        };
        capacity.release();
        Ok(session)
    }
}

#[derive(Debug)]
struct ContextCapacity {
    context: CudaContext,
    returned: bool,
    group: Option<Arc<GroupCapacity>>,
}
impl ContextCapacity {
    fn release(&mut self) {
        if self.returned {
            return;
        }
        if let Some(group) = &self.group {
            group.members.fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
            self.returned = true;
            return;
        }
        let mut admission = self.context.inner.admission.lock().unwrap();
        if !admission.poisoned {
            admission.available += 1;
            debug_assert!(admission.available <= CUDA_PERMIT_CAPACITY);
        }
        self.returned = true;
        drop(admission);
        self.context.inner.notify_capacity();
    }
}
impl Drop for ContextCapacity {
    fn drop(&mut self) {
        if !self.returned {
            let mut admission = self.context.inner.admission.lock().unwrap();
            admission.poisoned = true;
            admission.available = 0;
            drop(admission);
            if let Some(group) = &self.group {
                group.members.fetch_sub(1, Ordering::AcqRel);
            }
            self.context.inner.notify_capacity();
        }
    }
}

/// Long-lived resource owner. Per-proof streams and pool live here, never in
/// a device proving key.
#[derive(Clone, Debug)]
pub struct CudaSession {
    context: CudaContext,
    pool: CudaMemPool,
    producer: Arc<CudaStream>,
    consumer: Arc<CudaStream>,
    transfer: Arc<CudaStream>,
    download: Arc<CudaStream>,
    free: Arc<CudaStream>,
}

impl CudaSession {
    /// Acquire the sole production permit. A context whose retirement failed
    /// is permanently closed, including for subsequently constructed sessions.
    pub fn acquire(&self) -> CudaResult<CudaPermit> {
        self.acquire_impl(false)
    }

    /// The caller already owns its input and host grant.
    pub fn acquire_facts(&self) -> CudaResult<CudaPermit> {
        self.acquire_impl(true)
    }

    fn acquire_impl(&self, facts: bool) -> CudaResult<CudaPermit> {
        let _device = CudaDeviceScope::new(self.device_id())?;
        let capacity = self.context.acquire_capacity(facts)?;
        Ok(CudaPermit {
            session: self.clone(),
            capacity,
            retirement_attempted: false,
            recovery_synchronized: true,
            report: None,
        })
    }

    /// Reserve a complete set without enqueue or a partial capacity wait. The
    /// caller supplies distinct sessions; locks use physical device order.
    pub fn try_reserve_set(sessions: &[CudaSession]) -> CudaResult<Option<Vec<CudaReservation>>> {
        assert!(!sessions.is_empty());
        let mut order = (0..sessions.len()).collect::<Vec<_>>();
        order.sort_unstable_by_key(|&i| sessions[i].device_id());
        assert!(order.windows(2).all(|w| sessions[w[0]].device_id() != sessions[w[1]].device_id()));
        let mut guards = order
            .iter()
            .map(|&i| {
                sessions[i].context.inner.admission.lock().expect("CUDA admission lock poisoned")
            })
            .collect::<Vec<_>>();
        if guards.iter().any(|g| g.poisoned) {
            return Err(super::error::CudaError::new(cudaError_cudaErrorUnknown));
        }
        if guards.iter().any(|g| g.available == 0 || g.waiting_facts != 0) {
            return Ok(None);
        }
        for g in &mut guards {
            g.available -= 1;
        }
        drop(guards);
        Ok(Some(
            sessions
                .iter()
                .map(|session| CudaReservation {
                    session: session.clone(),
                    capacity: Some(ContextCapacity {
                        context: session.context.clone(),
                        returned: false,
                        group: None,
                    }),
                })
                .collect(),
        ))
    }

    /// Wait for the whole set. Every attempt releases all device locks before
    /// sleeping; the notification channel coalesces pending capacity changes.
    pub fn reserve_set(sessions: &[CudaSession]) -> CudaResult<Vec<CudaReservation>> {
        Self::wait_for_admission(sessions, || Self::try_reserve_set(sessions))
    }

    pub fn reserve_first(sessions: &[CudaSession]) -> CudaResult<(usize, CudaReservation)> {
        assert!(!sessions.is_empty());
        Self::wait_for_admission(sessions, || {
            for (rank, session) in sessions.iter().enumerate() {
                if let Some(mut reservations) =
                    Self::try_reserve_set(std::slice::from_ref(session))?
                {
                    return Ok(Some((rank, reservations.pop().unwrap())));
                }
            }
            Ok(None)
        })
    }

    fn wait_for_admission<T>(
        sessions: &[CudaSession],
        mut attempt: impl FnMut() -> CudaResult<Option<T>>,
    ) -> CudaResult<T> {
        if let Some(value) = attempt()? {
            return Ok(value);
        }
        let (signal, notified) = std::sync::mpsc::sync_channel(1);
        let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            let _ = signal.try_send(());
        });
        for session in sessions {
            session.watch_admission(&wake);
        }
        loop {
            if let Some(value) = attempt()? {
                return Ok(value);
            }
            notified.recv().expect("CUDA admission wakeup sender");
        }
    }

    /// Scheduler wakeup only; callbacks must not block or acquire device capacity.
    pub fn watch_admission(&self, callback: &Arc<dyn Fn() + Send + Sync>) {
        self.context
            .inner
            .watchers
            .lock()
            .expect("CUDA admission watcher lock poisoned")
            .push(Arc::downgrade(callback));
    }

    pub fn device_id(&self) -> usize {
        self.context.device_id()
    }

    pub fn is_poisoned(&self) -> bool {
        self.context.is_poisoned()
    }

    pub fn producer_stream(&self) -> &Arc<CudaStream> {
        &self.producer
    }
    pub fn consumer_stream(&self) -> &Arc<CudaStream> {
        &self.consumer
    }
    pub fn transfer_stream(&self) -> &Arc<CudaStream> {
        &self.transfer
    }
    pub fn download_stream(&self) -> &Arc<CudaStream> {
        &self.download
    }
    pub fn pool(&self) -> &CudaMemPool {
        &self.pool
    }

    pub fn recovery_handle(&self) -> CudaRecoveryHandle {
        CudaRecoveryHandle { session: self.clone(), report: None }
    }

    fn poison_and_recover(&self) -> bool {
        {
            let mut admission =
                self.context.inner.admission.lock().expect("CUDA admission lock poisoned");
            admission.poisoned = true;
            admission.available = 0;
        }
        self.context.inner.notify_capacity();
        let completed = self.synchronize_streams();
        if !completed {
            self.pool.retain_unconfirmed();
        }
        completed && !self.pool.unconfirmed()
    }

    /// A joined request may retire a healthy prefix after another card failed.
    /// Completion, rather than request-wide symmetry, decides device poison.
    pub fn finish_after_join(&self) -> bool {
        let completed = self.synchronize_streams() || self.poison_and_recover();
        completed && !self.pool.unconfirmed()
    }

    fn synchronize_streams(&self) -> bool {
        let device = CudaDeviceScope::new(self.device_id());
        let device_ok = device.is_ok();
        let producer_ok = device_ok && self.producer.synchronize().is_ok();
        let consumer_ok = device_ok && self.consumer.synchronize().is_ok();
        let transfer_ok = device_ok && self.transfer.synchronize().is_ok();
        let free_ok = device_ok && self.free.synchronize().is_ok();
        let download_ok = device_ok && self.download.synchronize().is_ok();
        producer_ok && consumer_ok && transfer_ok && download_ok && free_ok
    }
}

/// Safe, cloneable recovery authority for an in-flight proof. It can poison
/// admission and synchronize the session's complete stream set, but cannot access,
/// free, move, or retire persistent typed storage and cannot consume a permit.
#[derive(Clone)]
pub struct CudaRecoveryHandle {
    session: CudaSession,
    report: Option<CudaReporter>,
}
impl std::fmt::Debug for CudaRecoveryHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaRecoveryHandle").field("device", &self.session.device_id()).finish()
    }
}

impl CudaRecoveryHandle {
    pub fn poison_and_recover(&self) -> bool {
        self.session.poison_and_recover()
    }
}

/// A recursive proof's enclosing completion boundary. It owns no scheduler or
/// thread pool. Submitters use the existing per-device scopes; their enclosing
/// parallel call must join before finish_after_join may retire shared backing.
pub struct CudaGroupScope {
    sessions: Vec<CudaSession>,
    stopped: Arc<AtomicBool>,
    report: CudaReporter,
}
impl CudaGroupScope {
    pub fn new(sessions: Vec<CudaSession>, report: CudaReporter) -> Self {
        let stopped = Arc::new(AtomicBool::new(false));
        let first = Mutex::new(None::<String>);
        let stop = stopped.clone();
        let report = Arc::new(move |code, cause: String| {
            let mut root = first.lock().expect("CUDA group failure lock poisoned");
            if root.is_some() {
                return;
            }
            *root = Some(cause.clone());
            drop(root);
            stop.store(true, Ordering::Release);
            report(code, cause);
        });
        Self { sessions, stopped, report }
    }
    pub fn session(&self, rank: usize) -> &CudaSession {
        &self.sessions[rank]
    }
    pub fn recovery_handle(&self, rank: usize) -> CudaRecoveryHandle {
        CudaRecoveryHandle {
            session: self.sessions[rank].clone(),
            report: Some(self.report.clone()),
        }
    }
    pub fn record_failure(&self, error: impl std::fmt::Display) {
        (self.report)(None, error.to_string());
    }
    pub fn submit<T>(
        &self,
        rank: usize,
        work: impl FnOnce() -> Result<T, &'static str>,
    ) -> Result<T, &'static str> {
        if self.stopped.load(Ordering::Acquire) {
            return Err("recursive group stopped");
        }
        let mut scope =
            CudaInFlightScope::with_reporter(self.recovery_handle(rank), Some(self.report.clone()));
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(work));
        match result {
            Ok(Ok(value)) => {
                if self.sessions[rank].consumer_stream().synchronize().is_err() {
                    self.record_failure("recursive group consumer completion");
                    return Err("recursive group consumer completion");
                }
                scope.complete();
                Ok(value)
            }
            Ok(Err(error)) => {
                self.record_failure(error);
                Err(error)
            }
            Err(payload) => {
                self.record_failure("recursive group submitter panic");
                std::panic::resume_unwind(payload)
            }
        }
    }
    /// Called only after every current submitter has joined. Every call makes
    /// a fresh barrier, including after an earlier worker recovered locally.
    pub fn finish_after_join(&self) -> bool {
        let mut all = true;
        for session in &self.sessions {
            all &= session.finish_after_join();
        }
        all
    }
    pub fn unconfirmed(&self, rank: usize) -> bool {
        self.sessions[rank].pool.unconfirmed()
    }
    pub fn failed(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }
}

/// Physical tokens remain here while typed per-device permits retire their
/// own buffers. The outer joined proof is the only owner that returns capacity.
#[derive(Debug)]
struct GroupCapacity {
    physical: Mutex<Option<Vec<ContextCapacity>>>,
    members: std::sync::atomic::AtomicUsize,
}

pub struct CudaGroupAdmission {
    scope: Arc<CudaGroupScope>,
    capacity: Arc<GroupCapacity>,
}
impl CudaGroupAdmission {
    pub fn activate(
        reservations: Vec<CudaReservation>,
        report: CudaReporter,
    ) -> (Self, Vec<CudaPermit>) {
        assert!(!reservations.is_empty());
        let sessions = reservations.iter().map(|r| r.session.clone()).collect::<Vec<_>>();
        let count = sessions.len();
        let physical =
            reservations.into_iter().map(|mut r| r.capacity.take().unwrap()).collect::<Vec<_>>();
        let capacity = Arc::new(GroupCapacity {
            physical: Mutex::new(Some(physical)),
            members: std::sync::atomic::AtomicUsize::new(count),
        });
        let scope = Arc::new(CudaGroupScope::new(sessions.clone(), report));
        let permits = sessions
            .iter()
            .map(|session| CudaPermit {
                session: session.clone(),
                capacity: ContextCapacity {
                    context: session.context.clone(),
                    returned: false,
                    group: Some(capacity.clone()),
                },
                retirement_attempted: false,
                recovery_synchronized: true,
                report: Some(scope.report.clone()),
            })
            .collect();
        (Self { scope, capacity }, permits)
    }
    pub fn scope(&self) -> &Arc<CudaGroupScope> {
        &self.scope
    }
    /// All submitters, uploads, query jobs and typed member retirements must
    /// have joined. Establish fresh completion before exposing any member.
    pub fn finish_after_join(&self) -> bool {
        let completed = self.scope.finish_after_join();
        assert_eq!(
            self.capacity.members.load(Ordering::Acquire),
            0,
            "live recursive member at group retirement"
        );
        if let Some(physical) = self.capacity.physical.lock().unwrap().take() {
            for (rank, mut capacity) in physical.into_iter().enumerate() {
                if !self.scope.unconfirmed(rank) {
                    capacity.release();
                }
            }
        }
        completed
    }
}

/// Pre-enqueue physical admission. Cancellation returns the complete capacity
/// cleanly; activation transfers it to the existing poison-aware proof permit.
pub struct CudaReservation {
    session: CudaSession,
    capacity: Option<ContextCapacity>,
}
impl CudaReservation {
    pub fn activate(mut self) -> CudaPermit {
        CudaPermit {
            session: self.session.clone(),
            capacity: self.capacity.take().unwrap(),
            retirement_attempted: false,
            recovery_synchronized: true,
            report: None,
        }
    }
}
impl Drop for CudaReservation {
    fn drop(&mut self) {
        if let Some(mut capacity) = self.capacity.take() {
            capacity.release();
        }
    }
}

/// Exclusive capacity token for one production proof.
pub struct CudaPermit {
    session: CudaSession,
    capacity: ContextCapacity,
    retirement_attempted: bool,
    recovery_synchronized: bool,
    report: Option<CudaReporter>,
}
impl std::fmt::Debug for CudaPermit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaPermit")
            .field("device", &self.device_id())
            .field("retirement_attempted", &self.retirement_attempted)
            .finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetirementOrder {
    /// Producer readiness has been ordered onto the consumer stream.
    ConsumerOrdered,
    /// A readiness/event failure requires poison + host recovery first.
    RecoverProducer,
}

impl CudaPermit {
    pub fn device_id(&self) -> usize {
        self.session.device_id()
    }

    pub fn pool(&self) -> &CudaMemPool {
        &self.session.pool
    }

    pub fn producer_stream(&self) -> &Arc<CudaStream> {
        &self.session.producer
    }

    pub fn consumer_stream(&self) -> &Arc<CudaStream> {
        &self.session.consumer
    }

    pub fn free_stream(&self) -> &Arc<CudaStream> {
        &self.session.free
    }

    pub fn recovery_handle(&self) -> CudaRecoveryHandle {
        CudaRecoveryHandle { session: self.session.clone(), report: self.report.clone() }
    }

    pub fn same_stream(left: &CudaStream, right: &CudaStream) -> CudaResult<bool> {
        Ok(left.device()? == right.device()? && left.as_raw() == right.as_raw())
    }

    /// The single production retirement primitive.
    ///
    /// `enqueue_free` must only null an allocation after its free was accepted
    /// by CUDA. On failure the caller therefore still owns every not-yet-freed
    /// allocation. This method poisons admission and synchronizes all session
    /// streams before returning the original error. If recovery cannot be
    /// confirmed, [`Self::recovery_synchronized`] is false and the caller must
    /// leak rather than destruct stream-ordered allocations.
    pub fn retire_resources(
        &mut self,
        order: RetirementOrder,
        enqueue_free: impl FnOnce(&Arc<CudaStream>) -> CudaResult<()>,
    ) -> CudaResult<()> {
        debug_assert!(!self.capacity.returned, "returned CUDA permit retired twice");
        self.retirement_attempted = true;
        let _device = match CudaDeviceScope::new(self.device_id()) {
            Ok(device) => device,
            Err(error) => {
                self.poison_and_recover();
                return Err(error);
            }
        };

        if order == RetirementOrder::RecoverProducer {
            self.poison_and_recover();
            if !self.recovery_synchronized {
                return Err(super::error::CudaError::new(cudaError_cudaErrorUnknown));
            }
        }

        let result = if order == RetirementOrder::ConsumerOrdered {
            (|| {
                let retired = CudaEvent::new()?;
                retired.record(self.consumer_stream())?;
                if !Self::same_stream(self.consumer_stream(), self.free_stream())? {
                    self.free_stream().wait_event(&retired)?;
                }
                enqueue_free(self.free_stream())?;
                self.free_stream().synchronize()
            })()
        } else {
            enqueue_free(self.free_stream()).and_then(|()| self.free_stream().synchronize())
        };

        match result {
            Ok(()) => {
                if order == RetirementOrder::ConsumerOrdered {
                    self.return_capacity();
                }
                Ok(())
            }
            Err(error) => {
                self.poison_and_recover();
                Err(error)
            }
        }
    }

    /// Whether a failed retirement established a host-visible completion
    /// barrier on every stream. If false, allocation owners must be leaked.
    pub fn recovery_synchronized(&self) -> bool {
        self.recovery_synchronized
    }

    fn poison_and_recover(&mut self) {
        self.recovery_synchronized = self.recovery_handle().poison_and_recover();
    }

    fn return_capacity(&mut self) {
        self.capacity.release();
    }
}

impl Drop for CudaPermit {
    fn drop(&mut self) {
        if self.capacity.returned {
            return;
        }
        // A permit dropped before its owning lease ran retirement is a real
        // cancellation path. Poison first; synchronize before capacity could
        // become visible. A poisoned context never returns this capacity.
        if !self.retirement_attempted {
            let _ = self.retire_resources(RetirementOrder::RecoverProducer, |_| Ok(()));
        }
    }
}

#[cfg(test)]
mod device_tests {
    use super::{
        super::{
            allocation::DeviceAllocation,
            binding::{cudaGetDevice, cudaGetDeviceCount},
        },
        *,
    };
    fn current() -> usize {
        let mut d = 0;
        cuda_check(unsafe { cudaGetDevice(&mut d) }).unwrap();
        d as usize
    }

    fn require_two_devices() {
        let mut count = 0;
        cuda_check(unsafe { cudaGetDeviceCount(&mut count) }).unwrap();
        assert!(count >= 2, "select two CUDA devices for this test");
    }

    // A poisoned CUDA context outlives its last session in the process.
    fn run_poison_test(test: &str, body: fn()) {
        const CHILD: &str = "ZKDTVM_CUDA_POISON_TEST_CHILD";
        let name = format!("cudart::resource::device_tests::{test}");
        if std::env::var(CHILD).as_deref() == Ok(name.as_str()) {
            body();
            return;
        }

        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &name, "--ignored", "--nocapture"])
            .env(CHILD, &name)
            .output()
            .expect("could not start isolated CUDA test");
        let stdout = String::from_utf8_lossy(&output.stdout);
        // libtest also exits successfully when an exact filter matches zero tests.
        assert!(
            output.status.success() && stdout.lines().any(|line| line == "running 1 test"),
            "{name} child exited with {}\n{stdout}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
    }

    #[test]
    #[ignore = "requires two explicitly selected CUDA devices; poisons one owned context"]
    fn group_retains_physical_capacity_through_late_sibling_enqueue() {
        run_poison_test(
            "group_retains_physical_capacity_through_late_sibling_enqueue",
            late_enqueue,
        );
    }

    fn late_enqueue() {
        require_two_devices();
        let sessions = (0..2)
            .map(|rank| CudaContext::new(rank).unwrap().session().unwrap())
            .collect::<Vec<_>>();
        let reservations = CudaSession::reserve_set(&sessions).unwrap();
        let causes = Arc::new(Mutex::new(Vec::new()));
        let reported = causes.clone();
        let (group, mut permits) = CudaGroupAdmission::activate(
            reservations,
            Arc::new(move |_, message| reported.lock().unwrap().push(message)),
        );
        let scope = group.scope().clone();
        let entered = Arc::new(std::sync::Barrier::new(2));
        let (late_tx, late_rx) = std::sync::mpsc::sync_channel(1);
        let backing = Arc::new((0..4096u32).collect::<Vec<_>>());
        let output = std::thread::scope(|threads| {
            let first_scope = scope.clone();
            let first_entered = entered.clone();
            let first = threads.spawn(move || {
                let result = first_scope.submit(0, || {
                    first_entered.wait();
                    Err::<(), _>("first submitter failure")
                });
                assert_eq!(result, Err("first submitter failure"));
                // This sender runs after rank zero's local recovery has ended.
                late_tx.send(()).unwrap();
            });
            let second_scope = scope.clone();
            let second_entered = entered.clone();
            let source = backing.clone();
            let second = threads.spawn(move || {
                second_scope
                    .submit(1, || {
                        second_entered.wait();
                        late_rx.recv().unwrap();
                        let session = second_scope.session(1);
                        let output = DeviceAllocation::<u32>::alloc_async_from_pool(
                            source.len(),
                            session.consumer_stream().clone(),
                            session.pool(),
                        )
                        .unwrap();
                        let upload = super::super::allocation::HostUpload::new(
                            source,
                            (),
                            session.consumer_stream(),
                            session.pool(),
                        );
                        unsafe {
                            output.enqueue_copy_from_host(&upload.source).unwrap();
                        }
                        upload.complete().unwrap();
                        Ok(output)
                    })
                    .unwrap()
            });
            first.join().unwrap();
            second.join().unwrap()
        });
        assert!(CudaSession::try_reserve_set(&sessions[1..]).unwrap().is_none());
        {
            let _device = CudaDeviceScope::new(1).unwrap();
            assert_eq!(output.to_host_vec_on(sessions[1].consumer_stream()).unwrap(), *backing);
            drop(output);
        }
        for permit in &mut permits {
            permit.retire_resources(RetirementOrder::ConsumerOrdered, |_| Ok(())).unwrap();
        }
        // Local typed retirement cannot expose the healthy sibling yet.
        assert!(CudaSession::try_reserve_set(&sessions[1..]).unwrap().is_none());
        assert!(group.finish_after_join());
        assert!(CudaSession::try_reserve_set(&sessions[1..]).unwrap().is_some());
        assert!(CudaSession::try_reserve_set(&sessions[..1]).is_err());
        assert_eq!(*causes.lock().unwrap(), vec!["first submitter failure".to_string()]);
        assert_eq!(Arc::strong_count(&backing), 1);
    }

    #[test]
    #[ignore = "requires two explicitly selected CUDA devices"]
    fn group_reservation_is_atomic_and_unsubmitted_cancellation_is_clean() {
        require_two_devices();
        let sessions =
            (0..2).map(|i| CudaContext::new(i).unwrap().session().unwrap()).collect::<Vec<_>>();
        let (send, recv) = std::sync::mpsc::channel();
        let wake: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
            let _ = send.send(());
        });
        for s in &sessions {
            s.watch_admission(&wake);
        }
        let mut busy = sessions[1].acquire().unwrap();
        assert!(CudaSession::try_reserve_set(&sessions).unwrap().is_none());
        // Failed group acquisition must leave the other physical cards free.
        let one = CudaSession::try_reserve_set(&sessions[..1]).unwrap().unwrap();
        drop(one);
        assert!(recv.try_recv().is_ok());
        let group = std::thread::scope(|threads| {
            let admission = threads.spawn(|| CudaSession::reserve_set(&sessions).unwrap());
            busy.retire_resources(RetirementOrder::ConsumerOrdered, |_| Ok(())).unwrap();
            admission.join().unwrap()
        });
        for s in &sessions {
            assert!(CudaSession::try_reserve_set(&[s.clone()]).unwrap().is_none());
        }
        drop(group);
        assert!(sessions.iter().all(|s| !s.is_poisoned()));
        let group = CudaSession::reserve_set(&sessions).unwrap();
        for member in group {
            let mut permit = member.activate();
            let _device = CudaDeviceScope::new(permit.device_id()).unwrap();
            let data = DeviceAllocation::from_host_slice(
                &[17u32, 23],
                Some(permit.consumer_stream().clone()),
                Some(permit.pool()),
            )
            .unwrap();
            assert_eq!(data.to_host_vec_on(permit.consumer_stream()).unwrap(), vec![17, 23]);
            permit.retire_resources(RetirementOrder::ConsumerOrdered, |_| Ok(())).unwrap();
        }
    }

    #[test]
    #[ignore = "requires two explicitly selected CUDA devices"]
    fn devices_restore_share_admission_and_retire_on_creation_device() {
        require_two_devices();
        let original = current();
        let outer = CudaDeviceScope::new(1).unwrap();
        assert_eq!(current(), 1);
        let session = CudaContext::new(1).unwrap().session().unwrap();
        let same = CudaContext::new(1).unwrap().session().unwrap();
        let other = CudaContext::new(0).unwrap().session().unwrap();
        let mut held = session.acquire().unwrap();
        assert_eq!(current(), 1);
        {
            let mut other_held = other.acquire().unwrap();
            let mut scope = CudaInFlightScope::new(other_held.recovery_handle());
            assert_eq!(current(), 0);
            other_held.retire_resources(RetirementOrder::ConsumerOrdered, |_| Ok(())).unwrap();
            scope.complete();
        }
        assert_eq!(current(), 1);
        let allocation = DeviceAllocation::from_host_slice(&[17u32, 29], None, None).unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::scope(|threads| {
            let join = threads.spawn(move || {
                let _caller = CudaDeviceScope::new(0).unwrap();
                drop(allocation);
                assert_eq!(current(), 0);
                tx.send(false).unwrap();
                let mut permit = same.acquire().unwrap();
                tx.send(true).unwrap();
                permit.retire_resources(RetirementOrder::ConsumerOrdered, |_| Ok(())).unwrap();
            });
            assert!(!rx.recv().unwrap());
            assert!(rx.try_recv().is_err());
            held.retire_resources(RetirementOrder::ConsumerOrdered, |_| Ok(())).unwrap();
            assert!(rx.recv().unwrap());
            join.join().unwrap();
        });
        drop(outer);
        assert_eq!(current(), original);
    }
    #[test]
    #[ignore = "sticky unconfirmed allocator deliberately closes one test context"]
    fn sticky_unconfirmed_storage_survives_foreign_thread_drop() {
        run_poison_test("sticky_unconfirmed_storage_survives_foreign_thread_drop", foreign_drop);
    }

    fn foreign_drop() {
        let session = CudaContext::new(0).unwrap().session().unwrap();
        let _permit = session.acquire().unwrap();
        let allocation = super::super::allocation::DeviceAllocation::<u32>::alloc_async_from_pool(
            262144,
            session.consumer_stream().clone(),
            session.pool(),
        )
        .unwrap();
        let credit = Arc::new(());
        let weak = Arc::downgrade(&credit);
        let upload = super::super::allocation::HostUpload::new(
            vec![7u32; 16384],
            credit,
            session.consumer_stream(),
            session.pool(),
        );
        unsafe {
            allocation.enqueue_copy_from_host(&upload.source).unwrap();
        }
        session.consumer_stream().synchronize().unwrap();
        let copied = super::super::allocation::DeviceAllocation::from_host_vec(
            vec![9u32; 16],
            Some(session.consumer_stream().clone()),
            Some(session.pool()),
        )
        .unwrap();
        assert_eq!(copied.to_host_vec_on(session.consumer_stream()).unwrap(), vec![9u32; 16]);
        let before = session.pool().usage().unwrap().used;
        session.pool().retain_unconfirmed();
        assert!(!session.recovery_handle().poison_and_recover());
        assert!(copied.copy_from_host_owned(vec![5u32; 16]).is_err());
        assert!(copied.to_host_vec_on(session.consumer_stream()).is_err());
        std::thread::spawn(move || {
            drop(allocation);
            drop(copied);
            drop(upload);
        })
        .join()
        .unwrap();
        assert!(
            weak.upgrade().is_some(),
            "unconfirmed foreign-thread DMA backing retains its charge"
        );
        assert!(!session.finish_after_join());
        assert!(session.is_poisoned());
        assert_eq!(
            session.pool().usage().unwrap().used,
            before,
            "unknown reader retains allocation and allocator token outside its submitter frame"
        );
        assert!(session.acquire().is_err());
    }
}

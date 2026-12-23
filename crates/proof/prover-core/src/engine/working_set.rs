//! Shared host storage account and per-program packet capacity.
use crate::protocol::Val;
use pcs::whir::EvalsTwiddles;
use std::sync::{Arc, Condvar, Mutex, Weak};

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum WorkingSetError {
    BudgetExceeded { phase: String, live_bytes: usize, requested_bytes: usize, limit_bytes: usize },
    SizeOverflow,
}

impl std::fmt::Display for WorkingSetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BudgetExceeded { phase, live_bytes, requested_bytes, limit_bytes } => write!(
                f,
                "host budget for {phase}: live={live_bytes} requested={requested_bytes} limit={limit_bytes}",
            ),
            Self::SizeOverflow => f.write_str("recursive recording size overflow"),
        }
    }
}

impl std::error::Error for WorkingSetError {}

impl From<WorkingSetError> for String {
    fn from(error: WorkingSetError) -> Self {
        error.to_string()
    }
}
#[derive(Default)]
struct State {
    used: usize,
    peak: usize,
    native: usize,
    releasable: usize,
    discovery_waiters: usize,
}
pub struct WorkingSet {
    account: Arc<Account>,
    packet_limit: std::sync::atomic::AtomicUsize,
    _envelope: Option<Arc<Lease>>,
}
struct Account {
    limit: usize,
    state: Mutex<State>,
    released: Condvar,
    dft: Mutex<Weak<EvalsTwiddles<Val>>>,
}
pub struct Lease {
    owner: Arc<WorkingSet>,
    bytes: std::sync::atomic::AtomicUsize,
    native: std::sync::atomic::AtomicBool,
    floor: std::sync::atomic::AtomicUsize,
}
const NOT_FINISHING: usize = usize::MAX;
impl WorkingSet {
    pub fn new(limit: usize) -> Arc<Self> {
        Self::account(limit, None)
    }
    fn account(limit: usize, envelope: Option<Arc<Lease>>) -> Arc<Self> {
        Arc::new(Self {
            packet_limit: std::sync::atomic::AtomicUsize::new(limit),
            account: Arc::new(Account {
                limit,
                state: Mutex::new(State::default()),
                released: Condvar::new(),
                dft: Mutex::new(Weak::new()),
            }),
            _envelope: envelope,
        })
    }
    /// Freeze a separate packet capacity for each application while setup,
    /// requests and returned proof storage all charge the same host account.
    pub fn application(&self) -> Arc<Self> {
        Arc::new(Self {
            account: Arc::clone(&self.account),
            packet_limit: self.available().into(),
            _envelope: self._envelope.clone(),
        })
    }
    pub fn available(&self) -> usize {
        self.account.limit - self.account.state.lock().unwrap().used
    }
    pub fn limit(&self) -> usize {
        self.account.limit
    }
    pub fn packet_limit(&self) -> usize {
        self.packet_limit.load(std::sync::atomic::Ordering::Relaxed)
    }
    pub fn prepare_cpu_dft(self: &Arc<Self>) -> Result<Arc<EvalsTwiddles<Val>>, String> {
        use p3_field::TwoAdicField;
        let mut bank_slot = self.account.dft.lock().unwrap();
        if let Some(bank) = bank_slot.upgrade() {
            return Ok(bank);
        }
        let log = Val::TWO_ADICITY;
        // These are all supported transform layers, including Seal. Build
        // them in their final vectors before any application transform.
        let retained = EvalsTwiddles::<Val>::retained_bytes(log);
        let lease = Arc::new(self.reserve(retained, "CPU PCS twiddle tables")?);
        let bank = Arc::new(EvalsTwiddles::new(log, Some(lease)));
        *bank_slot = Arc::downgrade(&bank);
        if crate::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_HART_DFT_BANK log_height={log} retained_bytes={retained}");
        }
        Ok(bank)
    }
    pub fn cpu_dft(&self) -> Option<Arc<EvalsTwiddles<Val>>> {
        self.account.dft.lock().unwrap().upgrade()
    }
    /// Freeze capacity before stdin, reserving actual prepared owners and the
    /// producer/resident event allowance. Runtime pressure only delays phases.
    pub fn finish_preparation(&self, event_headroom: usize) -> Result<(), String> {
        let capacity = self
            .available()
            .checked_sub(event_headroom)
            .filter(|&n| n != 0)
            .ok_or("prepared application leaves no native capacity")?;
        self.packet_limit.store(capacity, std::sync::atomic::Ordering::Relaxed);
        if crate::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_HART_CAPACITY bytes={capacity} event_headroom={event_headroom}");
        }
        Ok(())
    }
    pub fn snapshot(&self) -> (usize, usize) {
        let state = self.account.state.lock().unwrap();
        (state.used, state.peak)
    }
    pub fn reset_peak(&self) {
        let mut state = self.account.state.lock().unwrap();
        state.peak = state.used;
    }
    pub fn reserve(self: &Arc<Self>, bytes: usize, phase: &str) -> Result<Lease, WorkingSetError> {
        let mut state = self.account.state.lock().unwrap();
        let used =
            state.used.checked_add(bytes).filter(|&used| used <= self.account.limit).ok_or_else(
                || WorkingSetError::BudgetExceeded {
                    phase: phase.to_owned(),
                    live_bytes: state.used,
                    requested_bytes: bytes,
                    limit_bytes: self.account.limit,
                },
            )?;
        state.used = used;
        state.peak = state.peak.max(used);
        Ok(Lease {
            owner: Arc::clone(self),
            bytes: std::sync::atomic::AtomicUsize::new(bytes),
            native: false.into(),
            floor: NOT_FINISHING.into(),
        })
    }
    /// Native workers enter without a compute lease. An admitted worker keeps
    /// its complete finishing envelope, so waiting peers cannot strand it.
    pub fn reserve_finisher(
        self: &Arc<Self>,
        bytes: usize,
        retained: usize,
    ) -> Result<Lease, String> {
        if bytes > self.account.limit {
            return Err("native phase exceeds application budget".into());
        }
        let mut state = self.account.state.lock().unwrap();
        loop {
            if state.discovery_waiters == 0 {
                if let Some(lease) = self.try_native_locked(&mut state, bytes, retained)? {
                    return Ok(lease);
                }
            }
            state = self.account.released.wait(state).unwrap();
        }
    }
    fn try_native_locked(
        self: &Arc<Self>,
        state: &mut State,
        bytes: usize,
        floor: usize,
    ) -> Result<Option<Lease>, String> {
        if bytes > self.account.limit - state.used {
            if bytes > self.account.limit - (state.used - state.native) {
                return Err(format!(
                    "native phase cannot finish: requested={bytes} retained={} limit={}",
                    state.used - state.native,
                    self.account.limit
                ));
            }
            return Ok(None);
        }
        state.used += bytes;
        state.native += bytes;
        state.releasable += bytes.saturating_sub(floor);
        state.peak = state.peak.max(state.used);
        Ok(Some(Lease {
            owner: Arc::clone(self),
            bytes: std::sync::atomic::AtomicUsize::new(bytes),
            native: true.into(),
            floor: floor.into(),
        }))
    }
    pub fn discover(self: &Arc<Self>, reader: usize) -> Result<Discovery, String> {
        let discovery = Discovery {
            credit: Arc::new(RecordCredit {
                lease: Lease {
                    owner: Arc::clone(self),
                    bytes: 0.into(),
                    native: false.into(),
                    floor: NOT_FINISHING.into(),
                },
                base: reader,
                growth: 0.into(),
            }),
        };
        discovery.ensure(reader)?;
        Ok(discovery)
    }

    pub fn reserve_payload(self: &Arc<Self>, bytes: usize) -> Result<Lease, String> {
        self.grow_payload(bytes)?;
        Ok(Lease::payload(Arc::clone(self), bytes))
    }

    fn grow_payload(&self, bytes: usize) -> Result<(), String> {
        let mut state = self.account.state.lock().unwrap();
        while bytes > self.account.limit - state.used {
            if bytes > self.account.limit - (state.used - state.native) {
                return Err("event payload exceeds retained application capacity".into());
            }
            state = self.account.released.wait(state).unwrap();
        }
        state.used += bytes;
        state.peak = state.peak.max(state.used);
        Ok(())
    }
}

/// A recorder grows independently while there is capacity. Waiting can count
/// only admitted finishers' releasable credit, never another recorder's bytes.
pub struct Discovery {
    credit: Arc<RecordCredit>,
}
pub struct RecordCredit {
    lease: Lease,
    base: usize,
    growth: std::sync::atomic::AtomicUsize,
}
impl RecordCredit {
    fn ensure(&self, bytes: usize) -> Result<(), WorkingSetError> {
        use std::sync::atomic::Ordering::{Acquire, Relaxed, Release};
        if bytes <= self.lease.bytes.load(Acquire) {
            return Ok(());
        }
        let owner = &self.lease.owner;
        let mut state = owner.account.state.lock().unwrap();
        let mut waited = None;
        loop {
            let current = self.lease.bytes.load(Relaxed);
            let needed = bytes.saturating_sub(current);
            let free = owner.account.limit - state.used;
            if needed <= free {
                let growth = needed.checked_next_multiple_of(16 << 20).unwrap_or(needed).min(free);
                state.used += growth;
                state.peak = state.peak.max(state.used);
                self.lease.bytes.store(current + growth, Release);
                if let Some(start) = waited {
                    state.discovery_waiters -= 1;
                    owner.account.released.notify_all();
                    let start: std::time::Instant = start;
                    if crate::diag_enabled() {
                        tracing::debug!(target: "zkdtvm::diagnostics",
                            "ZKDTVM_HART_DISCOVERY_WAIT target={bytes} seconds={:.6}",
                            start.elapsed().as_secs_f64()
                        );
                    }
                }
                return Ok(());
            }
            if needed > free + state.releasable {
                if waited.is_some() {
                    state.discovery_waiters -= 1;
                    owner.account.released.notify_all();
                }
                return Err(WorkingSetError::BudgetExceeded {
                    phase: "recursive recording".into(),
                    live_bytes: state.used - current,
                    requested_bytes: bytes,
                    limit_bytes: owner.account.limit,
                });
            }
            if waited.is_none() {
                state.discovery_waiters += 1;
                waited = Some(std::time::Instant::now());
            }
            state = owner.account.released.wait(state).unwrap();
        }
    }
}
impl RecordCredit {
    pub(crate) fn reserve_growth(&self, bytes: usize) -> Result<(), WorkingSetError> {
        use std::sync::atomic::Ordering::Relaxed;

        let old = self
            .growth
            .fetch_update(Relaxed, Relaxed, |old| old.checked_add(bytes))
            .map_err(|_| WorkingSetError::SizeOverflow)?;
        let total = self.base.checked_add(old + bytes).ok_or(WorkingSetError::SizeOverflow)?;
        self.ensure(total)
    }
}

impl Discovery {
    pub fn ensure(&self, bytes: usize) -> Result<(), String> {
        self.credit.ensure(bytes).map_err(Into::into)
    }

    pub fn record_credit(&self) -> Arc<RecordCredit> {
        Arc::clone(&self.credit)
    }

    pub fn finish(self, bytes: usize, retained: usize) -> Result<Lease, String> {
        self.ensure(bytes)?;
        self.credit.lease.shrink(bytes)?;
        let lease = self.credit.lease.carve(bytes)?;
        {
            let mut state = lease.owner.account.state.lock().unwrap();
            lease.native.store(true, std::sync::atomic::Ordering::Relaxed);
            lease.floor.store(retained, std::sync::atomic::Ordering::Relaxed);
            state.native += bytes;
            state.releasable += bytes.saturating_sub(retained);
        }
        Ok(lease)
    }
}

pub struct NativeAllocation {
    pub lease: Arc<Lease>,
    pub early_bytes: usize,
    pub row_bytes: usize,
    pub opening_bytes: usize,
    pub base_bytes: usize,
}

#[derive(Default)]
pub struct LocalWorkspace {
    pub(crate) phase: Option<(Arc<Lease>, usize, usize, usize)>,
    pub(crate) output: Option<Lease>,
    pub(crate) base: usize,
    pub(crate) device_algebra_bytes: Option<usize>,
}

impl LocalWorkspace {
    pub fn admitted(
        lease: Arc<Lease>,
        early: usize,
        rows: usize,
        opening: usize,
        output: Option<Lease>,
    ) -> Self {
        Self { phase: Some((lease, early, rows, opening)), output, ..Default::default() }
    }

    pub fn with_limits(mut self, base: usize) -> Self {
        self.base = base;
        self
    }

    pub fn with_device_algebra(mut self, bytes: usize) -> Self {
        self.device_algebra_bytes = Some(bytes);
        self
    }

    pub fn admit_shard_rows(
        &mut self,
        budget: &Arc<WorkingSet>,
        scratch: usize,
        output: usize,
    ) -> Result<(), String> {
        self.phase = None;
        self.output = None;
        let lease = Arc::new(budget.reserve_finisher(scratch + output, output)?);
        self.output = Some(lease.carve(output)?);
        self.phase = Some((lease, scratch, scratch, scratch));
        self.base = 0;
        self.device_algebra_bytes = None;
        Ok(())
    }

    /// Backings inside the admitted job reuse its rolling credit. Dropping an
    /// inner allocation releases room within this scope, not a split lease.
    pub fn cuda_backing(&self, resident: Option<usize>) -> Option<Arc<WorkingSet>> {
        let (lease, ..) = self.phase.as_ref()?;
        // Future is a floor on shrinking the envelope. Its work begins
        // after this stage's last reader and does not consume live bytes.
        Some(lease.cuda_backing(resident.unwrap_or(self.base)))
    }

    /// Bytes to reserve for algebra before retaining optional codewords on the device.
    /// Without a device-specific estimate, use the larger of the early and row
    /// reservations, less the original source backing.
    pub fn algebra_bytes(&self) -> usize {
        self.device_algebra_bytes.unwrap_or_else(|| {
            self.phase
                .as_ref()
                .map_or(0, |(_, early, rows, _)| (*early).max(*rows).saturating_sub(self.base))
        })
    }

    pub fn before_gkr(&self, concrete: u128) -> Result<(), &'static str> {
        if let Some((lease, early, rows, _)) = &self.phase {
            let concrete = usize::try_from(concrete)
                .ok()
                .and_then(|n| n.checked_add(self.base))
                .ok_or("terminal concrete GKR workspace size")?;
            // The compiled envelope is already a safe alternative bound.
            lease.shrink(concrete.max(*rows).min(*early)).map_err(|_| "terminal GKR admission")?;
        }
        Ok(())
    }
    pub fn finish_output(&mut self, bytes: usize) -> Result<Option<Lease>, &'static str> {
        let Some(lease) = self.output.take() else { return Ok(None) };
        lease.shrink(bytes).map_err(|_| "native result exceeds output credit")?;
        lease.retain();
        Ok(Some(lease))
    }
    pub fn before_early(&self) -> Result<(), &'static str> {
        if let Some((lease, early, _, _)) = &self.phase {
            lease.shrink(*early).map_err(|_| {
                tracing::debug!(target: "zkdtvm::diagnostics",
                    "ZKDTVM_HART_EARLY_ADMISSION reserved={} requested={early}",
                    lease.admitted_bytes()
                );
                "native early admission"
            })?;
        }
        Ok(())
    }
    pub fn opening_storage<P: pcs::whir::MlPCS>(
        &self,
        pcs: &P,
        dimensions: &[p3_matrix::Dimensions],
        options: pcs::whir::MlCommitOptions,
    ) -> Result<pcs::whir::mlpcs::OpeningStorage, &'static str> {
        opening_storage(
            self.phase.as_ref().map(|(lease, ..)| lease.as_ref()),
            pcs,
            dimensions,
            options,
        )
    }
    pub fn after_gkr(&self) -> Result<(), &'static str> {
        if let Some((lease, _, rows, _)) = &self.phase {
            lease.shrink(*rows).map_err(|_| "terminal GKR retirement")?;
        }
        Ok(())
    }
    pub fn before_rows(&self, concrete: u128) -> Result<(), &'static str> {
        if let Some((lease, _, rows, opening)) = &self.phase {
            let concrete = usize::try_from(concrete)
                .ok()
                .and_then(|n| n.checked_add(self.base))
                .ok_or("terminal concrete row workspace size")?;
            lease
                .shrink(concrete.max(*opening).min(*rows))
                .map_err(|_| "terminal row admission")?;
        }
        Ok(())
    }
    pub fn after_rows(&self) -> Result<(), &'static str> {
        if let Some((lease, _, _, opening)) = &self.phase {
            lease.shrink(*opening).map_err(|_| "native row retirement")?;
        }
        Ok(())
    }
}
/// Transfer the original Main allocation out of already admitted scratch.
pub fn opening_storage<P: pcs::whir::MlPCS>(
    lease: Option<&Lease>,
    pcs: &P,
    dimensions: &[p3_matrix::Dimensions],
    mut options: pcs::whir::MlCommitOptions,
) -> Result<pcs::whir::mlpcs::OpeningStorage, &'static str> {
    let Some(lease) = lease else { return Ok(Default::default()) };
    let disposable = lease.bytes.load(std::sync::atomic::Ordering::Relaxed);
    let raw = dimensions
        .iter()
        .map(|d| d.width * d.height * std::mem::size_of::<P::Field>())
        .sum::<usize>()
        .min(disposable);
    // A stacked evaluation cache is consumed by the functional writer; it
    // remains covered by writer scratch, rather than charged to the query.
    if let Some(stacking) = &mut options.stacking {
        stacking.cache_stacked_matrix = false;
    }
    let query = pcs.retained_memory_need(dimensions, options)?.min(disposable - raw);
    Ok(pcs::whir::mlpcs::OpeningStorage {
        raw: vec![lease
            .split(raw)
            .map_err(|_| "original raw allocation exceeds admitted envelope")?],
        query: vec![lease
            .split(query)
            .map_err(|_| "original query allocation exceeds admitted envelope")?],
    })
}
/// Reserved producer and resident payload credit; never lent to computation.
pub struct Ingress {
    lease: Lease,
    slot_bytes: usize,
    limit: usize,
    state: Mutex<(usize, bool)>,
}
impl Ingress {
    pub fn new(
        budget: &Arc<WorkingSet>,
        slots: usize,
        slot_bytes: usize,
    ) -> Result<Arc<Self>, String> {
        let slot_bytes = slot_bytes.div_ceil(1 << 20) * (1 << 20);
        let limit = slots.checked_mul(slot_bytes).ok_or("native ingress bound")?;
        Ok(Arc::new(Self {
            lease: budget.reserve(limit, "native payload ingress")?,
            slot_bytes,
            limit,
            state: Mutex::new((0, false)),
        }))
    }
    fn acquire(&self, bytes: usize) -> Result<(), String> {
        let mut state = self.state.lock().unwrap();
        if state.1 || bytes > self.limit - state.0 {
            return Err("native payload ingress exceeds reserved slots".into());
        }
        state.0 += bytes;
        Ok(())
    }
    fn release(&self, bytes: usize) {
        let mut state = self.state.lock().unwrap();
        state.0 -= bytes;
        if state.1 {
            self.lease.shrink(state.0).expect("retire ingress payload");
        }
    }
    pub fn finish(&self) {
        let mut state = self.state.lock().unwrap();
        state.1 = true;
        self.lease.shrink(state.0).expect("release unused ingress");
    }
}
/// Incremental builder storage. Once sealed, the payload carries its ingress
/// credit until materialization consumes the events.
#[derive(Default)]
pub struct Payload {
    ordinary: Option<Lease>,
    bytes: usize,
    ingress: Option<Arc<Ingress>>,
    pooled: usize,
}
impl Payload {
    pub fn new(budget: Option<Arc<WorkingSet>>) -> Self {
        Self {
            ordinary: budget.map(|owner| Lease::payload(owner, 0)),
            bytes: 0,
            ingress: None,
            pooled: 0,
        }
    }
    pub fn ensure(&mut self, bytes: usize) -> Result<(), String> {
        if bytes <= self.bytes {
            return Ok(());
        }
        let bytes = bytes.div_ceil(1 << 20) * (1 << 20);
        let pooled = self.ingress.as_ref().map_or(0, |pool| bytes.min(pool.slot_bytes));
        let previous = self.bytes - self.pooled;
        if let Some(credit) = &mut self.ordinary {
            credit.resize_payload(bytes - pooled)?;
        }
        if let Some(pool) = &self.ingress {
            if let Err(error) = pool.acquire(pooled - self.pooled) {
                if let Some(credit) = &self.ordinary {
                    credit.shrink(previous).expect("restore payload after failed ingress");
                }
                return Err(error);
            }
        }
        self.pooled = pooled;
        self.bytes = bytes;
        Ok(())
    }
    pub fn transfer(&mut self, pool: &Arc<Ingress>) -> Result<(), String> {
        if self.ingress.is_some() {
            return Ok(());
        }
        let pooled = self.bytes.min(pool.slot_bytes);
        pool.acquire(pooled)?;
        self.ingress = Some(Arc::clone(pool));
        self.pooled = pooled;
        if let Some(credit) = &mut self.ordinary {
            credit.shrink(self.bytes - pooled).expect("transfer ingress ownership");
        }
        Ok(())
    }

    /// Keep the sealed facts charged to the request while releasing their
    /// ingress capacity for the next producer.
    pub fn retire_ingress(&mut self) -> Result<(), String> {
        let Some(pool) = &self.ingress else {
            return Ok(());
        };
        if let Some(credit) = &mut self.ordinary {
            credit.resize_payload(self.bytes)?;
        } else {
            self.ordinary = Some(pool.lease.owner.reserve_payload(self.bytes)?);
        }
        pool.release(self.pooled);
        self.pooled = 0;
        self.ingress = None;
        Ok(())
    }
}
impl Drop for Payload {
    fn drop(&mut self) {
        if let Some(pool) = &self.ingress {
            pool.release(self.pooled);
        }
    }
}
/// The compiler's structural work for one source. Counts are independent of
/// a particular beta, public input, or sampled padding pattern.
#[derive(Clone, Copy, Debug)]
pub struct SourceWork {
    pub rows: crate::engine::rows::RowShape,
    pub lookups: usize,
    auxiliary_width: usize,
    auxiliary_degree: usize,
    varying: usize,
    literals: usize,
    finite: usize,
    multiplicity_bytes: usize,
    dictionary_rows: usize,
}
impl SourceWork {
    pub fn new<F: p3_field::Field, E: p3_field::ExtensionField<F>>(
        program: &crate::ir::program::Program<E>,
    ) -> Self {
        let base = crate::engine::rows::structurally_base::<F, E>(program);
        let auxiliary = crate::engine::auxiliary::SourceLayout::local(0, 0, 0, program);
        let mut result = Self {
            rows: crate::engine::rows::RowShape::from_program::<F, E>(program, &base),
            auxiliary_width: auxiliary.as_ref().map_or(0, |a| a.width()),
            auxiliary_degree: auxiliary
                .as_ref()
                .map_or(1, |a| a.batches.iter().map(|b| b.row_degree()).max().unwrap()),
            lookups: program.lookups.len(),
            varying: 0,
            literals: 0,
            finite: 0,
            multiplicity_bytes: 0,
            dictionary_rows: program.provider.as_ref().map_or(0, |p| p.entries),
        };
        for (i, l) in program.lookups.iter().enumerate() {
            let m = program.info[l.multiplicity].row_degree;
            if program.info[l.denominator].row_degree == 0 && m == 0 {
                continue;
            }
            result.varying += 1;
            if program.finite.get(i).is_some_and(Option::is_some) {
                result.finite += 1;
            } else {
                result.literals += 1;
            }
            // A base constant is a tag. A possibly non-base constant still
            // uses the extension representation in the concrete leaf owner.
            result.multiplicity_bytes += if base[l.multiplicity] {
                if m == 0 {
                    0
                } else {
                    4
                }
            } else {
                std::mem::size_of::<E>()
            };
        }
        result
    }
    pub fn add<F: p3_field::Field, E: p3_field::ExtensionField<F>>(
        self,
        inventory: &mut PhaseInventory,
        h: usize,
    ) {
        let e = std::mem::size_of::<E>() as u128;
        let n = h as u128;
        inventory.lookups += n * self.lookups as u128;
        inventory.dense_leaves += n * self.varying as u128;
        inventory.runs += (9 * self.lookups + 1) as u128;
        // A finite address can fall outside its dictionary; in that case
        // retain both the address and the exact literal pair.
        inventory.projections += n
            * ((2 * e) * (self.literals + self.finite) as u128
                + 4 * self.finite as u128
                + self.multiplicity_bytes as u128)
            + 2 * e * self.dictionary_rows as u128;
        inventory.rows.add(self.rows.workspace::<F, E>(h));
        inventory.auxiliary_degree =
            inventory.auxiliary_degree.max(self.auxiliary_degree).max(self.rows.degree + 1);
        inventory.auxiliary_tracks += n * e * (4 * self.lookups + self.auxiliary_width) as u128;
        if self.auxiliary_width != 0 {
            inventory.auxiliary_tracks += (std::mem::size_of::<E::ExtensionPacking>()
                * (self.auxiliary_width + crate::engine::auxiliary::LOCAL_FINGERPRINTS))
                as u128;
        }
        inventory.row_ops +=
            crate::engine::rows::weighted_row_ops(self.rows.operations, self.rows.degree, h);
    }

    pub fn auxiliary_dimensions(self, height: usize) -> Option<p3_matrix::Dimensions> {
        (height != 0 && self.auxiliary_width != 0)
            .then_some(p3_matrix::Dimensions { width: 5 * self.auxiliary_width, height })
    }
}
#[derive(Clone, Copy, Debug, Default)]
pub struct PhaseInventory {
    pub lookups: u128,
    pub dense_leaves: u128,
    pub runs: u128,
    pub projections: u128,
    rows: crate::engine::rows::RowWorkspace,
    pub row_ops: u128,
    pub auxiliary_degree: usize,
    auxiliary_tracks: u128,
}
impl PhaseInventory {
    pub fn gkr<E: p3_field::Field>(self) -> u128 {
        crate::engine::gkr::typed_workspace::<E>(
            self.lookups,
            self.dense_leaves,
            self.runs,
            self.projections,
        )
    }
    pub(crate) fn row_workspace(self) -> u128 {
        self.rows.bytes()
    }
    pub(crate) fn auxiliary_rows(self) -> u128 {
        self.row_workspace() + self.auxiliary_tracks
    }
    pub(crate) fn row_scratch(self) -> usize {
        self.rows.evaluator()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct NativeMemory {
    pub peak: usize,
    /// Frozen semantic cut envelope. Changing runtime storage must not
    /// silently resize the producer's packets.
    pub packet_peak: usize,
    pub commit: usize,
    pub early: usize,
    pub raw: usize,
    pub a_live: usize,
    pub f_live: usize,
    pub row_fold: usize,
    pub opening: usize,
    pub output: usize,
}
/// One source inventory drives both stable packet admission and phase leases.
pub fn native_memory<P: pcs::whir::mlpcs::MlPCS>(
    pcs: &P,
    wide: &[p3_matrix::Dimensions],
    interface: &[p3_matrix::Dimensions],
    prep: &[p3_matrix::Dimensions],
    auxiliary: &[p3_matrix::Dimensions],
    selected_p: &[p3_matrix::Dimensions],
    row_scratch: usize,
    inventory: Option<PhaseInventory>,
) -> Result<NativeMemory, &'static str> {
    use pcs::whir::{mlpcs::MlCommitOptions, PairedBatchKind};
    let options = MlCommitOptions::paired(PairedBatchKind::Main);
    let need = |dims: &[p3_matrix::Dimensions]| -> Result<(usize, usize), &'static str> {
        if dims.is_empty() {
            Ok((0, 0))
        } else {
            Ok((
                pcs.cpu_commit_memory_need(dims, options)?,
                pcs.retained_memory_need(dims, options)?,
            ))
        }
    };
    let (a_peak, a_live) = need(wide)?;
    let (f_peak, f_live) = need(interface)?;
    let aux_options = MlCommitOptions::paired(PairedBatchKind::P);
    let (aux_commit, aux_live, aux_raw) = if auxiliary.is_empty() {
        (0, 0, 0)
    } else {
        (
            pcs.cpu_commit_memory_need(auxiliary, aux_options)?,
            pcs.retained_memory_need(auxiliary, aux_options)?,
            auxiliary.iter().map(|d| d.width * d.height * 4).sum::<usize>(),
        )
    };
    let cells = wide.iter().chain(interface).map(|d| d.width * d.height).sum::<usize>();
    let rows = wide.iter().chain(interface).map(|d| d.height).sum::<usize>();
    let prep_cells = prep.iter().map(|d| d.width * d.height).sum::<usize>();
    let mut batches = Vec::new();
    if !wide.is_empty() {
        batches.push((wide, options));
    }
    if !auxiliary.is_empty() {
        batches.push((auxiliary, aux_options));
    }
    let mut opening = if batches.is_empty() { 0 } else { pcs.cpu_open_memory_need(&batches)? };
    // Each selected Program/Image block opens separately at the Main point.
    for dim in selected_p {
        opening = opening.max(pcs.cpu_open_memory_need(&[(
            std::slice::from_ref(dim),
            MlCommitOptions::paired(PairedBatchKind::Preprocessed),
        )])?);
    }
    let packing = 2 * <<Val as p3_field::Field>::Packing as p3_field::PackedValue>::WIDTH;
    let packed_tails = wide.iter().chain(interface).chain(prep).map(|d| d.width).sum::<usize>()
        * (2 * packing * std::mem::size_of::<crate::protocol::Challenge>());
    let packet_rows = cells
        .checked_mul(15)
        .and_then(|n| n.checked_add(rows * 60 + packed_tails))
        .and_then(|n| n.checked_add(prep_cells * 15))
        .and_then(|n| n.checked_add(row_scratch + 4 * aux_raw))
        .ok_or("native row fold size")?;
    let raw = cells.checked_mul(4).ok_or("native raw size")?;
    let auxiliary_commit = aux_commit + aux_raw;
    let aux_retained = aux_raw + aux_live;
    let opening = opening + aux_retained;
    let packet_early = raw
        .checked_add(a_live)
        .and_then(|n| n.checked_add(f_live))
        .and_then(|n| n.checked_add(auxiliary_commit.max(packet_rows + aux_retained).max(opening)))
        .and_then(|n| n.checked_add(16 << 20))
        .ok_or("native early envelope")?;
    // Native records transfer their matrices before encoding. The generic PCS
    // bound allows two input generations; natives retain only one here. A stays
    // committed while F is encoded. Materialization itself may overlap two raw
    // generations and is bounded separately.
    let f_raw = interface.iter().map(|d| d.width * d.height * 4).sum::<usize>();
    let a_raw = raw - f_raw;
    let commit_a = a_peak
        .checked_sub(a_raw)
        .and_then(|n| n.checked_add(f_raw))
        .ok_or("native A commit envelope")?;
    let commit_f = f_peak
        .checked_sub(f_raw)
        .and_then(|n| n.checked_add(a_raw))
        .and_then(|n| n.checked_add(a_live))
        .ok_or("native F commit envelope")?;
    let row_deltas = if wide.is_empty() {
        0
    } else {
        (p3_maybe_rayon::prelude::current_num_threads() + 1) * ((11 << 16) * 8 + (128 << 10))
    };
    let commit = commit_a.max(commit_f).max(
        raw.checked_mul(2)
            .and_then(|n| n.checked_add(row_deltas))
            .ok_or("native materialization size")?,
    );
    let mut output = 0;
    if inventory.is_some() {
        output = 1 << 20;
        if !batches.is_empty() {
            output += pcs.compact_group_output_need(&batches)?;
        }
        for dim in selected_p {
            output += pcs.compact_output_need(
                std::slice::from_ref(dim),
                MlCommitOptions::paired(PairedBatchKind::Preprocessed),
            )?;
        }
        output += 64
            * wide
                .iter()
                .chain(interface)
                .chain(prep)
                .chain(auxiliary)
                .map(|d| d.width)
                .sum::<usize>();
    }
    let packet_peak = commit.max(packet_early);
    let row_fold = inventory.map_or(Ok(packet_rows), |stats| {
        usize::try_from(stats.auxiliary_rows()).map_err(|_| "auxiliary row size")
    })? + aux_retained;
    let early = raw + a_live + f_live + auxiliary_commit.max(row_fold).max(opening) + (16 << 20);
    Ok(NativeMemory {
        peak: commit.max(early) + output,
        packet_peak,
        commit,
        early,
        raw,
        a_live,
        f_live,
        row_fold,
        opening,
        output,
    })
}
impl Lease {
    pub fn admitted_bytes(&self) -> usize {
        self.bytes.load(std::sync::atomic::Ordering::Relaxed)
    }

    pub fn cuda_backing(self: &Arc<Self>, resident: usize) -> Arc<WorkingSet> {
        WorkingSet::account(
            self.bytes.load(std::sync::atomic::Ordering::Relaxed).saturating_sub(resident),
            Some(Arc::clone(self)),
        )
    }

    fn payload(owner: Arc<WorkingSet>, bytes: usize) -> Self {
        Self { owner, bytes: bytes.into(), native: false.into(), floor: NOT_FINISHING.into() }
    }

    /// Resize storage owned by a serial payload producer. Only an
    /// independently running native phase can make a growth wait.
    pub fn resize_payload(&mut self, bytes: usize) -> Result<(), String> {
        use std::sync::atomic::Ordering::Relaxed;
        let old = self.bytes.load(Relaxed);
        if bytes == old {
            return Ok(());
        }
        if bytes < old {
            return self.shrink(bytes);
        }
        self.owner.grow_payload(bytes - old)?;
        self.bytes.store(bytes, Relaxed);
        Ok(())
    }
    /// This owner now survives the next admission; it cannot be counted as an
    /// independent phase that might retire while that admission waits.
    pub fn retain(&self) {
        use std::sync::atomic::Ordering::Relaxed;
        let mut state = self.owner.account.state.lock().unwrap();
        let bytes = self.bytes.load(Relaxed);
        let old = self.floor.swap(NOT_FINISHING, Relaxed);
        state.releasable -= bytes.saturating_sub(old);
        if self.native.swap(false, Relaxed) {
            state.native -= bytes;
        }
        self.owner.account.released.notify_all();
    }
    pub fn retire_commit(&self, early: usize) -> Result<(), String> {
        self.shrink(early.min(self.bytes.load(std::sync::atomic::Ordering::Relaxed)))
    }
    /// Transfer part of an already admitted envelope to its final data owner.
    pub fn split(&self, bytes: usize) -> Result<Arc<Lease>, String> {
        self.carve(bytes).map(Arc::new)
    }
    pub fn carve(&self, bytes: usize) -> Result<Lease, String> {
        use std::sync::atomic::Ordering::Relaxed;
        let _state = self.owner.account.state.lock().unwrap();
        let old = self.bytes.load(Relaxed);
        if bytes > old {
            return Err("native owner exceeds admitted envelope".into());
        }
        let floor = self.floor.load(Relaxed);
        let carved_floor = if floor == NOT_FINISHING { floor } else { floor.min(bytes) };
        if floor != NOT_FINISHING {
            self.floor.store(floor - carved_floor, Relaxed);
        }
        self.bytes.store(old - bytes, Relaxed);
        Ok(Lease {
            owner: Arc::clone(&self.owner),
            bytes: std::sync::atomic::AtomicUsize::new(bytes),
            native: self.native.load(Relaxed).into(),
            floor: carved_floor.into(),
        })
    }
    pub fn shrink(&self, bytes: usize) -> Result<(), String> {
        let mut state = self.owner.account.state.lock().unwrap();
        let old = self.bytes.load(std::sync::atomic::Ordering::Relaxed);
        if bytes > old {
            return Err("retained allocation exceeds admitted peak".into());
        }
        state.used -= old - bytes;
        let floor = self.floor.load(std::sync::atomic::Ordering::Relaxed);
        state.releasable -= old.saturating_sub(floor) - bytes.saturating_sub(floor);
        if self.native.load(std::sync::atomic::Ordering::Relaxed) {
            state.native -= old - bytes;
        }
        self.bytes.store(bytes, std::sync::atomic::Ordering::Relaxed);
        self.owner.account.released.notify_all();
        Ok(())
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        let bytes = self.bytes.load(std::sync::atomic::Ordering::Relaxed);
        if bytes == 0 {
            return;
        }
        let mut state = self.owner.account.state.lock().unwrap();
        state.used -= bytes;
        state.releasable -=
            bytes.saturating_sub(self.floor.load(std::sync::atomic::Ordering::Relaxed));
        if self.native.load(std::sync::atomic::Ordering::Relaxed) {
            state.native -= bytes;
        }
        self.owner.account.released.notify_all();
    }
}

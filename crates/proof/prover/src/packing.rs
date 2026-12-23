//! Numeric and hash pools span capture windows. Padded source sizes, lookup
//! counts and the work budget determine when a packet fills.

pub(crate) mod calls;

use p3_field::PrimeField32;
pub use prover_core::schema::manifest::profile::Profile;
use prover_core::{ir::air::AirSchema, protocol::Val as F, Chip, ProofProtocol};
use rv64::native_record::KeccakPermRecord;
use rv64_air::{
    hash,
    numeric::{self, NumericAir},
};
use std::{
    collections::{hash_map::Entry, BTreeMap, HashMap},
    ops::Range,
    sync::{Arc, Mutex},
};

type HostRows =
    (Vec<(String, prover_core::engine::raw::HostTrace)>, Option<rv64::byte::ByteCounts>);
type PreparedRows = Result<(HostRows, prover_core::engine::working_set::Lease), &'static str>;

enum EarlyRows {
    Computing(std::sync::mpsc::Receiver<PreparedRows>),
    Ready(PreparedRows),
}

pub struct Packet {
    early_rows: Mutex<Option<EarlyRows>>,
    sponge_links: Option<Arc<SpongeIndex<u32, numeric::SpongeLink>>>,
    pub profile: Profile,
    pub ordinal: u64,
    pub shapes: Vec<(String, usize)>,
    chunks: Vec<Arc<CallChunk>>,
    event_range: Option<Range<usize>>,
    ingress_chunks: Vec<Arc<CallChunk>>,
}

#[derive(Default)]
enum ChunkStorage {
    #[default]
    Empty,
    Native(calls::Columns),
    KeccakPerm(Vec<KeccakPermRecord>),
}

impl ChunkStorage {
    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Native(columns) => columns.len(),
            Self::KeccakPerm(rows) => rows.len(),
        }
    }
}

struct CallChunk {
    storage: ChunkStorage,
    payload: Arc<Mutex<prover_core::engine::working_set::Payload>>,
}

fn chunk_ranges<'a>(
    chunks: &'a [Arc<CallChunk>],
    range: Option<&Range<usize>>,
) -> impl Iterator<Item = (&'a ChunkStorage, Range<usize>)> {
    let (mut skip, mut need) = range.map_or((0, usize::MAX), |r| (r.start, r.len()));
    chunks.iter().filter_map(move |chunk| {
        let size = chunk.storage.len();
        let start = skip.min(size);
        skip -= start;
        let count = need.min(size - start);
        need -= count;
        (count != 0).then_some((&chunk.storage, start..start + count))
    })
}

impl Packet {
    pub(super) fn release_sources(self) {
        for shared in self.chunks.into_iter().chain(self.ingress_chunks) {
            // SHA and split packets can share a chunk. Only the last owner
            // can release its nested allocations.
            if let Some(mut chunk) = Arc::into_inner(shared) {
                if let ChunkStorage::Native(columns) = &mut chunk.storage {
                    columns.release_nested();
                }
            }
        }
    }

    pub(super) fn has_writer(&mut self) -> bool {
        self.early_rows.get_mut().unwrap().is_some()
    }

    pub(super) fn prepare_cpu_rows<'scope>(
        &mut self,
        scope: &'scope std::thread::Scope<'scope, '_>,
        budget: &Arc<prover_core::engine::working_set::WorkingSet>,
        cells: usize,
        packed: bool,
    ) {
        const MAX_HEADROOM: usize = 96 << 30;

        if self.profile == Profile::Blake2f || self.has_writer() {
            return;
        }
        if !self.is_native() {
            return;
        }
        if packed && calls::device_profile(self.profile) {
            return;
        }
        let bytes = cells * size_of::<F>() + rv64::byte::ByteCounts::STORAGE_BYTES;
        if budget.available().saturating_sub(bytes) <= (budget.limit() / 3).min(MAX_HEADROOM) {
            return;
        }
        let Ok(storage) = budget.reserve(bytes, "preparing RV64 precompile rows") else {
            return;
        };
        let chunks = self.chunks.clone();
        let range = self.event_range.clone();
        let profile = self.profile;
        let links = self.sponge_links.clone();
        let (send, recv) = std::sync::mpsc::channel();
        *self.early_rows.get_mut().unwrap() = Some(EarlyRows::Computing(recv));
        let ordinal = self.ordinal;
        scope.spawn(move || {
            let start = std::time::Instant::now();
            let rows = calls::host(
                &chunks,
                range.as_ref(),
                profile,
                links.as_ref().map(|link| &link.rows),
                packed,
                None,
                true,
            );
            drop((chunks, links));
            if prover_core::diag_enabled() {
                tracing::debug!(
                    target: "zkdtvm::diagnostics",
                    "EARLY_ROWS profile={profile:?} ordinal={ordinal} bytes={bytes} build_ns={}",
                    start.elapsed().as_nanos(),
                );
            }
            let _ = send.send(rows.map(|rows| (rows, storage)));
        });
    }

    pub(super) fn wait_cpu_rows(&self) {
        let mut state = self.early_rows.lock().unwrap();
        if matches!(state.as_ref(), Some(EarlyRows::Computing(_))) {
            let Some(EarlyRows::Computing(recv)) = state.take() else { unreachable!() };
            let pending_since = std::time::Instant::now();
            *state =
                Some(EarlyRows::Ready(recv.recv().unwrap_or(Err("precompile row worker stopped"))));
            if prover_core::diag_enabled() {
                tracing::debug!(
                    target: "zkdtvm::diagnostics",
                    "MAIN_EARLY_WAIT profile={:?} ordinal={} wait_ns={}",
                    self.profile,
                    self.ordinal,
                    pending_since.elapsed().as_nanos(),
                );
            }
        }
    }

    pub(super) fn take_cpu_rows(&self) -> Result<Option<HostRows>, &'static str> {
        match self.early_rows.lock().unwrap().take() {
            Some(EarlyRows::Ready(rows)) => rows.map(|(rows, _storage)| Some(rows)),
            Some(EarlyRows::Computing(_)) => Err("precompile row writer still running"),
            None => Ok(None),
        }
    }

    pub(super) fn keccak_records(&self) -> Vec<&[KeccakPermRecord]> {
        chunk_ranges(&self.chunks, self.event_range.as_ref())
            .map(|(chunk, span)| match chunk {
                ChunkStorage::KeccakPerm(rows) => &rows[span],
                _ => unreachable!("Keccak rounds packet storage"),
            })
            .collect()
    }

    pub(super) fn transfer(
        &self,
        ingress: &Arc<prover_core::engine::working_set::Ingress>,
    ) -> Result<(), String> {
        for chunk in &self.ingress_chunks {
            chunk.payload.lock().unwrap().transfer(ingress)?;
        }
        Ok(())
    }

    pub(super) fn retire_ingress(&self) -> Result<(), String> {
        for chunk in &self.ingress_chunks {
            chunk.payload.lock().unwrap().retire_ingress()?;
        }
        Ok(())
    }
}

enum Rows {
    Fixed(usize),
    PerUnit(usize),
    Blake2fRounds,
}

struct Source {
    name: String,
    rows: Rows,
    width: usize,
    lookups: usize,
    maximum_height: usize,
    row_scratch: usize,
    work: prover_core::engine::working_set::SourceWork,
}

struct Inventory {
    sources: Vec<Source>,
}

impl Source {
    fn padded(&self, count: usize, rounds: usize) -> Option<usize> {
        match self.rows {
            Rows::Fixed(rows) => Some(rows),
            Rows::PerUnit(rate) => count.checked_mul(rate)?.checked_next_power_of_two(),
            Rows::Blake2fRounds => rounds.checked_next_power_of_two(),
        }
    }
}

impl Inventory {
    fn shapes(&self, count: usize, rounds: usize) -> Vec<(String, usize)> {
        self.sources
            .iter()
            .map(|s| {
                let rows = s.padded(count, rounds).expect("admitted computation source height");
                (s.name.clone(), rows.ilog2() as usize)
            })
            .collect()
    }

    /// Split a large tail at an event boundary when two shapes remove at least
    /// one quarter of the padded rows. Both packets still share their event owners.
    fn split_tail(
        &self,
        count: usize,
        chunks: &[Arc<CallChunk>],
    ) -> Option<[(usize, Range<usize>); 2]> {
        const MIN_SPLIT_ROWS: usize = 1 << 17;

        let [source] = self.sources.as_slice() else {
            return None;
        };
        let Rows::PerUnit(rate) = source.rows else { return None };
        let padded = source.padded(count, 0)?;
        if padded < MIN_SPLIT_ROWS || count * rate > padded / 2 + padded / 4 {
            return None;
        }
        let left_limit = padded / 2 / rate;
        let events = chunks.iter().map(|chunk| chunk.storage.len()).sum::<usize>();
        // Every event contributes at least one unit, even in a variable-width stream.
        let (rows, cut) = if events == count {
            (left_limit, left_limit)
        } else {
            let mut rows = 0;
            let mut cut = 0;
            'chunks: for (chunk, range) in chunk_ranges(chunks, None) {
                for index in range {
                    let event_rows = if let ChunkStorage::Native(columns) = chunk {
                        columns.event_rows(index)
                    } else {
                        1
                    };
                    let next = rows + event_rows;
                    if next > left_limit {
                        break 'chunks;
                    }
                    rows = next;
                    cut += 1;
                }
            }
            (rows, cut)
        };
        if rows == 0 || rows == count || source.padded(count - rows, 0)? > padded / 4 {
            return None;
        }
        Some([(rows, 0..cut), (count - rows, cut..events)])
    }

    fn fits(&self, count: usize, rounds: usize, maximum_work: usize) -> bool {
        let mut lookups = 0usize;
        let mut main = Vec::new();
        let mut auxiliary = Vec::new();
        for source in &self.sources {
            let Some(rows) = source.padded(count, rounds) else {
                return false;
            };
            if rows.ilog2() as usize > source.maximum_height {
                return false;
            }
            let Some(next) =
                source.lookups.checked_mul(rows).and_then(|size| lookups.checked_add(size))
            else {
                return false;
            };
            lookups = next;
            auxiliary.extend(source.work.auxiliary_dimensions(rows));
            main.push(p3_matrix::Dimensions { width: source.width, height: rows });
        }
        lookups < (F::ORDER_U32 as usize)
            && prover_core::engine::working_set::native_memory(
                prover_core::protocol::HartSuite::default().pcs(),
                &main,
                &[],
                &[],
                &auxiliary,
                &[],
                self.sources.iter().map(|s| s.row_scratch).max().unwrap_or(0),
                None,
            )
            .is_ok_and(|need| need.packet_peak <= maximum_work)
    }
}

pub fn numeric_profile(profile: Profile) -> Option<numeric::Kind> {
    Profile::NUMERIC
        .iter()
        .position(|&candidate| candidate == profile)
        .map(|index| numeric::Kind::ALL[index])
}

pub fn hash_profile(profile: Profile) -> Option<hash::Profile> {
    use hash::Kind;
    let (kind, controller) = match profile {
        Profile::Keccak => (Kind::Keccak, true),
        Profile::ShaExtend => (Kind::ShaExtend, true),
        Profile::ShaCompress => (Kind::ShaCompress, true),
        Profile::KeccakRounds => (Kind::Keccak, false),
        Profile::ShaExtendRounds => (Kind::ShaExtend, false),
        Profile::ShaCompressRounds => (Kind::ShaCompress, false),
        _ => return None,
    };
    Some(hash::Kernel { kind, controller })
}

fn profiles(main: Profile) -> impl Iterator<Item = Profile> {
    let rounds = match main {
        Profile::Keccak | Profile::KeccakSponge => Some(Profile::KeccakRounds),
        Profile::ShaExtend => Some(Profile::ShaExtendRounds),
        Profile::ShaCompress => Some(Profile::ShaCompressRounds),
        _ => None,
    };
    std::iter::once(main).chain(rounds)
}

#[derive(Default)]
struct Pool {
    unassigned: Vec<Arc<CallChunk>>,
    storage: ChunkStorage,
    permutations: Vec<KeccakPermRecord>,
    payload: prover_core::engine::working_set::Payload,
    chips: Vec<ChipPool>,
}

struct ChipPool {
    profile: Profile,
    capacity: usize,
    count: usize,
    round_rows: usize,
    chunks: Vec<Arc<CallChunk>>,
}

impl Pool {
    fn close_chunk(&mut self) {
        if self.storage.len() == 0 {
            return;
        }
        let chunk = Arc::new(CallChunk {
            storage: std::mem::take(&mut self.storage),
            payload: Arc::new(Mutex::new(std::mem::take(&mut self.payload))),
        });
        for chip in &mut self.chips {
            if chip.profile == Profile::KeccakRounds {
                if !self.permutations.is_empty() {
                    chip.chunks.push(Arc::new(CallChunk {
                        storage: ChunkStorage::KeccakPerm(std::mem::take(&mut self.permutations)),
                        payload: chunk.payload.clone(),
                    }));
                }
            } else {
                chip.chunks.push(chunk.clone());
            }
        }
        self.unassigned.push(chunk);
    }
}

/// Replay owns the input index. Sponge packets share the step index until
/// the last packet releases it.
struct SpongeIndex<K, V> {
    rows: HashMap<K, V>,
    memory: prover_core::engine::working_set::Payload,
}

impl<K: Eq + std::hash::Hash, V> SpongeIndex<K, V> {
    fn new(budget: Option<Arc<prover_core::engine::working_set::WorkingSet>>) -> Self {
        Self {
            rows: HashMap::new(),
            memory: prover_core::engine::working_set::Payload::new(budget),
        }
    }

    fn entry(&mut self, key: K) -> Result<Entry<'_, K, V>, &'static str> {
        let capacity = self.rows.capacity();
        if self.rows.len() == capacity && !self.rows.contains_key(&key) {
            // These insert-only tables double their power-of-two bucket array.
            // Charge key/value and control bytes before reserving the new table.
            let buckets = if capacity == 0 { 4 } else { 2 * (capacity + 1).next_power_of_two() };
            self.memory
                .ensure(buckets * (size_of::<(K, V)>() + 1) + 16)
                .map_err(|_| "sponge routing exceeds the request payload budget")?;
            self.rows.try_reserve(1).map_err(|_| "sponge routing allocation")?;
        }
        Ok(self.rows.entry(key))
    }
}

/// Ordered replay owns one chain per complete permutation input. Only Sponge
/// packets wait for later calls to identify their final outgoing links.
struct SpongeReuse {
    tails: SpongeIndex<[u64; 25], u32>,
    links: SpongeIndex<u32, numeric::SpongeLink>,
    pending: Vec<Packet>,
    sessions: Vec<(u64, u32, bool, bool)>,
    session_storage: prover_core::engine::working_set::Payload,
}

impl SpongeReuse {
    fn new(budget: Option<Arc<prover_core::engine::working_set::WorkingSet>>) -> Self {
        Self {
            tails: SpongeIndex::new(budget.clone()),
            session_storage: prover_core::engine::working_set::Payload::new(budget.clone()),
            sessions: Vec::new(),
            links: SpongeIndex::new(budget),
            pending: Vec::new(),
        }
    }

    /// Link sessions by destination and step, independently of permutation reuse.
    fn link_sessions(
        sessions: &mut [(u64, u32, bool, bool)],
        links: &mut SpongeIndex<u32, numeric::SpongeLink>,
    ) -> Result<(), &'static str> {
        sessions.sort_unstable();
        let mut active = None;
        let mut closed = Some((0, 0));
        for &(dst, step, first, last) in sessions.iter() {
            if first {
                let previous = closed.take().ok_or("overlapping Keccak sessions")?;
                if previous.1 != 0 {
                    links.entry(previous.1)?.or_default().has_successor = true;
                    links.entry(step)?.or_default().closed = previous;
                }
                active = Some(dst);
            } else if active != Some(dst) {
                return Err("missing Keccak session");
            }
            if last {
                active = None;
                closed = Some((dst, step));
            }
        }
        if closed.is_none() {
            return Err("unclosed Keccak session");
        }
        Ok(())
    }

    fn observe(
        &mut self,
        record: &KeccakPermRecord,
        call: &numeric::sponge::Call,
    ) -> Result<bool, &'static str> {
        let session = call.session();
        if self.sessions.len() == self.sessions.capacity() {
            let capacity = (self.sessions.len() + 1).max(4).next_power_of_two();
            self.session_storage
                .ensure(capacity * std::mem::size_of_val(&session))
                .map_err(|_| "Keccak session payload budget")?;
            self.sessions
                .try_reserve_exact(capacity - self.sessions.len())
                .map_err(|_| "Keccak session allocation")?;
        }
        self.sessions.push(session);
        match self.tails.entry(record.state_in)? {
            Entry::Vacant(entry) => {
                entry.insert(record.step);
                Ok(true)
            }
            Entry::Occupied(mut entry) => {
                let previous = entry.insert(record.step);
                if previous >= record.step {
                    return Err("unordered sponge permutation");
                }
                self.links.entry(previous)?.or_default().feeds_next = true;
                self.links.entry(record.step)?.or_default().previous = Some(previous);
                Ok(false)
            }
        }
    }
}

pub struct Geometry {
    inventories: BTreeMap<Profile, Inventory>,
    budget: Option<Arc<prover_core::engine::working_set::WorkingSet>>,
}

impl Source {
    fn new<A: AirSchema<F>>(chip: &Chip<A, F>, rows: Rows, maximum_height: usize) -> Self {
        let program = chip.terminal_program();
        Self {
            name: chip.name(),
            rows,
            width: program.main_width,
            lookups: program.lookups.len(),
            work: prover_core::engine::working_set::SourceWork::new::<F, _>(program),
            row_scratch: prover_core::engine::rows::gate_workspace::<
                F,
                prover_core::protocol::Challenge,
            >(program),
            maximum_height,
        }
    }
}

impl Geometry {
    pub fn new(
        machines: &BTreeMap<Profile, super::packet::ComputationKeys>,
        budget: Option<Arc<prover_core::engine::working_set::WorkingSet>>,
    ) -> Self {
        use super::packet::ComputationKeys;
        let mut inventories = BTreeMap::new();
        for profile in Profile::ALL {
            let Some(machine) = machines.get(&profile) else { continue };
            let sources = match machine {
                ComputationKeys::Numeric(keys) => keys
                    .machine
                    .chips
                    .iter()
                    .map(|chip| {
                        use rv64_air::precompiles::{direct::jumpdest, k1_recover};
                        let rows = match &chip.air {
                            NumericAir::Kernel(_) => Rows::PerUnit(1),
                            NumericAir::JumpdestDictionary => {
                                Rows::Fixed(jumpdest::DICTIONARY_ROWS)
                            }
                            NumericAir::K1Group => Rows::PerUnit(k1_recover::GROUP_ROWS),
                            NumericAir::K1Round => Rows::PerUnit(k1_recover::FUSED_ROWS),
                            NumericAir::K1Dictionary => Rows::Fixed(k1_recover::DICTIONARY_ROWS),
                            NumericAir::Blake2fRound => Rows::Blake2fRounds,
                        };
                        Source::new(chip, rows, chip.air.source_profile().maximum_height)
                    })
                    .collect(),
                ComputationKeys::Hash(keys) => keys
                    .machine
                    .chips
                    .iter()
                    .map(|chip| {
                        let kernel = chip.air.0;
                        let mut source = Source::new(
                            chip,
                            Rows::PerUnit(kernel.rows_per_call()),
                            chip.air.source_profile().maximum_height,
                        );
                        if profile == Profile::KeccakRounds {
                            // Sponge steps share this trace. Cap packets to release them during replay.
                            source.maximum_height = source.maximum_height.min(19);
                        }
                        source
                    })
                    .collect(),
            };
            inventories.insert(profile, Inventory { sources });
        }
        Self { inventories, budget }
    }

    pub fn packer(&self) -> Packer<'_> {
        Packer {
            geometry: self,
            pools: BTreeMap::new(),
            sponge: None,
            ordinals: [0; prover_core::schema::manifest::profile::LOGICAL_COUNT],
        }
    }
}

pub struct Packer<'a> {
    geometry: &'a Geometry,
    sponge: Option<SpongeReuse>,
    pools: BTreeMap<Profile, Pool>,
    ordinals: [u64; prover_core::schema::manifest::profile::LOGICAL_COUNT],
}

impl Packer<'_> {
    fn packets(
        pool: &mut Pool,
        inventories: &BTreeMap<Profile, Inventory>,
        ordinals: &mut [u64],
        finish: bool,
    ) -> Result<Vec<Packet>, &'static str> {
        pool.close_chunk();
        let mut packets = Vec::new();
        for chip in &mut pool.chips {
            if chip.count == 0 || (!finish && chip.count < chip.capacity) {
                continue;
            }
            let profile = chip.profile;
            let inventory = &inventories[&profile];
            let count = std::mem::take(&mut chip.count);
            let rounds = std::mem::take(&mut chip.round_rows);
            let chunks = std::mem::take(&mut chip.chunks);
            let can_split = finish
                && numeric_profile(profile)
                    .is_none_or(|kind| kind.is_stream() || kind.is_fixed_256());
            let split = can_split.then(|| inventory.split_tail(count, &chunks)).flatten();
            let mut emit = |count, chunks, range| -> Result<(), &'static str> {
                let ordinal = ordinals[profile as usize];
                ordinals[profile as usize] =
                    ordinal.checked_add(1).ok_or("physical profile ordinal overflow")?;
                packets.push(Packet {
                    profile,
                    ordinal,
                    shapes: inventory.shapes(count, rounds),
                    chunks,
                    event_range: range,
                    ingress_chunks: std::mem::take(&mut pool.unassigned),
                    early_rows: Mutex::default(),
                    sponge_links: None,
                });
                Ok(())
            };
            if let Some([(left, before), (right, after)]) = split {
                tracing::debug!(
                    ?profile,
                    padded_rows = ?inventory.sources[0].padded(count, rounds),
                    first_rows = left,
                    second_rows = right,
                    "Split padded precompile tail"
                );
                emit(left, chunks.clone(), Some(before))?;
                emit(right, chunks, Some(after))?;
            } else {
                emit(count, chunks, None)?;
            }
        }
        Ok(packets)
    }

    pub(crate) fn push(
        &mut self,
        call: calls::Call,
        admit: impl Fn(Profile, &[(String, usize)]) -> bool,
    ) -> Result<Vec<Packet>, &'static str> {
        let main = call.profile();
        let rows = call.rows();
        let blake2f_rows = call.blake2f_round_rows();
        let permutation = match &call {
            calls::Call::Sponge(step) => {
                let record = step.permutation();
                self.sponge
                    .get_or_insert_with(|| SpongeReuse::new(self.geometry.budget.clone()))
                    .observe(&record, step)?
                    .then_some(record)
            }
            calls::Call::Keccak(step) => Some(step.permutation()),
            _ => None,
        };
        let maximum_work =
            self.geometry.budget.as_ref().map_or(usize::MAX, |b| b.limit().min(b.packet_limit()));
        let pool = self.pools.entry(main).or_default();
        if pool.chips.is_empty() {
            for profile in profiles(main) {
                if profile == Profile::Blake2f {
                    pool.chips.push(ChipPool {
                        profile,
                        capacity: usize::MAX,
                        count: 0,
                        round_rows: 0,
                        chunks: Vec::new(),
                    });
                    continue;
                }
                let inventory = &self.geometry.inventories[&profile];
                let fits = |count| {
                    inventory.fits(count, 0, maximum_work)
                        && admit(profile, &inventory.shapes(count, 0))
                };
                let mut capacity = usize::from(fits(1));
                let mut limit = 2;
                while capacity != 0 && fits(limit) {
                    capacity = limit;
                    limit *= 2;
                }
                // With power-of-two rates, every count in (capacity, 2 * capacity]
                // has exactly the rejected upper shape. Dictionaries never change.
                if inventory
                    .sources
                    .iter()
                    .any(|s| matches!(s.rows, Rows::PerUnit(rate) if !rate.is_power_of_two()))
                {
                    while capacity != 0 && limit - capacity > 1 {
                        let count = capacity + (limit - capacity) / 2;
                        if fits(count) {
                            capacity = count;
                        } else {
                            limit = count;
                        }
                    }
                }
                pool.chips.push(ChipPool {
                    profile,
                    capacity,
                    count: 0,
                    round_rows: 0,
                    chunks: Vec::new(),
                });
            }
        }
        let mut split_blake2f = false;
        if let Some(round_rows) = blake2f_rows {
            let chip = &pool.chips[0];
            let inventory = &self.geometry.inventories[&Profile::Blake2f];
            let fits = |count, rounds| {
                inventory.fits(count, rounds, maximum_work)
                    && admit(Profile::Blake2f, &inventory.shapes(count, rounds))
            };
            let next_calls = chip.count + 1;
            let next_rounds = chip.round_rows + round_rows;
            let grows = chip.count == 0
                || next_calls.next_power_of_two() > chip.count.next_power_of_two()
                || next_rounds.next_power_of_two() > chip.round_rows.next_power_of_two();
            if grows && !fits(next_calls, next_rounds) {
                if chip.count == 0 || !fits(1, round_rows) {
                    return Err("atomic BLAKE2F call exceeds admitted workspace or geometry");
                }
                split_blake2f = true;
            }
        }
        let dedicated = pool.chips.iter().any(|chip| rows > chip.capacity);
        if dedicated
            && !pool.chips.iter().all(|chip| {
                let inventory = &self.geometry.inventories[&chip.profile];
                inventory.fits(rows, 0, maximum_work)
                    && admit(chip.profile, &inventory.shapes(rows, 0))
            })
        {
            return Err("atomic call exceeds admitted native workspace or proof geometry");
        }
        let mut packets = if dedicated
            || split_blake2f
            || pool.chips.iter().any(|chip| chip.count + rows > chip.capacity)
        {
            Self::packets(pool, &self.geometry.inventories, &mut self.ordinals, true)?
        } else {
            Vec::new()
        };
        if pool.storage.len() == 0 {
            pool.payload =
                prover_core::engine::working_set::Payload::new(self.geometry.budget.clone());
            pool.storage = ChunkStorage::Native(call.columns());
        }
        let ChunkStorage::Native(columns) = &mut pool.storage else {
            return Err("mixed call widths");
        };
        let mut capacity = pool.permutations.capacity();
        if permutation.is_some() && pool.permutations.len() == capacity {
            capacity = (capacity + 1).max(4).next_power_of_two();
        }
        columns.append(call, &mut pool.payload, capacity * size_of::<KeccakPermRecord>())?;
        if let Some(record) = permutation {
            pool.permutations.push(record);
        }
        for chip in &mut pool.chips {
            if chip.profile != Profile::KeccakRounds || permutation.is_some() {
                chip.count += rows;
                if let Some(rounds) = blake2f_rows {
                    chip.round_rows += rounds;
                }
            }
        }
        if dedicated || pool.chips.iter().any(|chip| chip.count == chip.capacity) {
            packets.extend(Self::packets(
                pool,
                &self.geometry.inventories,
                &mut self.ordinals,
                dedicated,
            )?);
        }
        if main == Profile::KeccakSponge {
            let routing = self.sponge.as_mut().unwrap();
            routing
                .pending
                .extend(packets.extract_if(.., |packet| packet.profile == Profile::KeccakSponge));
        }
        Ok(packets)
    }

    pub fn finish(mut self) -> Result<Vec<Packet>, &'static str> {
        let mut packets = Vec::new();
        for mut pool in self.pools.into_values() {
            packets.extend(Self::packets(
                &mut pool,
                &self.geometry.inventories,
                &mut self.ordinals,
                true,
            )?);
        }
        if let Some(mut routing) = self.sponge {
            drop(routing.tails);
            SpongeReuse::link_sessions(&mut routing.sessions, &mut routing.links)?;
            packets.extend(routing.pending);
            let links = Arc::new(routing.links);
            for packet in packets.iter_mut().filter(|p| p.profile == Profile::KeccakSponge) {
                packet.sponge_links = Some(links.clone());
            }
        }
        packets.sort_by_key(|packet| (packet.profile, packet.ordinal));
        Ok(packets)
    }
}

#[cfg(test)]
#[test]
fn blake2f_rows() {
    use numeric::blake2f::{build_round_segments, head_trace, Call};
    use protocol::chip::HartChip;
    use prover_core::engine::raw::HostTrace;

    let keys =
        crate::numeric::NumericKeys::setup_with_budget(numeric::Kind::Blake2f, None).unwrap();
    let geometry = Geometry::new(
        &BTreeMap::from([(Profile::Blake2f, crate::packet::ComputationKeys::Numeric(keys))]),
        None,
    );
    let logs = |shapes: &[(String, usize)]| {
        let [(head, h), (round, r)] = shapes else { panic!("expected both BLAKE2F tables") };
        assert_eq!(head, HartChip::Blake2fHead.name());
        assert_eq!(round, HartChip::Blake2fRound.name());
        (*h, *r)
    };
    let pack = |max_head_log, max_round_log, expected: &[(usize, usize)]| {
        let probes = std::cell::RefCell::new(Vec::new());
        let mut packer = geometry.packer();
        let mut packets = Vec::new();
        for (step, rounds) in [12, 10, 2].into_iter().enumerate() {
            let call =
                Call::from_capture(step as u32, 0x20_0000, rounds, [0; 16], [0; 16], [0; 16])
                    .unwrap();
            packets.extend(
                packer
                    .push(
                        calls::Call::Blake2f(calls::Blake2f(Box::new(call))),
                        |profile, shapes| {
                            assert_eq!(profile, Profile::Blake2f);
                            let (h, r) = logs(shapes);
                            probes.borrow_mut().push((h, r));
                            h <= max_head_log && r <= max_round_log
                        },
                    )
                    .unwrap(),
            );
        }
        assert_eq!(probes.into_inner(), expected);
        packets.extend(packer.finish().unwrap());
        packets
            .iter()
            .map(|packet| {
                let calls = packet.blake2f_calls().unwrap();
                let (HostTrace::Compressed(head), _) = head_trace(&calls, false).unwrap() else {
                    panic!("expected compressed Head");
                };
                let (_, rounds) = build_round_segments(&calls).unwrap();
                let heads = head.main.values.len() / numeric::blake2f::HEAD_WIDTH;
                let (h, r) = logs(&packet.shapes);
                assert_eq!(
                    (1 << h, 1 << r),
                    (heads.next_power_of_two(), rounds.next_power_of_two())
                );
                (heads, rounds)
            })
            .collect::<Vec<_>>()
    };
    let joint = [(0, 1), (1, 2), (2, 2)];
    assert_eq!(pack(2, 2, &joint), [(3, 4)]);
    assert_eq!(pack(2, 1, &[(0, 1), (1, 2), (0, 0), (1, 1)]), [(1, 2), (2, 2)]);
    assert_eq!(pack(1, 2, &[(0, 1), (1, 2), (2, 2), (0, 0)]), [(2, 3), (1, 1)]);
}

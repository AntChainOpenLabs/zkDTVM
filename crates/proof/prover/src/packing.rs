//! Persistent numerical/hash pools. Capture boundaries never flush a native
//! packet; only its actual padded sources, field inventory and work budget do.
use p3_field::PrimeField32;
pub use prover_core::schema::manifest::profile::Profile;
use prover_core::{ir::air::AirSchema, protocol::Val as F, Chip, ProofProtocol};
use rv32::{
    native_record::{DivRem256Record, Fixed256Record, KeccakPermRecord},
    precompile_layout::CallHeader,
    syscalls::SyscallCode,
};
use rv32_air::{
    hash::{self, HashAir},
    numeric::{self, CallBatch, Event, NumericAir},
};
use std::{
    collections::{BTreeMap, HashMap},
    ops::Range,
    sync::{Arc, Mutex},
};

type HostRows = (Vec<(String, prover_core::engine::raw::HostTrace)>, rv32::byte::ByteCounts);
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
    Fixed256(Vec<Fixed256Record>),
    DivRem256(Vec<DivRem256Record>),
    KeccakPerm(Vec<KeccakPermRecord>),
    Flat {
        headers: Vec<CallHeader>,
        offsets: Vec<u32>,
        words: Vec<u32>,
    },
}

impl ChunkStorage {
    fn len(&self) -> usize {
        match self {
            Self::Empty => 0,
            Self::Fixed256(rows) => rows.len(),
            Self::DivRem256(rows) => rows.len(),
            Self::KeccakPerm(rows) => rows.len(),
            Self::Flat { headers, .. } => headers.len(),
        }
    }

    fn bytes_after(&self, call: Event<'_>) -> usize {
        let capacity = |len: usize| (len + 1).max(4).next_power_of_two();
        let rows = capacity(self.len());
        match self {
            Self::Fixed256(_) => rows * size_of::<Fixed256Record>(),
            Self::DivRem256(_) => rows * size_of::<DivRem256Record>(),
            Self::KeccakPerm(_) => rows * size_of::<KeccakPermRecord>(),
            Self::Flat { words, .. } => {
                rows * (size_of::<CallHeader>() + size_of::<u32>())
                    + (words.len() + call.words.len()).max(4).next_power_of_two() * size_of::<u32>()
            }
            Self::Empty => 0,
        }
    }

    fn for_call(call: Event<'_>) -> Self {
        if numeric::Kind::of_event(&call).is_some_and(|kind| kind.is_fixed_256()) {
            return match call.code {
                SyscallCode::UINT256_DIVREM | SyscallCode::UINT256_ADDMOD => {
                    Self::DivRem256(Vec::new())
                }
                _ => Self::Fixed256(Vec::new()),
            };
        }
        Self::Flat { headers: Vec::new(), offsets: Vec::new(), words: Vec::new() }
    }

    fn push(&mut self, call: Event<'_>, permutation: Option<KeccakPermRecord>) {
        match self {
            Self::Fixed256(rows) => rows.push(Fixed256Record {
                step: call.step,
                dst: call.arg0,
                src: call.arg1,
                code: call.code as u32,
                words: call.words.try_into().unwrap(),
            }),
            Self::DivRem256(rows) => rows.push(DivRem256Record {
                step: call.step,
                dst: call.arg0,
                src: call.arg1,
                code: call.code as u32,
                words: call.words.as_chunks().0.try_into().unwrap(),
            }),
            Self::KeccakPerm(rows) => rows.push(permutation.expect("replayed Keccak request")),
            Self::Flat { headers, offsets, words } => {
                headers.push(call.0.header());
                offsets.push(words.len().try_into().expect("precompile chunk words"));
                words.extend_from_slice(call.words);
            }
            Self::Empty => unreachable!("initialized precompile chunk"),
        }
    }

    fn batch<'a>(&'a self, links: Option<&'a numeric::SpongeLinks>) -> CallBatch<'a> {
        match self {
            Self::Fixed256(rows) => CallBatch::Fixed256(rows),
            Self::DivRem256(rows) => CallBatch::DivRem256(rows),
            Self::Flat { headers, offsets, words } => {
                CallBatch::Flat { headers, offsets, words, links }
            }
            _ => unreachable!("precompile call chunk"),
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

fn packet_chunks<'a>(
    chunks: &'a [Arc<CallChunk>],
    range: Option<&Range<usize>>,
    links: Option<&'a numeric::SpongeLinks>,
) -> Vec<CallBatch<'a>> {
    chunk_ranges(chunks, range).map(|(chunk, span)| chunk.batch(links).slice(span)).collect()
}

impl Packet {
    pub(super) fn numeric_rows(
        &self,
        kind: numeric::Kind,
    ) -> Result<numeric::Record, &'static str> {
        numeric::Record::from_chunks(kind, &self.call_chunks())
    }

    pub(super) fn prepare_cpu_rows<'scope>(
        &mut self,
        scope: &'scope std::thread::Scope<'scope, '_>,
        budget: &Arc<prover_core::engine::working_set::WorkingSet>,
        cells: usize,
        packed: bool,
    ) {
        let numeric = numeric_profile(self.profile).filter(|kind| !kind.is_fixed_256());
        let hash = hash_profile(self.profile).filter(|h| h.keccak_witness_layout().is_none());
        if numeric.is_none() && hash.is_none() {
            return;
        }
        let bytes = cells * size_of::<F>() + rv32::byte::ByteCounts::STORAGE_BYTES;
        let Ok(storage) = budget.reserve(bytes, "preparing sealed precompile rows") else {
            return;
        };
        let chunks = self.chunks.clone();
        let range = self.event_range.clone();
        let links = self.sponge_links.clone();
        let (send, recv) = std::sync::mpsc::channel();
        *self.early_rows.get_mut().unwrap() = Some(EarlyRows::Computing(recv));
        scope.spawn(move || {
            if let Some(kind) = numeric.filter(|kind| packed && kind.is_stream()) {
                let calls =
                    packet_chunks(&chunks, range.as_ref(), links.as_ref().map(|index| &index.rows));
                let result = kind.packed_host_rows(&calls, None).map(|rows| (rows, storage));
                let _ = send.send(result);
                return;
            }
            let calls =
                packet_chunks(&chunks, range.as_ref(), links.as_ref().map(|index| &index.rows));
            let result = if let Some(kind) = numeric {
                numeric::Record::from_chunks(kind, &calls).map(numeric::Record::into_traces)
            } else {
                hash::Record::from_chunks(hash.unwrap(), &calls).map(hash::Record::into_traces)
            };
            let _ = send.send(result.map(|(traces, counts)| {
                let traces = traces.into_iter().map(|(name, m)| (name, m.into())).collect();
                ((traces, counts), storage)
            }));
        });
    }

    pub(super) fn wait_cpu_rows(&self) {
        let mut state = self.early_rows.lock().unwrap();
        if matches!(state.as_ref(), Some(EarlyRows::Computing(_))) {
            let Some(EarlyRows::Computing(recv)) = state.take() else { unreachable!() };
            *state =
                Some(EarlyRows::Ready(recv.recv().unwrap_or(Err("precompile row worker stopped"))));
        }
    }

    pub(super) fn take_cpu_rows(&self) -> Result<Option<HostRows>, &'static str> {
        match self.early_rows.lock().unwrap().take() {
            Some(EarlyRows::Ready(rows)) => rows.map(|(rows, _storage)| Some(rows)),
            Some(EarlyRows::Computing(_)) => Err("precompile row writer still running"),
            None => Ok(None),
        }
    }

    pub(super) fn call_chunks(&self) -> Vec<CallBatch<'_>> {
        packet_chunks(
            &self.chunks,
            self.event_range.as_ref(),
            self.sponge_links.as_ref().map(|index| &index.rows),
        )
    }

    pub(super) fn fixed256_records(&self) -> Vec<&[Fixed256Record]> {
        self.records(|storage| match storage {
            ChunkStorage::Fixed256(rows) => rows,
            _ => unreachable!("fixed256 packet storage"),
        })
    }

    pub(super) fn divrem256_records(&self) -> Vec<&[DivRem256Record]> {
        self.records(|storage| match storage {
            ChunkStorage::DivRem256(rows) => rows,
            _ => unreachable!("divrem256 packet storage"),
        })
    }

    pub(super) fn keccak_records(&self) -> Vec<&[KeccakPermRecord]> {
        self.records(|storage| match storage {
            ChunkStorage::KeccakPerm(rows) => rows,
            _ => unreachable!("Keccak rounds packet storage"),
        })
    }

    fn records<T>(&self, read: impl Fn(&ChunkStorage) -> &[T]) -> Vec<&[T]> {
        chunk_ranges(&self.chunks, self.event_range.as_ref())
            .map(|(chunk, span)| &read(chunk)[span])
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
#[derive(Clone)]
struct Source {
    name: String,
    kind: Option<usize>,
    alternate_kind: Option<usize>,
    rows: usize,
    width: usize,
    lookups: usize,
    maximum_height: usize,
    row_scratch: usize,
    work: prover_core::engine::working_set::SourceWork,
}
#[derive(Clone)]
struct Inventory {
    sources: Vec<Source>,
}
impl Source {
    fn padded(&self, kind: usize, count: usize) -> Option<usize> {
        let count = match self.kind {
            None => 1,
            Some(source) if source == kind || self.alternate_kind == Some(kind) => count,
            Some(_) => 0,
        };
        if count == 0 {
            Some(0)
        } else {
            count.checked_mul(self.rows)?.checked_next_power_of_two()
        }
    }
}
impl Inventory {
    fn shapes(&self, kind: usize, count: usize) -> Vec<(String, usize)> {
        self.sources
            .iter()
            .filter_map(|s| {
                let rows = s.padded(kind, count).expect("admitted computation source height");
                (rows != 0).then(|| (s.name.clone(), rows.ilog2() as usize))
            })
            .collect()
    }

    /// Split a large tail at an event boundary when two shapes remove at least
    /// one quarter of the padded rows. Both packets still share their event owners.
    fn split_tail(
        &self,
        kind: usize,
        count: usize,
        chunks: &[Arc<CallChunk>],
    ) -> Option<[(usize, Range<usize>); 2]> {
        let [source] = self.sources.as_slice() else {
            return None;
        };
        let padded = source.padded(kind, count)?;
        const MIN_SPLIT_ROWS: usize = 1 << 17;
        if padded < MIN_SPLIT_ROWS || count * source.rows > padded / 2 + padded / 4 {
            return None;
        }
        let left_limit = padded / 2 / source.rows;
        let mut rows = 0;
        let mut cut = 0;
        'chunks: for (chunk, range) in chunk_ranges(chunks, None) {
            for index in range {
                let event_rows = if matches!(chunk, ChunkStorage::Flat { .. }) {
                    chunk.batch(None).call(index).rows()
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
        if rows == 0 || rows == count || source.padded(kind, count - rows)? > padded / 4 {
            return None;
        }
        let events = chunks.iter().map(|chunk| chunk.storage.len()).sum();
        Some([(rows, 0..cut), (count - rows, cut..events)])
    }
    fn fits(&self, kind: usize, count: usize, maximum_work: usize) -> bool {
        let mut lookups = 0usize;
        let mut main = Vec::new();
        let mut auxiliary = Vec::new();
        for source in &self.sources {
            let Some(rows) = source.padded(kind, count) else {
                return false;
            };
            if rows == 0 {
                continue;
            }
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

fn profiles(kind: usize) -> impl Iterator<Item = Profile> {
    let round = [Profile::KeccakRounds, Profile::ShaExtendRounds, Profile::ShaCompressRounds];
    let bulk = bulk(kind);
    let rounds = if bulk == Profile::KeccakSponge {
        Some(Profile::KeccakRounds)
    } else {
        kind.checked_sub(Profile::NUMERIC.len()).map(|i| round[i])
    };
    std::iter::once(bulk).chain(rounds)
}
fn kind(event: &Event) -> Result<usize, &'static str> {
    let code = event.code as u32;
    if let Some(kind) = numeric::Kind::of_event(event) {
        return Ok(kind as usize);
    }
    hash::Kind::ALL
        .into_iter()
        .position(|k| k.code() as u32 == code)
        .map(|kind| Profile::NUMERIC.len() + kind)
        .ok_or("unsupported numerical/hash pool call")
}
fn bulk(kind: usize) -> Profile {
    if kind >= Profile::NUMERIC.len() {
        return [Profile::Keccak, Profile::ShaExtend, Profile::ShaCompress]
            [kind - Profile::NUMERIC.len()];
    }
    Profile::NUMERIC[kind]
}
#[derive(Default)]
struct Pool {
    unassigned: Vec<Arc<CallChunk>>,
    storage: ChunkStorage,
    permutations: Option<ChunkStorage>,
    payload: prover_core::engine::working_set::Payload,
    chips: Vec<ChipPool>,
}

struct ChipPool {
    profile: Profile,
    capacity: usize,
    count: usize,
    chunks: Vec<Arc<CallChunk>>,
}

impl Pool {
    fn close_chunk(&mut self) {
        if self.storage.len() == 0 {
            return;
        }
        let payload = Arc::new(Mutex::new(std::mem::take(&mut self.payload)));
        let chunk = Arc::new(CallChunk {
            storage: std::mem::take(&mut self.storage),
            payload: payload.clone(),
        });
        let rounds =
            self.permutations.take().map(|storage| Arc::new(CallChunk { storage, payload }));
        for chip in &mut self.chips {
            if chip.profile == Profile::KeccakRounds {
                if let Some(rounds) = rounds.as_ref().filter(|c| c.storage.len() > 0) {
                    chip.chunks.push(rounds.clone());
                }
            } else {
                chip.chunks.push(chunk.clone());
            }
        }
        self.unassigned.push(chunk);
    }
}
/// Tie the routing allocation to its reader. The input index retires with
/// replay; the much smaller step index lives until the last Sponge packet.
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

    fn entry(
        &mut self,
        key: K,
    ) -> Result<std::collections::hash_map::Entry<'_, K, V>, &'static str> {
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
}

impl SpongeReuse {
    fn new(budget: Option<Arc<prover_core::engine::working_set::WorkingSet>>) -> Self {
        Self {
            tails: SpongeIndex::new(budget.clone()),
            links: SpongeIndex::new(budget),
            pending: Vec::new(),
        }
    }

    fn observe(&mut self, record: &KeccakPermRecord) -> Result<bool, &'static str> {
        use std::collections::hash_map::Entry;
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

pub struct Packer {
    sponge: Option<SpongeReuse>,
    budget: Option<std::sync::Arc<prover_core::engine::working_set::WorkingSet>>,
    maximum_work: usize,
    inventories: BTreeMap<Profile, Inventory>,
    pools: BTreeMap<usize, Pool>,
    ordinals: [u64; prover_core::schema::manifest::profile::LOGICAL_COUNT],
}
impl Packer {
    /// Called at application preparation. This compiles the finite real source
    /// geometry, independently of stdin, witness presence and capture size.
    pub fn new() -> Self {
        let mut inventories = BTreeMap::new();
        for profile in Profile::ALL {
            let mut sources = Vec::new();
            if let Some(native) = numeric_profile(profile) {
                for air in NumericAir::all(native) {
                    let (kind, rows) = match air {
                        NumericAir::Kernel(numeric::Kernel(k)) => (Some(k as usize), 1),
                        NumericAir::JumpdestDictionary => {
                            (None, rv32_air::precompiles::direct::jumpdest::DICTIONARY_ROWS)
                        }
                        NumericAir::K1Group => (
                            Some(numeric::Kind::K1Recover as usize),
                            rv32_air::precompiles::k1_recover::GROUP_ROWS,
                        ),
                        NumericAir::K1Round => (
                            Some(numeric::Kind::K1Recover as usize),
                            rv32_air::precompiles::k1_recover::FUSED_ROWS,
                        ),
                        NumericAir::K1Dictionary => {
                            (None, rv32_air::precompiles::k1_recover::DICTIONARY_ROWS)
                        }
                    };
                    let maximum_height = air.source_profile().maximum_height;
                    let chip = Chip::<_, F>::new_terminal(air);
                    sources.push(Source {
                        name: chip.name(),
                        kind,
                        alternate_kind: None,
                        rows,
                        width: chip.terminal_program().main_width,
                        lookups: chip.terminal_program().lookups.len(),
                        work: prover_core::engine::working_set::SourceWork::new::<F, _>(
                            chip.terminal_program(),
                        ),
                        row_scratch: prover_core::engine::rows::gate_workspace::<
                            F,
                            prover_core::protocol::Challenge,
                        >(chip.terminal_program()),
                        maximum_height,
                    });
                }
            } else if let Some(native) = hash_profile(profile) {
                for air in HashAir::all(native) {
                    let k = air.0;
                    let (kind, rows) =
                        (Some(Profile::NUMERIC.len() + k.kind as usize), k.rows_per_call());
                    let mut maximum_height = air.source_profile().maximum_height;
                    if profile == Profile::KeccakRounds {
                        // Release round packets during replay. Larger packets increase
                        // LDE padding and delay the final Hart proofs needed by Bridge.
                        const KECCAK_ROUND_PACKET_LOG_ROWS: usize = 19;
                        maximum_height = maximum_height.min(KECCAK_ROUND_PACKET_LOG_ROWS);
                    }
                    let chip = Chip::<_, F>::new_terminal(air);
                    // Lane permutations and sponge steps share the Keccak round trace.
                    sources.push(Source {
                        name: chip.name(),
                        kind,
                        alternate_kind: (profile == Profile::KeccakRounds)
                            .then_some(numeric::Kind::KeccakSponge as usize),
                        rows,
                        width: chip.terminal_program().main_width,
                        lookups: chip.terminal_program().lookups.len(),
                        work: prover_core::engine::working_set::SourceWork::new::<F, _>(
                            chip.terminal_program(),
                        ),
                        row_scratch: prover_core::engine::rows::gate_workspace::<
                            F,
                            prover_core::protocol::Challenge,
                        >(chip.terminal_program()),
                        maximum_height,
                    });
                }
            } else {
                continue;
            }
            inventories.insert(profile, Inventory { sources });
        }
        Self {
            budget: None,
            maximum_work: usize::MAX,
            inventories,
            pools: BTreeMap::new(),
            sponge: None,
            ordinals: [0; prover_core::schema::manifest::profile::LOGICAL_COUNT],
        }
    }
    fn work_limit(&self) -> usize {
        self.maximum_work.min(self.budget.as_ref().map_or(usize::MAX, |b| b.packet_limit()))
    }
    pub fn with_work_limit(mut self, bytes: usize) -> Self {
        self.maximum_work = bytes;
        self
    }
    pub fn with_working_set(
        mut self,
        budget: Option<std::sync::Arc<prover_core::engine::working_set::WorkingSet>>,
    ) -> Self {
        self.budget = budget;
        self
    }
    pub fn empty(&self) -> Self {
        Self {
            budget: self.budget.clone(),
            maximum_work: self.maximum_work,
            inventories: self.inventories.clone(),
            pools: BTreeMap::new(),
            sponge: None,
            ordinals: [0; prover_core::schema::manifest::profile::LOGICAL_COUNT],
        }
    }
    fn packets(
        kind: usize,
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
            let chunks = std::mem::take(&mut chip.chunks);
            let can_split = finish
                && numeric_profile(profile)
                    .is_none_or(|kind| kind.is_stream() || kind.is_fixed_256());
            let split = can_split.then(|| inventory.split_tail(kind, count, &chunks)).flatten();
            let mut emit = |count, chunks, range| -> Result<(), &'static str> {
                let ordinal = ordinals[profile as usize];
                ordinals[profile as usize] =
                    ordinal.checked_add(1).ok_or("physical profile ordinal overflow")?;
                packets.push(Packet {
                    profile,
                    ordinal,
                    shapes: inventory.shapes(kind, count),
                    chunks,
                    event_range: range,
                    ingress_chunks: std::mem::take(&mut pool.unassigned),
                    early_rows: Mutex::default(),
                    sponge_links: None,
                });
                Ok(())
            };
            if let Some([(left, before), (right, after)]) = split {
                tracing::debug!(?profile, padded_rows = ?inventory.sources[0].padded(kind, count),
                    first_rows = left, second_rows = right, "Split padded precompile tail");
                emit(left, chunks.clone(), Some(before))?;
                emit(right, chunks, Some(after))?;
            } else {
                emit(count, chunks, None)?;
            }
        }
        Ok(packets)
    }
    pub(super) fn push_admitted(
        &mut self,
        event: Event<'_>,
        permutation: Option<KeccakPermRecord>,
        admit: impl Fn(Profile, &[(String, usize)]) -> bool,
    ) -> Result<Vec<Packet>, &'static str> {
        let kind = kind(&event)?;
        let sponge = kind == numeric::Kind::KeccakSponge as usize;
        let needs_rounds = if sponge {
            self.sponge
                .get_or_insert_with(|| SpongeReuse::new(self.budget.clone()))
                .observe(permutation.as_ref().ok_or("missing sponge permutation")?)?
        } else {
            true
        };
        let maximum_work = self.work_limit();
        let pool = self.pools.entry(kind).or_default();
        if pool.chips.is_empty() {
            for profile in profiles(kind) {
                let inventory = &self.inventories[&profile];
                let fits = |count| {
                    inventory.fits(kind, count, maximum_work)
                        && admit(profile, &inventory.shapes(kind, count))
                };
                let mut capacity = usize::from(fits(1));
                let mut limit = 2;
                while capacity != 0 && fits(limit) {
                    capacity = limit;
                    limit *= 2;
                }
                while capacity != 0 && limit - capacity > 1 {
                    let count = capacity + (limit - capacity) / 2;
                    if fits(count) {
                        capacity = count;
                    } else {
                        limit = count;
                    }
                }
                pool.chips.push(ChipPool { profile, capacity, count: 0, chunks: Vec::new() });
            }
        }
        let rows = event.rows();
        let dedicated = pool.chips.iter().any(|chip| rows > chip.capacity);
        if dedicated
            && !pool.chips.iter().all(|chip| {
                let inventory = &self.inventories[&chip.profile];
                inventory.fits(kind, rows, maximum_work)
                    && admit(chip.profile, &inventory.shapes(kind, rows))
            })
        {
            return Err("atomic call exceeds admitted native workspace or proof geometry");
        }
        let mut packets =
            if dedicated || pool.chips.iter().any(|chip| chip.count + rows > chip.capacity) {
                Self::packets(kind, pool, &self.inventories, &mut self.ordinals, true)?
            } else {
                Vec::new()
            };
        if pool.storage.len() == 0 {
            pool.payload = prover_core::engine::working_set::Payload::new(self.budget.clone());
            pool.storage = ChunkStorage::for_call(event);
            if pool.chips.iter().any(|chip| chip.profile == Profile::KeccakRounds) {
                pool.permutations = Some(ChunkStorage::KeccakPerm(Vec::new()));
            }
        }
        let bytes = pool.storage.bytes_after(event)
            + pool.permutations.as_ref().map_or(0, |chunk| chunk.bytes_after(event));
        pool.payload.ensure(bytes).map_err(|_| "precompile chunk payload capacity")?;
        pool.storage.push(event, None);
        if needs_rounds {
            if let Some(permutations) = &mut pool.permutations {
                permutations.push(event, permutation);
            }
        }
        for chip in &mut pool.chips {
            if chip.profile != Profile::KeccakRounds || needs_rounds {
                chip.count += rows;
            }
        }
        if dedicated || pool.chips.iter().any(|chip| chip.count == chip.capacity) {
            packets.extend(Self::packets(
                kind,
                pool,
                &self.inventories,
                &mut self.ordinals,
                dedicated,
            )?);
        }
        if sponge {
            let routing = self.sponge.as_mut().unwrap();
            routing
                .pending
                .extend(packets.extract_if(.., |packet| packet.profile == Profile::KeccakSponge));
        }
        Ok(packets)
    }
    pub fn finish(mut self) -> Result<Vec<Packet>, &'static str> {
        let mut packets = Vec::new();
        for (kind, mut pool) in std::mem::take(&mut self.pools) {
            packets.extend(Self::packets(
                kind,
                &mut pool,
                &self.inventories,
                &mut self.ordinals,
                true,
            )?);
        }
        if let Some(routing) = self.sponge {
            packets.extend(routing.pending);
            drop(routing.tails);
            let links = Arc::new(routing.links);
            for packet in packets.iter_mut().filter(|p| p.profile == Profile::KeccakSponge) {
                packet.sponge_links = Some(links.clone());
            }
        }
        packets.sort_by_key(|packet| (packet.profile, packet.ordinal));
        Ok(packets)
    }
}

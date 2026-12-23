//! RV64 witness geometry and device writers shared by the runtime, prover, and CUDA.

use std::sync::Arc;

use crate::Opcode;

pub use crate::native_record::{KeccakPermRecord, RamCutRecord, RamImageEntry, RAM_BUCKETS};

mod replay_buffer;
pub use replay_buffer::{ReplayBuffer, ReplayStorage};

pub const NATIVE_BYTE_BINS: usize = crate::byte::BYTE_STRIDE * protocol::native_request::BYTE_ROWS;

pub const BLAKE2F_ROUNDS_PER_ROW: usize = abi::blake2f::ROUNDS_PER_ROW;
pub const BLAKE2F_MAX_ROUNDS: u32 = abi::blake2f::MAX_ROUNDS;
pub const BLAKE2F_MAX_ROUND_BLK: u16 = abi::blake2f::MAX_ROUND_BLK;
pub const BLAKE2F_SEGMENT_MAX_ROWS: u8 = 64;

/// Segment checkpoint for the CPU and CUDA BLAKE2F round writers (272 bytes).
///
/// Each segment spans `1 <= row_count <= BLAKE2F_SEGMENT_MAX_ROWS` (64) contiguous rows within a
/// single `BLAKE2B_ROUNDS` call, with `1 <= last_delta <= BLAKE2F_ROUNDS_PER_ROW` (10) rounds on
/// its final row and `round_blk + row_count - 1 <= BLAKE2F_MAX_ROUND_BLK`.
#[derive(Clone, Copy, Debug)]
#[repr(C)]
pub struct Blake2fSegment {
    pub step: u32,
    pub row_offset: u32,
    pub round_blk: u16,
    pub row_count: u8,
    pub last_delta: u8,
    pub pad: [u8; 4],
    pub v_start: [u64; 16],
    pub m: [u64; 16],
}
const _: () = {
    assert!((BLAKE2F_MAX_ROUNDS as usize).is_multiple_of(BLAKE2F_ROUNDS_PER_ROW));
    assert!(
        BLAKE2F_MAX_ROUND_BLK as usize
            == (BLAKE2F_MAX_ROUNDS as usize) / BLAKE2F_ROUNDS_PER_ROW - 1
    );
    assert!(size_of::<Blake2fSegment>() == 272);
    assert!(core::mem::offset_of!(Blake2fSegment, step) == 0);
    assert!(core::mem::offset_of!(Blake2fSegment, row_offset) == 4);
    assert!(core::mem::offset_of!(Blake2fSegment, round_blk) == 8);
    assert!(core::mem::offset_of!(Blake2fSegment, row_count) == 10);
    assert!(core::mem::offset_of!(Blake2fSegment, last_delta) == 11);
    assert!(core::mem::offset_of!(Blake2fSegment, pad) == 12);
    assert!(core::mem::offset_of!(Blake2fSegment, v_start) == 16);
    assert!(core::mem::offset_of!(Blake2fSegment, m) == 144);
};

pub const MUL_OPCODES: [Opcode; 5] =
    [Opcode::MUL, Opcode::MULH, Opcode::MULHU, Opcode::MULHSU, Opcode::MULW];
pub const DIVREM_OPCODES: [Opcode; 8] = [
    Opcode::DIV,
    Opcode::DIVU,
    Opcode::REM,
    Opcode::REMU,
    Opcode::DIVW,
    Opcode::DIVUW,
    Opcode::REMW,
    Opcode::REMUW,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct MemoryEffect {
    pub address: u64,
    pub before: u64,
    pub after: u64,
    pub step: u32,
    pub site: u16,
    pub kind: u16,
}

// Hint imports follow all ordinary RAM sites at the same clock tick.
pub const HINT_KIND: u16 = 3;
pub const HINT_SITE: u16 = 256;

impl MemoryEffect {
    pub fn new(
        address: u64,
        before: u64,
        after: u64,
        step: u32,
        site: u16,
        kind: crate::native_record::WriteKind,
    ) -> Result<Self, &'static str> {
        if address & 7 != 0 || address >= 1 << 48 {
            return Err("invalid aligned RV64 RAM cell");
        }
        Ok(Self { address, before, after, step, site, kind: kind as u16 })
    }

    pub fn hint(address: u64, step: u32, value: u64) -> Result<Self, &'static str> {
        let mut event =
            Self::new(address, 0, value, step, HINT_SITE, crate::native_record::WriteKind::Read)?;
        event.kind = HINT_KIND;
        Ok(event)
    }

    #[inline]
    pub fn bucket(self) -> usize {
        (self.address >> 25).min((RAM_BUCKETS - 1) as u64) as usize
    }
}

/// Replay buckets and CUDA use the same five words. Only transient producers
/// need a full MemoryEffect. The preceding cell is available after stable sorting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct RamRecord {
    address_kind: u32,
    address_hi: u16,
    pub site: u16,
    pub step: u32,
    after_lo: u32,
    after_hi: u32,
}

impl RamRecord {
    #[inline]
    pub fn pack(effect: MemoryEffect) -> Result<Self, &'static str> {
        let MemoryEffect { address, before, after, step, site, kind } = effect;
        if address & 7 != 0 || address >= 1 << 48 {
            return Err("invalid aligned RV64 RAM cell");
        }
        match kind {
            0 if before == after => {}
            1 => {}
            2 if before == 0 => {}
            HINT_KIND if before == 0 && site == HINT_SITE => {}
            _ => return Err("invalid RV64 RAM effect"),
        }
        Ok(Self {
            address_kind: address as u32 | u32::from(kind),
            address_hi: (address >> 32) as u16,
            site,
            step,
            after_lo: after as u32,
            after_hi: (after >> 32) as u32,
        })
    }

    #[inline]
    pub fn address(&self) -> u64 {
        (u64::from(self.address_hi) << 32) | u64::from(self.address_kind & !7)
    }

    #[inline]
    pub fn kind(&self) -> u16 {
        (self.address_kind & 7) as u16
    }

    #[inline]
    pub fn after(&self) -> u64 {
        (u64::from(self.after_hi) << 32) | u64::from(self.after_lo)
    }

    /// For a partial write, `previous` is the image value or the last result at
    /// this address. Reads reuse `after`. Full writes and hints use zero.
    #[inline]
    pub fn before(&self, previous: u64) -> u64 {
        match self.kind() {
            0 => self.after(),
            1 => previous,
            _ => 0,
        }
    }
}

const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<RamRecord>() == 20 && align_of::<RamRecord>() == 4);
    assert!(offset_of!(RamRecord, address_kind) == 0);
    assert!(offset_of!(RamRecord, address_hi) == 4);
    assert!(offset_of!(RamRecord, site) == 6);
    assert!(offset_of!(RamRecord, step) == 8);
    assert!(offset_of!(RamRecord, after_lo) == 12);
    assert!(offset_of!(RamRecord, after_hi) == 16);
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct AluRecord {
    pub step: u32,
    pub slot: u32,
    pub left: u64,
    pub right: u64,
}

impl AluRecord {
    pub const PADDING: Self = Self { step: 0, slot: u32::MAX, left: 0, right: 0 };

    /// Only Shift transports padding records. Other families pad on device.
    pub fn valid_for(self, family: AluFamily) -> bool {
        (self.slot as usize) < family.opcodes().len()
            || (family == AluFamily::Shift && self == Self::PADDING)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum AluFamily {
    Bitwise,
    Shift,
    Mul,
    DivRem,
}

impl AluFamily {
    /// Replay slot order, shared by host witnesses and device packets.
    pub const fn opcodes(self) -> &'static [Opcode] {
        use Opcode::*;
        match self {
            Self::Bitwise => &[AND, OR, XOR],
            Self::Shift => &[SLL, SRL, SRA, SLLW, SRLW, SRAW],
            Self::Mul => &MUL_OPCODES,
            Self::DivRem => &DIVREM_OPCODES,
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<MemoryEffect>() == 32);
    assert!(std::mem::size_of::<AluRecord>() == 24);
};

pub trait DeviceWitness: Send + Sync + 'static {
    fn replay_buffer(
        _: &Self::CpuRom,
        capacity: usize,
    ) -> ReplayBuffer<crate::native_record::CpuStepRecord> {
        ReplayBuffer::new(capacity)
    }

    type CpuRom: Clone + Send + Sync;
    type ProgramCounts: Clone + Send + Sync;
    type ImageCounts: Clone + Send + Sync;
    type ByteCounts: Clone + Send + Sync;
    type RamImage: Clone + Send + Sync;
    type RamBatches: Clone + Send + Sync;
    type RamSource: Clone + Send + Sync;
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct RamCut {
    pub end: RamCutRecord,
    pub segment: u32,
    pub effect: u32,
}

pub struct RamPlan<W: DeviceWitness> {
    pub source: W::RamSource,
    pub access: RamStream,
    pub origin: RamStream,
    pub image_used: W::ImageCounts,
}

pub struct RamStream {
    /// The exclusive event offset and the authenticated state at each cut.
    pub cuts: Vec<(usize, RamCut)>,
}

impl RamStream {
    pub fn events(&self) -> usize {
        self.cuts.last().map_or(0, |&(end, _)| end)
    }
}

pub struct RamEffects<P> {
    pub buckets: [Vec<RamRecord>; RAM_BUCKETS],
    pub payload: P,
}

pub type RamReplay<P> = (usize, Vec<RamEffects<P>>);

pub enum RamInput<P, Batches> {
    Host(Vec<RamEffects<P>>),
    Device { batches: Batches, events: usize },
}

impl<P, Batches> RamInput<P, Batches> {
    pub fn collect(replayed: std::sync::mpsc::Receiver<RamReplay<P>>) -> Self {
        let mut groups = replayed.into_iter().collect::<Vec<_>>();
        groups.sort_unstable_by_key(|(ordinal, _)| *ordinal);
        Self::Host(groups.into_iter().flat_map(|(_, groups)| groups).collect())
    }
}

pub struct AluRecords<P, R> {
    pub records: Vec<R>,
    pub payload: Option<Arc<P>>,
}

pub struct AluSpan<P, R> {
    pub source: Arc<AluRecords<P, R>>,
    pub range: std::ops::Range<usize>,
}

impl<P, R> AluSpan<P, R> {
    pub fn records(&self) -> &[R] {
        &self.source.records[self.range.clone()]
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct CpuWitnessSpec {
    pub pc_base: u32,
    pub end_pc: u32,
    pub first_step: u32,
    pub end_step: u32,
    pub u256_code: u32,
    pub full: u32,
}

/// Row offsets and the fixed permutation shared with the device writer.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct KeccakWitnessLayout {
    pub columns: [[u32; 15]; 2],
    pub rotate: [u32; 25],
    pub split_index: [u32; 25],
    pub constants: [u64; 24],
}

/// Witness production over caller-owned row storage and host memory permits.
pub trait MachineBackend<F, Trace, P>: Sync + Sized {
    type Witness: DeviceWitness;

    fn ram_owner(&self, _: &<Self::Witness as DeviceWitness>::RamSource) -> usize {
        0
    }

    fn copy_ram_access_tail(
        &self,
        _: &<Self::Witness as DeviceWitness>::RamSource,
        _: RamCut,
    ) -> Result<Option<<Self::Witness as DeviceWitness>::RamSource>, &'static str> {
        Ok(None)
    }

    fn prepare_cpu_rom(
        &self,
        _: &[crate::native_record::CpuRomRecord],
    ) -> Result<Option<<Self::Witness as DeviceWitness>::CpuRom>, &'static str> {
        Ok(None)
    }

    fn allocate_program_counts(
        &self,
        _: usize,
    ) -> Result<<Self::Witness as DeviceWitness>::ProgramCounts, &'static str> {
        Err("device Program demand unavailable")
    }

    fn program_witness(
        &self,
        _: &<Self::Witness as DeviceWitness>::ProgramCounts,
        _: usize,
    ) -> Result<Vec<Option<Trace>>, &'static str> {
        Err("device Program demand unavailable")
    }

    fn image_witness(
        &self,
        _: &<Self::Witness as DeviceWitness>::ImageCounts,
        _: usize,
    ) -> Result<Vec<Option<Trace>>, &'static str> {
        Err("device Image demand unavailable")
    }

    fn allocate_byte_counts(
        &self,
    ) -> Result<Option<<Self::Witness as DeviceWitness>::ByteCounts>, &'static str> {
        Ok(None)
    }

    fn read_byte_counts(
        &self,
        _: &<Self::Witness as DeviceWitness>::ByteCounts,
    ) -> Result<Vec<u32>, &'static str> {
        Err("device Byte demand unavailable")
    }

    fn uses_call_writer(&self) -> bool {
        false
    }

    fn call_witness(
        &self,
        _: CallRecords<'_>,
        _: Vec<u8>,
        _: Option<&<Self::Witness as DeviceWitness>::ByteCounts>,
    ) -> Result<Option<Trace>, &'static str> {
        Ok(None)
    }

    fn cpu_witness(
        &self,
        _: &<Self::Witness as DeviceWitness>::CpuRom,
        _: &ReplayBuffer<crate::native_record::CpuStepRecord>,
        _: &CpuWitnessSpec,
        _: Vec<u8>,
        _: Vec<F>,
        _: Option<&<Self::Witness as DeviceWitness>::ProgramCounts>,
        _: Option<&<Self::Witness as DeviceWitness>::ByteCounts>,
    ) -> Result<Trace, &'static str> {
        Err("RV64 CPU device writer unavailable")
    }

    fn high_witness(
        &self,
        _: &Arc<[AluSpan<P, u64>]>,
        _: Vec<u8>,
        _: Option<&<Self::Witness as DeviceWitness>::ByteCounts>,
    ) -> Result<Option<Trace>, &'static str> {
        Ok(None)
    }

    fn byte_mem_witness(
        &self,
        _: &Arc<[AluSpan<P, [u64; 4]>]>,
        _: Vec<u8>,
        _: Option<&<Self::Witness as DeviceWitness>::ByteCounts>,
    ) -> Result<Option<Trace>, &'static str> {
        Ok(None)
    }

    fn alu_witness(
        &self,
        _: AluFamily,
        _: &Arc<[AluSpan<P, AluRecord>]>,
        _: Vec<u8>,
        _: Option<&<Self::Witness as DeviceWitness>::ByteCounts>,
    ) -> Result<Option<Trace>, &'static str> {
        Ok(None)
    }

    fn prepare_ram_image(
        &self,
        _: &[RamImageEntry],
    ) -> Result<Option<<Self::Witness as DeviceWitness>::RamImage>, &'static str> {
        Ok(None)
    }

    fn stage_ram(
        &self,
        replayed: std::sync::mpsc::Receiver<RamReplay<P>>,
    ) -> Result<RamInput<P, <Self::Witness as DeviceWitness>::RamBatches>, &'static str> {
        Ok(RamInput::collect(replayed))
    }

    fn prepare_ram(
        &self,
        _: &<Self::Witness as DeviceWitness>::RamImage,
        _: RamInput<P, <Self::Witness as DeviceWitness>::RamBatches>,
        _: usize,
    ) -> Result<RamPlan<Self::Witness>, &'static str> {
        Err("device RAM scan unavailable")
    }

    fn ram_witness(
        &self,
        _: &<Self::Witness as DeviceWitness>::RamSource,
        _: bool,
        _: usize,
        _: usize,
        _: Option<RamCut>,
        _: RamCut,
        _: Vec<u8>,
        _: Vec<F>,
        _: Option<&<Self::Witness as DeviceWitness>::ByteCounts>,
    ) -> Result<Trace, &'static str> {
        Err("device RAM writer unavailable")
    }

    fn keccak_witness(
        &self,
        _records: &[&[KeccakPermRecord]],
        _layout: &KeccakWitnessLayout,
        _widths: Vec<u8>,
        _byte_counts: Option<&<Self::Witness as DeviceWitness>::ByteCounts>,
    ) -> Result<Option<Trace>, &'static str> {
        Ok(None)
    }

    fn blake2f_witness(
        &self,
        _segments: &[Blake2fSegment],
        _rows: usize,
        _widths: Vec<u8>,
        _byte_counts: Option<&<Self::Witness as DeviceWitness>::ByteCounts>,
    ) -> Result<Option<Trace>, &'static str> {
        Ok(None)
    }
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct CopyChunk {
    pub src: u64,
    pub dst: u64,
    pub step: u32,
    pub left: u16,
    pub index: u16,
    pub source: [u64; 5],
    pub before: [u64; 5],
    pub after: [u64; 5],
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct KeccakCall {
    pub address: u64,
    pub step: u32,
    pub count: u32,
    pub before: [u64; 26],
    pub after: [u64; 26],
}

const _: () = {
    assert!(size_of::<CopyChunk>() == 144 && core::mem::align_of::<CopyChunk>() == 8);
    assert!(core::mem::offset_of!(CopyChunk, src) == 0);
    assert!(core::mem::offset_of!(CopyChunk, dst) == 8);
    assert!(core::mem::offset_of!(CopyChunk, step) == 16);
    assert!(core::mem::offset_of!(CopyChunk, left) == 20);
    assert!(core::mem::offset_of!(CopyChunk, index) == 22);
    assert!(core::mem::offset_of!(CopyChunk, source) == 24);
    assert!(core::mem::offset_of!(CopyChunk, before) == 64);
    assert!(core::mem::offset_of!(CopyChunk, after) == 104);
};
const _: () = {
    assert!(size_of::<KeccakCall>() == 432 && core::mem::align_of::<KeccakCall>() == 8);
    assert!(core::mem::offset_of!(KeccakCall, address) == 0);
    assert!(core::mem::offset_of!(KeccakCall, step) == 8);
    assert!(core::mem::offset_of!(KeccakCall, count) == 12);
    assert!(core::mem::offset_of!(KeccakCall, before) == 16);
    assert!(core::mem::offset_of!(KeccakCall, after) == 224);
};

#[derive(Clone, Copy)]
#[repr(C)]
pub struct AlignedRecord {
    pub dst: u64,
    pub src: u64,
    pub step: u32,
    pub code: u32,
    pub words: [u32; 17],
}

/// Raw 64-bit cells or paired arithmetic words, never expanded trace rows.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct FixedInput<const N: usize> {
    pub dst: u64,
    pub src: u64,
    pub step: u32,
    pub mode: u32,
    pub cells: [u64; N],
}

pub enum CallRecords<'a> {
    Swap256(usize, &'a mut dyn FnMut() -> Result<FixedInput<8>, &'static str>),
    ReverseCopy32(usize, &'a mut dyn FnMut() -> Result<CopyChunk, &'static str>),
    ShortReverse(usize, &'a mut dyn FnMut() -> Result<CopyChunk, &'static str>),
    Uint256MulLo(usize, &'a mut dyn FnMut() -> Result<FixedInput<10>, &'static str>),
    ShortMulLo(usize, &'a mut dyn FnMut() -> Result<FixedInput<10>, &'static str>),
    Shift256(usize, &'a mut dyn FnMut() -> Result<FixedInput<8>, &'static str>),
    ShortShift(usize, &'a mut dyn FnMut() -> Result<FixedInput<8>, &'static str>),
    Uint256DivRem(usize, &'a mut dyn FnMut() -> Result<FixedInput<20>, &'static str>),
    ProjectedDivRem(usize, &'a mut dyn FnMut() -> Result<FixedInput<20>, &'static str>),
    // Generated directly into the stream's pinned slab, preserving the record ABI.
    StreamAddCmp(usize, &'a mut dyn FnMut() -> Result<AlignedRecord, &'static str>),
    StreamEquality(usize, &'a mut dyn FnMut() -> Result<AlignedRecord, &'static str>),
    StreamCopy(usize, &'a mut dyn FnMut(&mut [CopyChunk]) -> Result<(), &'static str>),
    StreamKeccak(usize, &'a mut dyn FnMut() -> Result<KeccakCall, &'static str>),
    StreamSponge(usize, &'a mut dyn FnMut() -> Result<SpongeRecord, &'static str>),
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
pub struct SpongeRecord {
    pub src: u64,
    pub dst: u64,
    pub step: u32,
    pub previous_step: u32,
    pub permutation_step: u32,
    pub mode: u32,
    pub length: u32,
    pub count: u32,
    pub reuse_previous: u32,
    pub reuse_next: u32,
    pub source: [u64; 18],
    pub store_before: [u64; 8],
    pub store_after: [u64; 8],
    pub previous: [u64; 25],
    pub input: [u64; 17],
    pub output: [u64; 25],
    pub closed: [u16; 5],
    pub delta: u16,
    pub differs: u16,
    pub has_successor: u16,
}

const _: () = assert!(size_of::<SpongeRecord>() == 872);

#[test]
fn alu_slots_are_family_scoped() {
    use AluFamily::*;
    for (family, limit) in [(Bitwise, 3), (Shift, 6), (Mul, 5), (DivRem, 8)] {
        for slot in 0..=limit {
            let event = AluRecord { step: 1, slot, left: 0, right: 1 };
            assert_eq!(event.valid_for(family), slot < limit);
        }
        assert_eq!(AluRecord::PADDING.valid_for(family), family == Shift);
        assert!(!AluRecord { step: 1, ..AluRecord::PADDING }.valid_for(family));
    }
}

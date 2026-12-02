use std::{
    hash::Hash,
    sync::atomic::{AtomicU32, Ordering::Relaxed},
};

use serde::{Deserialize, Serialize};

use crate::{ByteOpcode, Opcode};

/// The number of different byte operations.
pub const NUM_BYTE_OPS: usize = ByteOpcode::KeccakChi as usize + 1;

/// Byte Lookup Event.
///
/// This object encapsulates the information needed to prove a byte lookup operation. This includes
/// the opcode, operands, and result.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Hash)]
pub struct ByteLookupEvent {
    /// The opcode.
    pub opcode: ByteOpcode,
    /// The first operand.
    pub a1: u16,
    /// The second operand.
    pub a2: u8,
    /// The third operand.
    pub b: u8,
    /// The fourth operand.
    pub c: u8,
}

/// A type that can record byte lookup events.
pub trait ByteRecord {
    /// Adds a new [`ByteLookupEvent`] to the record.
    fn add_byte_lookup_event(&mut self, blu_event: ByteLookupEvent);

    /// Adds a `ByteLookupEvent` to verify `a` and `b` are bytes.
    fn add_u8_range_check(&mut self, a: u8, b: u8) {
        self.add_byte_lookup_event(ByteLookupEvent {
            opcode: ByteOpcode::U8Range,
            a1: 0,
            a2: 0,
            b: a,
            c: b,
        });
    }

    /// Adds bit range lookup
    fn add_bit_range_check(&mut self, value: u16, bit_width: u8) {
        self.add_byte_lookup_event(ByteLookupEvent {
            opcode: ByteOpcode::BitRange,
            a1: value,
            a2: bit_width,
            b: 0,
            c: 0,
        });
    }

    /// Adds a `ByteLookupEvent` to verify `a` is indeed u16.
    fn add_u16_range_check(&mut self, a: u16) {
        self.add_byte_lookup_event(ByteLookupEvent {
            opcode: ByteOpcode::U16Range,
            a1: a,
            a2: 0,
            b: 0,
            c: 0,
        });
    }

    /// Adds a BitVec lookup event. Low byte → b, high byte → c.
    fn add_bit_vec_lookup(&mut self, value: u16) {
        let b = (value & 0xFF) as u8;
        let c = ((value >> 8) & 0xFF) as u8;
        self.add_byte_lookup_event(ByteLookupEvent {
            opcode: ByteOpcode::BitVec,
            a1: 0,
            a2: 0,
            b,
            c,
        });
    }

    /// Adds `ByteLookupEvent`s to verify that all the bytes in the input slice are indeed bytes.
    fn add_u8_range_checks(&mut self, bytes: &[u8]) {
        let mut index = 0;
        while index + 1 < bytes.len() {
            self.add_u8_range_check(bytes[index], bytes[index + 1]);
            index += 2;
        }
        if index < bytes.len() {
            // If the input slice's length is odd, we need to add a check for the last byte.
            self.add_u8_range_check(bytes[index], 0);
        }
    }

    /// Adds `ByteLookupEvent`s to range-check each input value as a `u16`.
    fn add_u16_range_checks(&mut self, ls: &[u16]) {
        for x in ls {
            self.add_u16_range_check(*x);
        }
    }

    /// Adds a `ByteLookupEvent` to compute the bitwise AND of the two input values.
    fn lookup_and(&mut self, b: u8, c: u8) {
        self.add_byte_lookup_event(ByteLookupEvent {
            opcode: ByteOpcode::AND,
            a1: (b & c) as u16,
            a2: 0,
            b,
            c,
        });
    }

    /// Adds a `ByteLookupEvent` to compute the bitwise XOR of the two input values.
    fn lookup_xor(&mut self, b: u8, c: u8) {
        self.add_byte_lookup_event(ByteLookupEvent {
            opcode: ByteOpcode::XOR,
            a1: (b ^ c) as u16,
            a2: 0,
            b,
            c,
        });
    }
}

impl ByteLookupEvent {
    /// Canonical opcode and row of the fixed Byte supply table.
    pub fn supply_index(self) -> usize {
        let (opcode, row) = match self.opcode {
            ByteOpcode::BitRange if self.a2 >= 16 => (ByteOpcode::U16Range, self.a1 as usize),
            ByteOpcode::BitRange => (ByteOpcode::BitRange, (1usize << self.a2) + self.a1 as usize),
            ByteOpcode::U16Range => (ByteOpcode::U16Range, self.a1 as usize),
            opcode => (opcode, ((self.b as usize) << 8) + self.c as usize),
        };
        row * NUM_BYTE_OPS + opcode as usize
    }
    /// Creates a new `ByteLookupEvent`.
    #[must_use]
    pub fn new(opcode: ByteOpcode, a1: u16, a2: u8, b: u8, c: u8) -> Self {
        Self { opcode, a1, a2, b, c }
    }
}

/// Native witnesses already know their canonical Byte row. Count there
/// directly, without hashing event outputs or translating a second inventory.
#[derive(Clone)]
pub struct ByteCounts {
    counts: Vec<u32>,
}
impl Default for ByteCounts {
    fn default() -> Self {
        Self { counts: vec![0; NUM_BYTE_OPS * (1 << 16)] }
    }
}
impl ByteCounts {
    pub const STORAGE_BYTES: usize = NUM_BYTE_OPS * (1 << 16) * size_of::<u32>();

    pub fn atomic_bins(&mut self) -> &[AtomicU32] {
        const {
            assert!(align_of::<AtomicU32>() == align_of::<u32>());
        }
        // The native bins and atomic bins have the same representation.
        // The exclusive borrow prevents non-atomic access until all workers finish.
        unsafe {
            std::slice::from_raw_parts(
                self.counts.as_mut_ptr().cast::<AtomicU32>(),
                self.counts.len(),
            )
        }
    }

    pub fn merge_native_bins(&mut self, bins: &[u32]) {
        assert_eq!(bins.len(), self.counts.len());
        for (count, &device) in self.counts.iter_mut().zip(bins) {
            *count += device;
        }
    }

    pub fn add_count(&mut self, event: ByteLookupEvent, count: usize) {
        self.counts[event.supply_index()] += u32::try_from(count).expect("one Byte scope fits u32");
    }
    pub fn merge(&mut self, other: Self) {
        for (a, b) in self.counts.iter_mut().zip(other.counts) {
            *a += b;
        }
    }
}

const SCRATCH_SLOTS: usize = 8192;

#[derive(Clone, Copy, Default)]
struct ScratchBin {
    index: u32,
    count: u32,
}

/// A bounded, reusable cache of hot bins. Evictions merge into the current histogram.
pub struct ByteScratch {
    bins: Vec<ScratchBin>,
    touched: Vec<u16>,
}

impl Default for ByteScratch {
    fn default() -> Self {
        Self {
            bins: vec![ScratchBin::default(); SCRATCH_SLOTS],
            touched: Vec::with_capacity(SCRATCH_SLOTS),
        }
    }
}

pub struct ByteDelta<'a> {
    destination: &'a [AtomicU32],
    scratch: &'a mut ByteScratch,
}

impl<'a> ByteDelta<'a> {
    pub fn new(destination: &'a [AtomicU32], scratch: &'a mut ByteScratch) -> Self {
        Self { destination, scratch }
    }
}

impl Drop for ByteDelta<'_> {
    fn drop(&mut self) {
        for slot in self.scratch.touched.drain(..) {
            let bin = &mut self.scratch.bins[usize::from(slot)];
            self.destination[bin.index as usize].fetch_add(bin.count, Relaxed);
            bin.count = 0;
        }
    }
}

impl ByteRecord for ByteDelta<'_> {
    #[inline]
    fn add_byte_lookup_event(&mut self, event: ByteLookupEvent) {
        let index = event.supply_index() as u32;
        let slot = index.wrapping_mul(0x9e37_79b9) >> (32 - SCRATCH_SLOTS.ilog2());
        let bin = &mut self.scratch.bins[slot as usize];
        if bin.count == 0 {
            self.scratch.touched.push(slot as u16);
            bin.index = index;
        } else if bin.index != index || bin.count == u32::MAX {
            self.destination[bin.index as usize].fetch_add(bin.count, Relaxed);
            *bin = ScratchBin { index, count: 0 };
        }
        bin.count += 1;
    }
}
impl ByteRecord for ByteCounts {
    #[inline]
    fn add_byte_lookup_event(&mut self, event: ByteLookupEvent) {
        self.add_count(event, 1);
    }
}
pub trait ByteCountSource {
    fn visit_counts(&self, visit: impl FnMut(usize, usize));
}
impl ByteCountSource for ByteCounts {
    fn visit_counts(&self, mut visit: impl FnMut(usize, usize)) {
        for (index, &count) in self.counts.iter().enumerate() {
            if count != 0 {
                visit(index, count as usize);
            }
        }
    }
}
impl From<Opcode> for ByteOpcode {
    /// Convert an opcode to a byte opcode.
    fn from(value: Opcode) -> Self {
        match value {
            Opcode::AND => Self::AND,
            Opcode::OR => Self::OR,
            Opcode::XOR => Self::XOR,
            _ => panic!("Invalid opcode for ByteChip: {value:?}"),
        }
    }
}

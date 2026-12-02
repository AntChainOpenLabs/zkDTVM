//! Two consecutive Keccak-f[1600] rounds share their intermediate state in a single row.

use core::{
    borrow::{Borrow, BorrowMut},
    mem::{offset_of, size_of},
};
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use prover_core::KoalaBear as F;
use prover_core::{ir::air::NativeAirBuilder, InteractionKind};
use rv32::{
    byte::{ByteLookupEvent, ByteRecord},
    native_record::KeccakPermRecord,
    witness::KeccakWitnessLayout,
    ByteOpcode,
};

const R: [[usize; 5]; 5] = [
    [0, 1, 62, 28, 27],
    [36, 44, 6, 55, 20],
    [3, 10, 43, 25, 39],
    [41, 45, 15, 21, 8],
    [18, 2, 61, 56, 14],
];

const RC: [u64; 24] = [
    0x0000000000000001,
    0x0000000000008082,
    0x800000000000808A,
    0x8000000080008000,
    0x000000000000808B,
    0x0000000080000001,
    0x8000000080008081,
    0x8000000000008009,
    0x000000000000008A,
    0x0000000000000088,
    0x0000000080008009,
    0x000000008000000A,
    0x000000008000808B,
    0x800000000000008B,
    0x8000000000008089,
    0x8000000000008003,
    0x8000000000008002,
    0x8000000000000080,
    0x000000000000800A,
    0x800000008000000A,
    0x8000000080008081,
    0x8000000000008080,
    0x0000000080000001,
    0x8000000080008008,
];
use crate::relations;

const LANES: usize = 25;
const BYTES: usize = 8;
pub const SLICES: usize = 4;
pub const MAX_PAYLOAD: usize = 4 + LANES;

const fn source(lane: usize) -> usize {
    let x = lane % 5;
    let y = lane / 5;
    5 * x + (x + 3 * y) % 5
}

const fn rho(lane: usize) -> usize {
    R[lane / 5][lane % 5]
}

const fn incoming(byte: usize, rotate: usize, overflow: bool) -> usize {
    (byte + 8 - rotate / 8 - overflow as usize) % 8
}

const fn theta_split_indices() -> ([u32; LANES], usize) {
    let mut indices = [0; LANES];
    let mut splits = 0;
    let mut lane = 0;
    while lane < LANES {
        if !rho(lane).is_multiple_of(8) {
            indices[lane] = splits as u32;
            splits += 1;
        }
        lane += 1;
    }
    (indices, splits)
}

const THETA_SPLIT: ([u32; LANES], usize) = theta_split_indices();
// The CUDA writer stages one byte per split lane.
const _: () = assert!(THETA_SPLIT.1 == 22);
const BYTE_SITES: usize = BYTES * (5 * (4 + 1) + LANES + 5 * 3) + IOTA_BYTES.len();
const IOTA_BYTES: [usize; 4] = [0, 1, 3, 7];
const _: () = {
    let mut round = 0;
    while round < RC.len() {
        assert!(RC[round] & !0x8000_0000_8000_80ff == 0);
        round += 1;
    }
};

#[repr(C)]
#[derive(AlignedBorrow, Clone)]
pub struct Row<T> {
    pub active: T,
    pub step: [T; 2],
    pub round: T,
    pub round_lo: [T; 2],
    pub round_hi: [T; 6],
    pub states: [[[T; BYTES]; LANES]; 3],
    pub phases: [Phase<T>; 2],
}

#[repr(C)]
#[derive(AlignedBorrow, Clone)]
pub struct Phase<T> {
    pub iota_chi: [T; IOTA_BYTES.len()],
    /// The four potentially nonzero bytes of the selected round constant.
    pub iota_aux: [T; IOTA_BYTES.len()],
    pub parity: [[[T; BYTES]; 4]; 5],
    pub c_low: [[T; BYTES]; 5],
    pub delta: [[T; BYTES]; 5],
    pub theta: [[T; BYTES]; LANES],
    pub theta_low: [[T; BYTES]; THETA_SPLIT.1],
    /// For each y and byte, store the low and middle three-bit Chi packs.
    /// Each tuple holds input lanes 0..3, input lanes 3..5, then the corresponding outputs.
    /// Subtracting the two stored groups from the packed byte determines the high group.
    pub chi_parts: [[[[T; 4]; 2]; BYTES]; 5],
}

pub const WIDTH: usize = size_of::<Row<u8>>();
const _: () = assert!(WIDTH == 2500);

pub fn device_layout() -> KeccakWitnessLayout {
    let columns = std::array::from_fn(|half| {
        let phase = offset_of!(Row<u8>, phases) + half * size_of::<Phase<u8>>();
        let input = offset_of!(Row<u8>, states) + half * LANES * BYTES;
        [
            offset_of!(Row<u8>, active),
            offset_of!(Row<u8>, step),
            offset_of!(Row<u8>, round),
            offset_of!(Row<u8>, round_lo),
            offset_of!(Row<u8>, round_hi),
            input,
            input + LANES * BYTES,
            phase + offset_of!(Phase<u8>, iota_chi),
            phase + offset_of!(Phase<u8>, iota_aux),
            phase + offset_of!(Phase<u8>, parity),
            phase + offset_of!(Phase<u8>, c_low),
            phase + offset_of!(Phase<u8>, delta),
            phase + offset_of!(Phase<u8>, theta),
            phase + offset_of!(Phase<u8>, theta_low),
            phase + offset_of!(Phase<u8>, chi_parts),
        ]
        .map(|i| i as u32)
    });
    KeccakWitnessLayout {
        columns,
        rotate: std::array::from_fn(|lane| rho(lane) as u32),
        split_index: THETA_SPLIT.0,
        constants: RC,
    }
}

pub fn storage_widths() -> Vec<u8> {
    let mut widths = vec![1; WIDTH];
    widths[offset_of!(Row<u8>, step)..][..2].fill(2);
    for half in 0..2 {
        let phase = offset_of!(Row<u8>, phases) + half * size_of::<Phase<u8>>();
        let start = phase + offset_of!(Phase<u8>, chi_parts);
        for pack in widths[start..start + 5 * BYTES * 2 * 4].chunks_exact_mut(4) {
            pack.copy_from_slice(&[4, 2, 4, 2]);
        }
    }
    widths
}

impl<T: AbstractField> Phase<T> {
    fn rotated(&self, lane: usize, byte: usize) -> T {
        let src = source(lane);
        let rotation = rho(src);
        let shift = rotation % 8;
        let low = incoming(byte, rotation, false);
        if shift == 0 {
            self.theta[src][low].clone()
        } else {
            self.theta_low[THETA_SPLIT.0[src] as usize][low].clone()
                * T::from_canonical_usize(1 << shift)
                + self.theta[src][incoming(byte, rotation, true)].clone()
        }
    }
}

fn word<T: AbstractField>(bytes: &[T; BYTES], slice: usize) -> T {
    bytes[2 * slice].clone() + bytes[2 * slice + 1].clone() * T::from_canonical_u32(256)
}

pub fn precompute<AB: NativeAirBuilder<F = F>>(b: &mut AB) {
    let main = b.main().to_vec();
    let q: &Row<AB::VarMaybeExt> = main.as_slice().borrow();
    let n = |v| AB::VarMaybeExt::from(F::from_canonical_usize(v));
    for slice in 0..SLICES {
        for (round, state) in
            [(q.round.clone(), &q.states[0]), (q.round.clone() + n(2), &q.states[2])]
        {
            let head = [q.step[0].clone(), q.step[1].clone(), round, n(slice)];
            b.retain_request_lookup(
                n(relations::Relation::KeccakRound as usize),
                head.into_iter().chain(state.iter().map(|lane| word(lane, slice))),
            );
        }
    }
    for half in 0..2 {
        let before = &q.states[half];
        let after = &q.states[half + 1];
        let q = &q.phases[half];
        let mut lookup = |op: ByteOpcode, hi, lo, a, c| {
            let key = [n(op as usize), hi, lo, a, c];
            b.retain_precomputed(b.lookup_denominator(n(InteractionKind::Byte as usize), key));
        };
        for byte in 0..BYTES {
            for x in 0..5 {
                let mut parity = before[x][byte].clone();
                for y in 1..4 {
                    let next = q.parity[x][y - 1][byte].clone();
                    lookup(
                        ByteOpcode::XOR,
                        next.clone(),
                        n(0),
                        parity,
                        before[5 * y + x][byte].clone(),
                    );
                    parity = next;
                }
                lookup(
                    ByteOpcode::XorSplit7,
                    q.parity[x][3][byte].clone(),
                    q.c_low[x][byte].clone(),
                    parity,
                    before[20 + x][byte].clone(),
                );
                let right = (x + 1) % 5;
                let carry = q.parity[right][3][(byte + BYTES - 1) % BYTES].clone();
                let rotated = n(2) * q.c_low[right][byte].clone() + carry;
                let left = (x + 4) % 5;
                let parity_left =
                    n(128) * q.parity[left][3][byte].clone() + q.c_low[left][byte].clone();
                lookup(ByteOpcode::XOR, q.delta[x][byte].clone(), n(0), parity_left, rotated);
            }
            let chi = (0..LANES).map(|lane| q.rotated(lane, byte)).collect::<Vec<_>>();
            for lane in 0..LANES {
                let x = lane % 5;
                let shift = rho(lane) % 8;
                let (opcode, low) = if shift == 0 {
                    (ByteOpcode::XOR, n(0))
                } else {
                    (
                        ByteOpcode::XOR_SPLITS[7 - shift],
                        q.theta_low[THETA_SPLIT.0[lane] as usize][byte].clone(),
                    )
                };
                lookup(
                    opcode,
                    q.theta[lane][byte].clone(),
                    low,
                    before[lane][byte].clone(),
                    q.delta[x][byte].clone(),
                );
            }
            let pack = |v: [AB::VarMaybeExt; 5]| {
                let [a, b, c, d, e] = v;
                [a + n(512) * b + n(512 * 512) * c, d + n(512) * e]
            };
            for y in 0..5 {
                let [i0, i1] = pack(std::array::from_fn(|x| chi[5 * y + x].clone()));
                let [o0, o1] = pack(std::array::from_fn(|x| {
                    if 5 * y + x == 0 {
                        if let Some(i) = IOTA_BYTES.iter().position(|&b| b == byte) {
                            return q.iota_chi[i].clone();
                        }
                    }
                    after[5 * y + x][byte].clone()
                }));
                let parts = &q.chi_parts[y][byte];
                let scalar = AB::VarMaybeExt::from(F::from_canonical_u32(64).inverse());
                let total = [i0, i1, o0, o1];
                // Three three-bit groups reconstruct at shifts 0,3,6. Radix 512
                // keeps all carries within their lane. Three digits fit in the field.
                let high: [_; 4] = std::array::from_fn(|i| {
                    (total[i].clone() - parts[0][i].clone() - n(8) * parts[1][i].clone())
                        * scalar.clone()
                });
                for tuple in [parts[0].clone(), parts[1].clone(), high] {
                    let [a, b, c, d] = tuple;
                    lookup(ByteOpcode::KeccakChi, a, b, c, d);
                }
            }
            if let Some(slot) = IOTA_BYTES.iter().position(|&b| b == byte) {
                lookup(
                    ByteOpcode::XOR,
                    after[0][byte].clone(),
                    n(0),
                    q.iota_chi[slot].clone(),
                    q.iota_aux[slot].clone(),
                );
            }
        }
        if half == 1 {
            // Inside this row the next theta lookup range-checks every middle byte.
            // The outgoing state needs the same uniqueness for its radix digits.
            for lane in after {
                for pair in lane.chunks_exact(2) {
                    lookup(ByteOpcode::U8Range, n(0), n(0), pair[0].clone(), pair[1].clone());
                }
            }
        }
    }
}

pub fn eval<AB: NativeAirBuilder<F = F>>(b: &mut AB) {
    let values = b.main().to_vec();
    let q: &Row<AB::VarMaybeExt> = values.as_slice().borrow();
    let n = |v| AB::VarMaybeExt::from(F::from_canonical_usize(v));
    for group in [&q.round_lo[..], &q.round_hi[..]] {
        b.assert_eq(group.iter().cloned().sum::<AB::VarMaybeExt>(), q.active.clone());
    }
    for bit in [&q.active].into_iter().chain(&q.round_lo).chain(&q.round_hi) {
        b.assert_zero(bit.clone() * (bit.clone() - n(1)));
    }
    let round_index = q
        .round_lo
        .iter()
        .enumerate()
        .map(|(i, value)| value.clone() * n(2 * i))
        .chain(q.round_hi.iter().enumerate().map(|(i, value)| value.clone() * n(4 * i)))
        .sum::<AB::VarMaybeExt>();
    b.assert_eq(q.round.clone(), round_index);
    for half in 0..2 {
        let aux = &q.phases[half];
        for (slot, byte) in IOTA_BYTES.into_iter().enumerate() {
            let expected = RC
                .into_iter()
                .enumerate()
                .filter(|(round, _)| round % 2 == half)
                .map(|(round, constant)| {
                    let selected =
                        q.round_lo[(round / 2) % 2].clone() * q.round_hi[round / 4].clone();
                    let value = (constant >> (8 * byte)) as u8;
                    selected * n(usize::from(value))
                })
                .sum::<AB::VarMaybeExt>();
            b.assert_eq(aux.iota_aux[slot].clone(), expected);
        }
    }
}

pub fn lookup<AB: NativeAirBuilder<F = F>>(b: &mut AB) {
    let values = b.main().to_vec();
    let q: &Row<AB::VarMaybeExt> = values.as_slice().borrow();
    let active = q.active.clone();
    for _ in 0..SLICES {
        b.recv(active.clone());
        b.send(active.clone());
    }
    for _ in 0..2 * BYTE_SITES + LANES * BYTES / 2 {
        b.send(active.clone());
    }
}

fn supply(bytes: &mut impl ByteRecord, opcode: ByteOpcode, a: u8, b: u8) -> u8 {
    let output = match opcode {
        ByteOpcode::XOR => a ^ b,
        ByteOpcode::AND => a & b,
        _ => unreachable!(),
    };
    bytes.add_byte_lookup_event(ByteLookupEvent::new(opcode, u16::from(output), 0, a, b));
    output
}

fn supply_split(bytes: &mut impl ByteRecord, a: u8, b: u8, shift: usize) -> [u8; 2] {
    let (high, low) = crate::bytes::utils::shr_carry(a ^ b, shift as u8);
    bytes.add_byte_lookup_event(ByteLookupEvent::new(
        ByteOpcode::XOR_SPLITS[shift - 1],
        u16::from(high),
        low,
        a,
        b,
    ));
    [high, low]
}

pub fn populate<'a>(
    rows: impl Iterator<Item = &'a mut [F]>,
    record: KeccakPermRecord,
    bytes: &mut impl ByteRecord,
) {
    let KeccakPermRecord { step, mut state_in, .. } = record;
    for (pair, fields) in rows.enumerate() {
        let q: &mut Row<F> = fields.borrow_mut();
        let f = F::from_canonical_u8;
        let at = |word: u64, byte: usize| (word >> (8 * byte)) as u8;
        q.active = F::one();
        q.step = [F::from_canonical_u16(step as u16), F::from_canonical_u16((step >> 16) as u16)];
        q.round = F::from_canonical_usize(2 * pair);
        q.round_lo[pair % 2] = F::one();
        q.round_hi[pair / 2] = F::one();
        for half in 0..2 {
            let round = 2 * pair + half;
            let (inputs, outputs) = q.states.split_at_mut(half + 1);
            let before = &mut inputs[half];
            let after = &mut outputs[0];
            let q = &mut q.phases[half];
            let c: [u64; 5] =
                std::array::from_fn(|x| (0..5).fold(0, |acc, y| acc ^ state_in[5 * y + x]));
            let delta: [u64; 5] =
                std::array::from_fn(|x| c[(x + 4) % 5] ^ c[(x + 1) % 5].rotate_left(1));
            let theta = std::array::from_fn::<_, LANES, _>(|lane| state_in[lane] ^ delta[lane % 5]);
            let chi_in = std::array::from_fn::<_, LANES, _>(|lane| {
                let src = source(lane);
                theta[src].rotate_left(rho(src) as u32)
            });
            let chi: [u64; LANES] = std::array::from_fn(|lane| {
                let (x, y) = (lane % 5, lane / 5);
                chi_in[lane] ^ (!chi_in[5 * y + (x + 1) % 5] & chi_in[5 * y + (x + 2) % 5])
            });
            let mut next = chi;
            next[0] ^= RC[round];
            for byte in 0..BYTES {
                for x in 0..5 {
                    let mut parity = at(state_in[x], byte);
                    for y in 1..4 {
                        parity =
                            supply(bytes, ByteOpcode::XOR, parity, at(state_in[5 * y + x], byte));
                        q.parity[x][y - 1][byte] = f(parity);
                    }
                    let [high, low] = supply_split(bytes, parity, at(state_in[20 + x], byte), 7);
                    q.parity[x][3][byte] = f(high);
                    q.c_low[x][byte] = f(low);
                    let right = c[(x + 1) % 5].rotate_left(1);
                    q.delta[x][byte] = f(supply(
                        bytes,
                        ByteOpcode::XOR,
                        at(c[(x + 4) % 5], byte),
                        at(right, byte),
                    ));
                }
                for lane in 0..LANES {
                    let x = lane % 5;
                    let input = at(state_in[lane], byte);
                    before[lane][byte] = f(input);
                    let shift = rho(lane) % 8;
                    let d = at(delta[x], byte);
                    if shift == 0 {
                        q.theta[lane][byte] = f(supply(bytes, ByteOpcode::XOR, input, d));
                    } else {
                        let [high, low] = supply_split(bytes, input, d, 8 - shift);
                        q.theta[lane][byte] = f(high);
                        q.theta_low[THETA_SPLIT.0[lane] as usize][byte] = f(low);
                    }
                    after[lane][byte] = f(at(next[lane], byte));
                }
                for y in 0..5 {
                    for group in 0..3 {
                        let mut index = 0u16;
                        for x in 0..5 {
                            let digit = at(chi_in[5 * y + x], byte) >> (3 * group) & 7;
                            index |= u16::from(digit) << (3 * x);
                        }
                        bytes.add_byte_lookup_event(ByteLookupEvent::new(
                            ByteOpcode::KeccakChi,
                            0,
                            0,
                            (index >> 8) as u8,
                            index as u8,
                        ));
                        if group < 2 {
                            q.chi_parts[y][byte][group] =
                                crate::bytes::chi_tuple(index).map(F::from_canonical_u32);
                        }
                    }
                }
                if let Some(slot) = IOTA_BYTES.iter().position(|&b| b == byte) {
                    q.iota_chi[slot] = f(at(chi[0], byte));
                    q.iota_aux[slot] = f(at(RC[round], byte));
                    supply(bytes, ByteOpcode::XOR, at(chi[0], byte), at(RC[round], byte));
                }
            }
            if half == 1 {
                for lane in next {
                    for byte in (0..BYTES).step_by(2) {
                        bytes.add_u8_range_check(at(lane, byte), at(lane, byte + 1));
                    }
                }
            }
            state_in = next;
        }
    }
}

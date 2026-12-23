//! `Blake2fRound<10>` AIR (`W = 5,998`, `deg = 3`, `6,161 B/row`): executes 10 BLAKE2b rounds
//! per row using static `SIGMA[0..9]`, 16-bit × 4 implicit-carry addition (`add3` deg-3, `add2` deg-2),
//! `ByteOpcode::XOR` (`ROTR 32/24/16`), `ByteOpcode::XorSplit7` (`ROTR 63 = ROL 1`), and `take[10]`
//! early-truncation snapshot (`v_out[64]`).
//!
//! Hard tail-row invariant: even when `delta < 10`, all 10 rounds MUST be computed and all
//! `2,560` mixed byte lookups (+ `2` `BitRange(13)` lookups = `2,562` `RequestByte` lookups)
//! counted; only `v_out` is snapshotted at `t == delta - 1`.

use super::{constant, private_link, MSG_BUS, STATE_BUS};
use crate::bytes::air::bit_range_precompute_lc;
use ::protocol::interaction::InteractionKind;
use abi::blake2f::{G_INDICES, MAX_ROUND_BLK, ROUNDS_PER_ROW, SIGMA};
use core::{
    borrow::{Borrow, BorrowMut},
    mem::{offset_of, size_of},
};
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use prover_core::ir::air::NativeAirBuilder;
use rv64::{
    byte::{ByteLookupEvent, ByteRecord},
    ByteOpcode,
};

#[repr(C)]
#[derive(AlignedBorrow)]
pub struct GCols<T> {
    pub a1: [T; 8],
    pub xor_d1: [T; 8],
    pub c1: [T; 8],
    pub xor_b1: [T; 8],
    pub a2: [T; 8],
    pub xor_d2: [T; 8],
    pub c2: [T; 8],
    pub b2_hi: [T; 8],
    pub b2_lo: [T; 8],
}

#[repr(C)]
#[derive(AlignedBorrow)]
pub struct RoundRow<T> {
    pub active: T,
    pub step: [T; 2],
    pub round_blk: T,
    pub take: [T; ROUNDS_PER_ROW],
    /// 16-bit limbs for initial `v[0..4]` (indices 0..16) and `v[8..12]` (indices 16..32).
    pub v_in_ac: [T; 32],
    /// Bytes for initial `v[4..8]` (indices 0..32) and `v[12..16]` (indices 32..64).
    pub v_in_bd: [T; 64],
    /// 16-bit limbs for message `m[0..16]`.
    pub m: [T; 64],
    pub g_rounds: [[GCols<T>; 8]; ROUNDS_PER_ROW],
    /// 16-bit limbs for selected output state `v_out[0..16]`.
    pub v_out: [T; 64],
}

pub(crate) const WIDTH: usize = size_of::<RoundRow<u8>>();
const _: () = assert!(size_of::<GCols<u8>>() == 72);
const _: () = assert!(WIDTH == 5_998);
// The device G function addresses its nine consecutive groups directly.
const _: () = {
    assert!(offset_of!(GCols<u8>, a1) == 0);
    assert!(offset_of!(GCols<u8>, xor_d1) == 8);
    assert!(offset_of!(GCols<u8>, c1) == 16);
    assert!(offset_of!(GCols<u8>, xor_b1) == 24);
    assert!(offset_of!(GCols<u8>, a2) == 32);
    assert!(offset_of!(GCols<u8>, xor_d2) == 40);
    assert!(offset_of!(GCols<u8>, c2) == 48);
    assert!(offset_of!(GCols<u8>, b2_hi) == 56);
    assert!(offset_of!(GCols<u8>, b2_lo) == 64);
};

pub fn widths() -> Vec<u8> {
    let mut w = vec![1u8; WIDTH];
    // 2B columns: step[2], round_blk, v_in_ac[32], m[64], v_out[64] (163 cols total -> 6,161 B/row).
    for i in 0..2 {
        w[offset_of!(RoundRow<u8>, step) + i] = 2;
    }
    w[offset_of!(RoundRow<u8>, round_blk)] = 2;
    for i in 0..32 {
        w[offset_of!(RoundRow<u8>, v_in_ac) + i] = 2;
    }
    for i in 0..64 {
        w[offset_of!(RoundRow<u8>, m) + i] = 2;
        w[offset_of!(RoundRow<u8>, v_out) + i] = 2;
    }
    w
}

/// Representation of a 64-bit state word during AIR construction:
/// either 4 × 16-bit limbs (initial `a`/`c` in round 0) or 8 × 8-bit byte expressions.
#[derive(Clone)]
enum WordExpr<T> {
    Limbs([T; 4]),
    Bytes([T; 8]),
}

impl<T: AbstractField + Clone> WordExpr<T> {
    fn as_limbs<AB: NativeAirBuilder<VarMaybeExt = T>>(&self) -> [T; 4] {
        let two56 = constant::<AB>(256);
        match self {
            Self::Limbs(l) => l.clone(),
            Self::Bytes(bs) => {
                core::array::from_fn(|k| bs[2 * k].clone() + two56.clone() * bs[2 * k + 1].clone())
            }
        }
    }

    fn as_bytes(&self) -> &[T; 8] {
        match self {
            Self::Bytes(bs) => bs,
            Self::Limbs(_) => unreachable!("XOR operand must be byte-represented"),
        }
    }
}

fn byte_xor<AB: NativeAirBuilder>(
    b: &mut AB,
    res: AB::VarMaybeExt,
    lhs: AB::VarMaybeExt,
    rhs: AB::VarMaybeExt,
    active: AB::VarMaybeExt,
) {
    let key = [constant::<AB>(ByteOpcode::XOR as u32), res, AB::zero_maybe(), lhs, rhs];
    let denom = b.lookup_denominator(constant::<AB>(InteractionKind::Byte as u32), key);
    b.byte_lookup_opcodes(denom, &[ByteOpcode::XOR], active, true);
}

fn byte_xor_split7<AB: NativeAirBuilder>(
    b: &mut AB,
    hi: AB::VarMaybeExt,
    lo: AB::VarMaybeExt,
    lhs: AB::VarMaybeExt,
    rhs: AB::VarMaybeExt,
    active: AB::VarMaybeExt,
) {
    let key = [constant::<AB>(ByteOpcode::XorSplit7 as u32), hi, lo, lhs, rhs];
    let denom = b.lookup_denominator(constant::<AB>(InteractionKind::Byte as u32), key);
    b.retain_precomputed(denom);
    b.send(active);
}

fn constrain_add3<AB: NativeAirBuilder>(
    b: &mut AB,
    a: &[AB::VarMaybeExt; 4],
    bv: &[AB::VarMaybeExt; 4],
    x: &[AB::VarMaybeExt; 4],
    out: &[AB::VarMaybeExt; 4],
    inv_65536: &AB::VarMaybeExt,
) {
    let one = AB::one_maybe();
    let two = constant::<AB>(2);
    let mut carry = AB::zero_maybe();
    for k in 0..4 {
        let sum = a[k].clone() + bv[k].clone() + x[k].clone() + carry;
        carry = (sum - out[k].clone()) * inv_65536.clone();
        b.assert_zero(
            carry.clone() * (carry.clone() - one.clone()) * (carry.clone() - two.clone()),
        );
    }
}

fn constrain_add2<AB: NativeAirBuilder>(
    b: &mut AB,
    cv: &[AB::VarMaybeExt; 4],
    dv: &[AB::VarMaybeExt; 4],
    out: &[AB::VarMaybeExt; 4],
    inv_65536: &AB::VarMaybeExt,
) {
    let one = AB::one_maybe();
    let mut carry = AB::zero_maybe();
    for k in 0..4 {
        let sum = cv[k].clone() + dv[k].clone() + carry;
        carry = (sum - out[k].clone()) * inv_65536.clone();
        b.assert_zero(carry.clone() * (carry.clone() - one.clone()));
    }
}

pub(crate) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let main = b.main().to_vec();
    let r: &RoundRow<AB::VarMaybeExt> = main.as_slice().borrow();
    let one = AB::one_maybe();
    let two = constant::<AB>(2);
    let active = r.active.clone();
    let inv_65536: AB::VarMaybeExt = AB::F::from_canonical_u32(1 << 16).inverse().into();

    // 1. Control & take[10] gates (deg <= 2).
    b.assert_zero(active.clone() * (active.clone() - one.clone()));
    let mut take_sum = AB::zero_maybe();
    let mut delta = AB::zero_maybe();
    for (t, tk) in r.take.iter().enumerate() {
        b.assert_zero(tk.clone() * (tk.clone() - one.clone()));
        take_sum = take_sum + tk.clone();
        delta = delta + constant::<AB>((t + 1) as u32) * tk.clone();
    }
    b.assert_eq(take_sum, active.clone());

    // 2. Range check round_blk in [0..=6552] via 2 x BitRange(13) -> prevents r_in mod p wrap.
    let bits13 = constant::<AB>(13);
    bit_range_precompute_lc(b, r.round_blk.clone(), bits13.clone());
    b.send(active.clone());
    bit_range_precompute_lc(
        b,
        constant::<AB>(u32::from(MAX_ROUND_BLK)) * active.clone() - r.round_blk.clone(),
        bits13,
    );
    b.send(active.clone());

    // 3. Initial state v[0..16]:
    //    v[0..4] = v_in_ac[0..16], v[8..12] = v_in_ac[16..32] (limbs)
    //    v[4..8] = v_in_bd[0..32], v[12..16] = v_in_bd[32..64] (bytes)
    let mut v: [WordExpr<AB::VarMaybeExt>; 16] = core::array::from_fn(|w| match w {
        0..=3 => WordExpr::Limbs(core::array::from_fn(|k| r.v_in_ac[w * 4 + k].clone())),
        4..=7 => WordExpr::Bytes(core::array::from_fn(|i| r.v_in_bd[(w - 4) * 8 + i].clone())),
        8..=11 => WordExpr::Limbs(core::array::from_fn(|k| r.v_in_ac[(w - 4) * 4 + k].clone())),
        12..=15 => WordExpr::Bytes(core::array::from_fn(|i| r.v_in_bd[(w - 8) * 8 + i].clone())),
        _ => unreachable!(),
    });

    // Pack v_in[0..64] for private state bus receive.
    let v_in_limbs: Vec<AB::VarMaybeExt> =
        (0..16).flat_map(|w| v[w].as_limbs::<AB>().into_iter()).collect();
    let m_words: [[AB::VarMaybeExt; 4]; 16] =
        core::array::from_fn(|w| core::array::from_fn(|k| r.m[w * 4 + k].clone()));

    // 4. Unroll 10 rounds with static SIGMA[t].
    let mut selected_out: [AB::VarMaybeExt; 64] = core::array::from_fn(|_| AB::zero_maybe());

    for t in 0..ROUNDS_PER_ROW {
        let s = &SIGMA[t];
        for (g_idx, &(ai, bi, ci, di)) in G_INDICES.iter().enumerate() {
            let g = &r.g_rounds[t][g_idx];
            let x = &m_words[s[2 * g_idx]];
            let y = &m_words[s[2 * g_idx + 1]];

            let a_limbs = v[ai].as_limbs::<AB>();
            let b_bytes = v[bi].as_bytes().clone();
            let b_limbs = v[bi].as_limbs::<AB>();
            let c_limbs = v[ci].as_limbs::<AB>();
            let d_bytes = v[di].as_bytes().clone();

            // Step 1: a1 = a + b + x
            let a1_w = WordExpr::Bytes(g.a1.clone());
            let a1_limbs = a1_w.as_limbs::<AB>();
            constrain_add3(b, &a_limbs, &b_limbs, x, &a1_limbs, &inv_65536);

            // Step 2: d1 = (d ^ a1) >>> 32
            for i in 0..8 {
                byte_xor(
                    b,
                    g.xor_d1[i].clone(),
                    d_bytes[i].clone(),
                    g.a1[i].clone(),
                    active.clone(),
                );
            }
            let d1_bytes: [AB::VarMaybeExt; 8] =
                core::array::from_fn(|i| g.xor_d1[(i + 4) % 8].clone());
            let d1_w = WordExpr::Bytes(d1_bytes.clone());
            let d1_limbs = d1_w.as_limbs::<AB>();

            // Step 3: c1 = c + d1
            let c1_w = WordExpr::Bytes(g.c1.clone());
            let c1_limbs = c1_w.as_limbs::<AB>();
            constrain_add2(b, &c_limbs, &d1_limbs, &c1_limbs, &inv_65536);

            // Step 4: b1 = (b ^ c1) >>> 24
            for i in 0..8 {
                byte_xor(
                    b,
                    g.xor_b1[i].clone(),
                    b_bytes[i].clone(),
                    g.c1[i].clone(),
                    active.clone(),
                );
            }
            let b1_bytes: [AB::VarMaybeExt; 8] =
                core::array::from_fn(|i| g.xor_b1[(i + 3) % 8].clone());
            let b1_w = WordExpr::Bytes(b1_bytes.clone());
            let b1_limbs = b1_w.as_limbs::<AB>();

            // Step 5: a2 = a1 + b1 + y
            let a2_w = WordExpr::Bytes(g.a2.clone());
            let a2_limbs = a2_w.as_limbs::<AB>();
            constrain_add3(b, &a1_limbs, &b1_limbs, y, &a2_limbs, &inv_65536);

            // Step 6: d2 = (d1 ^ a2) >>> 16
            for i in 0..8 {
                byte_xor(
                    b,
                    g.xor_d2[i].clone(),
                    d1_bytes[i].clone(),
                    g.a2[i].clone(),
                    active.clone(),
                );
            }
            let d2_bytes: [AB::VarMaybeExt; 8] =
                core::array::from_fn(|i| g.xor_d2[(i + 2) % 8].clone());

            // Step 7: c2 = c1 + d2
            let d2_w = WordExpr::Bytes(d2_bytes);
            let d2_limbs = d2_w.as_limbs::<AB>();
            let c2_w = WordExpr::Bytes(g.c2.clone());
            let c2_limbs = c2_w.as_limbs::<AB>();
            constrain_add2(b, &c1_limbs, &d2_limbs, &c2_limbs, &inv_65536);

            // Step 8: b2 = (b1 ^ c2) >>> 63 = (b1 ^ c2) <<< 1 via XorSplit7
            for i in 0..8 {
                byte_xor_split7(
                    b,
                    g.b2_hi[i].clone(),
                    g.b2_lo[i].clone(),
                    b1_bytes[i].clone(),
                    g.c2[i].clone(),
                    active.clone(),
                );
            }
            let b2_bytes: [AB::VarMaybeExt; 8] = core::array::from_fn(|i| {
                two.clone() * g.b2_lo[i].clone() + g.b2_hi[(i + 7) % 8].clone()
            });

            v[ai] = a2_w;
            v[bi] = WordExpr::Bytes(b2_bytes);
            v[ci] = c2_w;
            v[di] = d2_w;
        }

        // Accumulate take[t] * state_after[t] (degree 2).
        let tk = r.take[t].clone();
        for w in 0..16 {
            let limbs = v[w].as_limbs::<AB>();
            for k in 0..4 {
                selected_out[w * 4 + k] =
                    selected_out[w * 4 + k].clone() + tk.clone() * limbs[k].clone();
            }
        }
    }

    for j in 0..64 {
        b.assert_eq(r.v_out[j].clone(), selected_out[j].clone());
    }

    // 5. Private MemberBase chains (S = 40, M = 41), unit multiplicity:
    //    Round receives r_in = 10 * round_blk and sends r_out = 10 * round_blk + delta.
    let r_in = constant::<AB>(ROUNDS_PER_ROW as u32) * r.round_blk.clone();
    let r_out = r_in.clone() + delta;

    private_link(
        b,
        STATE_BUS,
        [r.step[0].clone(), r.step[1].clone(), r_in.clone()].into_iter().chain(v_in_limbs),
        active.clone(),
        false,
    );
    private_link(
        b,
        STATE_BUS,
        [r.step[0].clone(), r.step[1].clone(), r_out.clone()]
            .into_iter()
            .chain(r.v_out.iter().cloned()),
        active.clone(),
        true,
    );
    private_link(
        b,
        MSG_BUS,
        [r.step[0].clone(), r.step[1].clone(), r_in].into_iter().chain(r.m.iter().cloned()),
        active.clone(),
        false,
    );
    private_link(
        b,
        MSG_BUS,
        [r.step[0].clone(), r.step[1].clone(), r_out].into_iter().chain(r.m.iter().cloned()),
        active,
        true,
    );
}

#[inline]
fn write_u64_limbs(dst: &mut [u32], val: u64) {
    dst[0] = (val & 0xffff) as u32;
    dst[1] = ((val >> 16) & 0xffff) as u32;
    dst[2] = ((val >> 32) & 0xffff) as u32;
    dst[3] = ((val >> 48) & 0xffff) as u32;
}

#[inline]
fn write_u64_bytes(dst: &mut [u32; 8], val: u64) {
    let bs = val.to_le_bytes();
    for i in 0..8 {
        dst[i] = u32::from(bs[i]);
    }
}

/// Populate one active `Blake2fRound` row into `row_slice`, returning the state after `delta` rounds.
/// Always runs all 10 rounds and counts all 2,562 Byte lookups even when `delta < 10`.
pub(crate) fn populate_u32(
    row_slice: &mut [u32],
    step: u32,
    round_blk: u16,
    delta: usize,
    v_start: &[u64; 16],
    m: &[u64; 16],
    bytes: &mut impl ByteRecord,
) -> [u64; 16] {
    debug_assert!((1..=ROUNDS_PER_ROW).contains(&delta));
    debug_assert!(round_blk <= MAX_ROUND_BLK);

    let r: &mut RoundRow<u32> = row_slice.borrow_mut();
    r.active = 1;
    r.step = [step & 0xffff, step >> 16];
    r.round_blk = u32::from(round_blk);
    r.take[delta - 1] = 1;

    bytes.add_bit_range_check(round_blk, 13);
    bytes.add_bit_range_check(MAX_ROUND_BLK - round_blk, 13);

    for i in 0..4 {
        write_u64_limbs(&mut r.v_in_ac[i * 4..i * 4 + 4], v_start[i]);
        write_u64_limbs(&mut r.v_in_ac[(i + 4) * 4..(i + 4) * 4 + 4], v_start[8 + i]);
        let b_bytes = v_start[4 + i].to_le_bytes();
        let d_bytes = v_start[12 + i].to_le_bytes();
        for k in 0..8 {
            r.v_in_bd[i * 8 + k] = u32::from(b_bytes[k]);
            r.v_in_bd[(i + 4) * 8 + k] = u32::from(d_bytes[k]);
        }
    }
    for w in 0..16 {
        write_u64_limbs(&mut r.m[w * 4..w * 4 + 4], m[w]);
    }

    let mut v = *v_start;
    let mut v_out_snap = [0u64; 16];

    for t in 0..ROUNDS_PER_ROW {
        let s = &SIGMA[t];
        for (g_idx, &(ai, bi, ci, di)) in G_INDICES.iter().enumerate() {
            let g = &mut r.g_rounds[t][g_idx];
            let a = v[ai];
            let bv = v[bi];
            let cv = v[ci];
            let d = v[di];
            let x = m[s[2 * g_idx]];
            let y = m[s[2 * g_idx + 1]];

            let a1 = a.wrapping_add(bv).wrapping_add(x);
            write_u64_bytes(&mut g.a1, a1);

            let xor_d1 = d ^ a1;
            write_u64_bytes(&mut g.xor_d1, xor_d1);
            let d_bs = d.to_le_bytes();
            let a1_bs = a1.to_le_bytes();
            for i in 0..8 {
                bytes.lookup_xor(d_bs[i], a1_bs[i]);
            }
            let d1 = xor_d1.rotate_right(32);

            let c1 = cv.wrapping_add(d1);
            write_u64_bytes(&mut g.c1, c1);

            let xor_b1 = bv ^ c1;
            write_u64_bytes(&mut g.xor_b1, xor_b1);
            let b_bs = bv.to_le_bytes();
            let c1_bs = c1.to_le_bytes();
            for i in 0..8 {
                bytes.lookup_xor(b_bs[i], c1_bs[i]);
            }
            let b1 = xor_b1.rotate_right(24);

            let a2 = a1.wrapping_add(b1).wrapping_add(y);
            write_u64_bytes(&mut g.a2, a2);

            let xor_d2 = d1 ^ a2;
            write_u64_bytes(&mut g.xor_d2, xor_d2);
            let d1_bs = d1.to_le_bytes();
            let a2_bs = a2.to_le_bytes();
            for i in 0..8 {
                bytes.lookup_xor(d1_bs[i], a2_bs[i]);
            }
            let d2 = xor_d2.rotate_right(16);

            let c2 = c1.wrapping_add(d2);
            write_u64_bytes(&mut g.c2, c2);

            let xor_b2 = b1 ^ c2;
            let b1_bs = b1.to_le_bytes();
            let c2_bs = c2.to_le_bytes();
            let xb2_bs = xor_b2.to_le_bytes();
            for i in 0..8 {
                let hi = xb2_bs[i] >> 7;
                let lo = xb2_bs[i] & 0x7f;
                g.b2_hi[i] = u32::from(hi);
                g.b2_lo[i] = u32::from(lo);
                bytes.add_byte_lookup_event(ByteLookupEvent::new(
                    ByteOpcode::XorSplit7,
                    u16::from(hi),
                    lo,
                    b1_bs[i],
                    c2_bs[i],
                ));
            }
            let b2 = xor_b2.rotate_right(63);

            v[ai] = a2;
            v[bi] = b2;
            v[ci] = c2;
            v[di] = d2;
        }
        if t + 1 == delta {
            v_out_snap = v;
        }
    }

    for w in 0..16 {
        write_u64_limbs(&mut r.v_out[w * 4..w * 4 + 4], v_out_snap[w]);
    }
    v_out_snap
}

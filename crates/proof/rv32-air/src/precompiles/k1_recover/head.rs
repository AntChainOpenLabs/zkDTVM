//! One authenticated call binds memory, failure semantics, the scalar relation
//! and the 65-round group computation.
use core::{
    borrow::{Borrow, BorrowMut},
    mem::size_of,
};

use abi::k1_recover::{EVENT_WORDS, INPUT_WORDS, OUTPUT_WORDS};
use curves::weierstrass::secp256k1::recovery::{ENDO_LE, LAMBDA_LE, ORDER_LE};
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use prover_core::ir::air::NativeAirBuilder;
use rv32::{byte::ByteRecord, native_record::WriteKind, syscalls::SyscallCode};

use crate::{
    bytes::air::{bit_range_precompute_lc, slice_u8_range_precompute_lc, u16_range_precompute_lc},
    numeric::Event,
    ram::Effect,
    relations::Relation,
};

use super::{
    modular::{at_beta, c, check_bool, coefficient, digit, halves, raw_halves, set, Modular},
    point::{
        link as point_link, point_range, populate_range, Coordinates, LimbRange, Point, PRIME,
    },
    ACCUMULATOR, COMB_ROUNDS, GROUP_POINT, ROUNDS, ROUND_SPEC, SUBSET,
};

const BASE_COUNT: usize = 16;
const VALID_RANGE_CERTS: usize = 3;
const PUBLIC_CERTS: usize = 2;
const SCALAR_CERTS: usize = 4;

#[derive(AlignedBorrow, Debug)]
#[repr(C)]
struct Address<T> {
    lo: T,
    hi: T,
    carries: [T; 11],
}

impl<T: AbstractField> Address<T> {
    fn word<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, i: usize) -> [T; 2] {
        let pair = i / 2;
        let carry = if pair == 0 { AB::zero_maybe() } else { self.carries[pair - 1].clone() };
        [
            c::<AB>(8) * (self.lo.clone() + c::<AB>(pair as u32) - c::<AB>(8192) * carry.clone())
                + c::<AB>((4 * (i % 2)) as u32),
            self.hi.clone() + carry,
        ]
    }

    fn precompute<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, b: &mut AB, active: T) {
        bit_range_precompute_lc(b, self.lo.clone(), c::<AB>(13));
        b.send(active);
        for carry in &self.carries {
            check_bool(b, carry.clone());
        }
    }
}

impl<F: Field> Address<F> {
    fn populate(&mut self, addr: u32, bytes: &mut impl ByteRecord) {
        let lo = (addr as u16) / 8;
        self.lo = F::from_canonical_u16(lo);
        self.hi = F::from_canonical_u16((addr >> 16) as u16);
        self.carries = core::array::from_fn(|i| F::from_bool(lo as usize + i + 1 >= 8192));
        bytes.add_bit_range_check(lo, 13);
    }
}

#[derive(AlignedBorrow, Debug)]
#[repr(C)]
struct ScalarInput<T> {
    digits: [T; 32],
    in_range: T,
    nonzero: T,
    inverse: T,
    comparison: LimbRange<T>,
}

impl<T: AbstractField> ScalarInput<T> {
    fn build<AB: NativeAirBuilder<VarMaybeExt = T>>(&self, b: &mut AB, active: T) {
        let digits = halves(&self.digits);
        let modulus = raw_halves(&ORDER_LE).map(T::from_canonical_u16);
        let mut below = modulus.clone();
        below[0] = below[0].clone() - AB::one_maybe();
        let remaining = active.clone() - self.in_range.clone();
        slice_u8_range_precompute_lc(b, &self.digits);
        for _ in 0..16 {
            b.send(active.clone());
        }
        self.comparison.precompute(b);
        LimbRange::<T>::lookup(b, active.clone());
        self.comparison.eval(b, &digits, &modulus, self.in_range.clone());
        self.comparison.eval(b, &below, &digits, remaining.clone());
        check_bool(b, self.nonzero.clone());
        check_bool(b, self.in_range.clone());
        check_bool(b, remaining);
        let sum = self.digits.iter().cloned().sum::<T>();
        b.assert_zero(active * (sum.clone() * self.inverse.clone() - self.nonzero.clone()));
        b.assert_zero(sum * (AB::one_maybe() - self.nonzero.clone()));
    }
}

impl<F: Field> ScalarInput<F> {
    fn populate(&mut self, value: &[u8; 32], bytes: &mut impl ByteRecord) {
        set(&mut self.digits, value, bytes);
        let value = raw_halves(value);
        let modulus = raw_halves(&ORDER_LE);
        let in_range = value.iter().rev().cmp(modulus.iter().rev()).is_lt();
        self.in_range = F::from_bool(in_range);
        if in_range {
            self.comparison.populate(&value, &modulus, bytes);
        } else {
            let mut below = modulus;
            below[0] -= 1;
            self.comparison.populate(&below, &value, bytes);
        }
        let sum = value.iter().map(|&x| u32::from(x)).sum::<u32>();
        if sum != 0 {
            self.nonzero = F::one();
            // Match the sum of bytes used by the AIR.
            let sum = value.iter().flat_map(|x| x.to_le_bytes()).map(u32::from).sum();
            self.inverse = F::from_canonical_u32(sum).inverse();
        }
    }
}

#[derive(AlignedBorrow, Debug)]
#[repr(C)]
struct Row<T> {
    active: T,
    step: [T; 2],
    parity: T,
    src: Address<T>,
    dst: Address<T>,
    input_first: T,
    gap: [T; 2],
    borrow: T,
    digest: [T; 32],
    r: ScalarInput<T>,
    s: ScalarInput<T>,
    scalar_valid: T,
    has_root: T,
    success: T,
    root: [T; 32],
    root_half: T,
    root_range: LimbRange<T>,
    r_squared: [T; 32],
    alpha: [T; 32],
    alpha_inverse: T,
    root_certs: [Modular<T>; VALID_RANGE_CERTS],
    public: Coordinates<T>,
    public_range: [LimbRange<T>; 2],
    q_squared: [T; 32],
    public_certs: [Modular<T>; PUBLIC_CERTS],
    sign: [T; 4],
    abs_bits: [[T; ROUNDS]; 4],
    generator_bits: [T; 256],
    scalar_combinations: [[T; 32]; 2],
    scalar_ranges: [LimbRange<T>; 3],
    determinant_inverse: T,
    scalar_certs: [Modular<T>; SCALAR_CERTS],
    phi_certs: [Modular<T>; 2],
    sign_carries: [[T; 15]; 4],
    base_ranges: [[LimbRange<T>; 2]; 4],
    subset: [Coordinates<T>; BASE_COUNT],
    subset_frequency: [T; BASE_COUNT],
}

pub(super) const WIDTH: usize = size_of::<Row<u8>>();

fn packed_bits<AB: NativeAirBuilder>(
    bits: impl IntoIterator<Item = AB::VarMaybeExt>,
) -> AB::VarMaybeExt {
    bits.into_iter().enumerate().map(|(i, bit)| c::<AB>(1 << i) * bit).sum()
}

fn digits<AB: NativeAirBuilder>(bits: &[AB::VarMaybeExt]) -> [AB::VarMaybeExt; 32] {
    core::array::from_fn(|i| packed_bits::<AB>(bits.iter().skip(8 * i).take(8).cloned()))
}

fn ram<AB: NativeAirBuilder>(
    b: &mut AB,
    step: &[AB::VarMaybeExt; 2],
    i: usize,
    address: [AB::VarMaybeExt; 2],
    read: bool,
    words: [AB::VarMaybeExt; 2],
    active: AB::VarMaybeExt,
) {
    let before = if read { words.clone() } else { [AB::zero_maybe(), AB::zero_maybe()] };
    b.retain_request_lookup(
        c::<AB>(Relation::RamEffect as u32),
        [
            step[0].clone(),
            step[1].clone(),
            c::<AB>(i as u32),
            address[0].clone(),
            address[1].clone(),
            c::<AB>(if read { WriteKind::Read } else { WriteKind::FullOverwrite } as u32),
            before[0].clone(),
            before[1].clone(),
            words[0].clone(),
            words[1].clone(),
        ],
    );
    b.send(active);
}

fn certificate<AB: NativeAirBuilder>(
    b: &mut AB,
    cert: &Modular<AB::VarMaybeExt>,
    modulus: &[u8; 32],
    active: AB::VarMaybeExt,
) -> AB::VarExt {
    let value = cert.precompute(b, modulus);
    for _ in 0..Modular::<AB::VarMaybeExt>::LOOKUPS {
        b.send(active.clone());
    }
    value
}

pub(crate) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let main = b.main().to_vec();
    let r: &Row<AB::VarMaybeExt> = main.as_slice().borrow();
    let active = r.active.clone();
    let valid = r.scalar_valid.clone();
    let group = r.has_root.clone();
    let success = r.success.clone();
    let zero = AB::zero_maybe();
    let one = AB::one_maybe();

    for flag in [&r.active, &r.parity, &r.input_first, &r.scalar_valid, &r.has_root, &r.success] {
        check_bool(b, flag.clone());
    }

    b.assert_zero(
        r.borrow.clone() * (r.borrow.clone() - one.clone()) * (r.borrow.clone() - c::<AB>(2)),
    );
    let src = r.src.word::<AB>(0);
    let dst = r.dst.word::<AB>(0);
    let code = c::<AB>(SyscallCode::SECP256K1_RECOVER as u32);
    b.retain_request_lookup(
        c::<AB>(Relation::NumericCall as u32),
        [
            r.step[0].clone(),
            r.step[1].clone(),
            code.clone(),
            r.parity.clone(),
            dst[0].clone(),
            dst[1].clone(),
            src[0].clone(),
            src[1].clone(),
            code,
            r.parity.clone(),
        ],
    );
    b.recv(active.clone());
    r.src.precompute(b, active.clone());
    r.dst.precompute(b, active.clone());
    u16_range_precompute_lc(b, r.gap[0].clone());
    b.send(active.clone());
    bit_range_precompute_lc(b, r.gap[1].clone(), c::<AB>(15));
    b.send(active.clone());
    let signed = c::<AB>(2) * r.input_first.clone() - one.clone();
    let length = c::<AB>((4 * OUTPUT_WORDS) as u32)
        + c::<AB>((4 * (INPUT_WORDS - OUTPUT_WORDS)) as u32) * r.input_first.clone();
    b.assert_zero(
        active.clone()
            * (signed.clone() * (dst[0].clone() - src[0].clone()) - length - r.gap[0].clone()
                + c::<AB>(65536) * r.borrow.clone()),
    );
    b.assert_zero(
        active.clone()
            * (signed * (dst[1].clone() - src[1].clone()) - r.gap[1].clone() - r.borrow.clone()),
    );

    let mut digest_le = r.digest.clone();
    digest_le.reverse();
    for (block, memory) in [&digest_le, &r.r.digits, &r.s.digits].into_iter().enumerate() {
        let halves = halves(memory);
        for word in 0..8 {
            let site = 8 * block + word;
            ram(
                b,
                &r.step,
                site,
                r.src.word::<AB>(site),
                true,
                [halves[2 * word].clone(), halves[2 * word + 1].clone()],
                active.clone(),
            );
        }
    }
    for (block, coordinate) in [&r.public.x, &r.public.y].into_iter().enumerate() {
        let mut big = coordinate.clone();
        big.reverse();
        let halves = halves(&big);
        for word in 0..8 {
            let site = 8 * block + word;
            ram(
                b,
                &r.step,
                INPUT_WORDS + site,
                r.dst.word::<AB>(site),
                false,
                [halves[2 * word].clone(), halves[2 * word + 1].clone()],
                active.clone(),
            );
        }
    }
    ram(
        b,
        &r.step,
        INPUT_WORDS + 16,
        r.dst.word::<AB>(16),
        false,
        [success.clone(), zero.clone()],
        active.clone(),
    );

    slice_u8_range_precompute_lc(b, &r.digest);
    for _ in 0..16 {
        b.send(active.clone());
    }
    r.r.build(b, active.clone());
    r.s.build(b, active.clone());
    b.assert_eq(
        valid.clone(),
        r.r.in_range.clone() * r.r.nonzero.clone() * r.s.in_range.clone() * r.s.nonzero.clone(),
    );
    b.assert_zero(group.clone() * (valid.clone() - one.clone()));
    b.assert_zero(success.clone() * (group.clone() - one.clone()));
    b.assert_eq(success.clone() + r.public.infinity.clone(), active.clone());

    for bytes in [&r.root, &r.r_squared, &r.alpha] {
        slice_u8_range_precompute_lc(b, bytes);
        for _ in 0..16 {
            b.send(valid.clone());
        }
    }
    r.root_range.precompute(b);
    LimbRange::<AB::VarMaybeExt>::lookup(b, valid.clone());
    let modulus = raw_halves(&PRIME).map(AB::VarMaybeExt::from_canonical_u16);
    r.root_range.eval(b, &halves(&r.root), &modulus, valid.clone());
    bit_range_precompute_lc(b, r.root_half.clone(), c::<AB>(7));
    b.send(group.clone());
    b.assert_zero(
        group.clone() * (r.root[0].clone() - c::<AB>(2) * r.root_half.clone() - r.parity.clone()),
    );
    b.assert_zero(
        valid.clone()
            * (r.alpha.iter().cloned().sum::<AB::VarMaybeExt>() * r.alpha_inverse.clone()
                - one.clone()),
    );

    let raw_x = at_beta::<AB>(b, &r.r.digits);
    let root = at_beta::<AB>(b, &r.root);
    let x_squared = at_beta::<AB>(b, &r.r_squared);
    let alpha = at_beta::<AB>(b, &r.alpha);
    let three = AB::from_ef(AB::EF::from_canonical_u32(3));
    let two = AB::from_ef(AB::EF::from_canonical_u32(2));
    let seven = AB::from_ef(AB::EF::from_canonical_u32(7));
    for (equation, proof) in [
        raw_x.clone() * raw_x.clone() - x_squared.clone(),
        raw_x * x_squared + seven.clone() - alpha.clone(),
        root.clone() * root - alpha * (three - two * group.clone()),
    ]
    .into_iter()
    .zip(&r.root_certs)
    {
        let certificate = certificate(b, proof, &PRIME, valid.clone());
        b.assert_zero_ext((equation + certificate) * valid.clone());
    }

    r.public.precompute(b);
    for _ in 0..32 {
        b.send(active.clone());
    }
    for range in &r.public_range {
        range.precompute(b);
        LimbRange::<AB::VarMaybeExt>::lookup(b, active.clone());
    }
    point_range(b, &r.public, &r.public_range, active.clone());
    slice_u8_range_precompute_lc(b, &r.q_squared);
    for _ in 0..16 {
        b.send(success.clone());
    }
    let qx = at_beta::<AB>(b, &r.public.x);
    let qy = at_beta::<AB>(b, &r.public.y);
    let qsq = at_beta::<AB>(b, &r.q_squared);
    for (equation, proof) in [
        qx.clone() * qx - qsq.clone(),
        qy.clone() * qy - qsq * at_beta::<AB>(b, &r.public.x) - seven,
    ]
    .into_iter()
    .zip(&r.public_certs)
    {
        let certificate = certificate(b, proof, &PRIME, success.clone());
        b.assert_zero_ext((equation + certificate) * success.clone());
    }

    build_scalar(b, r, group.clone());
    build_points(b, r, group, success);
}

fn build_scalar<AB: NativeAirBuilder>(
    b: &mut AB,
    r: &Row<AB::VarMaybeExt>,
    group: AB::VarMaybeExt,
) {
    for bit in r.abs_bits.iter().flatten().chain(&r.generator_bits).chain(&r.sign) {
        check_bool(b, bit.clone());
    }
    let w = digits::<AB>(&r.generator_bits);
    let order = raw_halves(&ORDER_LE).map(AB::VarMaybeExt::from_canonical_u16);
    for (value, range) in r.scalar_combinations.iter().chain([&w]).zip(&r.scalar_ranges) {
        range.precompute(b);
        LimbRange::<AB::VarMaybeExt>::lookup(b, group.clone());
        range.eval(b, &halves(value), &order, group.clone());
    }
    for value in &r.scalar_combinations {
        slice_u8_range_precompute_lc(b, value);
        for _ in 0..16 {
            b.send(group.clone());
        }
    }
    b.assert_zero(
        group.clone()
            * (r.scalar_combinations[1].iter().cloned().sum::<AB::VarMaybeExt>()
                * r.determinant_inverse.clone()
                - AB::one_maybe()),
    );

    let lambda = at_beta::<AB>(b, &LAMBDA_LE.map(AB::VarMaybeExt::from_canonical_u8));
    let one = AB::from_ef(AB::EF::one());
    let two = AB::from_ef(AB::EF::from_canonical_u32(2));
    let short = core::array::from_fn::<_, 4, _>(|i| {
        at_beta::<AB>(b, &digits::<AB>(&r.abs_bits[i]))
            * (one.clone() - two.clone() * r.sign[i].clone())
    });
    let [u, v] = r.scalar_combinations.each_ref().map(|x| at_beta::<AB>(b, x));
    let r_scalar = at_beta::<AB>(b, &r.r.digits);
    let s_scalar = at_beta::<AB>(b, &r.s.digits);
    let z = at_beta::<AB>(b, &r.digest);
    for (equation, proof) in [
        short[0].clone() + lambda.clone() * short[1].clone() - u.clone(),
        short[2].clone() + lambda * short[3].clone() - v.clone(),
        r_scalar.clone() * u - s_scalar * v.clone(),
        r_scalar * at_beta::<AB>(b, &w) - z * v,
    ]
    .into_iter()
    .zip(&r.scalar_certs)
    {
        let certificate = certificate(b, proof, &ORDER_LE, group.clone());
        b.assert_zero_ext((equation + certificate) * group.clone());
    }
}

fn build_points<AB: NativeAirBuilder>(
    b: &mut AB,
    r: &Row<AB::VarMaybeExt>,
    group: AB::VarMaybeExt,
    success: AB::VarMaybeExt,
) {
    let generator_index = |i: usize| {
        if i < COMB_ROUNDS {
            packed_bits::<AB>((0..8).map(|j| r.generator_bits[i + 32 * j].clone()))
        } else {
            AB::zero_maybe()
        }
    };
    for i in 0..ROUNDS {
        let subset_index = packed_bits::<AB>(r.abs_bits.iter().map(|bits| bits[i].clone()));
        super::link(
            b,
            ROUND_SPEC,
            r.step.clone().into_iter().chain([c::<AB>(i as u32), subset_index, generator_index(i)]),
        );
        b.send(group.clone());
    }

    r.subset[0].zero(b, group.clone());
    point_link(
        b,
        ACCUMULATOR,
        r.step.clone().into_iter().chain([c::<AB>((ROUNDS - 1) as u32)]),
        &r.subset[0],
    );
    b.send(group.clone());
    let total = r.subset_frequency.iter().cloned().sum::<AB::VarMaybeExt>();
    b.assert_eq(total, c::<AB>(ROUNDS as u32) * group.clone());
    for (i, (point, frequency)) in r.subset.iter().zip(&r.subset_frequency).enumerate() {
        // All head table points are byte-bounded. Derived subsets are canonical
        // through their unique complete group operations.
        point.precompute(b);
        for _ in 0..32 {
            b.send(group.clone());
        }
        bit_range_precompute_lc(b, frequency.clone(), c::<AB>(7));
        b.send(group.clone());
        b.assert_zero((AB::one_maybe() - group.clone()) * frequency.clone());
        point_link(b, SUBSET, r.step.clone().into_iter().chain([c::<AB>(i as u32)]), point);
        b.recv(frequency.clone());
        let parent = i & i.wrapping_sub(1);
        if parent != 0 {
            let single = i ^ parent;
            for (port, tag) in [parent, single, i].into_iter().enumerate() {
                point_link(
                    b,
                    GROUP_POINT,
                    r.step.clone().into_iter().chain([c::<AB>(i as u32), c::<AB>(port as u32)]),
                    &r.subset[tag],
                );
                b.send(group.clone());
            }
        }
    }

    let endomorphism = at_beta::<AB>(b, &ENDO_LE.map(AB::VarMaybeExt::from_canonical_u8));
    for i in 0..4 {
        let point = &r.subset[1 << i];
        let enabled = if i < 2 { group.clone() } else { success.clone() };
        let source_x = if i < 2 { &r.r.digits } else { &r.public.x };
        let source_y = if i < 2 { &r.root } else { &r.public.y };
        for range in &r.base_ranges[i] {
            range.precompute(b);
            LimbRange::<AB::VarMaybeExt>::lookup(b, group.clone());
        }
        point_range(b, point, &r.base_ranges[i], group.clone());
        b.assert_zero(group.clone() * (point.infinity.clone() + enabled.clone() - AB::one_maybe()));
        let raw_x = at_beta::<AB>(b, source_x);
        let x = at_beta::<AB>(b, &point.x);
        if i & 1 == 0 {
            for (left, right) in halves(source_x).into_iter().zip(halves(&point.x)) {
                b.assert_zero(enabled.clone() * (left - right));
            }
        } else {
            let certificate = certificate(b, &r.phi_certs[i / 2], &PRIME, enabled.clone());
            b.assert_zero_ext((endomorphism.clone() * raw_x - x + certificate) * enabled.clone());
        }
        let sign = if i < 2 { r.sign[i].clone() } else { AB::one_maybe() - r.sign[i].clone() };
        let flipped = enabled.clone() * sign;
        let copied = enabled - flipped.clone();
        let prime = raw_halves(&PRIME).map(AB::VarMaybeExt::from_canonical_u16);
        let mut carry = AB::zero_maybe();
        let mut carries = r.sign_carries[i].iter().cloned().chain([AB::zero_maybe()]);
        for ((input, output), prime) in
            halves(source_y).into_iter().zip(halves(&point.y)).zip(prime)
        {
            let next = carries.next().unwrap();
            check_bool(b, next.clone());
            b.assert_zero(copied.clone() * (input.clone() - output.clone()));
            b.assert_zero(
                flipped.clone() * (input + output + carry - prime - c::<AB>(65536) * next.clone()),
            );
            carry = next;
        }
    }
}

pub(crate) fn effects<E>(
    event: &Event,
    mut emit: impl FnMut(Effect) -> Result<(), E>,
) -> Result<(), E> {
    assert_eq!(event.words.len(), EVENT_WORDS);
    for (i, &word) in event.words[..INPUT_WORDS + OUTPUT_WORDS].iter().enumerate() {
        let read = i < INPUT_WORDS;
        let address = if read {
            event.arg1 + 4 * i as u32
        } else {
            event.arg0 + 4 * (i - INPUT_WORDS) as u32
        };
        emit(Effect {
            address,
            step: event.step,
            site: i as u16,
            write_kind: if read { WriteKind::Read } else { WriteKind::FullOverwrite },
            before: if read { word } else { 0 },
            after: word,
        })?;
    }
    Ok(())
}

/// Producer-only views shared by the boundary and the point witness writer.
pub(super) struct Witness {
    pub(super) step: u32,
    pub(super) table: [Point; 16],
    pub(super) masks: [u8; ROUNDS],
    pub(super) generator: [u8; COMB_ROUNDS],
}

pub(super) fn populate<F: Field>(
    output: &mut [F],
    event: &Event,
    bytes: &mut impl ByteRecord,
) -> Option<Witness> {
    use curves::weierstrass::secp256k1::recovery::short_relation;

    let row: &mut Row<F> = output.borrow_mut();
    let packed: [u8; abi::k1_recover::INPUT_BYTES] =
        core::array::from_fn(|i| event.words[i / 4].to_le_bytes()[i % 4]);
    let mut digest: [u8; 32] = packed[..32].try_into().unwrap();
    let r: [u8; 32] = packed[32..64].try_into().unwrap();
    let s: [u8; 32] = packed[64..].try_into().unwrap();
    let digest: [u8; 32] = {
        digest.reverse();
        digest
    };
    let order = raw_halves(&ORDER_LE);
    let scalar_valid = [&r, &s].into_iter().all(|x| {
        x.iter().any(|&byte| byte != 0)
            && raw_halves(x).iter().rev().cmp(order.iter().rev()).is_lt()
    });
    let status = event.words[INPUT_WORDS + OUTPUT_WORDS - 1] != 0;
    let has_root = event.words[EVENT_WORDS - 1] != 0;
    let root: [u8; 32] = core::array::from_fn(|i| {
        event.words[INPUT_WORDS + OUTPUT_WORDS + i / 4].to_le_bytes()[i % 4]
    });

    let pubkey = if status {
        let coordinate = |start: usize| {
            core::array::from_fn(|i| {
                let i = 31 - i;
                event.words[start + i / 4].to_le_bytes()[i % 4]
            })
        };
        Point { x: coordinate(INPUT_WORDS), y: coordinate(INPUT_WORDS + 8), infinity: false }
    } else {
        Point::INFINITY
    };

    row.active = F::one();
    row.step = [
        F::from_canonical_u16(event.step as u16),
        F::from_canonical_u16((event.step >> 16) as u16),
    ];
    row.parity = F::from_canonical_u16(event.imm16);
    row.src.populate(event.arg1, bytes);
    row.dst.populate(event.arg0, bytes);
    let input_first = event.arg1 < event.arg0;
    let (early, late, length) = if input_first {
        (event.arg1, event.arg0, 4 * INPUT_WORDS as u32)
    } else {
        (event.arg0, event.arg1, 4 * OUTPUT_WORDS as u32)
    };
    let gap = late - early - length;
    let borrow = (i64::from(gap as u16) + i64::from(early as u16) + i64::from(length)
        - i64::from(late as u16))
        / 65536;
    row.borrow = F::from_canonical_u32(borrow as u32);
    row.input_first = F::from_bool(input_first);
    let gap_hi = (gap >> 16) as u16;
    row.gap = [F::from_canonical_u16(gap as u16), F::from_canonical_u16(gap_hi)];
    bytes.add_u16_range_check(gap as u16);
    bytes.add_bit_range_check(gap_hi, 15);

    set(&mut row.digest, &digest, bytes);
    row.r.populate(&r, bytes);
    row.s.populate(&s, bytes);
    row.scalar_valid = F::from_bool(scalar_valid);
    row.has_root = F::from_bool(has_root);
    row.success = F::from_bool(status);
    row.public.populate(pubkey, bytes);
    populate_range(&mut row.public_range, pubkey, bytes);

    if !scalar_valid {
        return None;
    }
    let x = Point::field(r);
    let sq = Point::le(x.square());
    let alpha = Point::le(x * x.square() + curves::k256::FieldElement::from_u64(7));
    set(&mut row.root, &root, bytes);
    set(&mut row.r_squared, &sq, bytes);
    set(&mut row.alpha, &alpha, bytes);
    row.root_range.populate(&raw_halves(&root), &raw_halves(&PRIME), bytes);
    row.alpha_inverse = F::from_canonical_u32(alpha.iter().map(|x| u32::from(*x)).sum()).inverse();
    row.root_certs[0].populate(&PRIME, |i| coefficient(&r, &r, i) - digit(&sq, i), bytes);
    row.root_certs[1].populate(
        &PRIME,
        |i| coefficient(&r, &sq, i) + 7 * i64::from(i == 0) - digit(&alpha, i),
        bytes,
    );
    row.root_certs[2].populate(
        &PRIME,
        |i| {
            coefficient(&root, &root, i)
                - if has_root { digit(&alpha, i) } else { 3 * digit(&alpha, i) }
        },
        bytes,
    );

    if !has_root {
        return None;
    }
    row.root_half = F::from_canonical_u8(root[0] / 2);
    bytes.add_bit_range_check(u16::from(root[0] / 2), 7);

    if status {
        let q_sq = Point::le(Point::field(pubkey.x).square());
        set(&mut row.q_squared, &q_sq, bytes);
        row.public_certs[0].populate(
            &PRIME,
            |i| coefficient(&pubkey.x, &pubkey.x, i) - digit(&q_sq, i),
            bytes,
        );
        row.public_certs[1].populate(
            &PRIME,
            |i| {
                coefficient(&pubkey.y, &pubkey.y, i)
                    - coefficient(&pubkey.x, &q_sq, i)
                    - 7 * i64::from(i == 0)
            },
            bytes,
        );
    }

    let short = short_relation(&packed).expect("valid secp256k1 scalars");
    let mags: [[u8; 32]; 4] = short.scalars.map(|s| {
        let mut b = [0; 32];
        b[..16].copy_from_slice(&s.magnitude.to_le_bytes());
        b
    });
    let neg = short.scalars.map(|s| s.negative);
    row.sign = neg.map(F::from_bool);
    for (value, bits) in mags.iter().zip(&mut row.abs_bits) {
        for (i, bit) in bits.iter_mut().enumerate() {
            *bit = F::from_bool((value[i / 8] >> (i % 8)) & 1 != 0);
        }
    }
    let w = short.generator;
    for (i, bit) in row.generator_bits.iter_mut().enumerate() {
        *bit = F::from_bool((w[i / 8] >> (i % 8)) & 1 != 0);
    }
    let [u, v] = short.combinations();
    row.determinant_inverse =
        F::from_canonical_u32(v.iter().map(|x| u32::from(*x)).sum()).inverse();
    for (i, (output, value)) in row.scalar_combinations.iter_mut().zip([u, v]).enumerate() {
        set(output, &value, bytes);
        let sign = |i| if neg[i] { -1 } else { 1 };
        row.scalar_certs[i].populate(
            &ORDER_LE,
            |k| {
                sign(2 * i) * digit(&mags[2 * i], k)
                    + sign(2 * i + 1) * coefficient(&mags[2 * i + 1], &LAMBDA_LE, k)
                    - digit(&value, k)
            },
            bytes,
        );
    }
    let order = raw_halves(&ORDER_LE);
    for (value, proof) in [u, v, w].iter().zip(&mut row.scalar_ranges) {
        proof.populate(&raw_halves(value), &order, bytes);
    }
    row.scalar_certs[2].populate(
        &ORDER_LE,
        |i| coefficient(&r, &u, i) - coefficient(&s, &v, i),
        bytes,
    );
    row.scalar_certs[3].populate(
        &ORDER_LE,
        |i| coefficient(&r, &w, i) - coefficient(&digest, &v, i),
        bytes,
    );

    let x_beta = Point::field(ENDO_LE);
    let original = Point { x: r, y: root, infinity: false };
    let mut table = [Point::INFINITY; BASE_COUNT];
    for i in 0..4 {
        let mut base = if i < 2 { original } else { pubkey };
        let source = base;
        if !base.infinity {
            if i & 1 != 0 {
                base.x = Point::le(x_beta * Point::field(base.x));
                row.phi_certs[i / 2].populate(
                    &PRIME,
                    |k| coefficient(&source.x, &ENDO_LE, k) - digit(&base.x, k),
                    bytes,
                );
            }
            let negate = neg[i] ^ (i >= 2);
            if negate {
                base.y = Point::le(-Point::field(base.y));
            }
            if negate {
                let mut carry = 0u32;
                for (limb, (a, b)) in
                    raw_halves(&source.y).into_iter().zip(raw_halves(&base.y)).enumerate()
                {
                    carry = (u32::from(a) + u32::from(b) + carry) >> 16;
                    if let Some(cell) = row.sign_carries[i].get_mut(limb) {
                        *cell = F::from_canonical_u32(carry);
                    } else {
                        debug_assert_eq!(carry, 0);
                    }
                }
            }
        }
        populate_range(&mut row.base_ranges[i], base, bytes);
        table[1 << i] = base;
    }

    let mut projective = table.map(Point::projective);
    for i in 1usize..BASE_COUNT {
        let parent = i & (i - 1);
        if parent != 0 {
            projective[i] = projective[parent] + projective[i ^ parent];
            table[i] = Point::from_projective(projective[i]);
        }
    }
    let masks: [u8; ROUNDS] = core::array::from_fn(|i| {
        short
            .scalars
            .iter()
            .enumerate()
            .map(|(j, value)| (((value.magnitude >> i) & 1) as u8) << j)
            .sum()
    });
    let mut frequency = [0u16; BASE_COUNT];
    for &mask in &masks {
        frequency[usize::from(mask)] += 1;
    }
    for (&point, out) in table.iter().zip(&mut row.subset) {
        out.populate(point, bytes);
    }
    for (frequency, out) in frequency.into_iter().zip(&mut row.subset_frequency) {
        *out = F::from_canonical_u16(frequency);
        bytes.add_bit_range_check(frequency, 7);
    }
    let generator =
        core::array::from_fn(|i| (0..8).map(|b| ((w[4 * b + i / 8] >> (i % 8)) & 1) << b).sum());
    Some(Witness { step: event.step, table, masks, generator })
}

//! Complete affine addition on authenticated canonical curve points.
use core::{
    borrow::{Borrow, BorrowMut},
    mem::size_of,
};
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use prover_core::ir::air::NativeAirBuilder;
use rv32::byte::ByteRecord;

use super::{
    modular::{at_beta, c, check_bool, coefficient, digit, halves, set, Modular},
    point::{link, point_range, populate_range, Coordinates, LimbRange, Point, PRIME},
    ACCUMULATOR, FIXED_SPEC, GENERATOR, GROUP_POINT, WITH_VARIABLE,
};
use crate::{
    bytes::air::slice_u8_range_precompute_lc,
    gadgets::field::folded::{fold_bytes, folded_product, radix_delta, FoldedModCert},
};
use curves::weierstrass::secp256k1::Secp256k1BaseField as K1;

#[derive(AlignedBorrow, Debug)]
#[repr(C)]
pub(super) struct Unequal<T> {
    select: [T; 16],
    difference: T,
    inverse: T,
}

impl<T: AbstractField> Unequal<T> {
    pub(super) fn eval<AB: NativeAirBuilder<VarMaybeExt = T>>(
        &self,
        b: &mut AB,
        left: &[T; 32],
        right: &[T; 32],
        when: T,
    ) {
        let mut chosen = AB::zero_maybe();
        let mut difference = AB::zero_maybe();
        for ((select, left), right) in self.select.iter().zip(halves(left)).zip(halves(right)) {
            check_bool(b, select.clone());
            chosen = chosen + select.clone();
            difference = difference + select.clone() * (left - right);
        }
        b.assert_eq(chosen, when.clone());
        b.assert_eq(difference, self.difference.clone());
        b.assert_eq(self.difference.clone() * self.inverse.clone(), when);
    }
}

impl<F: Field> Unequal<F> {
    pub(super) fn populate(&mut self, left: &[u8; 32], right: &[u8; 32]) {
        let (i, (&l, &r)) = super::modular::raw_halves(left)
            .iter()
            .zip(&super::modular::raw_halves(right))
            .enumerate()
            .find(|(_, (l, r))| l != r)
            .expect("unequal point coordinates");
        self.select[i] = F::one();
        self.difference = F::from_canonical_u16(l) - F::from_canonical_u16(r);
        self.inverse = self.difference.inverse();
    }
}

#[derive(AlignedBorrow, Debug)]
#[repr(C)]
struct Row<T> {
    active: T,
    step: [T; 2],
    ordinal: T,
    fixed: T,
    nonlast: T,
    round_inverse: T,
    fixed_index: T,
    // left identity, right identity, inverse pair, secant, tangent
    branch: [T; 5],
    left: Coordinates<T>,
    right: Coordinates<T>,
    output: Coordinates<T>,
    distinct: Unequal<T>,
    slope: [T; 32],
    slope_cert: Modular<T>,
    x_cert: FoldedModCert<T, K1>,
    y_cert: FoldedModCert<T, K1>,
    y_top: T,
    range: [LimbRange<T>; 2],
}

pub(super) const WIDTH: usize = size_of::<Row<u8>>();

pub(crate) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let main = b.main().to_vec();
    let r: &Row<AB::VarMaybeExt> = main.as_slice().borrow();
    let active = r.active.clone();
    let one = AB::one_maybe();
    let [left_id, right_id, inverse, ordinary, tangent] = r.branch.clone();
    let finite = inverse.clone() + ordinary.clone() + tangent.clone();
    let regular = ordinary.clone() + tangent.clone();

    let fixed = r.fixed.clone();
    let subset = active.clone() - fixed.clone();
    let tag = || r.step.clone().into_iter().chain([r.ordinal.clone()]);

    for (port, coordinates) in [&r.left, &r.right, &r.output].into_iter().enumerate() {
        link(
            b,
            GROUP_POINT,
            r.step.clone().into_iter().chain([r.ordinal.clone(), c::<AB>(port as u32)]),
            coordinates,
        );
        b.recv(subset.clone());
    }
    super::link(b, FIXED_SPEC, tag().chain([r.fixed_index.clone()]));
    b.recv(fixed.clone());
    super::link(b, GENERATOR, [r.fixed_index.clone()].into_iter().chain(r.right.fields()));
    b.send(fixed.clone());
    link(b, WITH_VARIABLE, tag(), &r.left);
    b.recv(fixed.clone());
    link(
        b,
        ACCUMULATOR,
        r.step.clone().into_iter().chain([r.ordinal.clone() - one.clone()]),
        &r.output,
    );
    b.send(r.nonlast.clone());
    for flag in [&fixed, &subset, &r.nonlast] {
        check_bool(b, flag.clone());
    }
    b.assert_zero(r.nonlast.clone() * (one.clone() - fixed.clone()));
    b.assert_zero(
        fixed.clone() * (r.ordinal.clone() * r.round_inverse.clone() - r.nonlast.clone()),
    );
    let terminal = fixed.clone() - r.nonlast.clone();
    b.assert_zero(terminal.clone() * r.ordinal.clone());
    r.output.zero(b, terminal);

    // The head authenticates all three subset operands byte for byte.
    // On the fixed-base path, the accumulator is already byte-bounded.
    // Only the half-word comb entry and the new accumulator need U8Range.
    for point in [&r.right, &r.output] {
        point.precompute(b);
        for _ in 0..32 {
            b.send(fixed.clone());
        }
    }
    for range in &r.range {
        range.precompute(b);
        LimbRange::<AB::VarMaybeExt>::lookup(b, active.clone());
    }
    slice_u8_range_precompute_lc(b, &r.slope);
    for _ in 0..16 {
        b.send(regular.clone());
    }
    let slope_cert = r.slope_cert.precompute(b, &PRIME);
    for _ in 0..Modular::<AB::VarMaybeExt>::LOOKUPS {
        b.send(regular.clone());
    }
    let x_cert = r.x_cert.precompute(
        b,
        AB::zero_maybe(),
        0,
        15,
        16384,
        AB::from_ef(AB::EF::from_canonical_u32(32)),
    );
    let bias = b.beta_powers()[32].clone();
    let y_cert = r.y_cert.precompute(b, r.y_top.clone(), 1, 15, 12288, bias);
    for _ in 0..94 {
        b.send(regular.clone());
    }
    check_bool(b, r.y_top.clone());

    check_bool(b, active.clone());
    for flag in &r.branch {
        check_bool(b, flag.clone());
    }
    b.assert_eq(r.branch.iter().cloned().sum::<AB::VarMaybeExt>(), active.clone());
    b.assert_zero(left_id.clone() * (r.left.infinity.clone() - one.clone()));
    b.assert_zero(right_id.clone() * r.left.infinity.clone());
    b.assert_zero(right_id.clone() * (r.right.infinity.clone() - one));
    b.assert_zero(finite.clone() * r.left.infinity.clone());
    b.assert_zero(finite * r.right.infinity.clone());
    r.output.equal(b, &r.right, left_id);
    r.output.equal(b, &r.left, right_id);
    r.output.zero(b, inverse.clone());
    b.assert_zero(regular.clone() * r.output.infinity.clone());
    point_range(b, &r.output, &r.range, active);

    // A finite pair with the same x is either a tangent or a pair of negatives.
    let same_x = inverse.clone() + tangent.clone();
    for (left, right) in halves(&r.left.x).into_iter().zip(halves(&r.right.x)) {
        b.assert_zero(same_x.clone() * (left - right));
    }
    for (left, right) in halves(&r.left.y).into_iter().zip(halves(&r.right.y)) {
        b.assert_zero(tangent.clone() * (left - right));
    }
    // Share the inequality witness. Secants separate x, inverses separate y.
    let left = core::array::from_fn(|i| {
        r.left.x[i].clone() * ordinary.clone() + r.left.y[i].clone() * inverse.clone()
    });
    let right = core::array::from_fn(|i| {
        r.right.x[i].clone() * ordinary.clone() + r.right.y[i].clone() * inverse.clone()
    });
    r.distinct.eval(b, &left, &right, ordinary.clone() + inverse.clone());

    let p_x = at_beta::<AB>(b, &r.left.x);
    let p_y = at_beta::<AB>(b, &r.left.y);
    let q_x = at_beta::<AB>(b, &r.right.x);
    let q_y = at_beta::<AB>(b, &r.right.y);
    let slope = at_beta::<AB>(b, &r.slope);
    let two = AB::from_ef(AB::EF::from_canonical_u32(2));
    let three = AB::from_ef(AB::EF::from_canonical_u32(3));
    let secant = (q_x - p_x.clone()) * slope.clone() + p_y.clone() - q_y;
    let doubling = two * p_y * slope - three * p_x.clone() * p_x;
    b.assert_zero_ext(
        secant * ordinary.clone() + doubling * tangent.clone() + slope_cert * regular.clone(),
    );

    let delta = radix_delta(b);
    let px = fold_bytes::<AB>(b, &r.left.x);
    let py = fold_bytes::<AB>(b, &r.left.y);
    let qx = fold_bytes::<AB>(b, &r.right.x);
    let ox = fold_bytes::<AB>(b, &r.output.x);
    let oy = fold_bytes::<AB>(b, &r.output.y);
    let slope = fold_bytes::<AB>(b, &r.slope);
    let x_eq = ox[0].clone() + px[0].clone() + qx[0].clone()
        - folded_product::<AB>(&slope, &slope, &delta);
    let y_eq = oy[0].clone()
        + py[0].clone()
        + folded_product::<AB>(
            &slope,
            &core::array::from_fn(|i| ox[i].clone() - px[i].clone()),
            &delta,
        );
    b.assert_zero_ext((x_eq + x_cert[0].clone() + x_cert[1].clone()) * regular.clone());
    b.assert_zero_ext((y_eq + y_cert[0].clone() + y_cert[1].clone()) * regular);
}

#[derive(Clone, Copy)]
pub(super) enum Phase {
    Subset,
    Fixed { generator: u8 },
}

pub(super) fn populate<F: Field>(
    row: &mut [F],
    step: u32,
    ordinal: u16,
    phase: Phase,
    p: Point,
    q: Point,
    result: Point,
    bytes: &mut impl ByteRecord,
) {
    let r: &mut Row<F> = row.borrow_mut();
    r.active = F::one();
    r.step = [F::from_canonical_u16(step as u16), F::from_canonical_u16((step >> 16) as u16)];
    r.ordinal = F::from_canonical_u16(ordinal);
    if let Phase::Fixed { generator } = phase {
        r.fixed = F::one();
        r.fixed_index = F::from_canonical_u8(generator);
        r.nonlast = F::from_bool(ordinal != 0);
        if ordinal != 0 {
            r.round_inverse = F::from_canonical_u16(ordinal).inverse();
        }
    }
    r.left.write(p);
    if matches!(phase, Phase::Fixed { .. }) {
        r.right.populate(q, bytes);
        r.output.populate(result, bytes);
    } else {
        r.right.write(q);
        r.output.write(result);
    }
    populate_range(&mut r.range, result, bytes);
    let branch = if p.infinity {
        0
    } else if q.infinity {
        1
    } else if p.x != q.x {
        r.distinct.populate(&p.x, &q.x);
        3
    } else if p.y != q.y {
        r.distinct.populate(&p.y, &q.y);
        2
    } else {
        4
    };
    r.branch[branch] = F::one();
    if branch < 3 {
        return;
    }
    let x = Point::field(p.x);
    let y = Point::field(p.y);
    let slope = if branch == 3 {
        (Point::field(q.y) - y) * (Point::field(q.x) - x).invert().unwrap()
    } else {
        let x2 = x.square();
        (x2 + x2 + x2) * (y + y).invert().unwrap()
    };
    let slope = Point::le(slope);
    set(&mut r.slope, &slope, bytes);
    r.slope_cert.populate(
        &PRIME,
        |i| {
            if branch == 3 {
                coefficient(&q.x, &slope, i) - coefficient(&p.x, &slope, i) + digit(&p.y, i)
                    - digit(&q.y, i)
            } else {
                2 * coefficient(&p.y, &slope, i) - 3 * coefficient(&p.x, &p.x, i)
            }
        },
        bytes,
    );
    r.x_cert.populate(
        |i| {
            digit(&result.x, i) + digit(&p.x, i) + digit(&q.x, i)
                - coefficient(&slope, &slope, i)
                - 32 * digit(&PRIME, i)
        },
        0,
        15,
        16384,
        bytes,
    );
    r.y_top = F::from_canonical_u8(r.y_cert.populate(
        |i| {
            digit(&result.y, i) + digit(&p.y, i) + coefficient(&slope, &result.x, i)
                - coefficient(&slope, &p.x, i)
                - digit(&PRIME, i.wrapping_sub(32))
        },
        1,
        15,
        12288,
        bytes,
    ));
}

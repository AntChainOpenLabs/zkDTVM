//! Complete double-and-add row. Ordinary rounds use M=A+B, C=M+A and
//! prove both slopes without storing M.y.
use core::{
    borrow::{Borrow, BorrowMut},
    mem::size_of,
};

use curves::weierstrass::secp256k1::Secp256k1BaseField as K1;
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use prover_core::ir::air::NativeAirBuilder;
use rv64::byte::ByteRecord;

use crate::{
    bytes::air::{bit_range_precompute_lc, slice_u8_range_precompute_lc},
    gadgets::field::folded::{fold_bytes, folded_product, radix_delta, FoldedModCert},
};

use super::{
    group::Unequal,
    modular::{at_beta, c, check_bool, coefficient, digit, halves, raw_halves, set, Modular},
    point::{link, point_range, populate_range, Coordinates, LimbRange, Point, PRIME},
    ACCUMULATOR, FIXED_SPEC, ROUND_SPEC, SUBSET, WITH_VARIABLE,
};

#[derive(AlignedBorrow, Debug)]
#[repr(C)]
struct Row<T> {
    active: T,
    step: [T; 2],
    ordinal: T,
    low_round: T,
    partition: T,
    mask: T,
    generator: T,
    left: Coordinates<T>,
    right: Coordinates<T>,
    output: Coordinates<T>,
    // Left identity, right identity, inverse, distinct x, equal points.
    branch: [T; 5],
    same_intermediate_x: T,
    distinct: Unequal<T>,
    intermediate_distinct: Unequal<T>,
    intermediate_x: [T; 32],
    intermediate_range: LimbRange<T>,
    slopes: [[T; 32]; 2],
    slope_certs: [Modular<T>; 2],
    x_certs: [FoldedModCert<T, K1>; 2],
    y_cert: FoldedModCert<T, K1>,
    y_top: T,
    output_range: [LimbRange<T>; 2],
}

pub(super) const WIDTH: usize = size_of::<Row<u8>>();

#[cfg(test)]
mod tests {
    use super::*;
    use crate::numeric::NumericAir;
    use curves::k256::ProjectivePoint;
    use p3_field::AbstractExtensionField;
    use prover_core::{
        ir::program::{Known, Source},
        protocol::Challenge,
        Chip, KoalaBear as F,
    };

    #[test]
    fn fused_round_checks_tangent_and_cancellation() {
        let chip = Chip::<_, F>::new_terminal(NumericAir::K1Round);
        let program = chip.terminal_program();
        let beta = Challenge::from_base_slice(&[
            F::from_canonical_u32(3),
            F::one(),
            F::zero(),
            F::one(),
            F::zero(),
        ]);
        let g = ProjectivePoint::GENERATOR;
        let p = Point::from_projective(g);
        for (q, tangent, cancel) in [(g, true, false), (-g.double(), false, true)] {
            let mut row = vec![F::zero(); WIDTH];
            let result = Point::from_projective(g.double() + q);
            populate(
                &mut row,
                100,
                1,
                1,
                0,
                p,
                Point::from_projective(q),
                result,
                &mut rv64::byte::ByteCounts::default(),
            );
            let witness: &Row<F> = row.as_slice().borrow();
            assert_eq!(witness.branch[4], F::from_bool(tangent));
            assert_eq!(witness.same_intermediate_x, F::from_bool(cancel));
            let mut values = Vec::new();
            program.evaluate(
                |source| match source {
                    Source::Main(index) => Challenge::from(row[index]),
                    other => panic!("unexpected source {other:?}"),
                },
                |known| match known {
                    Known::Alpha => beta,
                    Known::BetaPower(index) => beta.exp_u64(index as u64),
                    other => panic!("unexpected constant {other:?}"),
                },
                &mut values,
            );
            assert!(program.gates.iter().all(|&id| values[id] == Challenge::zero()));
        }
    }
}

fn equal_value<AB: NativeAirBuilder>(
    b: &mut AB,
    a: &[AB::VarMaybeExt; 32],
    x: &[AB::VarMaybeExt; 32],
    enabled: AB::VarMaybeExt,
) {
    for (left, right) in halves(a).into_iter().zip(halves(x)) {
        b.assert_zero(enabled.clone() * (left - right));
    }
}

pub(crate) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let main = b.main().to_vec();
    let r: &Row<AB::VarMaybeExt> = main.as_slice().borrow();
    let active = r.active.clone();
    let one = AB::one_maybe();
    let [left_id, right_id, inverse, ordinary, tangent] = r.branch.clone();
    let on_both = ordinary.clone() + tangent.clone();
    let first = on_both.clone() + right_id.clone();
    let cancel = r.same_intermediate_x.clone();
    let second = on_both.clone() - cancel.clone();
    let final_slope = right_id.clone() + second.clone();

    let tag = || r.step.clone().into_iter().chain([r.ordinal.clone()]);
    super::link(b, ROUND_SPEC, tag().chain([r.mask.clone(), r.generator.clone()]));
    b.recv(active.clone());
    link(b, ACCUMULATOR, tag(), &r.left);
    b.recv(active.clone());
    link(b, SUBSET, r.step.clone().into_iter().chain([r.mask.clone()]), &r.right);
    b.send(active.clone());
    super::link(b, FIXED_SPEC, tag().chain([r.generator.clone()]));
    b.send(r.low_round.clone());
    link(b, WITH_VARIABLE, tag(), &r.output);
    b.send(r.low_round.clone());
    link(
        b,
        ACCUMULATOR,
        r.step.clone().into_iter().chain([r.ordinal.clone() - one.clone()]),
        &r.output,
    );
    b.send(active.clone() - r.low_round.clone());
    bit_range_precompute_lc(b, r.partition.clone(), c::<AB>(6));
    b.send(active.clone());
    check_bool(b, active.clone());
    check_bool(b, r.low_round.clone());
    check_bool(b, active.clone() - r.low_round.clone());
    b.assert_zero(
        active.clone()
            * (r.partition.clone()
                - r.ordinal.clone()
                - c::<AB>(32) * (c::<AB>(2) * r.low_round.clone() - one.clone())),
    );

    // Both inputs arrive in authenticated byte form, from the accumulator
    // and the call's subset table. Only the new output needs byte ranges.
    r.output.precompute(b);
    for _ in 0..32 {
        b.send(active.clone());
    }
    for range in &r.output_range {
        range.precompute(b);
        LimbRange::<AB::VarMaybeExt>::lookup(b, active.clone());
    }
    point_range(b, &r.output, &r.output_range, active.clone());

    for flag in &r.branch {
        check_bool(b, flag.clone());
    }
    check_bool(b, cancel.clone());
    check_bool(b, second.clone());
    b.assert_eq(r.branch.iter().cloned().sum::<AB::VarMaybeExt>(), active.clone());
    b.assert_zero(left_id.clone() * (r.left.infinity.clone() - one.clone()));
    b.assert_zero((active.clone() - left_id.clone()) * r.left.infinity.clone());
    b.assert_zero(right_id.clone() * (r.right.infinity.clone() - one));
    b.assert_zero((on_both.clone() + inverse.clone()) * r.right.infinity.clone());
    r.output.equal(b, &r.right, left_id);
    r.output.equal(b, &r.left, inverse.clone());
    r.output.zero(b, cancel.clone());
    b.assert_zero(final_slope.clone() * r.output.infinity.clone());

    equal_value(b, &r.left.x, &r.right.x, tangent.clone() + inverse.clone());
    equal_value(b, &r.left.y, &r.right.y, tangent.clone());
    let left = core::array::from_fn(|i| {
        r.left.x[i].clone() * ordinary.clone() + r.left.y[i].clone() * inverse.clone()
    });
    let right = core::array::from_fn(|i| {
        r.right.x[i].clone() * ordinary.clone() + r.right.y[i].clone() * inverse.clone()
    });
    r.distinct.eval(b, &left, &right, ordinary.clone() + inverse);
    equal_value(b, &r.left.x, &r.intermediate_x, cancel);
    r.intermediate_distinct.eval(b, &r.left.x, &r.intermediate_x, second.clone());
    equal_value(b, &r.output.x, &r.intermediate_x, right_id.clone());
    equal_value(b, &r.slopes[0], &r.slopes[1], right_id.clone());

    slice_u8_range_precompute_lc(b, &r.intermediate_x);
    for _ in 0..16 {
        b.send(first.clone());
    }
    r.intermediate_range.precompute(b);
    LimbRange::<AB::VarMaybeExt>::lookup(b, first.clone());
    r.intermediate_range.eval(
        b,
        &halves(&r.intermediate_x),
        &raw_halves(&PRIME).map(AB::VarMaybeExt::from_canonical_u16),
        first.clone(),
    );
    for (slopes, enable) in r.slopes.iter().zip([first.clone(), final_slope.clone()]) {
        slice_u8_range_precompute_lc(b, slopes);
        for _ in 0..16 {
            b.send(enable.clone());
        }
    }

    let slope0 = at_beta::<AB>(b, &r.slopes[0]);
    let slope1 = at_beta::<AB>(b, &r.slopes[1]);
    let px = at_beta::<AB>(b, &r.left.x);
    let py = at_beta::<AB>(b, &r.left.y);
    let qx = at_beta::<AB>(b, &r.right.x);
    let qy = at_beta::<AB>(b, &r.right.y);
    let mx = at_beta::<AB>(b, &r.intermediate_x);
    let two = AB::from_ef(AB::EF::from_canonical_u32(2));
    let three = AB::from_ef(AB::EF::from_canonical_u32(3));
    let d0 = (qx - px.clone()) * slope0.clone() + py.clone() - qy;
    let t0 = two.clone() * py.clone() * slope0.clone() - three * px.clone() * px.clone();
    let s0 = r.slope_certs[0].precompute(b, &PRIME);
    for _ in 0..Modular::<AB::VarMaybeExt>::LOOKUPS {
        b.send(first.clone());
    }
    b.assert_zero_ext(d0 * ordinary + t0 * (right_id.clone() + tangent) + s0 * first.clone());
    let d1 = (mx - px) * (slope0 + slope1) + two * py;
    let s1 = r.slope_certs[1].precompute(b, &PRIME);
    for _ in 0..Modular::<AB::VarMaybeExt>::LOOKUPS {
        b.send(second.clone());
    }
    b.assert_zero_ext((d1 + s1) * second.clone());

    let px = fold_bytes::<AB>(b, &r.left.x);
    let qx = fold_bytes::<AB>(b, &r.right.x);
    let py = fold_bytes::<AB>(b, &r.left.y);
    let mx = fold_bytes::<AB>(b, &r.intermediate_x);
    let ox = fold_bytes::<AB>(b, &r.output.x);
    let oy = fold_bytes::<AB>(b, &r.output.y);
    let [s0, s1] = r.slopes.each_ref().map(|s| fold_bytes::<AB>(b, s));
    let delta = radix_delta(b);
    let x0 = mx[0].clone() + px[0].clone() + qx[0].clone() - folded_product::<AB>(&s0, &s0, &delta)
        + (px[0].clone() - qx[0].clone()) * right_id;
    let x1 = ox[0].clone() + mx[0].clone() + px[0].clone() - folded_product::<AB>(&s1, &s1, &delta);
    for ((equation, enabled), cert) in [(x0, first), (x1, second)].into_iter().zip(&r.x_certs) {
        let [low, high] = cert.precompute(
            b,
            AB::zero_maybe(),
            0,
            15,
            16384,
            AB::from_ef(AB::EF::from_canonical_u32(32)),
        );
        for _ in 0..47 {
            b.send(enabled.clone());
        }
        b.assert_zero_ext((equation + low + high) * enabled);
    }
    let y = oy[0].clone()
        + py[0].clone()
        + folded_product::<AB>(
            &s1,
            &core::array::from_fn(|i| ox[i].clone() - px[i].clone()),
            &delta,
        );
    let bias = b.beta_powers()[32].clone();
    let [low, high] = r.y_cert.precompute(b, r.y_top.clone(), 1, 15, 12288, bias);
    check_bool(b, r.y_top.clone());
    for _ in 0..47 {
        b.send(final_slope.clone());
    }
    b.assert_zero_ext((y + low + high) * final_slope);
}

pub(super) fn populate<F: Field>(
    row: &mut [F],
    step: u32,
    ordinal: u16,
    mask: u8,
    generator: u8,
    p: Point,
    q: Point,
    result: Point,
    bytes: &mut impl ByteRecord,
) {
    let r: &mut Row<F> = row.borrow_mut();
    r.active = F::one();
    r.step = [F::from_canonical_u16(step as u16), F::from_canonical_u16((step >> 16) as u16)];
    r.ordinal = F::from_canonical_u16(ordinal);
    r.low_round = F::from_bool(ordinal < 32);
    let partition = if ordinal < 32 { ordinal + 32 } else { ordinal - 32 };
    r.partition = F::from_canonical_u16(partition);
    bytes.add_bit_range_check(partition, 6);
    r.mask = F::from_canonical_u8(mask);
    r.generator = F::from_canonical_u8(generator);
    r.left.write(p);
    r.right.write(q);
    r.output.populate(result, bytes);
    populate_range(&mut r.output_range, result, bytes);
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
    if branch == 0 || branch == 2 {
        return;
    }

    let (x, y) = (Point::field(p.x), Point::field(p.y));
    let q_x = if branch == 1 { x } else { Point::field(q.x) };
    let s0 = if branch == 3 {
        (Point::field(q.y) - y) * (q_x - x).invert().unwrap()
    } else {
        let x2 = x.square();
        (x2 + x2 + x2) * (y + y).invert().unwrap()
    };
    let mx = s0.square() - x - q_x;
    let mx_bytes = Point::le(mx);
    let slope0 = Point::le(s0);
    set(&mut r.intermediate_x, &mx_bytes, bytes);
    r.intermediate_range.populate(&raw_halves(&mx_bytes), &raw_halves(&PRIME), bytes);
    set(&mut r.slopes[0], &slope0, bytes);
    r.slope_certs[0].populate(
        &PRIME,
        |i| {
            if branch == 3 {
                coefficient(&q.x, &slope0, i) - coefficient(&p.x, &slope0, i) + digit(&p.y, i)
                    - digit(&q.y, i)
            } else {
                2 * coefficient(&p.y, &slope0, i) - 3 * coefficient(&p.x, &p.x, i)
            }
        },
        bytes,
    );
    r.x_certs[0].populate(
        |i| {
            digit(&mx_bytes, i) + digit(&p.x, i) + digit(if branch == 1 { &p.x } else { &q.x }, i)
                - coefficient(&slope0, &slope0, i)
                - 32 * digit(&PRIME, i)
        },
        0,
        15,
        16384,
        bytes,
    );

    let slope1 = if branch == 1 {
        slope0
    } else if mx_bytes == p.x {
        assert!(result.infinity);
        r.same_intermediate_x = F::one();
        return;
    } else {
        r.intermediate_distinct.populate(&p.x, &mx_bytes);
        // Negate the product at magnitude one. The sum y + y has magnitude two.
        let twice_y_over_dx = (y + y) * (mx - x).invert().unwrap();
        let slope1 = Point::le(-twice_y_over_dx - s0);
        r.slope_certs[1].populate(
            &PRIME,
            |i| {
                coefficient(&mx_bytes, &slope0, i) - coefficient(&p.x, &slope0, i)
                    + coefficient(&mx_bytes, &slope1, i)
                    - coefficient(&p.x, &slope1, i)
                    + 2 * digit(&p.y, i)
            },
            bytes,
        );
        r.x_certs[1].populate(
            |i| {
                digit(&result.x, i) + digit(&p.x, i) + digit(&mx_bytes, i)
                    - coefficient(&slope1, &slope1, i)
                    - 32 * digit(&PRIME, i)
            },
            0,
            15,
            16384,
            bytes,
        );
        slope1
    };
    set(&mut r.slopes[1], &slope1, bytes);
    r.y_top = F::from_canonical_u8(r.y_cert.populate(
        |i| {
            digit(&result.y, i) + digit(&p.y, i) + coefficient(&slope1, &result.x, i)
                - coefficient(&slope1, &p.x, i)
                - digit(&PRIME, i.wrapping_sub(32))
        },
        1,
        15,
        12288,
        bytes,
    ));
}

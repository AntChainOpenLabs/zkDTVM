mod support;
use blake3_air::{byte::XorByteBuses, sampler::*};
use core::borrow::{Borrow, BorrowMut};
use p3_field::{AbstractField, PrimeField32};
use prover_core::ir::{air::NativeAir, symbolic::SymbolicAirBuilder};
use support::{sample_check, F};
const B: SamplerBuses =
    SamplerBuses { xor: XorByteBuses { kind: 64, indices: [16, 17, 18] }, mask: 21 };

#[test]
fn raw_bits_and_field_acceptance_cover_exact_boundaries() {
    for raw in [
        0,
        1,
        255,
        256,
        F::ORDER_U32 - 1,
        F::ORDER_U32,
        F::ORDER_U32 + 1,
        0x7fffffff,
        0x80000000,
        0xff000000,
        u32::MAX,
    ] {
        let row = sample_row::<F>(raw, None);
        assert_eq!(sample_check(&row, B), 0, "field {raw:x}");
        let q: &SampleCols<F> = row.as_slice().borrow();
        assert_eq!(q.reject, F::from_bool(raw & 0x7fffffff >= F::ORDER_U32));
        for bits in 0..=30 {
            let row = sample_row::<F>(raw, Some(bits));
            assert_eq!(sample_check(&row, B), 0, "bits {raw:x} {bits}");
            let q: &SampleCols<F> = row.as_slice().borrow();
            assert_eq!(q.reject, F::zero());
            assert_eq!(q.value.as_canonical_u32(), raw & ((1 << bits) - 1));
        }
    }
    for raw in [F::ORDER_U32 - 1, F::ORDER_U32, 0x7fffffff, 0x80000000] {
        let mut row = sample_row::<F>(raw, None);
        let q: &mut SampleCols<F> = row.as_mut_slice().borrow_mut();
        q.raw_reject = F::one() - q.raw_reject;
        q.reject = q.raw_reject;
        assert!(sample_check(&row, B) > 0, "wrong classification {raw:x}");
    }
    // Moving a bit from an earlier byte to a later one preserves the total
    // bit count, but must fail the low-bit prefix constraint.
    let mut row = sample_row::<F>(u32::MAX, Some(16));
    let q: &mut SampleCols<F> = row.as_mut_slice().borrow_mut();
    q.byte_bits[0] = F::from_canonical_u32(7);
    q.masked[0] = F::from_canonical_u32(127);
    q.byte_bits[2] = F::one();
    q.masked[2] = F::one();
    q.value = F::from_canonical_u32(0x1ff7f);
    assert!(sample_check(&row, B) > 0);
}

#[test]
fn four_byte_sampler_has_no_bit_decomposition() {
    let air = BlakeSampleAir { buses: B };
    let mut b = SymbolicAirBuilder::<F>::new_empty();
    b.with_main_width(SAMPLE_WIDTH);
    b.width_max_beta_power(5);
    air.build(&mut b);
    assert_eq!(SAMPLE_WIDTH, 20);
    assert_eq!(b.lookup_infos.len(), 5);
    assert_eq!(b.get_max_degree(), 3);
    let table = mask_fixed_trace::<F>();
    assert_eq!(table.values.len(), 4096 * 4);
}

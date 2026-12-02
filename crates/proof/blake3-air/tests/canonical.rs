mod support;
use blake3_air::{byte::XorByteBuses, canonical::*};
use core::borrow::{Borrow, BorrowMut};
use p3_air::BaseAir;
use p3_field::{AbstractField, Field, PrimeField32};
use prover_core::ir::{
    air::{NativeAir, NativeAirBuilder},
    symbolic::SymbolicAirBuilder,
};
use support::{lookup_check, F};
const BUSES: XorByteBuses = XorByteBuses { kind: 64, indices: [91, 92, 93] };
const AIR: CanonicalFieldAir = CanonicalFieldAir { xor_buses: BUSES };

struct BytesAir;
impl BaseAir<F> for BytesAir {
    fn width(&self) -> usize {
        5
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for BytesAir {
    fn width(&self) -> usize {
        5
    }
    fn required_max_beta_power(&self) -> usize {
        5
    }
    fn build(&self, b: &mut AB) {
        let q: CanonicalBytesCols<AB::VarMaybeExt> =
            <[_] as Borrow<CanonicalBytesCols<AB::VarMaybeExt>>>::borrow(b.main()).clone();
        precompute_canonical_bytes(b, &q.bytes, BUSES);
        eval_canonical_bytes(b, &q.bytes, q.high_inverse);
        for _ in 0..4 {
            b.recv(AB::one_maybe());
        }
    }
}

#[test]
fn derived_byte_value_preserves_membership_and_canonical_boundary() {
    for value in [0, 1, 255, 256, 65535, 65536, 0x00ffffff, 0x01000000, F::ORDER_U32 - 1] {
        let mut row = vec![F::zero(); 5];
        let q: &mut CanonicalBytesCols<F> = row.as_mut_slice().borrow_mut();
        q.populate(F::from_canonical_u32(value));
        assert_eq!(q.value(), F::from_canonical_u32(value));
        assert_eq!(lookup_check(&BytesAir, &row, &[], BUSES).0, 0);
    }
    for raw in [F::ORDER_U32, F::ORDER_U32 + 1, 0x7fffffff, 0x80000000, 0xffffffff] {
        let mut row = vec![F::zero(); 5];
        let q: &mut CanonicalBytesCols<F> = row.as_mut_slice().borrow_mut();
        q.bytes = raw.to_le_bytes().map(F::from_canonical_u8);
        q.high_inverse =
            (q.bytes[3] - F::from_canonical_u32(127)).try_inverse().unwrap_or(F::zero());
        assert!(lookup_check(&BytesAir, &row, &[], BUSES).0 > 0, "alias {raw:x}");
    }
    let mut row = vec![F::zero(); 5];
    let q: &mut CanonicalBytesCols<F> = row.as_mut_slice().borrow_mut();
    q.bytes[0] = F::from_canonical_u32(256);
    q.high_inverse = (-F::from_canonical_u32(127)).inverse();
    assert!(lookup_check(&BytesAir, &row, &[], BUSES).0 > 0);
}

#[test]
fn canonical_boundaries_and_modular_aliases() {
    for value in
        [0, 1, 255, 256, 65535, 65536, 0x00ffffff, 0x01000000, 0x7effffff, F::ORDER_U32 - 1]
    {
        let row = canonical_field_row(F::from_canonical_u32(value));
        assert_eq!(lookup_check(&AIR, &row, &[], BUSES).0, 0, "{value:x}");
    }
    // Recompute the modular field value and inverse for forged byte encodings.
    // This targets canonicality, rather than merely breaking recomposition.
    for raw in [F::ORDER_U32, F::ORDER_U32 + 1, 0x7fffffff, 0x80000000, 0xffffffff] {
        let mut row = canonical_field_row(F::from_wrapped_u32(raw));
        let q: &mut CanonicalFieldCols<F> = row.as_mut_slice().borrow_mut();
        q.bytes = raw.to_le_bytes().map(F::from_canonical_u8);
        q.high_inverse =
            (q.bytes[3] - F::from_canonical_u32(127)).try_inverse().unwrap_or(F::zero());
        assert!(lookup_check(&AIR, &row, &[], BUSES).0 > 0, "alias {raw:x}");
    }
    // Correct modular recomposition with a non-byte low limb still fails.
    let mut row = canonical_field_row(F::from_canonical_u32(256));
    let q: &mut CanonicalFieldCols<F> = row.as_mut_slice().borrow_mut();
    q.bytes = [F::from_canonical_u32(256), F::zero(), F::zero(), F::zero()];
    assert!(lookup_check(&AIR, &row, &[], BUSES).0 > 0);
}

#[test]
fn canonical_cost_is_six_columns_four_lookups_degree_three() {
    let mut b = SymbolicAirBuilder::<F>::new_empty();
    b.with_main_width(CANONICAL_FIELD_WIDTH);
    b.width_max_beta_power(5);
    AIR.build(&mut b);
    assert_eq!(CANONICAL_FIELD_WIDTH, 6);
    assert_eq!(b.gate.len(), 2);
    assert_eq!(b.lookup_infos.len(), 4);
    assert_eq!(b.get_max_degree(), 3);
}

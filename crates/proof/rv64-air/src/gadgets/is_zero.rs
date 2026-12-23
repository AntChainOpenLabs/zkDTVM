//! An operation to check if the input is 0.
//!
//! This is guaranteed to return 1 if and only if the input is 0.
//!
//! The idea is that 1 - input * inverse is exactly the boolean value indicating whether the input
//! is 0.
use derive::AlignedBorrow;
use p3_field::Field;
use prover_core::ir::air::NativeAirBuilder;

/// A set of columns needed to compute whether the given word is 0.
#[derive(AlignedBorrow, Default, Debug, Clone, Copy)]
#[repr(C)]
pub struct IsZeroOperation<T> {
    /// The inverse of the input.
    pub inverse: T,

    /// Result indicating whether the input is 0. This equals `inverse * input == 0`.
    pub result: T,
}

impl<F: Field> IsZeroOperation<F> {
    pub fn populate(&mut self, a: u32) -> u32 {
        self.populate_from_field_element(F::from_canonical_u32(a))
    }

    pub fn populate_from_field_element(&mut self, a: F) -> u32 {
        if a == F::zero() {
            self.inverse = F::zero();
            self.result = F::one();
        } else {
            self.inverse = a.inverse();
            self.result = F::zero();
        }
        let prod = self.inverse * a;
        debug_assert!(prod == F::one() || prod == F::zero());
        (a == F::zero()) as u32
    }
}

pub fn is_zero_op_gate_constraints<AB: prover_core::ir::air::NativeAirBuilder>(
    builder: &mut AB,
    a: AB::VarMaybeExt,
    inverse: AB::VarMaybeExt,
    result: AB::VarMaybeExt,
    is_real: AB::VarMaybeExt,
) {
    let one = AB::one_maybe();
    let is_zero = one.clone() - inverse * a.clone();
    builder.when(is_real.clone()).assert_zero(is_zero - result.clone());
    builder.when(is_real.clone()).assert_zero(result.clone() * (one - result.clone()));
    builder.when(is_real).when(result).assert_zero(a);
}

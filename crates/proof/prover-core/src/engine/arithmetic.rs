//! Arithmetic shared by native verifiers and their constrained replay.
use p3_field::{AbstractField, Field};

pub trait VerifierArithmetic: AbstractField + Copy {
    /// A replay expression may elide only a statically known zero. It must not
    /// choose its circuit from a witness's numerical value.
    fn known_zero(self) -> bool;
}

impl<E: Field> VerifierArithmetic for E {
    fn known_zero(self) -> bool {
        self.is_zero()
    }
}

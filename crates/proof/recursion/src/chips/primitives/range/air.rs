use crate::chips::RecursionAirRows;
use ::protocol::chip::ChipIdentity;
use core::borrow::Borrow;

use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field};
use prover_core::{
    engine::trace::CompressedMatrix,
    ir::air::{AirSchema, NativeAir, NativeAirBuilder},
};

use crate::{
    chips::primitives::{
        bus::{RangeCheckerBus, RangeCheckerBusMessage},
        range::trace::RangeCheckerTraceGenerator,
    },
    dsl::system::RecursionRecord,
    seal::config::F,
};

#[repr(C)]
#[derive(AlignedBorrow, Debug, Clone)]
pub struct RangeCheckerCols<T, const NUM_BITS: usize> {
    pub value: T,
    pub bits: [T; NUM_BITS],
    pub mult: T,
}

#[derive(Debug, Clone, Copy)]
pub struct RangeCheckerAir<const NUM_BITS: usize> {
    pub bus: RangeCheckerBus,
}

impl<const NUM_BITS: usize> RangeCheckerAir<NUM_BITS> {
    pub const fn new(bus: RangeCheckerBus) -> Self {
        Self { bus }
    }
}

impl<Fld: Field, const NUM_BITS: usize> BaseAir<Fld> for RangeCheckerAir<NUM_BITS> {
    fn width(&self) -> usize {
        RangeCheckerCols::<Fld, NUM_BITS>::width()
    }
}

impl<AB, const NUM_BITS: usize> NativeAir<AB> for RangeCheckerAir<NUM_BITS>
where
    AB: NativeAirBuilder,
{
    fn width(&self) -> usize {
        RangeCheckerCols::<AB::F, NUM_BITS>::width()
    }

    fn required_max_beta_power(&self) -> usize {
        self.bus.required_max_beta_power_floor()
    }

    fn build(&self, builder: &mut AB) {
        let main = builder.main().to_vec();
        let local: &RangeCheckerCols<AB::VarMaybeExt, NUM_BITS> = main.as_slice().borrow();
        let denominator = self.bus.denominator(
            builder,
            RangeCheckerBusMessage {
                value: local.value.clone(),
                max_bits: AB::VarMaybeExt::from(AB::F::from_canonical_usize(NUM_BITS)),
            },
        );
        builder.retain_precomputed(denominator);
        builder.send(local.mult.clone());

        let mut reconstructed = AB::zero_maybe();
        let mut power_of_two = AB::one_maybe();
        for bit in &local.bits {
            builder.assert_zero(bit.clone() * (bit.clone() - AB::one_maybe()));
            reconstructed = reconstructed + bit.clone() * power_of_two.clone();
            power_of_two = power_of_two * AB::VarMaybeExt::from(AB::F::two());
        }
        builder.assert_eq(local.value.clone(), reconstructed);
    }
}

impl<const NUM_BITS: usize> AirSchema<F> for RangeCheckerAir<NUM_BITS> {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Range(NUM_BITS)
    }
}

impl RecursionAirRows for RangeCheckerAir<8> {
    fn num_rows(&self, input: &RecursionRecord) -> Option<usize> {
        Some(RangeCheckerTraceGenerator::trace_height(&input.range))
    }

    fn generate_trace(&self, input: &RecursionRecord) -> CompressedMatrix<F> {
        RangeCheckerTraceGenerator::generate_trace_compressed_from_pool(&input.range)
    }

    fn included(&self, record: &RecursionRecord) -> bool {
        record.range.counts().next().is_some()
    }
}

#[cfg(test)]
mod tests {
    use crate::{
        chips::primitives::{bus::RangeCheckerBus, range::*},
        seal::config::F,
    };

    #[test]
    fn symbolic_analysis() {
        let air = RangeCheckerAir::<7>::new(RangeCheckerBus::new());
        let compiled = std::sync::Arc::new(prover_core::CompiledAir::<F>::new(&air, false));
        let chip = prover_core::Chip::from_compiled(air, compiled, Some(3));
        assert_eq!(chip.num_lookup(), 1);
        assert_eq!(chip.beta_power_count(), 14);
        assert_eq!(chip.degree, 3);

        let air = RangeCheckerAir::<8>::new(RangeCheckerBus::new());
        let compiled = std::sync::Arc::new(prover_core::CompiledAir::<F>::new(&air, false));
        let chip = prover_core::Chip::from_compiled(air, compiled, Some(3));
        assert_eq!(chip.num_lookup(), 1);
        assert_eq!(chip.beta_power_count(), 14);
        assert_eq!(chip.degree, 3);
    }
}

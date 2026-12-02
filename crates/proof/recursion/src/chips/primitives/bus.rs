use derive::AlignedBorrow;
use prover_core::ir::air::NativeAirBuilder;

use crate::chips::{
    interaction_full_air::RecursionNativeAirBus, interaction_registry::RANGE_CHECKER_SCHEMA,
};

#[repr(C)]
#[derive(AlignedBorrow, Debug, Clone)]
pub struct RangeCheckerBusMessage<T> {
    pub value: T,
    pub max_bits: T,
}

impl<T> RangeCheckerBusMessage<T> {
    pub fn into_payload(self) -> [T; 2] {
        [self.value, self.max_bits]
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RangeCheckerBus {
    bus: RecursionNativeAirBus,
}

impl RangeCheckerBus {
    pub const fn new() -> Self {
        Self { bus: RecursionNativeAirBus::new(RANGE_CHECKER_SCHEMA) }
    }

    pub(crate) fn check_byte<AB: NativeAirBuilder>(
        builder: &mut AB,
        value: AB::VarMaybeExt,
        active: AB::VarMaybeExt,
    ) {
        use p3_field::AbstractField;
        let max_bits = AB::VarMaybeExt::from(AB::F::from_canonical_u8(8));
        let denominator =
            Self::new().denominator(builder, RangeCheckerBusMessage { value, max_bits });
        builder.retain_precomputed(denominator);
        builder.recv(active);
    }

    pub const fn required_max_beta_power_floor(&self) -> usize {
        self.bus.required_max_beta_power_floor()
    }

    pub fn denominator<AB>(
        &self,
        builder: &AB,
        message: RangeCheckerBusMessage<AB::VarMaybeExt>,
    ) -> AB::VarExt
    where
        AB: NativeAirBuilder,
    {
        self.bus.denominator(builder, message.into_payload())
    }
}

impl Default for RangeCheckerBus {
    fn default() -> Self {
        Self::new()
    }
}

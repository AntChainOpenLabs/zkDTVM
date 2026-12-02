use crate::chips::interaction_full_air::RecursionNativeAirBus;
use prover_core::ir::air::NativeAirBuilder;

/// Native BLAKE event identity: Observe=0, Field=1, Bits=2.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TranscriptEventBus {
    bus: RecursionNativeAirBus,
}
impl TranscriptEventBus {
    pub const fn new() -> Self {
        Self {
            bus: RecursionNativeAirBus::new(
                crate::chips::interaction_registry::BLAKE_TRANSCRIPT_EVENT_SCHEMA,
            ),
        }
    }
    pub fn denominator<AB: NativeAirBuilder>(
        &self,
        b: &AB,
        proof: AB::VarMaybeExt,
        tidx: AB::VarMaybeExt,
        kind: AB::VarMaybeExt,
        value: AB::VarMaybeExt,
    ) -> AB::VarExt {
        self.event(b, proof, tidx, kind, AB::zero_maybe(), value)
    }
    pub fn event<AB: NativeAirBuilder>(
        &self,
        b: &AB,
        proof: AB::VarMaybeExt,
        tidx: AB::VarMaybeExt,
        kind: AB::VarMaybeExt,
        bits: AB::VarMaybeExt,
        value: AB::VarMaybeExt,
    ) -> AB::VarExt {
        self.bus.denominator_for_proof(b, proof, [tidx, kind, bits, value])
    }
}
impl Default for TranscriptEventBus {
    fn default() -> Self {
        Self::new()
    }
}

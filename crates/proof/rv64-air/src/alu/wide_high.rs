//! Constraint specification
//! Each active lane receives the step and upper two result limbs from CpuFull
//! on the WideHigh relation. Both limbs require a 16-bit range lookup.
//! Inactive lanes contribute neither a receipt nor a range request.

use super::*;
use ::protocol::{
    bus::{BusTuple, EffectTuple},
    chip::{ChipIdentity, HartChip},
};
pub const NAME: &str = HartChip::WideHigh.name();
pub const LOG_CAPACITY: usize = 21;
pub const LANES: usize = prover_core::schema::manifest::profile::Profile::WideHigh.lanes();
pub const WIDTH: usize = LANES * 5;
pub fn storage_widths() -> Vec<u8> {
    [1, 2, 2, 2, 2].repeat(LANES)
}

/// Replay packs the execution step below the upper half of the result.
pub fn lane(event: u64, bytes: &mut impl ByteRecord) -> [Val; 5] {
    let [lo, hi] = step_limbs(event as u32);
    let high = [(event >> 32) as u16, (event >> 48) as u16];
    bytes.add_u16_range_checks(&high);
    [Val::one(), lo, hi, Val::from_canonical_u16(high[0]), Val::from_canonical_u16(high[1])]
}

#[derive(Copy, Clone, Debug, Default)]
pub struct Air;
impl<F: Field> BaseAir<F> for Air {
    fn width(&self) -> usize {
        WIDTH
    }
}
impl<AB: NativeAirBuilder> NativeAir<AB> for Air {
    fn width(&self) -> usize {
        WIDTH
    }
    fn required_max_beta_power(&self) -> usize {
        crate::cpu::EFFECT_WIDTH + 3
    }
    fn build(&self, b: &mut AB) {
        let cols = b.main().to_vec();
        for lane in cols.chunks_exact(5) {
            let active = lane[0].clone();
            let mut payload: [_; 13] = core::array::from_fn(|_| AB::zero_maybe());
            payload[..2].clone_from_slice(&lane[3..5]);
            let step = [lane[1].clone(), lane[2].clone()];
            b.request_lookup(
                c::<AB>(crate::relations::Relation::WideHigh as u32),
                EffectTuple { step, payload }.fields(),
                active.clone(),
                false,
            );
            for limb in &lane[3..5] {
                let z = AB::zero_maybe();
                let denom = b.lookup_denominator(
                    byte_kind::<AB>(),
                    [c::<AB>(ByteOpcode::U16Range as u32), limb.clone(), z.clone(), z.clone(), z],
                );
                b.byte_lookup_opcodes(denom, &[ByteOpcode::U16Range], active.clone(), true);
            }
            b.assert_zero(active.clone() * (active - AB::one_maybe()));
        }
    }
}
impl AirSchema<Val> for Air {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Hart(HartChip::WideHigh)
    }
    fn native_lookup_keys(&self) -> bool {
        true
    }
    fn max_trace_log_height(&self) -> usize {
        LOG_CAPACITY
    }
}

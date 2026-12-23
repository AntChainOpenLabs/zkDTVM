//! Physical consecutive-range statements for the native CPU protocol.

use crate::{
    protocol::{hash::BlakePurpose, Challenge, Val},
    schema::{
        manifest::tree::{Digest, Hasher},
        summary::{Encoder, NativeEncoder},
    },
};
use ::protocol::interaction::native_request::NATIVE_RELATION_BUDGETS;
pub use ::protocol::pins::LOCAL_LOOKUP_POW_BITS;
use p3_field::{AbstractField, PrimeField32};
use serde::{Deserialize, Serialize};

pub const VERSION: u16 = 2;
pub const MAX_BYTE_DEMAND: u64 = Val::ORDER_U32 as u64 - 1;
/// Disjoint RequestByte opcode classes. Since opcode is an explicit lookup key
/// field (and BitVec uses a distinct InteractionKind), sends in different
/// classes can never target the same dictionary entry and cannot sum to `p`.
pub const BYTE_DEMAND_CLASSES: usize = 5;
pub const MAX_BYTE_SCOPES: usize = 31;
pub const BYTE_BUDGETS: usize = BYTE_DEMAND_CLASSES + MAX_BYTE_SCOPES - 1;
pub const ALL_BYTE_DEMAND_MASK: u8 = (1u8 << BYTE_DEMAND_CLASSES) - 1;

pub const fn byte_opcode_class(op: ::protocol::interaction::ByteOpcode) -> usize {
    use ::protocol::interaction::ByteOpcode::*;
    match op {
        U16Range => 0,
        U8Range => 1,
        BitRange | MSB | BitVec => 2,
        XOR => 3,
        AND | OR | ShrCarry | XorSplit1 | XorSplit2 | XorSplit3 | XorSplit4 | XorSplit5
        | XorSplit6 | XorSplit7 | KeccakChi => 4,
    }
}

pub fn byte_opcode_mask(opcodes: &[::protocol::interaction::ByteOpcode]) -> u8 {
    opcodes.iter().fold(0u8, |mask, &op| mask | (1u8 << byte_opcode_class(op)))
}
pub const NATIVE_POW_BITS: usize = 23;
/// Maximum fingerprint degree of a native original (the Input link is widest).
pub const MAX_NATIVE_KEY_DEGREE: usize = 71;
/// Maximum degree in beta of a gate on a trusted native original.
pub const MAX_NATIVE_GATE_DEGREE: usize = 95;
/// Request pole cap derived with unique decoding, 23-bit lookup grinding and
/// a conservative key degree of 256. Preparation enforces degree 71.
pub const MAX_NATIVE_POLES: u64 = 64_042_896_400;
/// A `SortedRam` boundary stores three address limbs, two step limbs, a site
/// and four limbs for the cell value after the last effect.
pub const MEMORY_END_WIDTH: usize = 10;
pub const INPUT_END_WIDTH: usize = 37;

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Presence<B> {
    pub execution: B,
    pub memory: B,
    pub input: B,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Ends<B> {
    pub before: Vec<B>,
    pub after: Vec<B>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Selected<I> {
    pub blocks: I,
    pub first: I,
    pub last: I,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Execution<I, B> {
    pub start_pc: I,
    pub end_pc: I,
    pub start_step: I,
    pub end_step: I,
    pub steps: I,
    pub start_micro: B,
    pub end_micro: B,
    pub initial_rf: Digest<B>,
    pub final_rf: Digest<B>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Summary<I = u64, B = Val, S = [Challenge; crate::engine::auxiliary::NATIVE_FINGERPRINTS]>
{
    pub start: I,
    pub count: I,
    pub total: I,
    pub root: Digest<B>,
    pub presence: Presence<B>,
    pub sigma: S,
    /// Five per-class populations for scope zero, then one population per additional scope.
    #[serde(with = "byte_budgets")]
    pub byte_demand: [I; BYTE_BUDGETS],
    pub lookup_poles: I,
    pub input_global_sites: I,
    pub relation_sites: [I; NATIVE_RELATION_BUDGETS],
    pub execution: Execution<I, B>,
    pub memory: Ends<B>,
    pub input: Ends<B>,
    pub input_required: I,
    pub input_actual: I,
    pub selected: [Selected<I>; 2],
}
impl<I, B, S> Summary<I, B, S> {
    pub fn with_sigma<T>(self, sigma: T) -> Summary<I, B, T> {
        let Self {
            start,
            count,
            total,
            root,
            presence,
            byte_demand,
            lookup_poles,
            input_global_sites,
            relation_sites,
            execution,
            memory,
            input,
            input_required,
            input_actual,
            selected,
            ..
        } = self;
        Summary {
            start,
            count,
            total,
            root,
            presence,
            sigma,
            byte_demand,
            lookup_poles,
            input_global_sites,
            relation_sites,
            execution,
            memory,
            input,
            input_required,
            input_actual,
            selected,
        }
    }
}
impl<I, B, E> Summary<I, B, [E; crate::engine::auxiliary::NATIVE_FINGERPRINTS]> {
    pub fn words<T: AbstractField>(
        &self,
        encoder: &mut impl Encoder<I, B, E, T>,
    ) -> Result<Vec<T>, &'static str> {
        if self.memory.before.len() != MEMORY_END_WIDTH
            || self.memory.after.len() != MEMORY_END_WIDTH
            || self.input.before.len() != INPUT_END_WIDTH
            || self.input.after.len() != INPUT_END_WIDTH
        {
            return Err("physical summary carry widths");
        }
        let mut words = vec![T::from_canonical_u16(0x5052), T::from_canonical_u16(VERSION)];
        let [start, ..] = encoder.integer(&self.start);
        let [count, ..] = encoder.integer(&self.count);
        let [total, ..] = encoder.integer(&self.total);
        words.extend([start, count, total]);
        for value in &self.root {
            words.push(encoder.digest_limb(value)?);
        }
        for present in [&self.presence.execution, &self.presence.memory, &self.presence.input] {
            let [present, _] = encoder.base(present)?;
            words.push(present);
        }
        for sigma in &self.sigma {
            words.extend(encoder.extension(sigma)?.into_iter().flatten());
        }
        for demand in &self.byte_demand {
            let [lo, mid, hi, _] = encoder.integer(demand);
            words.extend([lo, mid, hi]);
        }
        let [lp0, lp1, lp2, _] = encoder.integer(&self.lookup_poles);
        words.extend([lp0, lp1, lp2]);
        for count in core::iter::once(&self.input_global_sites).chain(&self.relation_sites) {
            let [lo, mid, hi, _] = encoder.integer(count);
            words.extend([lo, mid, hi]);
        }
        for value in [
            &self.execution.start_pc,
            &self.execution.end_pc,
            &self.execution.start_step,
            &self.execution.end_step,
            &self.execution.steps,
        ] {
            let [lo, hi, ..] = encoder.integer(value);
            words.extend([lo, hi]);
        }
        for micro in [&self.execution.start_micro, &self.execution.end_micro] {
            let [m, _] = encoder.base(micro)?;
            words.push(m);
        }
        for value in self.execution.initial_rf.iter().chain(&self.execution.final_rf) {
            words.push(encoder.digest_limb(value)?);
        }
        for value in self.memory.before.iter().chain(&self.memory.after) {
            words.push(encoder.digest_limb(value)?);
        }
        for value in self.input.before.iter().chain(&self.input.after) {
            words.extend(encoder.base(value)?);
        }
        for value in [&self.input_required, &self.input_actual] {
            words.extend(encoder.integer(value));
        }
        for selected in &self.selected {
            for value in [&selected.blocks, &selected.first, &selected.last] {
                words.extend(encoder.integer(value));
            }
        }
        Ok(words)
    }
}
impl Summary {
    pub fn digest(&self) -> Result<Digest, &'static str> {
        crate::schema::manifest::tree::NativeHasher
            .hash(BlakePurpose::ManifestNode, &self.words(&mut NativeEncoder)?)
    }
}

mod byte_budgets {
    use super::BYTE_BUDGETS;
    use serde::{de::Error, Deserialize, Deserializer, Serialize, Serializer};

    pub fn serialize<I: Serialize, S: Serializer>(
        budgets: &[I; BYTE_BUDGETS],
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        budgets.as_slice().serialize(serializer)
    }

    pub fn deserialize<'de, I: Deserialize<'de>, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<[I; BYTE_BUDGETS], D::Error> {
        Vec::deserialize(deserializer)?
            .try_into()
            .map_err(|_| D::Error::custom("physical summary Byte budget width"))
    }
}

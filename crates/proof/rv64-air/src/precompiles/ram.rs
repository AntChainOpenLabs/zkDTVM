//! Bind arithmetic operands to the chronological RAM ledger.

use derive::AlignedBorrow;
use p3_field::AbstractField;
use prover_core::{ir::air::NativeAirBuilder, Word};

#[derive(AlignedBorrow, Default, Debug, Clone, Copy)]
#[repr(C)]
pub struct ReadWord<T> {
    pub access: Word<T>,
}

impl<F: AbstractField> ReadWord<F> {
    pub(crate) fn populate_state(&mut self, value: u32) {
        self.access = value.into();
    }
}

#[derive(AlignedBorrow, Default, Debug, Clone, Copy)]
#[repr(C)]
pub struct RamSlot<T> {
    pub prev_value: Word<T>,
    pub access: Word<T>,
}

impl<F: AbstractField> RamSlot<F> {
    pub(crate) fn populate_state(&mut self, before: u32, after: u32) {
        self.prev_value = before.into();
        self.access = after.into();
    }
}

#[derive(AlignedBorrow, Default, Debug, Clone, Copy)]
#[repr(C)]
pub struct CompactReadWord<T>(pub [T; 2]);

#[derive(AlignedBorrow, Default, Debug, Clone, Copy)]
#[repr(C)]
pub struct CompactRamSlot<T> {
    pub prev: [T; 2],
    pub after: [T; 2],
}

#[derive(AlignedBorrow, Default, Debug, Clone, Copy)]
#[repr(C)]
pub struct HalfWriteSlot<T> {
    pub prev: Word<T>,
    pub after: [T; 2],
}

#[derive(AlignedBorrow, Default, Debug, Clone, Copy)]
#[repr(C)]
pub struct OverwriteCompact<T>(pub [T; 2]);

pub(crate) fn word_limbs<F: AbstractField>(value: u32) -> [F; 2] {
    [F::from_canonical_u16(value as u16), F::from_canonical_u16((value >> 16) as u16)]
}

pub(crate) struct OperandWord<T> {
    pub before: [T; 2],
    pub after: [T; 2],
}

/// Bind 32-bit arithmetic words in evaluator order. The adapter pairs them
/// into 64-bit RAM cells in memory order and emits lookups at their full addresses.
pub(crate) struct RamBindings<'a, AB: NativeAirBuilder> {
    words: &'a mut [Option<OperandWord<AB::VarMaybeExt>>],
    sites: std::slice::Iter<'a, usize>,
    check_ram_before_bytes: bool,
    // The terminal compiler consumes all lookup denominators before extension values.
    pub(crate) arithmetic: Vec<AB::VarExt>,
}

impl<'a, AB: NativeAirBuilder> RamBindings<'a, AB> {
    pub(crate) fn new(
        words: &'a mut [Option<OperandWord<AB::VarMaybeExt>>],
        order: &'a [usize],
        check_ram_before_bytes: bool,
    ) -> Self {
        assert_eq!(words.len(), order.len());
        Self { words, sites: order.iter(), check_ram_before_bytes, arithmetic: Vec::new() }
    }

    pub(crate) fn bind(
        &mut self,
        builder: &mut AB,
        before: &Word<AB::VarMaybeExt>,
        after: &Word<AB::VarMaybeExt>,
    ) {
        self.bind_words(builder, before, pack_word::<AB>(after));
    }

    pub(crate) fn bind_half(&mut self, builder: &mut AB, slot: &HalfWriteSlot<AB::VarMaybeExt>) {
        self.bind_words(builder, &slot.prev, slot.after.clone());
        for limb in &slot.after {
            crate::bytes::air::u16_range_precompute_lc(builder, limb.clone());
        }
    }

    fn bind_words(
        &mut self,
        builder: &mut AB,
        before: &Word<AB::VarMaybeExt>,
        after: [AB::VarMaybeExt; 2],
    ) {
        self.bind_limbs(pack_word::<AB>(before), after);
        // Certify the previous word's bytes before packing them into limbs.
        if self.check_ram_before_bytes {
            crate::bytes::air::slice_u8_range_precompute_lc(builder, &before.0);
        }
    }

    pub(crate) fn bind_limbs(&mut self, before: [AB::VarMaybeExt; 2], after: [AB::VarMaybeExt; 2]) {
        let index = *self.sites.next().expect("unmapped operand");
        assert!(self.words[index].replace(OperandWord { before, after }).is_none());
    }
}

fn pack_word<AB: NativeAirBuilder>(word: &Word<AB::VarMaybeExt>) -> [AB::VarMaybeExt; 2] {
    core::array::from_fn(|i| {
        word[i * 2].clone()
            + AB::VarMaybeExt::from(AB::F::from_canonical_u32(256)) * word[i * 2 + 1].clone()
    })
}

pub(crate) fn ram_lookup<AB: NativeAirBuilder>(
    builder: &mut AB,
    active: AB::VarMaybeExt,
    check_before: bool,
) {
    if check_before {
        builder.send(active.clone());
        builder.send(active);
    }
}

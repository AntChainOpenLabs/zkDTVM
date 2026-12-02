//! Bind arithmetic operands to the chronological RAM ledger.

use ::protocol::bus::{BusTuple, RamEffectTuple};
use derive::AlignedBorrow;
use p3_field::AbstractField;
use prover_core::{ir::air::NativeAirBuilder, InteractionKind, Word};
use rv32::{byte::ByteRecord, native_record::WriteKind};

pub(crate) fn precompute_pointer_high<AB: NativeAirBuilder>(
    builder: &mut AB,
    high: AB::VarMaybeExt,
) {
    let bits = AB::VarMaybeExt::from(AB::F::from_canonical_u32(15));
    let bias = AB::VarMaybeExt::from(AB::F::from_canonical_u32(256));
    crate::bytes::air::bit_range_precompute_lc(builder, high.clone(), bits.clone());
    crate::bytes::air::bit_range_precompute_lc(builder, high + bias, bits);
}

pub(crate) fn record_pointer_high(bytes: &mut impl ByteRecord, high: u16) {
    bytes.add_bit_range_check(high, 15);
    bytes.add_bit_range_check(high + 256, 15);
}

pub(crate) fn constrain_address_carry<AB: NativeAirBuilder>(
    builder: &mut AB,
    active: AB::VarMaybeExt,
    address_high: AB::VarMaybeExt,
    pointer_high: AB::VarMaybeExt,
) {
    let carry = address_high - pointer_high;
    builder.assert_zero(active * carry.clone() * (carry - AB::one_maybe()));
}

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

pub(crate) struct RamBindings<'a, AB: NativeAirBuilder> {
    step: [AB::VarMaybeExt; 2],
    ram_addr_hi: &'a [AB::VarMaybeExt],
    ram_writes: &'a [WriteKind],
    ram_sites: Option<&'a [usize]>,
    ram_site_base: Option<AB::VarMaybeExt>,
    ram_site: usize,
    check_ram_before_bytes: bool,
    pub(crate) call: Vec<AB::VarMaybeExt>,
    // The terminal compiler consumes all lookup denominators before extension values.
    pub(crate) arithmetic: Vec<AB::VarExt>,
    pub(crate) arguments: [AB::VarMaybeExt; 4],
}

impl<'a, AB: NativeAirBuilder> RamBindings<'a, AB> {
    pub(crate) fn new(
        step: [AB::VarMaybeExt; 2],
        addresses: &'a [AB::VarMaybeExt],
        writes: &'a [WriteKind],
    ) -> Self {
        Self {
            step,
            ram_addr_hi: addresses,
            ram_writes: writes,
            ram_sites: None,
            ram_site_base: None,
            ram_site: 0,
            check_ram_before_bytes: true,
            call: Vec::new(),
            arithmetic: Vec::new(),
            arguments: core::array::from_fn(|_| AB::zero_maybe()),
        }
    }

    pub(crate) fn sites(mut self, order: &'a [usize], check_before: bool) -> Self {
        self.ram_sites = Some(order);
        self.check_ram_before_bytes = check_before;
        self
    }

    pub(crate) fn site_base(mut self, base: AB::VarMaybeExt) -> Self {
        self.ram_site_base = Some(base);
        self
    }

    pub(crate) fn bind(
        &mut self,
        builder: &mut AB,
        address: AB::VarMaybeExt,
        before: &Word<AB::VarMaybeExt>,
        after: &Word<AB::VarMaybeExt>,
    ) {
        self.bind_words(builder, address, before, pack_word::<AB>(after));
    }

    pub(crate) fn bind_half(
        &mut self,
        builder: &mut AB,
        address: AB::VarMaybeExt,
        slot: &HalfWriteSlot<AB::VarMaybeExt>,
    ) {
        self.bind_words(builder, address, &slot.prev, slot.after.clone());
        for limb in &slot.after {
            crate::bytes::air::u16_range_precompute_lc(builder, limb.clone());
        }
    }

    fn bind_words(
        &mut self,
        builder: &mut AB,
        address: AB::VarMaybeExt,
        before: &Word<AB::VarMaybeExt>,
        after: [AB::VarMaybeExt; 2],
    ) {
        self.bind_limbs(builder, address, pack_word::<AB>(before), after);
        // Certify the previous word's bytes before packing them into limbs.
        if self.check_ram_before_bytes {
            crate::bytes::air::slice_u8_range_precompute_lc(builder, &before.0);
        }
    }

    pub(crate) fn bind_limbs(
        &mut self,
        builder: &mut AB,
        address: AB::VarMaybeExt,
        before: [AB::VarMaybeExt; 2],
        after: [AB::VarMaybeExt; 2],
    ) {
        let literal = |n: u32| AB::VarMaybeExt::from(AB::F::from_canonical_u32(n));
        let index = self.ram_sites.map_or(self.ram_site, |sites| sites[self.ram_site]);
        let current_site =
            literal(index as u32) + self.ram_site_base.clone().unwrap_or_else(AB::zero_maybe);
        let addr_hi = self.ram_addr_hi[index].clone();
        // SortedRam certifies addr_lo in [0..65532] (4-byte aligned), addr_hi in [0..0x7f00],
        // and addr_lo + 65536*addr_hi < p, so this affine relation uniquely binds (addr_lo, addr_hi)
        // to the computed address over the integers.
        let addr_lo = address - literal(65536) * addr_hi.clone();
        let is_write = literal(self.ram_writes[index] as u32);
        self.ram_site += 1;
        builder.retain_request_lookup(
            literal(crate::relations::Relation::RamEffect as u32),
            RamEffectTuple {
                step: self.step.clone(),
                site: current_site,
                address: [addr_lo, addr_hi],
                operation: is_write,
                before,
                after,
            }
            .fields(),
        );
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
        builder.send(active.clone());
    }
    builder.send(active);
}

pub(crate) fn retain_hash_link<AB: NativeAirBuilder>(
    builder: &mut AB,
    kind: InteractionKind,
    values: Vec<AB::VarMaybeExt>,
) {
    use crate::relations;
    let relation = match kind {
        InteractionKind::Keccak => relations::Relation::KeccakRound,
        InteractionKind::ShaExtend => relations::Relation::ShaExtendRound,
        InteractionKind::ShaCompress => relations::Relation::ShaCompressRound,
        _ => unreachable!("native hash-link schema"),
    };
    let relation: AB::VarMaybeExt = AB::F::from_canonical_u16(relation as u16).into();
    if kind == InteractionKind::Keccak {
        let (position, state) = values.split_at(3);
        for slice in 0..crate::precompiles::direct::keccak::SLICES {
            let header =
                position.iter().cloned().chain([AB::F::from_canonical_usize(slice).into()]);
            let limbs = state
                .iter()
                .skip(slice)
                .step_by(crate::precompiles::direct::keccak::SLICES)
                .cloned();
            builder
                .retain_request_lookup(relation.clone(), header.chain(limbs).collect::<Vec<_>>());
        }
    } else {
        builder.retain_request_lookup(relation, values);
    }
}

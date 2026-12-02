//! Native call, round-boundary and RAM bindings for the hash controllers.

use core::borrow::{Borrow, BorrowMut};

use p3_field::AbstractField;
use p3_matrix::Matrix;
use prover_core::{
    ir::air::{NativeAirBuilder, RowColumn},
    InteractionKind,
};

use crate::{
    bytes::air::{slice_u16_range_lookup, slice_u16_range_precompute_lc},
    gadgets::compact::{add_n_without_result_gate_constraints, CompactWord},
    numeric::Event,
    precompiles::ram::{
        precompute_pointer_high, record_pointer_high, retain_hash_link, word_limbs, CompactRamSlot,
        RamBindings,
    },
};
use rv32::{byte::ByteRecord, native_record::WriteKind};

use super::{c, Kind, F};

impl Kind {
    const fn pointers(self) -> usize {
        match self {
            Self::ShaCompress => 2,
            _ => 1,
        }
    }

    const fn memory_words(self) -> usize {
        match self {
            Self::Keccak => 50,
            Self::ShaExtend => 0,
            Self::ShaCompress => 8,
        }
    }

    const fn slot_start(self) -> usize {
        3 + 2 * self.pointers()
    }

    const fn final_start(self) -> usize {
        self.slot_start() + 4 * self.memory_words()
    }

    const fn high_start(self) -> usize {
        self.final_start() + if matches!(self, Self::ShaCompress) { 16 } else { 0 }
    }

    pub(super) const fn controller_width(self) -> usize {
        self.high_start() + self.memory_words().saturating_sub(1)
    }

    pub(super) fn controller_reserved(self) -> Vec<RowColumn> {
        let mut cols = vec![RowColumn::Main(0)];
        if self == Self::ShaCompress {
            cols.extend((self.slot_start()..self.high_start()).map(RowColumn::Main));
        }
        cols
    }

    pub(super) fn precompute_controller<AB: NativeAirBuilder>(self, builder: &mut AB) {
        let cols = builder.main().to_vec();
        let step = [cols[1].clone(), cols[2].clone()];
        let args: [AB::VarMaybeExt; 4] = core::array::from_fn(|i| {
            cols.get(3 + i)
                .filter(|_| i < self.pointers() * 2)
                .cloned()
                .unwrap_or_else(AB::zero_maybe)
        });
        let [a0, a1, b0, b1] = args;
        precompute_pointer_high(builder, a1.clone());
        if self == Self::ShaCompress {
            precompute_pointer_high(builder, b1.clone());
        }
        let code = self.code() as u32;
        let lo = c::<AB>(code & 0xffff);
        let hi = c::<AB>(code >> 16);
        builder.retain_request_lookup(
            c::<AB>(crate::relations::Relation::NumericCall as u32),
            [
                step[0].clone(),
                step[1].clone(),
                lo.clone(),
                hi.clone(),
                a0.clone(),
                a1.clone(),
                b0.clone(),
                b1.clone(),
                lo,
                hi,
            ],
        );
        let a = a0 + c::<AB>(65536) * a1.clone();
        let (ptr, high, base) = if self == Self::ShaCompress {
            (b0 + c::<AB>(65536) * b1.clone(), b1, 64)
        } else {
            (a.clone(), a1, 0)
        };
        let slots = cols[self.slot_start()..self.final_start()]
            .chunks_exact(4)
            .map(|cols| -> &CompactRamSlot<AB::VarMaybeExt> { cols.borrow() })
            .collect::<Vec<_>>();
        let (link, first_round, final_round) = match self {
            Self::Keccak => (InteractionKind::Keccak, 0, 24),
            Self::ShaExtend => (InteractionKind::ShaExtend, 16, 64),
            Self::ShaCompress => (InteractionKind::ShaCompress, 0, 64),
        };
        for (first, round) in [(true, first_round), (false, final_round)] {
            let mut payload = step.to_vec();
            if self != Self::Keccak {
                payload.push(a.clone());
            }
            payload.push(c::<AB>(round));
            if self == Self::ShaCompress && !first {
                payload.extend_from_slice(&cols[self.final_start()..self.high_start()]);
            } else {
                payload.extend(slots.iter().flat_map(|slot| {
                    if first {
                        slot.prev.clone()
                    } else {
                        slot.after.clone()
                    }
                }));
            }
            retain_hash_link(builder, link, payload);
        }
        let addrs = core::iter::once(high.clone())
            .chain(cols[self.high_start()..].iter().cloned())
            .collect::<Vec<_>>();
        let writes = [WriteKind::SubWrite; 50];
        let mut ram = RamBindings::new(step, &addrs, &writes).site_base(c::<AB>(base));
        for (i, slot) in slots.iter().enumerate() {
            ram.bind_limbs(
                builder,
                ptr.clone() + c::<AB>(4 * i as u32),
                slot.prev.clone(),
                slot.after.clone(),
            );
            slice_u16_range_precompute_lc(builder, &slot.after);
        }
        for actual in &cols[self.high_start()..] {
            builder.retain_base_affine(actual.clone() - high.clone());
        }
    }

    pub(super) fn eval_controller<AB: NativeAirBuilder>(self, builder: &mut AB) {
        let reserved = builder.project_columns(self.controller_reserved());
        let row = reserved.row_slice(0);
        let active = row[0].clone();
        builder.assert_zero(active.clone() * (AB::one_maybe() - active.clone()));
        if self == Self::ShaCompress {
            let (slots, output) = row[1..].split_at(32);
            for (slot, final_word) in slots.chunks_exact(4).zip(output.chunks_exact(2)) {
                let prev = CompactWord([slot[0].clone(), slot[1].clone()]);
                let after = CompactWord([slot[2].clone(), slot[3].clone()]);
                let final_word = CompactWord([final_word[0].clone(), final_word[1].clone()]);
                add_n_without_result_gate_constraints(
                    builder,
                    &[prev, final_word],
                    after,
                    active.clone(),
                );
            }
        }
        let precomputed = builder.precomputed();
        let values = precomputed.row_slice(0);
        let n = self.memory_words().saturating_sub(1);
        let one = AB::from_ef(AB::EF::one());
        for carry in &values[values.len() - n..] {
            builder.assert_zero_ext(carry.clone() * (carry.clone() - one.clone()) * active.clone());
        }
    }

    pub(super) fn lookup_controller<AB: NativeAirBuilder>(self, builder: &mut AB) {
        let active = builder.main()[0].clone();
        slice_u16_range_lookup(builder, active.clone(), self.pointers() * 2);
        builder.recv(active.clone());
        let slices = if self == Self::Keccak { super::keccak::SLICES } else { 1 };
        for _ in 0..slices {
            builder.send(active.clone());
        }
        for _ in 0..slices {
            builder.recv(active.clone());
        }
        for _ in 0..self.memory_words() {
            builder.send(active.clone());
            slice_u16_range_lookup(builder, active.clone(), 2);
        }
    }

    pub(super) fn fill_controller(self, event: &Event, row: &mut [F], bytes: &mut impl ByteRecord) {
        row[0] = F::one();
        row[1..3].copy_from_slice(&word_limbs(event.step));
        for (i, arg) in [event.arg0, event.arg1].into_iter().take(self.pointers()).enumerate() {
            row[3 + 2 * i..5 + 2 * i].copy_from_slice(&word_limbs(arg));
            record_pointer_high(bytes, (arg >> 16) as u16);
        }
        let skip = match self {
            Self::Keccak => 0,
            Self::ShaCompress => 64,
            Self::ShaExtend => return,
        };
        for (i, effect) in event.hash_effects(self).skip(skip).enumerate() {
            let start = self.slot_start() + 4 * i;
            let slot: &mut CompactRamSlot<F> = row[start..start + 4].borrow_mut();
            slot.prev = word_limbs(effect.before);
            slot.after = word_limbs(effect.after);
            bytes.add_u16_range_check(effect.after as u16);
            bytes.add_u16_range_check((effect.after >> 16) as u16);
            if i != 0 {
                row[self.high_start() + i - 1] =
                    F::from_canonical_u16((effect.address >> 16) as u16);
            }
            if self == Self::ShaCompress {
                let start = self.final_start() + 2 * i;
                row[start..start + 2]
                    .copy_from_slice(&word_limbs(effect.after.wrapping_sub(effect.before)));
            }
        }
    }
}

const _: () = {
    assert!(Kind::Keccak.controller_width() == 254);
    assert!(Kind::ShaExtend.controller_width() == 5);
    assert!(Kind::ShaCompress.controller_width() == 62);
};

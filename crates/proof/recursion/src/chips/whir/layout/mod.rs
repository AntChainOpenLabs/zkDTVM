//! Core source, column and physical pool owners. Integer cursors bind complete
//! inventories to transcript claims, immutable prep units and sorted packing.
use crate::{
    chips::{
        interaction_full_air::RecursionNativeAirBus, interaction_registry::*,
        transcript::bus::TranscriptEventBus,
    },
    dsl::system::RecursionRecord,
    seal::config::{EF, F},
};
use core::borrow::{Borrow, BorrowMut};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractExtensionField, AbstractField, Field};
use p3_matrix::Matrix;
use pcs::whir::paired::PairedBatchKind;
use prover_core::{
    engine::trace::CompressedMatrix,
    ir::air::{AirSchema, NativeAir, NativeAirBuilder, RowColumn},
};
fn f(n: usize) -> F {
    F::from_canonical_usize(n)
}
fn c<AB: NativeAirBuilder>(n: usize) -> AB::VarMaybeExt {
    AB::VarMaybeExt::from(AB::F::from_canonical_usize(n))
}
fn boolean<AB: NativeAirBuilder>(b: &mut AB, v: AB::VarMaybeExt) {
    b.assert_zero(v.clone() * (v - AB::one_maybe()));
}
fn range<AB: NativeAirBuilder>(b: &mut AB, v: AB::VarMaybeExt, bits: &[AB::VarMaybeExt]) {
    for bit in bits {
        boolean(b, bit.clone());
    }
    b.assert_eq(v, unpack::<AB>(bits));
}
use super::common::{bits, unpack};
fn inverse(n: usize) -> F {
    if n == 0 {
        F::zero()
    } else {
        f(n).inverse()
    }
}
#[derive(Clone)]
pub struct Source {
    pub batch: usize,
    pub kind: PairedBatchKind,
    pub index: usize,
    pub h: usize,
    pub width: usize,
    pub active: bool,
    pub chip: usize,
    pub batch_pos: usize,
    pub static_id: usize,
    pub stable: u32,
    pub matrix: usize,
    pub start: usize,
    pub span: usize,
    pub previous: usize,
    pub cursor: usize,
    pub tidx: usize,
}
pub fn sources(p: &crate::dsl::system::RecursionProofRecord) -> Vec<Source> {
    let core = p.whir.compact.as_ref().unwrap();
    let mut rows = Vec::new();
    let mut cursor = 0;
    let mut main_offset = 0;
    for (slot, layout) in core.inventory.layouts.iter().enumerate() {
        let batch = core.inventory.slot(slot);
        let kind = layout.kind();
        let is_prep = kind == PairedBatchKind::Preprocessed;
        let dims = layout.source_dimensions();
        let mut positions = vec![None; dims.len()];
        for (pos, &index) in core.inventory.active_sources[slot].iter().enumerate() {
            positions[index].get_or_insert(pos);
        }
        let mut locations = vec![(0, 0, 0, 0); dims.len()];
        for (matrix, pool) in layout.pools().iter().enumerate() {
            let mut previous = 0;
            for (span, s) in pool.spans.iter().enumerate() {
                locations[s.source] = (matrix, s.start, span, previous);
                previous = s.source + 1;
            }
        }
        let offset = main_offset;
        if kind == PairedBatchKind::Main {
            main_offset += dims.len();
        }
        for (index, dim) in dims.iter().enumerate() {
            let width = dim.width / if kind == PairedBatchKind::P { 5 } else { 1 };
            let pos = positions[index];
            let active = pos.is_some() && width > 0;
            let chip = if is_prep {
                pos.map_or(0, |position| core.inventory.source_chips[slot][position])
            } else {
                index
            };
            let original = if is_prep {
                None
            } else if kind == PairedBatchKind::P {
                Some(core.inventory.auxiliary[index])
            } else {
                let chip = &p.proof_shape.chips
                    [if kind == PairedBatchKind::Main { offset + index } else { index }];
                Some((chip.static_chip_id, chip.stable_air_id))
            };
            let prep = if is_prep {
                core.inventory.prep.iter().find(|p| p.batch == batch && p.source == index)
            } else {
                None
            };
            let location = locations[index];
            rows.push(Source {
                batch,
                kind,
                index,
                h: dim.height.ilog2() as usize,
                width,
                active,
                chip,
                batch_pos: if is_prep { pos.unwrap_or(0) } else { index },
                static_id: prep.map_or_else(|| original.unwrap().0, |p| p.static_chip_id),
                stable: prep.map_or_else(|| original.unwrap().1, |p| p.stable_air_id),
                matrix: location.0,
                start: location.1,
                span: location.2,
                previous: location.3,
                cursor,
                tidx: core.claims_tidx,
            });
            if active {
                cursor += width;
            }
        }
    }
    rows
}

mod source;
pub use source::*;
mod column;
pub(crate) use column::record_ranges;
pub use column::*;
mod pool;
pub use pool::*;

//! Trusted-role Merkle routing. Core leaves and roots consume the constrained
//! physical directory.
use crate::{
    chips::{
        interaction_full_air::RecursionNativeAirBus, interaction_registry::*, RecursionAirRows,
    },
    dsl::system::RecursionRecord,
    seal::config::F,
};
use ::protocol::chip::{ChipIdentity, StaticChip};
use core::borrow::{Borrow, BorrowMut};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::AbstractField;
use p3_matrix::Matrix;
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
fn bits<const N: usize>(n: usize) -> [F; N] {
    core::array::from_fn(|i| f((n >> i) & 1))
}
#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct CoreMerkleCols<T> {
    pub proof: T,
    pub root: T,
    pub leaf: T,
    pub commit: T,
    pub index_bits: [T; 24],
    pub level: T,
    pub injects: T,
    pub width: T,
    pub heights: [T; 25],
}
const WIDTH: usize = CoreMerkleCols::<u8>::width();
const _: () = assert!(WIDTH == 56);
impl<T: AbstractField> CoreMerkleCols<T> {
    fn unit(&self) -> T {
        self.heights
            .iter()
            .enumerate()
            .fold(self.commit.clone() * T::from_canonical_usize(32), |sum, (height, flag)| {
                sum + flag.clone() * T::from_canonical_usize(height)
            })
    }

    fn index(&self) -> T {
        self.index_bits
            .iter()
            .enumerate()
            .fold(T::zero(), |sum, (i, bit)| sum + bit.clone() * T::from_canonical_usize(1 << i))
    }
}
fn denoms<AB: NativeAirBuilder<F = F>>(
    b: &AB,
    q: &CoreMerkleCols<AB::VarMaybeExt>,
) -> Vec<AB::VarExt> {
    let bus = |s, p| RecursionNativeAirBus::new(s).denominator_for_proof(b, q.proof.clone(), p);
    let unit = q.unit();
    let mut out = vec![
        bus(MERKLE_ROOT_SHAPE_SCHEMA, vec![q.commit.clone(), q.level.clone(), q.injects.clone()]),
        bus(
            MERKLE_LEAF_ROUTE_SCHEMA,
            vec![
                q.commit.clone(),
                unit.clone(),
                q.index(),
                q.level.clone(),
                q.width.clone(),
                q.injects.clone(),
            ],
        ),
    ];
    out.push(bus(
        CORE_MERKLE_SHAPE_SCHEMA,
        vec![q.commit.clone(), q.level.clone(), q.injects.clone()],
    ));
    out.push(bus(
        CORE_LEAF_GEOMETRY_SCHEMA,
        vec![q.commit.clone(), unit, q.level.clone(), q.width.clone(), q.injects.clone()],
    ));

    out
}
#[derive(Clone, Copy, Debug)]
pub struct CoreMerkleAir;
impl BaseAir<F> for CoreMerkleAir {
    fn width(&self) -> usize {
        WIDTH
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for CoreMerkleAir {
    fn width(&self) -> usize {
        WIDTH
    }
    fn required_max_beta_power(&self) -> usize {
        MERKLE_LEAF_ROUTE_SCHEMA.denominator_value_count()
    }
    fn build(&self, b: &mut AB) {
        {
            let q: &CoreMerkleCols<AB::VarMaybeExt> = b.main().borrow();
            for d in denoms(b, q) {
                b.retain_precomputed(d);
            }
        }
        {
            let r = b.project_columns((0..WIDTH).map(RowColumn::Main));
            let row = r.row_slice(0);
            let q: &CoreMerkleCols<AB::VarMaybeExt> = row.as_ref().borrow();
            b.recv(q.root.clone());
            b.recv(q.leaf.clone());
            b.recv(q.root.clone());
            b.recv(q.leaf.clone());
        }
        {
            let r = b.project_columns((0..WIDTH).map(RowColumn::Main));
            let row = r.row_slice(0);
            let q: &CoreMerkleCols<AB::VarMaybeExt> = row.as_ref().borrow();
            let boolean =
                |b: &mut AB, v: AB::VarMaybeExt| b.assert_zero(v.clone() * (v - c::<AB>(1)));
            for v in [q.root.clone(), q.leaf.clone(), q.root.clone() + q.leaf.clone()] {
                boolean(b, v);
            }
            for bit in &q.index_bits {
                boolean(b, bit.clone());
            }
            b.assert_zero(q.root.clone() * q.index());
            for flag in &q.heights {
                boolean(b, flag.clone());
            }
            b.assert_eq(
                q.heights.iter().cloned().fold(AB::zero_maybe(), |s, v| s + v),
                q.leaf.clone(),
            );
            for i in 0..24 {
                let live = q.heights[i + 1..].iter().cloned().fold(AB::zero_maybe(), |s, v| s + v);
                b.assert_zero(q.index_bits[i].clone() * (q.leaf.clone() - live));
            }
        }
    }
}
impl CoreMerkleAir {
    fn populated_rows(&self, r: &RecursionRecord) -> usize {
        r.proof_records
            .iter()
            .flat_map(|p| p.merkle_path.rows())
            .filter(|r| r.is_leaf_last || r.is_last)
            .count()
    }
}
impl AirSchema<F> for CoreMerkleAir {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Static(StaticChip::WhirMerkle)
    }
    fn max_trace_log_height(&self) -> usize {
        crate::chips::transcript::merkle_path::bounds::weighted_max_log_height()
    }
}

impl RecursionAirRows for CoreMerkleAir {
    fn included(&self, r: &RecursionRecord) -> bool {
        r.proof_records.iter().any(|p| p.merkle_path.row_count() != 0)
    }

    fn num_rows(&self, r: &RecursionRecord) -> Option<usize> {
        Some(self.populated_rows(r).max(2).next_power_of_two())
    }

    fn generate_trace(&self, r: &RecursionRecord) -> CompressedMatrix<F> {
        let populated = self.populated_rows(r);
        let rows = populated.max(2).next_power_of_two();
        let mut data = vec![F::zero(); populated * WIDTH];
        let mut dst = data.chunks_exact_mut(WIDTH);
        for row in r
            .proof_records
            .iter()
            .flat_map(|p| p.merkle_path.rows())
            .filter(|r| r.is_leaf_last || r.is_last)
        {
            let q: &mut CoreMerkleCols<F> = dst.next().unwrap().borrow_mut();
            q.proof = f(row.proof_idx);
            q.root = f(usize::from(row.is_last));
            q.leaf = f(usize::from(row.is_leaf_last));
            q.commit = f(row.commit_id);
            q.index_bits = bits(row.cur_idx);
            q.level = f(row.level + usize::from(row.is_last));
            q.injects = f(row.injects
                + usize::from(matches!(
                    row.op,
                    crate::dsl::system::RecursionMerklePathOp::InjectCompress
                )));
            q.width = f(row.length as usize / 4);
            if row.is_leaf_last {
                q.heights[row.unit_key - row.commit_id * 32] = F::one();
            }
        }
        crate::chips::whir::common::compressed_values(data, WIDTH, rows.next_power_of_two())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chips::interaction_full_air::record_check::check_row;

    #[test]
    fn group_leaf_index_and_geometry_are_authenticated_at_the_route_owner() {
        let air = CoreMerkleAir;
        let mut row = vec![F::zero(); WIDTH];
        let q: &mut CoreMerkleCols<F> = row.as_mut_slice().borrow_mut();
        q.leaf = F::one();
        q.commit = f(3);
        q.width = f(10);
        q.heights[3] = F::one();
        q.index_bits = bits(7);
        let (gates, before) = check_row(&air, &row, &[]);
        assert_eq!(gates, 0);
        let q: &mut CoreMerkleCols<F> = row.as_mut_slice().borrow_mut();
        q.index_bits = bits(8);
        assert!(check_row(&air, &row, &[]).0 > 0);
        let q: &mut CoreMerkleCols<F> = row.as_mut_slice().borrow_mut();
        q.heights[3] = F::zero();
        q.heights[4] = F::one();
        let (gates, changed) = check_row(&air, &row, &[]);
        assert_eq!(gates, 0);
        assert_ne!(before, changed, "height changes the trusted geometry and leaf route");
        for mutation in 0..3 {
            let mut forged = row.clone();
            let q: &mut CoreMerkleCols<F> = forged.as_mut_slice().borrow_mut();
            match mutation {
                0 => q.proof += F::one(),
                1 => q.width += F::one(),
                _ => q.level += F::one(),
            }
            let (gates, terms) = check_row(&air, &forged, &[]);
            assert_eq!(gates, 0);
            assert_ne!(changed, terms, "cross-child/width/level must change authenticated route");
        }
        assert_eq!(air.max_trace_log_height(), 23);
    }
}

//! Complete source and family-column chains over the actual Compact claims.
use crate::{
    chips::{
        interaction_full_air::RecursionNativeAirBus,
        interaction_registry::{
            COMPOSITE_PROJECTION_COLUMN_SCHEMA, COMPOSITE_PROJECTION_SOURCE_SCHEMA,
            COMPOSITE_SOURCE_CATALOGUE_SCHEMA, WHIR_OPENED_EVAL_SCHEMA,
        },
        RecursionAirRows,
    },
    dsl::system::{RecursionProgram, RecursionRecord},
    seal::config::{EF, F},
};
use ::protocol::chip::{ChipIdentity, StaticChip};
use p3_air::BaseAir;
use p3_field::{AbstractExtensionField, AbstractField};
use p3_matrix::Matrix;
use prover_core::{
    engine::trace::CompressedMatrix,
    ir::air::{AirSchema, NativeAir, NativeAirBuilder, RowColumn},
};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Contribution {
    pub family: usize,
    pub root: usize,
    pub rank: usize,
    pub column: usize,
    pub index: usize,
    pub first_column: usize,
    pub weight: EF,
    pub opened: EF,
    pub before: EF,
    pub after: EF,
}

#[derive(Clone, Copy, Debug)]
pub struct ProjectionAir;

/// The catalogue is keyed data, shared by every recursive child of one
/// controller. Each native child consumes each selected origin at most once.
#[derive(Clone, Copy, Debug)]
pub struct CatalogAir;

impl BaseAir<F> for CatalogAir {
    fn width(&self) -> usize {
        5
    }
}

impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for CatalogAir {
    fn width(&self) -> usize {
        5
    }
    fn required_max_beta_power(&self) -> usize {
        COMPOSITE_SOURCE_CATALOGUE_SCHEMA.required_max_beta_power_floor()
    }
    fn build(&self, b: &mut AB) {
        {
            let tuple = b.preprocessed()[..5].to_vec();
            let d =
                RecursionNativeAirBus::new(COMPOSITE_SOURCE_CATALOGUE_SCHEMA).denominator(b, tuple);
            b.retain_precomputed(d);
        }
        {
            let matrix = b.project_columns(
                core::iter::once(RowColumn::Prep(5)).chain((0..5).map(RowColumn::Main)),
            );
            let m = matrix.row_slice(0);
            b.send(m[1].clone());
        }
        {
            let matrix = b.project_columns(
                core::iter::once(RowColumn::Prep(5)).chain((0..5).map(RowColumn::Main)),
            );
            let m = matrix.row_slice(0);
            let mut count = AB::zero_maybe();
            for i in 0..4 {
                let bit = m[2 + i].clone();
                b.assert_zero(bit.clone() * (bit.clone() - AB::one_maybe()));
                count = count + bit * F::from_canonical_usize(1 << i);
            }
            b.assert_eq(count, m[1].clone());
            b.assert_zero((AB::one_maybe() - m[0].clone()) * m[1].clone());
        }
    }
}

impl AirSchema<F> for CatalogAir {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Static(StaticChip::PrepCatalog)
    }
    fn preprocessed_width(&self) -> usize {
        6
    }
}

impl RecursionAirRows for CatalogAir {
    fn included(&self, r: &RecursionRecord) -> bool {
        r.proof_records.iter().any(|p| !p.catalogue_sources.is_empty())
    }

    fn num_rows(&self, r: &RecursionRecord) -> Option<usize> {
        Some(
            r.proof_records
                .iter()
                .map(|p| p.catalogue_len)
                .max()
                .unwrap_or(0)
                .max(2)
                .next_power_of_two(),
        )
    }

    fn preprocessed_num_rows(&self, p: &RecursionProgram<F>, _: usize) -> Option<usize> {
        Some(p.arithmetic().catalogue.len().max(2).next_power_of_two())
    }

    fn generate_preprocessed_trace(&self, p: &RecursionProgram<F>) -> Option<CompressedMatrix<F>> {
        let values = p
            .arithmetic()
            .catalogue
            .iter()
            .flat_map(|row| row.iter().copied().chain([F::one()]))
            .collect();
        Some(crate::chips::whir::common::compressed_values(
            values,
            6,
            self.preprocessed_num_rows(p, 0).unwrap(),
        ))
    }

    fn generate_trace(&self, r: &RecursionRecord) -> CompressedMatrix<F> {
        let len = r.proof_records.iter().map(|p| p.catalogue_len).max().unwrap_or(0);
        let mut counts = vec![0usize; len];
        for i in r.proof_records.iter().flat_map(|p| p.catalogue_sources.iter().copied()) {
            counts[i] += 1;
        }
        let values = counts
            .into_iter()
            .flat_map(|n| {
                assert!(n <= 8, "native catalogue reader arity");
                [n, n & 1, (n >> 1) & 1, (n >> 2) & 1, n >> 3].map(F::from_canonical_usize)
            })
            .collect();
        crate::chips::whir::common::compressed_values(values, 5, self.num_rows(r).unwrap())
    }
}

const WIDTH: usize = 28;

impl BaseAir<F> for ProjectionAir {
    fn width(&self) -> usize {
        WIDTH
    }
}

impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for ProjectionAir {
    fn width(&self) -> usize {
        WIDTH
    }
    fn required_max_beta_power(&self) -> usize {
        COMPOSITE_PROJECTION_SOURCE_SCHEMA.required_max_beta_power_floor()
    }
    fn build(&self, b: &mut AB) {
        {
            let m = b.main().to_vec();
            let [proof, family, root, rank, column, index, start] =
                core::array::from_fn(|i| m[1 + i].clone());
            let source = RecursionNativeAirBus::new(COMPOSITE_PROJECTION_SOURCE_SCHEMA);
            let column_bus = RecursionNativeAirBus::new(COMPOSITE_PROJECTION_COLUMN_SCHEMA);
            let opened = RecursionNativeAirBus::new(WHIR_OPENED_EVAL_SCHEMA);
            let one = AB::one_maybe();
            let ds = [
                source.denominator_for_proof(
                    b,
                    proof.clone(),
                    [root.clone(), rank.clone(), family.clone(), start.clone(), column.clone()]
                        .into_iter()
                        .chain(m[8..13].iter().cloned()),
                ),
                source.denominator_for_proof(
                    b,
                    proof.clone(),
                    [
                        root.clone(),
                        rank.clone(),
                        family.clone(),
                        start.clone(),
                        column.clone() + one.clone(),
                    ]
                    .into_iter()
                    .chain(m[8..13].iter().cloned()),
                ),
                opened.denominator_for_proof(
                    b,
                    proof.clone(),
                    [root, rank.clone(), rank, start + column.clone()]
                        .into_iter()
                        .chain(m[13..18].iter().cloned()),
                ),
                column_bus.denominator_for_proof(
                    b,
                    proof.clone(),
                    [family.clone(), column.clone(), index.clone()]
                        .into_iter()
                        .chain(m[18..23].iter().cloned()),
                ),
                column_bus.denominator_for_proof(
                    b,
                    proof,
                    [family, column, index + one].into_iter().chain(m[23..28].iter().cloned()),
                ),
            ];
            for d in ds {
                b.retain_precomputed(d);
            }
        }
        {
            let matrix = b.project_columns((0..WIDTH).map(RowColumn::Main));
            let m = matrix.row_slice(0);
            for send in [false, true, false, false, true] {
                if send {
                    b.send(m[0].clone());
                } else {
                    b.recv(m[0].clone());
                }
            }
        }
        {
            let matrix = b.project_columns((0..WIDTH).map(RowColumn::Main));
            let m = matrix.row_slice(0);
            b.assert_zero(m[0].clone() * (m[0].clone() - AB::one_maybe()));
            let weight = core::array::from_fn(|i| m[8 + i].clone());
            let opened = core::array::from_fn(|i| m[13 + i].clone());
            let mut product = core::array::from_fn(|_| AB::zero_maybe());
            p3_field::extension::trinomial_quintic_mul(&weight, &opened, &mut product);
            // Regional Prep filler is the protocol's fixed zero row.
            for (i, term) in product.into_iter().enumerate() {
                b.assert_zero(m[23 + i].clone() - m[18 + i].clone() - term);
            }
        }
    }
}

impl AirSchema<F> for ProjectionAir {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Static(StaticChip::PrepProjection)
    }
}

impl RecursionAirRows for ProjectionAir {
    fn included(&self, r: &RecursionRecord) -> bool {
        r.proof_records.iter().any(|p| !p.prep_projection.is_empty())
    }

    fn num_rows(&self, r: &RecursionRecord) -> Option<usize> {
        Some(
            r.proof_records
                .iter()
                .map(|p| p.prep_projection.len())
                .sum::<usize>()
                .max(2)
                .next_power_of_two(),
        )
    }

    fn generate_trace(&self, r: &RecursionRecord) -> CompressedMatrix<F> {
        let mut values = Vec::new();
        for proof in &r.proof_records {
            for row in &proof.prep_projection {
                values.extend(
                    [
                        1,
                        proof.proof_idx,
                        row.family,
                        row.root,
                        row.rank,
                        row.column,
                        row.index,
                        row.first_column,
                    ]
                    .map(F::from_canonical_usize),
                );
                for v in [row.weight, row.opened, row.before, row.after] {
                    values.extend_from_slice(v.as_base_slice());
                }
            }
        }
        crate::chips::whir::common::compressed_values(values, WIDTH, self.num_rows(r).unwrap())
    }
}

//! Canonical row placement for a keyed family with independently committed pieces.

use crate::engine::trace::CompressedMatrix;
use p3_field::{AbstractField, ExtensionField, Field};
use p3_matrix::Matrix;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece {
    pub slot: usize,
    pub log_height: usize,
    pub tag: usize,
    pub scope: usize,
    tag_bits: usize,
    end: usize,
}

impl Piece {
    pub fn row(self, local: usize) -> usize {
        assert!(local < 1 << self.log_height);
        (local << self.tag_bits) | self.tag
    }

    pub fn selector<T: AbstractField + Copy>(self, point: &[T]) -> T {
        assert_eq!(point.len(), self.log_height + self.tag_bits);
        point[self.log_height..]
            .iter()
            .enumerate()
            .map(
                |(i, &u)| {
                    if (self.tag >> (self.tag_bits - 1 - i)) & 1 == 1 {
                        u
                    } else {
                        T::one() - u
                    }
                },
            )
            .product()
    }
}

fn reverse_low(x: usize, bits: usize) -> usize {
    if bits == 0 {
        0
    } else {
        x.reverse_bits() >> (usize::BITS as usize - bits)
    }
}

/// Pieces are addressed by roster slot even when their intervals are sorted
/// by size. Reversing the regional row address maps its low tag to an interval
/// prefix; this lets the Boolean reader locate a piece without a row directory.
#[derive(Debug)]
pub struct FamilyPlacement {
    pieces: Vec<Piece>,
    log_height: usize,
}

impl FamilyPlacement {
    pub fn new(log_heights: &[Option<usize>], log_limit: usize) -> Result<Self, &'static str> {
        let mut pieces = log_heights
            .iter()
            .enumerate()
            .filter_map(|(slot, &h)| h.map(|h| (slot, h)))
            .collect::<Vec<_>>();
        pieces.sort_unstable_by_key(|&(slot, h)| (core::cmp::Reverse(h), slot));
        let total = pieces
            .iter()
            .try_fold(0usize, |sum, &(_, h)| {
                let rows = 1usize.checked_shl(u32::try_from(h).ok()?)?;
                sum.checked_add(rows)
            })
            .and_then(usize::checked_next_power_of_two)
            .ok_or("virtual family height overflow")?;
        let log_height = total.ilog2() as usize;
        if pieces.is_empty() || log_height > log_limit {
            return Err("virtual family height admission");
        }
        let mut cursor = 0;
        let pieces = pieces
            .into_iter()
            .map(|(slot, h)| {
                let tag_bits = log_height - h;
                let tag = reverse_low(cursor >> h, tag_bits);
                cursor += 1 << h;
                Piece { slot, log_height: h, tag, scope: slot + 1, tag_bits, end: cursor }
            })
            .collect();
        Ok(Self { pieces, log_height })
    }

    pub fn log_height(&self) -> usize {
        self.log_height
    }
    pub fn pieces(&self) -> &[Piece] {
        &self.pieces
    }

    pub(crate) fn with_scopes(mut self, starts: &[usize]) -> Self {
        for piece in &mut self.pieces {
            piece.scope = starts[piece.slot];
        }
        self
    }
    pub(crate) fn identity(&self) -> Option<Piece> {
        match self.pieces.as_slice() {
            [piece] => Some(*piece),
            _ => None,
        }
    }

    pub(crate) fn grouped_weights<T: AbstractField + Copy, K: Ord>(
        &self,
        point: &[T],
        mut origin: impl FnMut(Piece) -> K,
    ) -> std::collections::BTreeMap<K, T> {
        let mut weights = std::collections::BTreeMap::new();
        for &piece in &self.pieces {
            *weights.entry(origin(piece)).or_insert_with(T::zero) += piece.selector(point);
        }
        weights
    }

    /// Zero belongs to filler or to a shared source.
    pub fn scope<T: AbstractField + Copy>(&self, point: &[T]) -> T {
        self.pieces
            .iter()
            .map(|&piece| T::from_canonical_usize(piece.scope) * piece.selector(point))
            .sum()
    }

    pub fn locate(&self, row: usize) -> Option<(Piece, usize)> {
        debug_assert!(row < 1 << self.log_height);
        let reversed = reverse_low(row, self.log_height);
        let i = self.pieces.partition_point(|piece| piece.end <= reversed);
        self.pieces.get(i).map(|&piece| (piece, row >> piece.tag_bits))
    }

    /// First, last and index use piece-local coordinates; the unassigned
    /// portion has no local position.
    pub fn positions<T: AbstractField + Copy>(&self, point: &[T]) -> [T; 3] {
        self.pieces.iter().fold([T::zero(); 3], |mut out, &piece| {
            let local = &point[..piece.log_height];
            let weight = piece.selector(point);
            out[0] += weight * local.iter().map(|&u| T::one() - u).product();
            out[1] += weight * local.iter().copied().product();
            out[2] += weight * crate::ir::program::row_index(local);
            out
        })
    }

    /// A shared row value on the unassigned part of the family, together with
    /// independently authenticated claims at the original point prefixes.
    pub fn endpoint<T: AbstractField + Copy>(
        &self,
        point: &[T],
        padding: &[T],
        mut original: impl FnMut(Piece) -> Vec<T>,
    ) -> Vec<T> {
        assert_eq!(point.len(), self.log_height);
        let mut out = padding.to_vec();
        for &piece in &self.pieces {
            let weight = piece.selector(point);
            let values = original(piece);
            assert_eq!(values.len(), out.len());
            for ((out, &pad), value) in out.iter_mut().zip(padding).zip(values) {
                *out += weight * (value - pad);
            }
        }
        out
    }
}

/// Read either Main or Prep in the same family placement. Padding internal
/// to a piece comes from that original source, not from the regional filler.
#[derive(Clone, Copy)]
pub struct PlacedRows<'a, F> {
    placement: &'a FamilyPlacement,
    sources: &'a [Option<&'a CompressedMatrix<F>>],
    padding: &'a [F],
    support: [usize; 2],
}

impl<'a, F: Field> PlacedRows<'a, F> {
    pub fn new(
        placement: &'a FamilyPlacement,
        sources: &'a [Option<&'a CompressedMatrix<F>>],
        padding: &'a [F],
    ) -> Result<Self, &'static str> {
        use p3_matrix::compressed::PaddingPosition;
        if padding.is_empty() {
            return Err("empty placed family width");
        }
        let mut support = [1 << placement.log_height(), 0];
        for &piece in placement.pieces() {
            let source =
                sources.get(piece.slot).copied().flatten().ok_or("missing family piece")?;
            if source.total_height != 1 << piece.log_height || source.width() != padding.len() {
                return Err("family piece dimensions");
            }
            let stored = source.stored_height();
            let total = source.total_height;
            let span = if stored != total && source.cached_padding_row.as_slice() != padding {
                0..total
            } else if source.padding_position == PaddingPosition::Front {
                total - stored..total
            } else {
                0..stored
            };
            if !span.is_empty() {
                support[0] = support[0].min(piece.row(span.start));
                support[1] = support[1].max(piece.row(span.end - 1) + 1);
            }
        }
        if support[1] == 0 {
            support[0] = 0;
        }
        Ok(Self { placement, sources, padding, support })
    }

    pub fn get(&self, row: usize, col: usize) -> F {
        self.placement.locate(row).map_or_else(
            || self.padding[col],
            |(piece, local)| self.sources[piece.slot].unwrap().get(local, col),
        )
    }

    pub fn placement(&self) -> &'a FamilyPlacement {
        self.placement
    }
    pub fn width(&self) -> usize {
        self.padding.len()
    }

    pub fn stored_rows(&self) -> usize {
        self.support[1]
    }

    pub fn padding_row(&self) -> &'a [F] {
        self.padding
    }

    pub fn with_row<R>(&self, row: usize, consume: impl FnOnce(&[F]) -> R) -> R {
        if let Some((piece, local)) = self.placement.locate(row) {
            consume(&self.sources[piece.slot].unwrap().row_slice(local))
        } else {
            consume(self.padding)
        }
    }

    // This is only a bounding interval. Original pad rows interleaved with
    // stored rows inside it are still read through their actual piece.
    pub(crate) fn extent(&self) -> std::ops::Range<usize> {
        self.support[0]..self.support[1]
    }

    pub(crate) fn padding(&self, col: usize) -> F {
        self.padding[col]
    }

    /// Commit Main in the placed layout. Only the actual constant suffix
    /// can be left implicit by the contiguous compressed matrix encoding.
    pub fn materialize_main(&self) -> CompressedMatrix<F> {
        use crate::engine::trace::PaddingRow;
        use p3_matrix::dense::RowMajorMatrix;
        use p3_maybe_rayon::prelude::*;
        let width = self.padding.len();
        let mut values = vec![F::zero(); self.support[1] * width];
        values.par_chunks_mut(width).enumerate().for_each(|(row, values)| {
            self.with_row(row, |source| values.copy_from_slice(source));
        });
        CompressedMatrix::new(
            RowMajorMatrix::new(values, width),
            PaddingRow::General(self.padding.to_vec()),
            1 << self.placement.log_height(),
        )
    }

    pub(crate) fn evaluate<E: ExtensionField<F>>(&self, point: &[E]) -> Vec<E> {
        let padding = self.padding.iter().copied().map(E::from_base).collect::<Vec<_>>();
        let columns = (0..padding.len()).collect::<Vec<_>>();
        self.placement.endpoint(point, &padding, |piece| {
            let weights = crate::engine::multilinear::numeric_eq_table(&point[..piece.log_height]);
            crate::engine::openings::evaluate_columns(
                self.sources[piece.slot].unwrap(),
                &weights,
                &columns,
            )
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        engine::{
            multilinear::eq_table,
            openings::evaluate_columns,
            recursive::{OriginalDirectory, PrepOriginal},
            rows::{PrepRows, RowSources},
            trace::PaddingRow,
        },
        ir::program::{RowVar, Source},
        protocol::{Challenge as E, ConfigClass, NativeRecursiveSuite, Val as F},
        ProofProtocol,
    };
    use p3_field::AbstractExtensionField;
    use p3_matrix::{dense::RowMajorMatrix, Dimensions};
    use pcs::whir::{mlpcs::MlPCS, transcript::CanObserve, PairedBatchKind};
    use std::sync::Arc;

    #[test]
    fn virtual_prep_matches_literal_rows_at_non_boolean_point() {
        let f = F::from_canonical_usize;
        let make = |values: &[usize], pad, h: usize| {
            CompressedMatrix::new(
                RowMajorMatrix::new(values.iter().copied().map(f).collect(), 2),
                PaddingRow::General(vec![f(pad), f(pad + 1)]),
                1usize << h,
            )
        };
        let a = make(&[2, 3, 4, 5, 6, 7], 8, 2);
        let b = make(&[10, 11], 12, 1);
        let c = make(&[14, 15], 16, 0);
        let placement = FamilyPlacement::new(&[Some(0), Some(2), None, Some(1)], 22).unwrap();
        let sources = [Some(&c), Some(&a), None, Some(&b)];
        let padding = [f(18), f(19)];
        let rows = PlacedRows::new(&placement, &sources, &padding).unwrap();
        // A has tag 0 (even rows); B has tag 1 (1 mod 4); C has tag 3.
        let literal = [[2, 3], [10, 11], [4, 5], [14, 15], [6, 7], [12, 13], [8, 9], [18, 19]];
        for (i, row) in literal.iter().enumerate() {
            assert_eq!([rows.get(i, 0), rows.get(i, 1)], row.map(f));
        }
        let point = core::array::from_fn::<_, 3, _>(|i| E::from_base_fn(|j| f(2 + i + 7 * j)));
        let expected = eq_table(&point)
            .into_iter()
            .zip(literal)
            .fold([E::zero(); 2], |sum, (w, row)| core::array::from_fn(|c| sum[c] + w * f(row[c])));
        let actual = placement.endpoint(&point, &padding.map(E::from_base), |piece| {
            let weights = eq_table(&point[..piece.log_height]);
            evaluate_columns(sources[piece.slot].unwrap(), &weights, &[0, 1])
        });
        assert_eq!(actual, expected);

        // Two pieces share one original and its local point. The family
        // occupies four variables even though the joint point has five.
        let repeated = FamilyPlacement::new(&[Some(2), Some(2), Some(1), Some(0)], 22).unwrap();
        let joint = core::array::from_fn::<_, 5, _>(|i| E::from_base_fn(|j| f(3 + 2 * i + 7 * j)));
        let family = &joint[..4];
        let mut repeated_rows = [[18, 19]; 16];
        for (r, values) in [[2, 3], [4, 5], [6, 7], [8, 9]].into_iter().enumerate() {
            repeated_rows[4 * r] = values;
            repeated_rows[4 * r + 2] = values;
        }
        repeated_rows[1] = [10, 11];
        repeated_rows[9] = [12, 13];
        repeated_rows[5] = [14, 15];
        let expected =
            repeated_rows.iter().enumerate().fold([E::zero(); 2], |sum, (row, values)| {
                let weight = family
                    .iter()
                    .enumerate()
                    .map(|(j, &u)| if row & (1 << (3 - j)) == 0 { E::one() - u } else { u })
                    .product::<E>();
                core::array::from_fn(|c| sum[c] + weight * f(values[c]))
            });
        let opened = [&a, &b, &c].map(|source| {
            let h = source.total_height.ilog2() as usize;
            evaluate_columns(source, &eq_table(&family[..h]), &[0, 1])
        });
        let actual = repeated
            .grouped_weights(family, |piece| [0, 0, 1, 2][piece.slot])
            .into_iter()
            .fold(padding.map(E::from_base), |sum, (origin, weight)| {
                core::array::from_fn(|c| sum[c] + weight * (opened[origin][c] - f(18 + c)))
            });
        assert_eq!(actual, expected);

        // The taller unused pool remains authenticated in the first original
        // tree. All three Prep claims and Main use one Compact opening.
        let unused = make(&[30, 31], 32, 5);
        let main = rows.materialize_main();
        let source =
            RowSources::<_, std::convert::Infallible>::new(&main, Some(PrepRows::Virtual(rows)));
        let indices = [0, 0, 1, 0, 2, 1, 3, 0];
        let selectors = [RowVar::First, RowVar::Last, RowVar::Index];
        let positions = [[1, 1, 0, 1, 0, 0, 0, 0], [0, 0, 0, 1, 0, 1, 1, 0], indices];
        let scopes = [2, 4, 2, 1, 2, 4, 2, 0];
        for (i, row) in literal.iter().enumerate() {
            for (c, value) in row.iter().enumerate() {
                assert_eq!(source.at(i, RowVar::Source(Source::Main(c))), f(*value));
                assert_eq!(source.at(i, RowVar::Source(Source::Prep(c))), f(*value));
            }
            for (var, values) in selectors.into_iter().zip(positions) {
                assert_eq!(source.at(i, var), f(values[i]));
            }
            assert_eq!(source.at(i, RowVar::Scope), f(scopes[i]));
        }
        let weights = eq_table(&point);
        assert_eq!(
            placement.positions(&point),
            positions.map(|values| { weights.iter().zip(values).map(|(&w, v)| w * f(v)).sum() })
        );
        assert_eq!(
            placement.scope(&point),
            weights.iter().zip(scopes).map(|(&w, v)| w * f(v)).sum::<E>()
        );
        let batches = [vec![a, unused], vec![b], vec![c], vec![main]];
        let suite = NativeRecursiveSuite::default();
        let (roots, data): (Vec<_>, Vec<_>) = batches
            .iter()
            .enumerate()
            .map(|(i, matrices)| {
                let kind =
                    if i == 3 { PairedBatchKind::Main } else { PairedBatchKind::Preprocessed };
                suite.pcs().commit_with_options(
                    matrices.iter().collect(),
                    suite.batch_commit_options(kind, None),
                )
            })
            .unzip();
        let dims = |m: &CompressedMatrix<F>| Dimensions { width: m.width(), height: m.height() };
        let prep = batches[..3]
            .iter()
            .map(|matrices| {
                matrices
                    .iter()
                    .enumerate()
                    .map(|(i, m)| (format!("source{i}"), dims(m)))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let directory = OriginalDirectory::new(
            ConfigClass::Recursive,
            NativeRecursiveSuite::compact_geometry(),
            [2, 0, 1, 0]
                .into_iter()
                .map(|i| PrepOriginal {
                    catalog_id: i,
                    root: roots[i],
                    sources: &prep[i],
                    selected: vec![0],
                })
                .collect(),
            roots[3],
            vec![dims(&batches[3][0])],
        )
        .unwrap();
        let claims = batches
            .iter()
            .map(|matrices| {
                let source = &matrices[0];
                let weights = eq_table(&point[..source.height().ilog2() as usize]);
                vec![evaluate_columns(source, &weights, &[0, 1])]
            })
            .collect::<Vec<_>>();
        let mut prover = suite.challenger();
        for &root in &directory.roots {
            prover.observe(root);
        }
        let mut verifier = prover.clone();
        let proof = suite
            .pcs()
            .open(
                batches.into_iter().map(|m| m.into_iter().map(Arc::new).collect()).collect(),
                data,
                &point,
                &claims,
                &directory.context,
                &mut prover,
            )
            .unwrap();
        let trace = suite
            .pcs()
            .verify(
                directory.roots,
                &directory.dimensions,
                &point,
                &claims,
                &proof,
                &directory.context,
                &mut verifier,
            )
            .unwrap();
        assert_eq!(proof.query_openings.pruned.as_ref().unwrap().round_pruned.len(), 4);
        let paired = trace.paired.unwrap();
        assert_eq!(
            paired.observations.iter().map(|c| c.batch_idx).collect::<Vec<_>>(),
            [0, 0, 1, 1, 2, 2, 3, 3]
        );
        assert!(!proof.iopp_oracles.is_empty());
    }
}

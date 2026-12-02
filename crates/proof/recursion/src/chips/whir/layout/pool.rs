use super::*;
use crate::chips::RecursionAirRows;
use ::protocol::chip::{ChipIdentity, StaticChip};

// The pool index occupies the low eight bits of the (height, batch, matrix) order key.
const POOL_MATRIX_BITS: usize = 8;
const POOL_MATRIX_RADIX: usize = 1 << POOL_MATRIX_BITS;
const POOL_BATCH_BOUND: usize = if crate::chips::whir::compact::NATIVE_BATCHES
    > crate::chips::whir::compact::COMPOSITE_BATCHES
{
    crate::chips::whir::compact::NATIVE_BATCHES
} else {
    crate::chips::whir::compact::COMPOSITE_BATCHES
};
const POOL_ORDER_BITS: usize = (23 * POOL_BATCH_BOUND * POOL_MATRIX_RADIX).ilog2() as usize + 1;

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct CorePoolCols<T, const N: usize = 3, const X: usize = 0> {
    pub active: T,
    pub proof: T,
    pub info: [T; 11],
    pub batch: [T; N],
    pub root_count: [T; X],
    pub matrix_bits: [T; POOL_MATRIX_BITS],
    pub matrix_slack: [T; POOL_MATRIX_BITS],
    pub last: T,
    pub last_inverse: T,
    pub heights: [T; 24],
    pub width_bits: [T; 17],
    pub block_bits: [T; 15],
    pub missing: [T; 5],
    pub block_inverse: T,
    pub pool_active: T,
    pub span_bits: [T; 8],
    pub span_inverse: T,
    pub source_bits: [T; 8],
    pub identity: T,
    pub previous_height: T,
    pub previous_identity: T,
    pub previous_n: T,
    pub previous_offset: T,
    pub first: T,
    pub matrix_inverse: T,
    pub same_height: T,
    pub height_inverse: T,
    pub height_gap: [T; 5],
    pub identity_gap: [T; 8],
    pub same_n: T,
    pub n_inverse: T,
    pub offset: T,
    pub finish_bits: [T; 21],
    pub order_out: [T; 4],
    pub unit_close: T,
    pub global_index_bits: [T; 13],
    pub global_slack_bits: [T; 13],
    pub global_last: T,
    pub global_slack_inverse: T,
    pub global_previous_key: T,
    pub global_key: T,
    pub global_out_key: T,
    pub global_gap_bits: [T; POOL_ORDER_BITS],
    pub global_base_bits: [T; 17],
    pub global_finish_bits: [T; 17],
}
impl<T: AbstractField, const N: usize, const X: usize> CorePoolCols<T, N, X> {
    fn integer(bits: &[T]) -> T {
        bits.iter()
            .enumerate()
            .fold(T::zero(), |s, (i, bit)| s + bit.clone() * T::from_canonical_usize(1 << i))
    }
    pub fn matrix(&self) -> T {
        Self::integer(&self.matrix_bits)
    }
    pub fn logical_width(&self) -> T {
        Self::integer(&self.width_bits)
    }
    pub fn blocks(&self) -> T {
        Self::integer(&self.block_bits)
    }
    pub fn spans(&self) -> T {
        Self::integer(&self.span_bits)
    }
    pub fn last_source(&self) -> T {
        Self::integer(&self.source_bits)
    }
    pub fn finish(&self) -> T {
        Self::integer(&self.finish_bits)
    }
    pub fn global_index(&self) -> T {
        Self::integer(&self.global_index_bits)
    }
    pub fn global_base(&self) -> T {
        Self::integer(&self.global_base_bits)
    }
}
fn pb<AB: NativeAirBuilder<F = F>, const N: usize, const X: usize>(
    q: &CorePoolCols<AB::VarMaybeExt, N, X>,
) -> AB::VarMaybeExt {
    if N == 3 {
        q.batch[1].clone() + q.batch[2].clone() * f(2)
    } else {
        q.batch.iter().enumerate().fold(AB::zero_maybe(), |s, (i, v)| s + v.clone() * f(i))
    }
}
fn h<AB: NativeAirBuilder<F = F>, const N: usize, const X: usize>(
    q: &CorePoolCols<AB::VarMaybeExt, N, X>,
) -> AB::VarMaybeExt {
    q.heights.iter().enumerate().fold(AB::zero_maybe(), |s, (i, v)| s + v.clone() * f(i))
}
fn n<AB: NativeAirBuilder<F = F>, const N: usize, const X: usize>(
    q: &CorePoolCols<AB::VarMaybeExt, N, X>,
    geometry: pcs::whir::paired::CompactGeometry,
) -> AB::VarMaybeExt {
    q.heights.iter().enumerate().fold(AB::zero_maybe(), |s, (i, v)| {
        s + v.clone() * f(i.min(geometry.row_bits()) + geometry.prefix_bits())
    })
}
fn t<AB: NativeAirBuilder<F = F>, const N: usize, const X: usize>(
    q: &CorePoolCols<AB::VarMaybeExt, N, X>,
    geometry: pcs::whir::paired::CompactGeometry,
) -> AB::VarMaybeExt {
    q.heights.iter().enumerate().fold(AB::zero_maybe(), |s, (i, v)| {
        s + v.clone() * f(i.saturating_sub(geometry.row_bits()))
    })
}
fn len<AB: NativeAirBuilder<F = F>, const N: usize, const X: usize>(
    q: &CorePoolCols<AB::VarMaybeExt, N, X>,
    geometry: pcs::whir::paired::CompactGeometry,
) -> AB::VarMaybeExt {
    q.heights.iter().enumerate().fold(AB::zero_maybe(), |s, (i, v)| {
        s + v.clone() * f(1 << i.saturating_sub(geometry.row_bits()))
    })
}
fn pool_denoms<AB: NativeAirBuilder<F = F>, const N: usize, const X: usize>(
    b: &AB,
    q: &CorePoolCols<AB::VarMaybeExt, N, X>,
    geometry: pcs::whir::paired::CompactGeometry,
) -> Vec<AB::VarExt> {
    let bus = |s, p| RecursionNativeAirBus::new(s).denominator_for_proof(b, q.proof.clone(), p);
    let id = pb::<AB, N, X>(q);
    let one = c::<AB>(1);
    let mut out = vec![
        bus(CORE_LAYOUT_INFO_SCHEMA, q.info.to_vec()),
        bus(
            CORE_POOL_ORDER_CHAIN_SCHEMA,
            vec![
                id.clone(),
                q.matrix(),
                q.previous_height.clone(),
                q.previous_identity.clone(),
                q.previous_n.clone(),
                q.previous_offset.clone(),
            ],
        ),
        bus(
            CORE_POOL_ORDER_CHAIN_SCHEMA,
            vec![
                id.clone(),
                q.matrix() + one.clone(),
                q.order_out[0].clone(),
                q.order_out[1].clone(),
                q.order_out[2].clone(),
                q.order_out[3].clone(),
            ],
        ),
        bus(
            CORE_POOL_INFO_SCHEMA,
            vec![
                id.clone(),
                q.matrix(),
                h::<AB, N, X>(q),
                n::<AB, N, X>(q, geometry),
                t::<AB, N, X>(q, geometry),
                q.logical_width(),
                q.blocks(),
                q.offset.clone(),
                q.pool_active.clone(),
            ],
        ),
        bus(
            CORE_SOURCE_POOL_SCHEMA,
            vec![id.clone(), q.matrix(), h::<AB, N, X>(q), q.pool_active.clone()],
        ),
        bus(
            CORE_POOL_SPAN_CHAIN_SCHEMA,
            vec![id.clone(), q.matrix(), c::<AB>(0), c::<AB>(0), c::<AB>(0)],
        ),
        bus(
            CORE_POOL_SPAN_CHAIN_SCHEMA,
            vec![id.clone(), q.matrix(), q.spans(), q.last_source(), q.logical_width()],
        ),
        bus(CORE_BLOCK_CURSOR_SCHEMA, vec![id.clone(), q.matrix(), c::<AB>(0)]),
        bus(CORE_BLOCK_CURSOR_SCHEMA, vec![id.clone(), q.matrix(), q.blocks()]),
        bus(
            CORE_UNIT_WIDTH_SCHEMA,
            vec![id.clone(), q.previous_n.clone(), q.previous_offset.clone()],
        ),
        bus(CORE_UNIT_WIDTH_SCHEMA, vec![id.clone(), n::<AB, N, X>(q, geometry), q.finish()]),
        bus(
            CORE_GLOBAL_POOL_CHAIN_SCHEMA,
            vec![q.global_index(), q.global_previous_key.clone(), q.global_base()],
        ),
        bus(
            CORE_GLOBAL_POOL_CHAIN_SCHEMA,
            vec![q.global_index() + one, q.global_out_key.clone(), q.global_base() + q.blocks()],
        ),
        bus(CORE_GLOBAL_BLOCK_BASE_SCHEMA, vec![id.clone(), q.matrix(), q.global_base()]),
    ];
    if X != 0 {
        out.push(bus(COMPOSITE_POOL_COUNT_SCHEMA, vec![id, q.root_count[0].clone()]));
    }
    out
}
fn eval_global_order<AB: NativeAirBuilder<F = F>, const N: usize, const X: usize>(
    b: &mut AB,
    q: &CorePoolCols<AB::VarMaybeExt, N, X>,
    geometry: pcs::whir::paired::CompactGeometry,
) {
    boolean(b, q.global_last.clone());
    b.assert_eq(
        q.global_out_key.clone(),
        (c::<AB>(1) - q.global_last.clone()) * q.global_key.clone(),
    );
    range(b, q.global_index(), &q.global_index_bits);
    range(b, q.global_base(), &q.global_base_bits);
    for bit in q.global_slack_bits.iter().chain(&q.global_gap_bits).chain(&q.global_finish_bits) {
        boolean(b, bit.clone());
    }
    let slack = unpack::<AB>(&q.global_slack_bits);
    b.assert_zero(
        q.active.clone() * (q.global_index() + c::<AB>(1) + slack.clone() - q.info[4].clone()),
    );
    b.assert_eq(
        slack.clone() * q.global_slack_inverse.clone(),
        q.active.clone() - q.global_last.clone(),
    );
    b.assert_zero(q.global_last.clone() * slack);
    b.assert_zero(
        q.active.clone()
            * (q.global_key.clone()
                - c::<AB>(1)
                - ((c::<AB>(22) - n::<AB, N, X>(q, geometry)) * f(N) + pb::<AB, N, X>(q))
                    * f(POOL_MATRIX_RADIX)
                - q.matrix()),
    );
    b.assert_zero(
        q.active.clone()
            * (q.global_key.clone()
                - q.global_previous_key.clone()
                - c::<AB>(1)
                - unpack::<AB>(&q.global_gap_bits)),
    );
    b.assert_zero(
        q.active.clone() * (q.global_base() + q.blocks() - unpack::<AB>(&q.global_finish_bits)),
    );
}
#[derive(Clone, Copy, Debug, Default)]
pub struct CorePoolAir<const N: usize = 3, const X: usize = 0>(
    pub pcs::whir::paired::CompactGeometry,
    pub Option<usize>,
);
impl<const N: usize, const X: usize> BaseAir<F> for CorePoolAir<N, X> {
    fn width(&self) -> usize {
        CorePoolCols::<u8, N, X>::width()
    }
}
impl<AB: NativeAirBuilder<F = F>, const N: usize, const X: usize> NativeAir<AB>
    for CorePoolAir<N, X>
{
    fn width(&self) -> usize {
        CorePoolCols::<u8, N, X>::width()
    }
    fn required_max_beta_power(&self) -> usize {
        13
    }
    fn build(&self, b: &mut AB) {
        {
            let q: &CorePoolCols<AB::VarMaybeExt, N, X> = b.main().borrow();
            for d in pool_denoms(b, q, self.0) {
                b.retain_precomputed(d);
            }
        }
        {
            let r = b.project_columns((0..CorePoolCols::<u8, N, X>::width()).map(RowColumn::Main));
            let row = r.row_slice(0);
            let q: &CorePoolCols<AB::VarMaybeExt, N, X> = row.as_ref().borrow();
            b.recv(q.active.clone());
            b.recv(q.active.clone());
            b.send(q.active.clone());
            b.send(q.blocks());
            b.send(q.spans());
            b.send(q.active.clone());
            b.recv(q.active.clone());
            b.send(q.active.clone());
            b.recv(q.active.clone());
            b.send(q.unit_close.clone());
            b.send(q.last.clone());
            b.recv(q.active.clone());
            b.send(q.active.clone());
            b.send(q.blocks());
            if X != 0 {
                b.recv(q.active.clone());
            }
        }
        {
            let r = b.project_columns((0..CorePoolCols::<u8, N, X>::width()).map(RowColumn::Main));
            let row = r.row_slice(0);
            let q: &CorePoolCols<AB::VarMaybeExt, N, X> = row.as_ref().borrow();
            let geometry = self.0;
            boolean(b, q.active.clone());
            if let Some(proof) = self.1 {
                b.assert_zero(q.active.clone() * (q.proof.clone() - c::<AB>(proof)));
            }
            for flag in &q.heights[geometry.source_log_height() + 1..] {
                b.assert_zero(flag.clone());
            }
            for flags in [&q.batch[..], &q.heights[..]] {
                for flag in flags {
                    boolean(b, flag.clone());
                }
                b.assert_eq(
                    flags.iter().cloned().fold(AB::zero_maybe(), |s, v| s + v),
                    q.active.clone(),
                );
            }
            for flag in [
                q.last.clone(),
                q.pool_active.clone(),
                q.first.clone(),
                q.same_height.clone(),
                q.same_n.clone(),
            ] {
                boolean(b, flag);
            }
            for bit in &q.matrix_bits {
                boolean(b, bit.clone());
            }
            for bit in &q.width_bits {
                boolean(b, bit.clone());
            }
            for bit in &q.block_bits {
                boolean(b, bit.clone());
            }
            for bit in &q.span_bits {
                boolean(b, bit.clone());
            }
            for bit in &q.source_bits {
                boolean(b, bit.clone());
            }
            for bit in &q.finish_bits {
                boolean(b, bit.clone());
            }
            for (i, v) in
                [h::<AB, N, X>(q), q.identity.clone(), n::<AB, N, X>(q, geometry), q.finish()]
                    .into_iter()
                    .enumerate()
            {
                b.assert_eq(
                    q.order_out[i].clone(),
                    (c::<AB>(1) - q.last.clone()) * v
                        + q.last.clone() * c::<AB>(if i == 0 { 24 } else { 0 }),
                );
            }
            b.assert_eq(
                q.unit_close.clone(),
                (q.active.clone() - q.first.clone()) * (c::<AB>(1) - q.same_n.clone()),
            );
            let (count, prep) = if X == 0 {
                (
                    (0..3).fold(AB::zero_maybe(), |s, i| {
                        s + q.batch[i].clone() * q.info[8 + i].clone()
                    }),
                    q.batch[0].clone(),
                )
            } else {
                (
                    q.root_count[0].clone(),
                    if X == 2 {
                        q.batch[..crate::chips::whir::compact::NATIVE_PREP_SLOTS]
                            .iter()
                            .cloned()
                            .sum()
                    } else {
                        q.active.clone() - q.batch[N - 2].clone() - q.batch[N - 1].clone()
                    },
                )
            };
            let main = if X == 0 {
                q.batch[1].clone() + q.batch[2].clone()
            } else {
                q.active.clone() - prep.clone()
            };
            for bit in &q.matrix_slack {
                boolean(b, bit.clone());
            }
            let slack = unpack::<AB>(&q.matrix_slack);
            b.assert_zero(q.active.clone() * (q.matrix() + c::<AB>(1) + slack.clone() - count));
            b.assert_eq(slack.clone() * q.last_inverse.clone(), q.active.clone() - q.last.clone());
            b.assert_zero(q.last.clone() * slack);
            b.assert_zero((c::<AB>(1) - q.active.clone()) * q.blocks());
            b.assert_zero((c::<AB>(1) - q.active.clone()) * q.spans());
            b.assert_eq(q.blocks() * q.block_inverse.clone(), q.active.clone());
            for bit in &q.missing {
                boolean(b, bit.clone());
            }
            for bit in &q.missing[geometry.prefix_bits()..] {
                b.assert_zero(bit.clone());
            }
            b.assert_zero(
                q.active.clone()
                    * (q.blocks() * f(geometry.lanes())
                        - q.logical_width()
                        - unpack::<AB>(&q.missing)),
            );
            b.assert_eq(q.spans() * q.span_inverse.clone(), q.active.clone());
            b.assert_zero(main.clone() * (q.pool_active.clone() - c::<AB>(1)));
            b.assert_zero(prep.clone() * (q.spans() - c::<AB>(1)));
            b.assert_zero(prep.clone() * (q.last_source() - q.identity.clone() - c::<AB>(1)));
            b.assert_eq(q.matrix() * q.matrix_inverse.clone(), q.active.clone() - q.first.clone());
            b.assert_zero(q.first.clone() * q.matrix());
            b.assert_zero(q.first.clone() * (q.previous_height.clone() - c::<AB>(24)));
            b.assert_zero(q.first.clone() * q.previous_n.clone());
            b.assert_zero(q.first.clone() * q.previous_offset.clone());
            b.assert_zero(q.first.clone() * q.previous_identity.clone());
            let hd = q.previous_height.clone() - h::<AB, N, X>(q);
            for bit in &q.height_gap {
                boolean(b, bit.clone());
            }
            b.assert_zero(q.active.clone() * (hd.clone() - unpack::<AB>(&q.height_gap)));
            b.assert_eq(
                hd.clone() * q.height_inverse.clone(),
                q.active.clone() - q.same_height.clone(),
            );
            b.assert_zero(q.same_height.clone() * hd);
            b.assert_zero(main.clone() * q.same_height.clone());
            for bit in &q.identity_gap {
                boolean(b, bit.clone());
            }
            b.assert_zero(
                q.same_height.clone()
                    * (q.identity.clone()
                        - q.previous_identity.clone()
                        - c::<AB>(1)
                        - unpack::<AB>(&q.identity_gap)),
            );
            let nd = q.previous_n.clone() - n::<AB, N, X>(q, geometry);
            b.assert_eq(nd.clone() * q.n_inverse.clone(), q.active.clone() - q.same_n.clone());
            b.assert_zero(q.same_n.clone() * nd);
            b.assert_zero(
                q.active.clone()
                    * (q.offset.clone() - q.same_n.clone() * q.previous_offset.clone()),
            );
            b.assert_zero(
                q.active.clone()
                    * (q.finish() - q.offset.clone() - q.blocks() * len::<AB, N, X>(q, geometry)),
            );
            eval_global_order(b, q, geometry);
        }
    }
}
impl<const N: usize, const X: usize> CorePoolAir<N, X> {
    fn populated_rows(&self, r: &RecursionRecord) -> usize {
        r.proof_records
            .iter()
            .filter(|p| self.1.is_none_or(|proof| proof == p.proof_idx))
            .filter_map(|p| p.whir.compact.as_ref())
            .flat_map(|c| &c.inventory.layouts)
            .map(|l| l.pools().len())
            .sum::<usize>()
    }
}
impl<const N: usize, const X: usize> AirSchema<F> for CorePoolAir<N, X> {
    fn identity(&self) -> ChipIdentity {
        if self.0 == pcs::whir::paired::CompactGeometry::BUNDLE {
            ChipIdentity::Static(StaticChip::WhirBundlePool)
        } else if X == 0 {
            ChipIdentity::Static(StaticChip::WhirPool)
        } else if X == 2 {
            ChipIdentity::Static(StaticChip::WhirHartPool)
        } else {
            ChipIdentity::Static(StaticChip::WhirRosterPool)
        }
    }
}

impl<const N: usize, const X: usize> RecursionAirRows for CorePoolAir<N, X> {
    fn included(&self, r: &RecursionRecord) -> bool {
        r.proof_records
            .iter()
            .any(|p| self.1.is_none_or(|proof| proof == p.proof_idx) && p.whir.compact.is_some())
    }

    fn num_rows(&self, r: &RecursionRecord) -> Option<usize> {
        Some(self.populated_rows(r).max(2).next_power_of_two())
    }

    fn generate_trace(&self, r: &RecursionRecord) -> CompressedMatrix<F> {
        let populated = self.populated_rows(r);
        let rows = populated.max(2).next_power_of_two();
        let mut data = vec![F::zero(); populated * CorePoolCols::<u8, N, X>::width()];
        let mut dst = data.chunks_exact_mut(CorePoolCols::<u8, N, X>::width());
        for p in &r.proof_records {
            if self.1.is_some_and(|id| id != p.proof_idx) {
                continue;
            }
            let Some(core) = &p.whir.compact else {
                continue;
            };
            let mut previous = 0;
            let global = core
                .preparation
                .blocks
                .iter()
                .filter(|b| b.block_idx == 0)
                .enumerate()
                .map(|(index, block)| {
                    let pool = &core.inventory.layout_for_slot(block.batch_idx).unwrap().pools()
                        [block.matrix_idx];
                    let key = 1
                        + ((22 - pool.physical_log_height) * N + block.batch_idx)
                            * POOL_MATRIX_RADIX
                        + block.matrix_idx;
                    let entry = (
                        (block.batch_idx, block.matrix_idx),
                        (index, block.global_block_idx, previous, key),
                    );
                    previous = key;
                    entry
                })
                .collect::<std::collections::BTreeMap<_, _>>();
            for (slot, layout) in core.inventory.layouts.iter().enumerate() {
                let batch = core.inventory.slot(slot);
                let (mut ph, mut pi, mut pn, mut po) = (24usize, 0usize, 0usize, 0usize);
                for (matrix, pool) in layout.pools().iter().enumerate() {
                    let q: &mut CorePoolCols<F, N, X> = dst.next().unwrap().borrow_mut();
                    let h = pool.original_log_height;
                    let n = pool.physical_log_height;
                    let same = pn == n;
                    let offset = if same { po } else { 0 };
                    let finish = offset + pool.blocks * (1 << pool.tail_log_height);
                    q.active = F::one();
                    q.proof = f(p.proof_idx);
                    q.info = crate::chips::whir::prelude::info(p, core);
                    q.batch[batch] = F::one();
                    if X != 0 {
                        q.root_count[0] = f(layout.pools().len());
                    }

                    q.matrix_bits = bits(matrix);
                    let slack = layout.pools().len() - matrix - 1;
                    q.matrix_slack = bits(slack);
                    q.last = f(usize::from(slack == 0));
                    q.last_inverse = inverse(slack);
                    q.heights[h] = F::one();

                    q.width_bits = bits(pool.logical_width);

                    q.block_bits = bits(pool.blocks);
                    q.missing = bits(self.0.lanes() * pool.blocks - pool.logical_width);
                    q.block_inverse = inverse(pool.blocks);
                    q.pool_active = f(usize::from(
                        layout.kind() != PairedBatchKind::Preprocessed
                            || core.inventory.active_sources[slot].contains(&pool.spans[0].source),
                    ));

                    q.span_bits = bits(pool.spans.len());
                    q.span_inverse = inverse(pool.spans.len());
                    let last = pool.spans.last().unwrap().source + 1;

                    q.source_bits = bits(last);
                    q.identity = f(pool.identity);
                    q.previous_height = f(ph);
                    q.previous_identity = f(pi);
                    q.previous_n = f(pn);
                    q.previous_offset = f(po);
                    q.unit_close = f(usize::from(matrix != 0 && !same));
                    q.first = f(usize::from(matrix == 0));
                    q.matrix_inverse = inverse(matrix);
                    q.same_height = f(usize::from(ph == h));
                    q.height_inverse = inverse(ph - h);
                    q.height_gap = bits(ph - h);
                    q.identity_gap = bits(if ph == h { pool.identity - pi - 1 } else { 0 });
                    q.same_n = f(usize::from(same));
                    q.n_inverse = if pn == n { F::zero() } else { (f(pn) - f(n)).inverse() };
                    q.offset = f(offset);

                    q.finish_bits = bits(finish);
                    q.order_out = if slack == 0 {
                        [f(24), F::zero(), F::zero(), F::zero()]
                    } else {
                        [f(h), f(pool.identity), f(n), f(finish)]
                    };
                    let (index, base, previous, key) = global[&(batch, matrix)];
                    let slack = global.len() - index - 1;

                    q.global_index_bits = bits(index);
                    q.global_slack_bits = bits(slack);
                    q.global_last = f(usize::from(slack == 0));
                    q.global_slack_inverse = inverse(slack);
                    q.global_previous_key = f(previous);
                    q.global_key = f(key);
                    q.global_out_key = if slack == 0 { F::zero() } else { f(key) };
                    q.global_gap_bits = bits(key - previous - 1);

                    q.global_base_bits = bits(base);
                    q.global_finish_bits = bits(base + pool.blocks);
                    (ph, pi, pn, po) = (h, pool.identity, n, finish);
                }
            }
        }
        crate::chips::whir::common::compressed_values(
            data,
            CorePoolCols::<u8, N, X>::width(),
            rows.next_power_of_two(),
        )
    }
}

#[cfg(test)]
mod stage_b_tests {
    use super::*;
    use crate::seal::config::EF;
    use p3_field::AbstractExtensionField;
    use prover_core::ir::{
        program::{compile, Source},
        symbolic::SymbolicAirBuilder,
    };

    #[test]
    fn merged_global_order_is_the_old_relation_after_alias_substitution_at_extension_points() {
        for seed in 1..=8 {
            let row = (0..CorePoolCols::<u8>::width())
                .map(|i| EF::from_base_fn(|e| f(seed * 13 + i * 17 + e * 23)))
                .collect::<Vec<_>>();
            let q: &CorePoolCols<EF> = row.as_slice().borrow();
            let one = EF::one();
            let unpack =
                |bits: &[EF]| bits.iter().enumerate().map(|(i, &b)| b * f(1 << i)).sum::<EF>();
            let n = q.heights.iter().enumerate().map(|(i, &b)| b * f(i.min(19) + 3)).sum::<EF>();
            let batch = q.batch[1] + q.batch[2] * f(2);
            // Independent unmerged relation, with the identity token aliases
            // (active, total, batch, height, matrix, blocks) substituted directly.
            let mut expected = vec![
                q.global_last * (q.global_last - one),
                q.global_out_key - (one - q.global_last) * q.global_key,
            ];
            for (value, bits) in [
                (q.global_index(), &q.global_index_bits[..]),
                (q.global_base(), &q.global_base_bits[..]),
            ] {
                expected.extend(bits.iter().map(|&b| b * (b - one)));
                expected.push(value - unpack(bits));
            }
            expected.extend(
                q.global_slack_bits
                    .iter()
                    .chain(&q.global_gap_bits)
                    .chain(&q.global_finish_bits)
                    .map(|&b| b * (b - one)),
            );
            let slack = unpack(&q.global_slack_bits);
            expected.extend([
                q.active * (q.global_index() + one + slack - q.info[4]),
                slack * q.global_slack_inverse - q.active + q.global_last,
                q.global_last * slack,
                q.active
                    * (q.global_key
                        - one
                        - ((EF::from_base(f(22)) - n) * f(3) + batch) * f(POOL_MATRIX_RADIX)
                        - q.matrix()),
                q.active
                    * (q.global_key - q.global_previous_key - one - unpack(&q.global_gap_bits)),
                q.active * (q.global_base() + q.blocks() - unpack(&q.global_finish_bits)),
            ]);
            let mut builder = SymbolicAirBuilder::<F>::new_empty();
            builder.with_main_width(row.len());
            let variables = builder.main.clone();
            let columns: &CorePoolCols<_> = variables.as_slice().borrow();
            eval_global_order(&mut builder, columns, pcs::whir::paired::CompactGeometry::CORE);
            let program = compile(&builder).unwrap();
            let mut values = Vec::new();
            program.evaluate(
                |source| match source {
                    Source::Main(column) => row[column],
                    Source::Prep(_) => unreachable!("global order uses only Main columns"),
                },
                |_| unreachable!("global order uses no transcript challenges"),
                &mut values,
            );
            assert_eq!(
                program.gates.iter().map(|&gate| values[gate]).collect::<Vec<_>>(),
                expected
            );
        }
    }
}

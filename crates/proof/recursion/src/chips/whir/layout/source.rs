use super::*;
use crate::chips::RecursionAirRows;
use ::protocol::chip::{ChipIdentity, StaticChip};

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct CoreSourceCols<T, const N: usize, const X: usize> {
    pub active: T,
    pub proof: T,
    pub info: [T; 11],
    pub batch: [T; N],
    pub prep_count: [T; X],
    pub source_bits: [T; 8],
    pub source_slack: [T; 8],
    pub last: T,
    pub last_inverse: T,
    pub height: T,
    pub stored_width: T,
    pub width_bits: [T; 17],
    pub nonempty: T,
    pub width_inverse: T,
    pub claim_active: T,
    pub dim_mult: T,
    pub chip: T,
    pub batch_pos: T,
    pub static_id: T,
    pub stable: [T; 2],
    pub main_active: T,
    pub main_height: T,
    pub matrix: T,
    pub start: T,
    pub span: T,
    pub previous: T,
    pub source_gap: [T; 8],
    pub claim_cursor: T,
    pub next_source: T,
    pub next_claim: T,
}
impl<T: AbstractField, const N: usize, const X: usize> CoreSourceCols<T, N, X> {
    fn integer(bits: &[T]) -> T {
        bits.iter()
            .enumerate()
            .fold(T::zero(), |s, (i, bit)| s + bit.clone() * T::from_canonical_usize(1 << i))
    }
    pub fn source(&self) -> T {
        Self::integer(&self.source_bits)
    }
    pub fn logical_width(&self) -> T {
        Self::integer(&self.width_bits)
    }
}
pub(super) fn batch<AB: NativeAirBuilder<F = F>, const N: usize, const X: usize>(
    q: &CoreSourceCols<AB::VarMaybeExt, N, X>,
) -> AB::VarMaybeExt {
    if N == 3 {
        q.batch[1].clone() + q.batch[2].clone() * f(2)
    } else {
        q.batch.iter().enumerate().fold(AB::zero_maybe(), |s, (i, v)| s + v.clone() * f(i))
    }
}
pub(super) fn source_info<AB: NativeAirBuilder<F = F>, const N: usize, const X: usize>(
    q: &CoreSourceCols<AB::VarMaybeExt, N, X>,
) -> Vec<AB::VarMaybeExt> {
    vec![
        batch::<AB, N, X>(q),
        q.source(),
        q.height.clone(),
        q.logical_width(),
        q.claim_active.clone(),
        q.chip.clone(),
        q.batch_pos.clone(),
        q.static_id.clone(),
        q.matrix.clone(),
        q.start.clone(),
        q.claim_cursor.clone(),
        q.info[7].clone(),
    ]
}
pub(super) fn source_denoms<AB: NativeAirBuilder<F = F>, const N: usize, const X: usize>(
    b: &AB,
    q: &CoreSourceCols<AB::VarMaybeExt, N, X>,
) -> Vec<AB::VarExt> {
    let bus = |s, p| RecursionNativeAirBus::new(s).denominator_for_proof(b, q.proof.clone(), p);
    let id = batch::<AB, N, X>(q);
    let mut out = vec![
        bus(CORE_LAYOUT_INFO_SCHEMA, q.info.to_vec()),
        bus(CORE_CLAIMS_CURSOR_SCHEMA, vec![id.clone(), q.source(), q.claim_cursor.clone()]),
        bus(
            CORE_CLAIMS_CURSOR_SCHEMA,
            vec![id.clone() + q.last.clone(), q.next_source.clone(), q.next_claim.clone()],
        ),
        bus(
            PROOF_SHAPE_BATCH_DIM_SCHEMA,
            vec![
                id.clone(),
                q.batch_pos.clone(),
                q.chip.clone(),
                q.static_id.clone(),
                q.stored_width.clone(),
                q.height.clone(),
            ],
        ),
        bus(
            CORE_PREP_PRESENCE_SCHEMA,
            vec![
                q.static_id.clone(),
                q.stable[0].clone(),
                q.stable[1].clone(),
                q.logical_width(),
                q.main_active.clone(),
                q.chip.clone(),
                q.main_height.clone(),
            ],
        ),
        bus(CORE_ACTIVE_CHIP_SCHEMA, vec![q.static_id.clone(), q.chip.clone(), q.height.clone()]),
        bus(CORE_SOURCE_INFO_SCHEMA, source_info::<AB, N, X>(q)),
        bus(CORE_SOURCE_COLUMN_CURSOR_SCHEMA, vec![id.clone(), q.source(), c::<AB>(0)]),
        bus(CORE_SOURCE_COLUMN_CURSOR_SCHEMA, vec![id.clone(), q.source(), q.logical_width()]),
        bus(
            CORE_POOL_SPAN_CHAIN_SCHEMA,
            vec![id.clone(), q.matrix.clone(), q.span.clone(), q.previous.clone(), q.start.clone()],
        ),
        bus(
            CORE_POOL_SPAN_CHAIN_SCHEMA,
            vec![
                id.clone(),
                q.matrix.clone(),
                q.span.clone() + c::<AB>(1),
                q.source() + c::<AB>(1),
                q.start.clone() + q.logical_width(),
            ],
        ),
    ];
    out.push(bus(
        CORE_SOURCE_POOL_SCHEMA,
        vec![id, q.matrix.clone(), q.height.clone(), q.claim_active.clone()],
    ));
    out.push(bus(
        COMPOSITE_PREP_SOURCE_SCHEMA,
        vec![
            batch::<AB, N, X>(q),
            q.source(),
            q.height.clone(),
            q.logical_width(),
            q.prep_count[0].clone(),
            q.claim_active.clone(),
            q.batch_pos.clone(),
            q.static_id.clone(),
        ],
    ));
    out
}
#[derive(Clone, Copy, Debug, Default)]
pub struct CoreSourceAir<const N: usize, const X: usize>;
impl<const N: usize, const X: usize> BaseAir<F> for CoreSourceAir<N, X> {
    fn width(&self) -> usize {
        CoreSourceCols::<u8, N, X>::width()
    }
}
impl<AB: NativeAirBuilder<F = F>, const N: usize, const X: usize> NativeAir<AB>
    for CoreSourceAir<N, X>
{
    fn width(&self) -> usize {
        CoreSourceCols::<u8, N, X>::width()
    }
    fn required_max_beta_power(&self) -> usize {
        14
    }
    fn build(&self, b: &mut AB) {
        {
            let q: &CoreSourceCols<AB::VarMaybeExt, N, X> = b.main().borrow();
            for d in source_denoms(b, q) {
                b.retain_precomputed(d);
            }
        }
        {
            let r =
                b.project_columns((0..CoreSourceCols::<u8, N, X>::width()).map(RowColumn::Main));
            let row = r.row_slice(0);
            let q: &CoreSourceCols<AB::VarMaybeExt, N, X> = row.as_ref().borrow();
            b.recv(q.active.clone());
            b.recv(q.active.clone());
            b.send(q.active.clone());
            b.recv(q.dim_mult.clone());
            b.recv(AB::zero_maybe());
            b.send(if X == 2 { AB::zero_maybe() } else { q.batch[N - 2].clone() });
            b.send(q.logical_width());
            b.send(q.nonempty.clone());
            b.recv(q.nonempty.clone());
            b.recv(q.nonempty.clone());
            b.send(q.nonempty.clone());
            b.recv(q.nonempty.clone());
            if X == 2 {
                b.recv(q.active.clone());
            } else {
                b.recv(q.active.clone() - q.batch[N - 2].clone());
            }
        }
        {
            let r =
                b.project_columns((0..CoreSourceCols::<u8, N, X>::width()).map(RowColumn::Main));
            let row = r.row_slice(0);
            let q: &CoreSourceCols<AB::VarMaybeExt, N, X> = row.as_ref().borrow();
            boolean(b, q.active.clone());
            for flag in &q.batch {
                boolean(b, flag.clone());
            }
            b.assert_eq(
                q.batch.iter().cloned().fold(AB::zero_maybe(), |s, v| s + v),
                q.active.clone(),
            );
            for flag in
                [q.last.clone(), q.nonempty.clone(), q.main_active.clone(), q.claim_active.clone()]
            {
                boolean(b, flag);
            }
            for bit in &q.source_bits {
                boolean(b, bit.clone());
            }
            for bit in &q.width_bits {
                boolean(b, bit.clone());
            }
            let (prep, main, perm) = if X == 2 {
                let first_main = crate::chips::whir::compact::NATIVE_PREP_SLOTS;
                let prep = q.batch[..first_main].iter().cloned().sum();
                let main = q.batch[first_main..N - 1].iter().cloned().sum();
                (prep, main, q.batch[N - 1].clone())
            } else {
                (
                    q.active.clone() - q.batch[N - 2].clone() - q.batch[N - 1].clone(),
                    q.batch[N - 2].clone(),
                    q.batch[N - 1].clone(),
                )
            };
            let count = if X == 2 {
                q.prep_count[0].clone()
            } else {
                prep.clone() * q.prep_count[0].clone()
                    + main.clone() * q.info[2].clone()
                    + perm.clone() * q.prep_count[0].clone()
            };
            for bit in &q.source_slack {
                boolean(b, bit.clone());
            }
            let slack = unpack::<AB>(&q.source_slack);
            b.assert_zero(q.active.clone() * (q.source() + c::<AB>(1) + slack.clone() - count));
            b.assert_eq(slack.clone() * q.last_inverse.clone(), q.active.clone() - q.last.clone());
            b.assert_zero(q.last.clone() * slack);
            b.assert_eq(
                q.next_source.clone(),
                (q.source() + q.active.clone()) * (c::<AB>(1) - q.last.clone()),
            );
            b.assert_eq(
                q.stored_width.clone(),
                q.logical_width() * (c::<AB>(1) + perm.clone() * f(4)),
            );
            b.assert_eq(
                q.next_claim.clone(),
                q.claim_cursor.clone() + q.claim_active.clone() * q.logical_width(),
            );
            b.assert_eq(q.logical_width() * q.width_inverse.clone(), q.nonempty.clone());
            b.assert_zero((q.active.clone() - q.nonempty.clone()) * q.logical_width());
            b.assert_eq(
                q.dim_mult.clone(),
                main.clone() + perm.clone() + prep.clone() * q.claim_active.clone(),
            );
            b.assert_eq(
                q.claim_active.clone(),
                q.nonempty.clone()
                    * (main.clone() + perm.clone() + prep.clone() * q.main_active.clone()),
            );
            b.assert_zero((main.clone() + perm.clone()) * (q.source() - q.chip.clone()));
            b.assert_zero((main.clone() + perm.clone()) * (q.source() - q.batch_pos.clone()));
            b.assert_zero(prep.clone() * (c::<AB>(1) - q.main_active.clone()) * q.chip.clone());
            b.assert_zero(
                prep.clone() * q.claim_active.clone() * (q.height.clone() - q.main_height.clone()),
            );
            b.assert_zero(prep.clone() * (q.chip.clone() - q.batch_pos.clone()));
            for bit in &q.source_gap {
                boolean(b, bit.clone());
            }
            b.assert_zero(
                q.nonempty.clone()
                    * (q.source() - q.previous.clone() - unpack::<AB>(&q.source_gap)),
            );
        }
    }
}
impl<const N: usize, const X: usize> CoreSourceAir<N, X> {
    fn populated_rows(&self, r: &RecursionRecord) -> usize {
        r.proof_records
            .iter()
            .filter(|p| p.whir.compact.is_some())
            .map(|p| sources(p).len())
            .sum::<usize>()
    }
}
impl<const N: usize, const X: usize> AirSchema<F> for CoreSourceAir<N, X> {
    fn identity(&self) -> ChipIdentity {
        if X == 2 {
            ChipIdentity::Static(StaticChip::WhirHartSource)
        } else {
            ChipIdentity::Static(StaticChip::WhirRosterSource)
        }
    }
}

impl<const N: usize, const X: usize> RecursionAirRows for CoreSourceAir<N, X> {
    fn included(&self, r: &RecursionRecord) -> bool {
        r.proof_records.iter().any(|p| p.whir.compact.is_some())
    }

    fn num_rows(&self, r: &RecursionRecord) -> Option<usize> {
        Some(self.populated_rows(r).max(2).next_power_of_two())
    }

    fn generate_trace(&self, r: &RecursionRecord) -> CompressedMatrix<F> {
        let populated = self.populated_rows(r);
        let rows = populated.max(2).next_power_of_two();
        let mut data = vec![F::zero(); populated * CoreSourceCols::<u8, N, X>::width()];
        let mut dst = data.chunks_exact_mut(CoreSourceCols::<u8, N, X>::width());
        for p in &r.proof_records {
            let Some(core) = &p.whir.compact else {
                continue;
            };
            for s in sources(p) {
                let q: &mut CoreSourceCols<F, N, X> = dst.next().unwrap().borrow_mut();
                q.active = F::one();
                q.proof = f(p.proof_idx);
                q.info = crate::chips::whir::prelude::info(p, core);
                q.batch[s.batch] = F::one();

                q.source_bits = bits(s.index);
                let count = if X == 2
                    || s.kind == PairedBatchKind::Preprocessed
                    || s.kind == PairedBatchKind::P
                {
                    core.inventory.layout_for_slot(s.batch).unwrap().source_dimensions().len()
                } else {
                    p.proof_shape.chips.len()
                };
                q.prep_count[0] = f(count);
                let slack = count - s.index - 1;
                q.source_slack = bits(slack);
                q.last = f(usize::from(slack == 0));
                q.last_inverse = inverse(slack);
                q.height = f(s.h);
                q.stored_width = f(s.width * if s.kind == PairedBatchKind::P { 5 } else { 1 });

                q.width_bits = bits(s.width);
                q.nonempty = f(usize::from(s.width > 0));
                q.width_inverse = inverse(s.width);
                q.claim_active = f(usize::from(s.active));
                q.dim_mult = f(usize::from(s.kind != PairedBatchKind::Preprocessed || s.active));
                q.chip = f(s.chip);
                q.batch_pos = f(s.batch_pos);
                q.static_id = f(s.static_id);
                q.stable = [f((s.stable & 65535) as usize), f((s.stable >> 16) as usize)];
                // P claims belong to the trusted P directory. Its consumer may
                // be in another root (Exec RF lives in F, not in wide A).
                q.main_active = f(usize::from(s.active));
                q.main_height = f(if s.active { s.h } else { 0 });
                q.matrix = f(s.matrix);
                q.start = f(s.start);
                q.span = f(s.span);
                q.previous = f(s.previous);
                q.source_gap = bits(s.index - s.previous);
                q.claim_cursor = f(s.cursor);
                q.next_source = f(if slack == 0 { 0 } else { s.index + 1 });
                q.next_claim = f(s.cursor + if s.active { s.width } else { 0 });
            }
        }
        crate::chips::whir::common::compressed_values(
            data,
            CoreSourceCols::<u8, N, X>::width(),
            rows.next_power_of_two(),
        )
    }
}

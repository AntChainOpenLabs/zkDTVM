use super::*;
use crate::chips::RecursionAirRows;
use ::protocol::chip::{ChipIdentity, StaticChip};

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct CoreColumnCols<T> {
    pub active: T,
    pub claim_mult: T,
    pub proof: T,
    pub info: [T; 12],
    pub column_bytes: [T; 3],
    pub slack_bytes: [T; 3],
    pub value: [T; 5],
    pub demand_bytes: [T; 2],
}
impl<T: AbstractField> CoreColumnCols<T> {
    fn integer(bytes: &[T]) -> T {
        bytes
            .iter()
            .enumerate()
            .fold(T::zero(), |s, (i, bit)| s + bit.clone() * T::from_canonical_usize(1 << (8 * i)))
    }
    pub fn column(&self) -> T {
        Self::integer(&self.column_bytes)
    }
    pub fn demand(&self) -> T {
        Self::integer(&self.demand_bytes)
    }
}
const CW: usize = CoreColumnCols::<u8>::width();
const _: () = assert!(CW <= 30);
fn column_denoms<AB: NativeAirBuilder<F = F>>(
    b: &AB,
    q: &CoreColumnCols<AB::VarMaybeExt>,
) -> Vec<AB::VarExt> {
    let bus = |s, p| RecursionNativeAirBus::new(s).denominator_for_proof(b, q.proof.clone(), p);
    let mut out = vec![bus(CORE_SOURCE_INFO_SCHEMA, q.info.to_vec())];
    for i in 0..2 {
        out.push(bus(
            CORE_SOURCE_COLUMN_CURSOR_SCHEMA,
            vec![q.info[0].clone(), q.info[1].clone(), q.column() + c::<AB>(i)],
        ));
    }
    for i in 0..5 {
        out.push(TranscriptEventBus::new().event(
            b,
            q.proof.clone(),
            q.info[11].clone() + (q.info[10].clone() + q.column()) * f(5) + c::<AB>(i),
            c::<AB>(0),
            c::<AB>(0),
            q.value[i].clone(),
        ));
    }
    let mut v = vec![q.info[0].clone(), q.info[8].clone(), q.info[9].clone() + q.column()];
    v.extend(q.value.iter().cloned());
    out.push(bus(CORE_ORIGINAL_COLUMN_SCHEMA, v));
    let mut opened = vec![q.info[0].clone(), q.info[6].clone(), q.info[5].clone(), q.column()];
    opened.extend(q.value.iter().cloned());
    out.push(bus(WHIR_OPENED_EVAL_SCHEMA, opened));
    out
}
#[derive(Clone, Copy, Debug, Default)]
pub struct CoreColumnAir;
impl BaseAir<F> for CoreColumnAir {
    fn width(&self) -> usize {
        CW
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for CoreColumnAir {
    fn width(&self) -> usize {
        CW
    }
    fn required_max_beta_power(&self) -> usize {
        14
    }
    fn build(&self, b: &mut AB) {
        {
            let q: &CoreColumnCols<AB::VarMaybeExt> = b.main().borrow();
            for d in column_denoms(b, q) {
                b.retain_precomputed(d);
            }
        }
        {
            let r = b.project_columns((0..CW).map(RowColumn::Main));
            let row = r.row_slice(0);
            let q: &CoreColumnCols<AB::VarMaybeExt> = row.as_ref().borrow();
            b.recv(q.active.clone());
            b.recv(q.active.clone());
            b.send(q.active.clone());
            for _ in 0..5 {
                b.recv(q.claim_mult.clone());
            }
            b.send(q.active.clone());
            b.send(q.demand());
        }
        {
            let r = b.project_columns((0..CW).map(RowColumn::Main));
            let row = r.row_slice(0);
            let q: &CoreColumnCols<AB::VarMaybeExt> = row.as_ref().borrow();
            boolean(b, q.active.clone());
            b.assert_eq(q.claim_mult.clone(), q.active.clone() * q.info[4].clone());
            for bytes in [&q.column_bytes, &q.slack_bytes] {
                for byte in &bytes[..2] {
                    crate::chips::primitives::bus::RangeCheckerBus::check_byte(
                        b,
                        byte.clone(),
                        q.active.clone(),
                    );
                }
                boolean(b, bytes[2].clone());
            }
            for byte in &q.demand_bytes {
                crate::chips::primitives::bus::RangeCheckerBus::check_byte(
                    b,
                    byte.clone(),
                    q.active.clone(),
                );
            }
            crate::chips::primitives::bus::RangeCheckerBus::check_byte(
                b,
                q.demand_bytes[1].clone() * f(32),
                q.active.clone(),
            );
            b.assert_zero((c::<AB>(1) - q.active.clone()) * q.demand());
            let slack = CoreColumnCols::<AB::VarMaybeExt>::integer(&q.slack_bytes);
            b.assert_zero(q.active.clone() * (q.column() + c::<AB>(1) + slack - q.info[3].clone()));
            for v in &q.value {
                b.assert_zero((c::<AB>(1) - q.info[4].clone()) * v.clone());
            }
            b.assert_zero((c::<AB>(1) - q.info[4].clone()) * q.demand());
        }
    }
}
impl CoreColumnAir {
    fn populated_rows(&self, r: &RecursionRecord) -> usize {
        r.proof_records
            .iter()
            .filter(|p| p.whir.compact.is_some())
            .flat_map(sources)
            .map(|s| s.width)
            .sum::<usize>()
    }
}
impl AirSchema<F> for CoreColumnAir {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Static(StaticChip::WhirColumn)
    }
}

impl RecursionAirRows for CoreColumnAir {
    fn included(&self, r: &RecursionRecord) -> bool {
        r.proof_records.iter().any(|p| p.whir.compact.is_some())
    }

    fn num_rows(&self, r: &RecursionRecord) -> Option<usize> {
        Some(self.populated_rows(r).max(2).next_power_of_two())
    }

    fn generate_trace(&self, r: &RecursionRecord) -> CompressedMatrix<F> {
        let populated = self.populated_rows(r);
        let rows = populated.max(2).next_power_of_two();
        let mut data = vec![F::zero(); populated * CW];
        let mut dst = data.chunks_exact_mut(CW);
        for p in &r.proof_records {
            let Some(core) = &p.whir.compact else {
                continue;
            };
            let values = core
                .preparation
                .observations
                .iter()
                .map(|o| ((o.batch_idx, o.source_idx, o.column_idx), o.value))
                .collect::<std::collections::BTreeMap<_, _>>();
            let demands = core
                .opened_eval_demands
                .iter()
                .map(|d| ((d.batch_id, d.batch_pos, d.chip_idx, d.value_idx), d.multiplicity))
                .collect::<std::collections::BTreeMap<_, _>>();
            for s in sources(p) {
                for col in 0..s.width {
                    let q: &mut CoreColumnCols<F> = dst.next().unwrap().borrow_mut();
                    q.active = F::one();
                    q.proof = f(p.proof_idx);
                    q.claim_mult = f(usize::from(s.active));
                    q.info = [
                        f(s.batch),
                        f(s.index),
                        f(s.h),
                        f(s.width),
                        f(usize::from(s.active)),
                        f(s.chip),
                        f(s.batch_pos),
                        f(s.static_id),
                        f(s.matrix),
                        f(s.start),
                        f(s.cursor),
                        f(s.tidx),
                    ];

                    q.column_bytes = field_bytes(col);
                    q.slack_bytes = field_bytes(s.width - col - 1);
                    let value = values.get(&(s.batch, s.index, col)).copied().unwrap_or(EF::zero());
                    q.value.copy_from_slice(value.as_base_slice());
                    // Inactive prep entries have no active chip/claim rank.
                    // Their placeholder zero ranks must not alias chip zero's
                    // real opening demand in the fixed role registry.
                    let demand = if s.active {
                        demands.get(&(s.batch, s.batch_pos, s.chip, col)).copied().unwrap_or(0)
                            as usize
                    } else {
                        0
                    };

                    q.demand_bytes = field_bytes(demand);
                }
            }
        }
        crate::chips::whir::common::compressed_values(data, CW, rows.next_power_of_two())
    }
}

fn field_bytes<const N: usize>(value: usize) -> [F; N] {
    core::array::from_fn(|i| f((value >> (8 * i)) & 255))
}

pub(crate) fn record_ranges(
    proof: &crate::dsl::system::RecursionProofRecord,
    ranges: &mut crate::dsl::system::RecursionRangePool,
) {
    let Some(core) = &proof.whir.compact else { return };
    let mut demands = std::collections::BTreeMap::<_, u32>::new();
    for demand in &core.opened_eval_demands {
        demands.insert(
            (demand.batch_id, demand.batch_pos, demand.chip_idx, demand.value_idx),
            demand.multiplicity,
        );
    }
    for source in sources(proof) {
        for col in 0..source.width {
            let position = col as u16;
            let slack = (source.width - col - 1) as u16;
            for byte in position.to_le_bytes().into_iter().chain(slack.to_le_bytes()) {
                ranges.record_byte(byte);
            }
            let count = if source.active {
                demands
                    .get(&(source.batch, source.batch_pos, source.chip, col))
                    .copied()
                    .unwrap_or(0)
            } else {
                0
            };
            let high = (count >> 8) as u8;
            for byte in [count as u8, high, high * 32] {
                ranges.record_byte(byte);
            }
        }
    }
}

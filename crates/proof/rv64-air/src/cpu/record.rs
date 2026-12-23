//! Assemble a CPU shard from instruction facts and public endpoint values.
//! Register digest authentication and external relation closure belong to
//! their proving components. This writer neither invents nor hashes RF cuts.

use core::borrow::Borrow;

use p3_field::{AbstractField, PrimeField32};
use p3_matrix::dense::RowMajorMatrix;
use prover_core::{
    engine::trace::{CompressedMatrix, PaddingRow},
    protocol::Val,
};
use rv64::byte::ByteCounts;

use super::{full_columns, witness::Fact, Air, Row, FULL_WIDTH, WIDTH};
use crate::cpu::{
    END_MICRO, END_PC, END_STEP, FULL_CLOCK_LIMIT, LOG_CAPACITY, POPULATION, PUBLIC_WIDTH,
    START_MICRO, START_PC, START_STEP,
};

pub struct Record {
    pub air: Air,
    pub main: CompressedMatrix<Val>,
    pub bytes: ByteCounts,
}

impl Record {
    /// Select the CPU layout from the public cuts and number of active physical
    /// rows. The host supplies primary and U256 micro facts; padding is synthesized.
    pub fn trace(facts: &[Fact], public: &[Val; PUBLIC_WIDTH]) -> Result<Self, &'static str> {
        Self::trace_iter(facts.iter().copied().map(Ok), public)
    }

    pub fn trace_iter(
        facts: impl ExactSizeIterator<Item = Result<Fact, &'static str>>,
        public: &[Val; PUBLIC_WIDTH],
    ) -> Result<Self, &'static str> {
        let count = facts.len();
        if count == 0 || count > 1 << LOG_CAPACITY {
            return Err("RV64 CPU shard size outside supported range");
        }
        let clock = |at: usize| -> Result<u32, &'static str> {
            let lo =
                u16::try_from(public[at].as_canonical_u32()).map_err(|_| "invalid Step limb")?;
            let hi = u16::try_from(public[at + 1].as_canonical_u32())
                .map_err(|_| "invalid Step limb")?;
            Ok(u32::from(lo) | u32::from(hi) << 16)
        };
        let start = clock(START_STEP)?;
        let end = clock(END_STEP)?;
        let full = count.is_power_of_two()
            && public[START_MICRO] == Val::zero()
            && public[END_MICRO] == Val::zero()
            && end < FULL_CLOCK_LIMIT
            && start.checked_add(count as u32) == Some(end);
        let height = count.next_power_of_two();
        let width = if full { FULL_WIDTH } else { WIDTH };
        let mut main = Vec::with_capacity((count + usize::from(count < height)) * width);
        let mut bytes = ByteCounts::default();
        let mut expected_pc = public[START_PC];
        let mut expected_step = [public[START_STEP], public[START_STEP + 1]];
        let mut expected_micro = public[START_MICRO];
        let mut population = 0usize;
        for fact in facts {
            let fact = fact?;
            if matches!(fact, Fact::Padding { .. }) {
                return Err("padding must follow all active CPU facts");
            }
            let wide = fact.main_row::<Val>(full, &mut bytes)?;
            let row: &Row<Val> = wide.as_slice().borrow();
            if (row.pc, row.step, row.is_micro) != (expected_pc, expected_step, expected_micro) {
                return Err("disconnected RV64 CPU fact");
            }
            expected_pc = row.next_pc;
            expected_step = row.next_step;
            expected_micro = row.next_micro;
            population += usize::from(matches!(fact, Fact::Main(_)));
            if full {
                main.extend(full_columns(&wide));
            } else {
                main.extend(super::tail_columns(&wide));
            }
        }
        if expected_pc != public[END_PC]
            || expected_micro != public[END_MICRO]
            || expected_step != [public[END_STEP], public[END_STEP + 1]]
            || public[POPULATION] != Val::from_canonical_usize(population)
        {
            return Err("RV64 CPU facts disagree with final public cut");
        }
        let padding = if count < height {
            if expected_micro != Val::zero() {
                return Err("padding cannot interrupt a U256 instruction");
            }
            let mut pad = Fact::Padding {
                pc: expected_pc.as_canonical_u32().checked_mul(4).ok_or("invalid PC index")?,
                step: end,
                previous_active: true,
            }
            .main_row::<Val>(false, &mut bytes)?;
            pad = super::tail_columns(&pad);
            main.extend_from_slice(&pad);
            pad[core::mem::offset_of!(Row<u8>, previous_active)] = Val::zero();
            PaddingRow::General(pad.to_vec())
        } else {
            PaddingRow::None
        };
        Ok(Self {
            air: Air { full, ..Air::default() },
            bytes,
            main: CompressedMatrix::new(RowMajorMatrix::new(main, width), padding, height),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cpu::witness::MainFact;
    use p3_matrix::Matrix;
    use rv64::{Inst, Opcode};

    const PC: u32 = 0x20_0800;
    fn add(offset: u32) -> Fact {
        Fact::Main(MainFact {
            instruction: Inst::new(Opcode::ADD, 6, 6, 1, false, true),
            pc: PC + 4 * offset,
            step: 65535 + offset,
            reads: [u64::from(offset), 1, u64::from(offset)],
            after: u64::from(offset) + 1,
            memory_before: None,
        })
    }
    fn cuts(count: u32) -> [Val; PUBLIC_WIDTH] {
        let mut pv = [Val::zero(); PUBLIC_WIDTH];
        pv[START_PC] = Val::from_canonical_u32(PC / 4);
        pv[END_PC] = Val::from_canonical_u32(PC / 4 + count);
        pv[START_STEP..START_STEP + 2].copy_from_slice(&crate::cpu::limbs_f(65535));
        pv[END_STEP..END_STEP + 2].copy_from_slice(&crate::cpu::limbs_f(65535 + count));
        pv[POPULATION] = Val::from_canonical_u32(count);
        pv
    }

    #[test]
    fn wide_multiply_crosses_a_shard_cut_at_the_same_step() {
        let code = rv64::syscalls::SyscallCode::U256XU2048_MUL as u64;
        let primary = Fact::Main(MainFact {
            instruction: Inst { kind: Opcode::ECALL, operands: rv64::Operands::GuestCall },
            pc: PC,
            step: 65535,
            reads: [0x1_0000_8004, 0x2_0000_1004, code],
            after: code,
            memory_before: None,
        });
        let micro = Fact::U256Micro { pc: PC, step: 65535, values: [0x3_0000_4004, 0x4_0000_2004] };
        let mut left = cuts(0);
        left[END_MICRO] = Val::one();
        left[POPULATION] = Val::one();
        let mut right = cuts(1);
        right[START_MICRO] = Val::one();
        right[POPULATION] = Val::zero();
        assert!(!Record::trace(&[primary], &left).unwrap().air.full);
        let r = Record::trace(&[micro], &right).unwrap();
        assert!(!r.air.full);
        let row = r.main.row_slice(0);
        let cols: &Row<Val> = row.as_ref().borrow();
        assert_eq!(row.as_ref()[60], Val::zero());
        assert_eq!(
            cols.effect[..8].iter().map(|v| v.as_canonical_u32()).collect::<Vec<_>>(),
            [0x4004, 0, 3, 0, 0x2004, 0, 4, 0]
        );
        assert!(Record::trace(&[primary, micro], &cuts(1)).is_ok());
        assert!(Record::trace(&[primary], &cuts(1)).is_err());
        assert!(Record::trace(&[micro], &cuts(1)).is_err());
    }

    #[test]
    fn batch_selects_full_or_preserves_the_first_padding_transition() {
        for count in [4u32, 5] {
            let facts = (0..count).map(add).collect::<Vec<_>>();
            let rec = Record::trace(&facts, &cuts(count)).unwrap();
            assert_eq!(rec.air.full, count == 4);
            assert_eq!(rec.main.width(), if count == 4 { FULL_WIDTH } else { WIDTH });
            assert_eq!(rec.main.height(), count.next_power_of_two() as usize);
            if count == 5 {
                assert_eq!(rec.main.get(0, 60), Val::one());
                assert_eq!(rec.main.get(5, 60), Val::zero());
                assert_eq!(rec.main.get(6, 60), Val::zero());
                assert_eq!(rec.main.get(5, 1), Val::one());
                assert_eq!(rec.main.get(6, 1), Val::zero());
                assert_eq!(rec.main.get(7, 5), cuts(5)[END_PC]);
            }
        }
        let mut byte_cut = cuts(1);
        byte_cut[START_PC] = Val::from_canonical_u32(PC);
        assert!(Record::trace(&[add(0)], &byte_cut).is_err());
        assert!(Record::trace(&[add(0), add(2)], &cuts(2)).is_err());
        assert!(Record::trace(&[add(0)], &cuts(2)).is_err());
    }
}

//! Expand integer CPU facts into the committed RV64 row and Byte multiplicities.

use core::borrow::BorrowMut;

use ::protocol::bus::EffectTuple;
use p3_field::Field;
use prover_core::engine::twist::{Operand, Row as RegisterRow};
use rv64::{byte::ByteRecord, semantics::decoded as semantics, Inst, Opcode, Operands};

use super::{ecall_main, limbs_f, rom::RomRow, row::word, Row, WIDTH};
use crate::cpu::add_sub_limbs;

/// Integer values consumed and produced by a primary instruction. Disabled
/// read ports take their value from ROM. A disabled destination retains its old
/// value. Loads and stores include the previous aligned eight-byte RAM cell.
#[derive(Clone, Copy, Debug)]
pub struct MainFact {
    pub instruction: Inst,
    pub pc: u32,
    pub step: u32,
    pub reads: [u64; 3],
    pub after: u64,
    pub memory_before: Option<u64>,
}

#[derive(Clone, Copy, Debug)]
pub enum Fact {
    Main(MainFact),
    U256Micro { pc: u32, step: u32, values: [u64; 2] },
    Padding { pc: u32, step: u32, previous_active: bool },
}

fn limbs(value: u64) -> [u16; 4] {
    core::array::from_fn(|i| (value >> (16 * i)) as u16)
}

impl Fact {
    /// Emit the logical 104 columns and update exactly the active Byte
    /// multiplicities. Full rows are projected after shard eligibility is
    /// known. Validation finishes before an invalid fact can alter counts.
    pub fn main_row<F: Field>(
        &self,
        full: bool,
        bytes: &mut impl ByteRecord,
    ) -> Result<[F; WIDTH], &'static str> {
        let (columns, active_step) = match *self {
            Self::Main(fact) => {
                if full
                    && matches!(fact.instruction.operands, Operands::GuestCall)
                    && fact.reads[2] == rv64::syscalls::SyscallCode::U256XU2048_MUL as u64
                {
                    return Err("CpuFull cannot start a microstep");
                }
                (fact.columns(full, bytes)?, Some(fact.step))
            }
            Self::U256Micro { pc, step, values } => {
                if full
                    || !semantics::valid_pc(u64::from(pc))
                    || !semantics::valid_pc(u64::from(pc) + 4)
                {
                    return Err("invalid U256 microstep");
                }
                let next = step.checked_add(1).ok_or("CPU step overflow")?;
                let mut columns = [F::zero(); WIDTH];
                let r: &mut Row<F> = columns.as_mut_slice().borrow_mut();
                r.previous_active = F::one();
                r.is_micro = F::one();
                r.pc = F::from_canonical_u32(pc / 4);
                r.next_pc = F::from_canonical_u32(pc / 4 + 1);
                r.step = limbs_f(step);
                r.next_step = limbs_f(next);
                let [lo, hi] = values.map(word::<F>);
                r.registers.write_row(RegisterRow {
                    reads: [
                        Operand { register: 12, value: lo, enabled: true },
                        Operand { register: 13, value: hi, enabled: true },
                        Operand { register: 0, value: [F::zero(); 4], enabled: false },
                    ],
                    write: None,
                });
                r.effect[..4].copy_from_slice(&lo);
                r.effect[4..8].copy_from_slice(&hi);
                (columns, Some(step))
            }
            Self::Padding { pc, step, previous_active } => {
                if full || (pc != 0 && !semantics::valid_pc(u64::from(pc))) {
                    return Err("invalid CPU padding");
                }
                let mut columns = [F::zero(); WIDTH];
                let r: &mut Row<F> = columns.as_mut_slice().borrow_mut();
                r.previous_active = F::from_bool(previous_active);
                r.pc = F::from_canonical_u32(pc / 4);
                r.next_pc = r.pc;
                r.step = limbs_f(step);
                r.next_step = r.step;
                (columns, None)
            }
        };
        if let Some(step) = active_step.filter(|_| !full) {
            bytes.add_u16_range_check(step as u16);
        }
        Ok(columns)
    }
}

impl MainFact {
    fn memory_event(&self) -> Result<(u64, crate::ram::CellEffect), &'static str> {
        use crate::ram::{CellEffect, WriteKind};

        let address = semantics::memory_address(self.instruction, self.reads[0])
            .ok_or("invalid CPU memory address")?;
        let previous = self.memory_before.ok_or("missing CPU memory cell")?;
        let (write_kind, before, after) = match self.instruction.operands {
            Operands::Load { .. } => (WriteKind::Read, previous, previous),
            Operands::Store { .. } => {
                let value =
                    semantics::store(self.instruction.kind, address, self.reads[2], previous)
                        .ok_or("invalid store")?;
                if self.instruction.kind == Opcode::SD {
                    (WriteKind::FullOverwrite, 0, value)
                } else {
                    (WriteKind::SubWrite, previous, value)
                }
            }
            _ => return Err("RAM effect requires load or store"),
        };
        Ok((
            address,
            CellEffect {
                address: address & !7,
                step: self.step,
                site: 0,
                write_kind,
                before,
                after,
            },
        ))
    }

    fn operand_values(&self, rom: &RomRow) -> [u64; 3] {
        let mut values = self.reads;
        for (i, literal) in [rom.b, rom.c].into_iter().enumerate() {
            if !rom.reads[i].1 {
                values[i] = literal;
            }
        }
        values
    }

    fn columns<F: Field>(
        &self,
        full: bool,
        bytes: &mut impl ByteRecord,
    ) -> Result<[F; WIDTH], &'static str> {
        let inst = self.instruction;
        let rom = RomRow::new(self.pc, inst)?;
        let values = self.operand_values(&rom);
        let [left, right, old] = values;
        let is_memory = matches!(inst.operands, Operands::Load { .. } | Operands::Store { .. });
        if is_memory != self.memory_before.is_some() {
            return Err("CPU memory fact disagrees with instruction");
        }
        if matches!(inst.operands, Operands::GuestCall) {
            if inst.kind != Opcode::ECALL {
                return Err("invalid guest-call opcode");
            }
            return ecall_main(self.pc, self.step, old, [left, right], self.after, bytes);
        }

        let next_step = self.step.checked_add(1).ok_or("CPU step overflow")?;
        let mut columns = [F::zero(); WIDTH];
        let row: &mut Row<F> = columns.as_mut_slice().borrow_mut();
        rom.write_columns(row);
        let reads: [_; 3] = core::array::from_fn(|i| {
            let (register, enabled) = rom.reads[i];
            Operand { register, enabled, value: word(values[i]) }
        });
        for (i, read) in reads.iter().enumerate().filter(|(_, read)| read.enabled) {
            if read.register == 0 && values[i] != 0 {
                return Err("x0 read is nonzero");
            }
            if reads[..i].iter().any(|prior| {
                prior.enabled && prior.register == read.register && prior.value != read.value
            }) {
                return Err("CPU ports disagree on one register");
            }
        }
        let read_register = |reg| {
            rom.reads
                .iter()
                .zip(values)
                .find_map(|(&(id, enabled), value)| (enabled && id == reg as u8).then_some(value))
                .expect("decoded register is a ROM read port")
        };
        let pc = u64::from(self.pc);
        let mut next_pc = pc + 4;
        let mut address = 0;
        let mut cell_after = 0;
        let result = match inst.operands {
            Operands::Load { .. } | Operands::Store { .. } => {
                let (effective, event) = self.memory_event()?;
                address = effective;
                cell_after = event.after;
                if matches!(inst.operands, Operands::Store { .. }) {
                    old
                } else {
                    semantics::load(inst.kind, address, event.before).ok_or("invalid load")?
                }
            }
            Operands::Branch { .. } => {
                next_pc = semantics::branch(inst, pc, read_register)
                    .ok_or("invalid selected branch target")?;
                old
            }
            Operands::Jump { .. } => {
                let (link, target) =
                    semantics::jump(inst, pc, read_register).ok_or("invalid jump target")?;
                next_pc = target;
                link
            }
            Operands::Binary { .. } | Operands::PcRelative { .. } => {
                semantics::alu(inst, pc, read_register).ok_or("invalid CPU arithmetic operation")?
            }
            _ => return Err("unsupported CPU instruction"),
        };
        let write = !row.registers.write.is_zero();
        if self.after != if write { result } else { old } {
            return Err("CPU destination disagrees with integer operation");
        }
        let next = u32::try_from(next_pc)
            .ok()
            .filter(|pc| semantics::valid_pc(u64::from(*pc)))
            .ok_or("invalid CPU successor")?;
        row.fetch_pc = F::from_canonical_u32(self.pc / 4);
        row.pc = row.fetch_pc;
        row.next_pc = F::from_canonical_u32(next / 4);
        row.previous_active = F::one();
        row.step = limbs_f(self.step);
        row.next_step = limbs_f(next_step);
        // Literal values belong to the local equations, never to Twist.
        let ports = rom.twist_reads();
        let reads = core::array::from_fn(|i| {
            if ports[i].1 {
                reads[i]
            } else {
                Operand { register: 0, enabled: true, value: word(0) }
            }
        });
        row.registers.write_row(RegisterRow { reads, write: write.then(|| word(result)) });
        if matches!(inst.kind, Opcode::LB | Opcode::SB) {
            row.effect = EffectTuple::rv64(
                row.step,
                row.target_or_opcode,
                word(left),
                word(right),
                word(self.after),
            )
            .payload;
        } else if let Some(before) = self.memory_before {
            row.memory_witness(inst.kind, values, address, before, cell_after, bytes);
        } else if !row.is_jalr.is_zero() {
            let (parts, carry) = add_sub_limbs(limbs(left), limbs(right), false);
            row.scratch[..4].copy_from_slice(&carry.map(F::from_bool));
            row.scratch[4] = F::from_bool(parts[0] & 1 != 0);
            row.byte_a.set_bit_range(parts[0] >> 2, 14, bytes);
            row.byte_b.set_u16(parts[1], bytes);
        } else if !row.is_cmp.is_zero() || !row.is_branch.is_zero() {
            let (lhs, rhs) = if row.is_branch.is_zero() { (left, right) } else { (old, left) };
            row.compare_witness(lhs, rhs, bytes);
        } else if !row.is_ext.is_zero() {
            row.effect = EffectTuple::rv64(
                row.step,
                row.target_or_opcode,
                word(left),
                word(right),
                word(result),
            )
            .payload;
        } else if row.is_static.is_zero() {
            row.add_witness(left, right, full, bytes);
        }
        Ok(columns)
    }
}

impl<F: Field> Row<F> {
    fn add_witness(&mut self, left: u64, right: u64, full: bool, bytes: &mut impl ByteRecord) {
        let (parts, carry) =
            add_sub_limbs(limbs(left), limbs(right), !self.sub_or_invert.is_zero());
        let stages = if self.word_add.is_zero() { 4 } else { 2 };
        self.scratch[..stages].copy_from_slice(&carry.map(F::from_bool)[..stages]);
        self.byte_a.set_u16(parts[0], bytes);
        if stages == 4 {
            self.byte_b.set_u16(parts[1], bytes);
            self.effect[0] = F::from_canonical_u16(parts[2]);
            self.effect[1] = F::from_canonical_u16(parts[3]);
            if !full {
                bytes.add_u16_range_check(parts[2]);
                bytes.add_u16_range_check(parts[3]);
            }
        } else {
            self.scratch[4] = F::from_bool(parts[1] >> 15 != 0);
            self.byte_b.set_bit_range(parts[1] & 0x7fff, 15, bytes);
        }
    }

    fn compare_witness(&mut self, left: u64, right: u64, bytes: &mut impl ByteRecord) {
        let a = limbs(left);
        let b = limbs(right);
        let equal = core::array::from_fn::<_, 4, _>(|i| F::from_bool(a[i] == b[i]));
        self.effect[0] = equal[0];
        self.scratch[4..7].copy_from_slice(&equal[1..]);
        for i in 0..4 {
            let diff = F::from_canonical_u16(a[i]) - F::from_canonical_u16(b[i]);
            self.scratch[i] = diff.try_inverse().unwrap_or(F::zero());
        }
        self.effect[5] = equal[3] * equal[2];
        self.effect[6] = self.effect[5] * equal[1];
        self.effect[11] = self.effect[6] * equal[0];
        let i = (0..4).rev().find(|&i| a[i] != b[i]).unwrap_or(0);
        let (x, y) = (a[i], b[i]);
        self.effect[2] = F::from_canonical_u16(x);
        self.effect[3] = F::from_canonical_u16(y);
        let ordered = self.is_eq.is_zero();
        let signed = !self.is_signed.is_zero();
        let lt = if signed { (left as i64) < (right as i64) } else { left < right };
        if ordered {
            self.effect[4] = F::from_bool(lt);
            if signed && a[3] != b[3] {
                self.cmp_signed_hi = F::one();
                let (min, max) = if lt { (x, y) } else { (y, x) };
                let (min_neg, max_neg) = (min >= 0x8000, max >= 0x8000);
                self.effect[7..11].copy_from_slice(&[
                    F::from_bool(min_neg),
                    F::from_bool(max_neg),
                    F::from_canonical_u16(min),
                    F::from_canonical_u16(max),
                ]);
                let first = if min_neg { min - 0x8000 } else { max };
                let second = if min_neg == max_neg { max - min - 1 } else { max };
                self.byte_a.set_bit_range(first, 15, bytes);
                self.byte_b.set_bit_range(second, 15, bytes);
            } else {
                self.byte_a.set_u16(if lt { y - x - 1 } else { x - y }, bytes);
            }
        }
        if !self.is_branch.is_zero() {
            self.effect[12] = F::from_bool(
                (if ordered { lt } else { left == right }) ^ !self.sub_or_invert.is_zero(),
            );
        }
    }

    fn memory_witness(
        &mut self,
        op: Opcode,
        reads: [u64; 3],
        address: u64,
        before: u64,
        after: u64,
        bytes: &mut impl ByteRecord,
    ) {
        use Opcode::*;
        let [left, right, _] = reads;
        let (_, carry) = add_sub_limbs(limbs(left), limbs(right), false);
        self.scratch[..4].copy_from_slice(&carry.map(F::from_bool));
        let offset = (address & 7) as usize;
        let half = offset >> 1;
        self.scratch[4] = F::from_bool(offset & 2 != 0);
        self.scratch[5] = F::from_bool(offset & 4 != 0);
        let origin = if op == SD { 0 } else { before };
        self.effect[1..4].copy_from_slice(&word::<F>(address & !7)[..3]);
        self.effect[4] = self.is_store + F::from_bool(op == SD);
        self.effect[5..9].copy_from_slice(&word(origin));
        self.effect[9..13].copy_from_slice(&word(after));
        if matches!(op, LB | LBU | SB | LH | LHU | SH) {
            self.scratch[6] = self.scratch[4] * self.scratch[5];
        }
        match op {
            LBU => {
                self.byte_a.set_bit_range((before >> (8 * offset)) as u8 as u16, 8, bytes);
                self.byte_b.set_bit_range((before >> (8 * (offset ^ 1))) as u8 as u16, 8, bytes);
            }
            LH | LHU | SH | LW | LWU | SW => {
                let word_access = matches!(op, LW | LWU | SW);
                let parts = limbs(after);
                if word_access {
                    self.scratch[6] = F::from_canonical_u16(parts[half]);
                }
                let high = parts[half + usize::from(word_access)];
                if matches!(op, LH | LW) {
                    self.byte_a.set_bit_range(high & 0x7fff, 15, bytes);
                    self.byte_b.a1 = F::from_bool(high >> 15 != 0);
                } else {
                    self.byte_a.a1 = F::from_canonical_u16(high);
                }
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use p3_field::AbstractField;
    use prover_core::protocol::Val;

    #[test]
    fn branch_admits_an_untaken_sentinel_and_rejects_a_taken_one() {
        let mut fact = MainFact {
            instruction: Inst::new(Opcode::BNE, 3, 6, 2, false, true),
            pc: 0x20_0800,
            step: 21,
            reads: [0x1_0000_0001, 0, 0x1_0000_0001],
            after: 0x1_0000_0001,
            memory_before: None,
        };
        let mut bytes = Vec::new();
        let row = Fact::Main(fact).main_row::<Val>(false, &mut bytes).unwrap();
        assert_eq!(row[51], Val::one());
        assert_eq!(row[5], Val::from_canonical_u32(fact.pc / 4 + 1));
        assert_eq!(bytes.len(), 1);
        fact.reads[0] = 1;
        assert!(Fact::Main(fact).main_row::<Val>(false, &mut bytes).is_err());
        assert_eq!(bytes.len(), 1);
    }
}

//! Replay writes each record into its preallocated, disjoint span.
use super::{alu_family, WindowBoundary, ALU_FAMILIES, ALU_SHIFT, RAM_BUCKETS, SHIFT_LANES};
use rv64::{
    native_record::{CpuStepRecord as Cpu, WriteKind},
    semantics::{alu, branch, cell_address, load, sext, store},
    syscalls::SyscallCode,
    witness::{AluRecord as Alu, MemoryEffect as Effect, RamRecord},
    ByteOpcode, Image, Opcode, Operands, ValueSource,
};
use rv64_vm::rv64::Calls;
use std::mem::MaybeUninit;

const BUCKETS: usize = 3 * 64 + 3 * 32;

pub struct ShiftTails {
    events: [[Alu; SHIFT_LANES - 1]; BUCKETS],
    lengths: [u8; BUCKETS],
}

impl Default for ShiftTails {
    fn default() -> Self {
        Self { events: [[Alu::PADDING; SHIFT_LANES - 1]; BUCKETS], lengths: [0; BUCKETS] }
    }
}

impl ShiftTails {
    pub fn push(&mut self, record: Alu) -> Option<[Alu; SHIFT_LANES]> {
        let slot = record.slot as usize;
        let bucket = if slot < 3 {
            slot * 64 + (record.right as usize & 63)
        } else {
            192 + (slot - 3) * 32 + (record.right as usize & 31)
        };
        let len = &mut self.lengths[bucket];
        let events = &mut self.events[bucket];
        if *len as usize == events.len() {
            *len = 0;
            Some([events[0], events[1], events[2], record])
        } else {
            events[*len as usize] = record;
            *len += 1;
            None
        }
    }

    pub fn records(&self) -> impl Iterator<Item = Alu> + '_ {
        self.events
            .iter()
            .zip(&self.lengths)
            .flat_map(|(events, &len)| events[..usize::from(len)].iter().copied())
    }

    pub fn padded_len(&self) -> usize {
        self.lengths.iter().filter(|&&n| n != 0).count() * SHIFT_LANES
    }

    pub fn drain_rows(&mut self) -> impl Iterator<Item = [Alu; SHIFT_LANES]> + '_ {
        self.events.iter().zip(&mut self.lengths).filter_map(|(events, len)| {
            let count = std::mem::take(len) as usize;
            if count == 0 {
                return None;
            }
            let mut row = [Alu::PADDING; SHIFT_LANES];
            row[..count].copy_from_slice(&events[..count]);
            Some(row)
        })
    }
}

pub struct ShiftBucketWriter {
    tails: ShiftTails,
    complete: Vec<Alu>,
}

impl ShiftBucketWriter {
    pub fn new(count: usize) -> Self {
        Self {
            tails: ShiftTails::default(),
            complete: Vec::with_capacity(count / SHIFT_LANES * SHIFT_LANES),
        }
    }

    pub fn finish(self) -> (Vec<Alu>, ShiftTails) {
        (self.complete, self.tails)
    }

    fn write(&mut self, record: Alu) {
        if let Some(row) = self.tails.push(record) {
            self.complete.extend(row);
        }
    }
}

pub struct Output<'a> {
    pub cpu: &'a mut [MaybeUninit<Cpu>],
    pub alu: [&'a mut [MaybeUninit<Alu>]; ALU_FAMILIES],
    pub ram: [&'a mut [MaybeUninit<RamRecord>]; RAM_BUCKETS],
    pub shift: &'a mut ShiftBucketWriter,
    pub shift_count: u32,
}

pub struct Replay<'a> {
    pub start: WindowBoundary,
    pub end: WindowBoundary,
    pub old_words: &'a [u64],
}

pub struct RamWriter<'a> {
    bins: [std::slice::IterMut<'a, MaybeUninit<RamRecord>>; RAM_BUCKETS],
}

impl RamWriter<'_> {
    #[inline]
    pub fn write(&mut self, effect: Effect) -> Result<(), &'static str> {
        let record = RamRecord::pack(effect)?;
        self.bins[effect.bucket()].next().ok_or("RV64 RAM overflow")?.write(record);
        Ok(())
    }
}

#[inline]
fn slot(op: Opcode) -> u32 {
    use Opcode::*;
    match op {
        XOR => ByteOpcode::XOR as u32,
        OR => ByteOpcode::OR as u32,
        AND => ByteOpcode::AND as u32,
        SLL | SRL | SRA => op as u32 - SLL as u32,
        SLLW | SRLW | SRAW => 3 + op as u32 - SLLW as u32,
        MUL | MULH | MULHU | MULHSU => op as u32 - MUL as u32,
        MULW => 4,
        DIV | DIVU | REM | REMU => op as u32 - DIV as u32,
        DIVW | DIVUW | REMW | REMUW => 4 + op as u32 - DIVW as u32,
        _ => unreachable!("no external ALU slot"),
    }
}

#[test]
fn replay_slots_match_witness_order() {
    use rv64::witness::AluFamily::*;
    for family in [Bitwise, Shift, Mul, DivRem] {
        for (index, &opcode) in family.opcodes().iter().enumerate() {
            assert_eq!(alu_family(opcode), Some(family as usize));
            assert_eq!(slot(opcode) as usize, index, "{opcode:?}");
        }
    }
}

impl Replay<'_> {
    pub fn write(
        &self,
        image: &Image,
        output: Output<'_>,
        calls: &Calls,
        call: impl FnMut(usize, &[u64; 32], &mut RamWriter<'_>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        self.write_collect(image, output, calls, call, |_, _| {}, |_| Ok(()))
    }

    pub fn write_collect(
        &self,
        image: &Image,
        output: Output<'_>,
        calls: &Calls,
        mut call: impl FnMut(usize, &[u64; 32], &mut RamWriter<'_>) -> Result<(), &'static str>,
        mut high: impl FnMut(u32, u32),
        mut byte_mem: impl FnMut([u64; 4]) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let mut cut = self.start;
        let mut old_words = self.old_words.iter().copied();
        let mut lengths = calls.hint_lengths.iter();
        let mut extra = calls.extra.iter();
        let mut calls = calls.headers.iter().enumerate();
        let mut cpu = output.cpu.iter_mut();
        let mut lanes = output.alu.map(|bin| bin.iter_mut());
        let mut ram = RamWriter { bins: output.ram.map(|bin| bin.iter_mut()) };
        let mut shift_left = output.shift_count;
        for step in self.start.step..self.end.step {
            let pc = cut.pc;
            let address = u32::try_from(pc).map_err(|_| "RV64 replay outside ROM")?;
            let offset = address.checked_sub(image.pc_base).ok_or("RV64 replay below ROM")?;
            if pc & 3 != 0 {
                return Err("unaligned RV64 replay PC");
            }
            let index = offset as usize / 4;
            let inst = *image.instructions.get(index).ok_or("RV64 replay outside ROM")?;
            let op = inst.kind;
            let regs = &cut.registers;
            let read = |src| match src {
                ValueSource::Register(r) => regs[r as usize],
                ValueSource::Immediate(x) => sext(x),
            };
            let mut next = pc + 4;
            let mut micro = None;
            let mut hint = 0u64;
            let (rd, lhs, rhs_or_before, value) = match inst.operands {
                Operands::Binary { destination, left, right } => {
                    let (a, b) = (read(left), read(right));
                    let rd = destination as usize;
                    if rd != 0 {
                        if let Some(family) = alu_family(op) {
                            let record = Alu { step, slot: slot(op), left: a, right: b };
                            if family == ALU_SHIFT {
                                shift_left =
                                    shift_left.checked_sub(1).ok_or("RV64 shift overflow")?;
                                output.shift.write(record);
                            } else {
                                lanes[family].next().ok_or("RV64 ALU overflow")?.write(record);
                            }
                        }
                    }
                    // ADD includes LUI and ADDI. Keep the true arithmetic value even for x0.
                    let wide = matches!(op, Opcode::ADD | Opcode::SUB);
                    let result = if wide || rd != 0 { alu(op, a, b) } else { 0 };
                    // Always execute the original operation. Only the wide
                    // receiver is omitted for ROM-authenticated constants and copies.
                    if wide
                        && rv64::semantics::decoded::static_wide_result(inst).is_none()
                        && !rv64::semantics::decoded::copy_wide(inst)
                    {
                        high(step, (result >> 32) as u32);
                    }
                    (rd, a, b, if rd == 0 { 0 } else { result })
                }
                Operands::Load { destination: reg, base, offset }
                | Operands::Store { source: reg, base, offset } => {
                    let (a, b) = (regs[base as usize], sext(offset));
                    let address = a.wrapping_add(b);
                    let cell = cell_address(op, address)
                        .map_err(|_| "RV64 replay invalid memory address")?;
                    let mut before = 0;
                    if op != Opcode::SD {
                        before = old_words.next().ok_or("RV64 missing RAM predecessor")?;
                    }
                    let old = regs[reg as usize];
                    let (kind, after, result) = match op {
                        Opcode::SD => (WriteKind::FullOverwrite, old, old),
                        Opcode::SW | Opcode::SH | Opcode::SB => {
                            (WriteKind::SubWrite, store(op, address, old, before), old)
                        }
                        _ => (WriteKind::Read, before, load(op, address, before)),
                    };
                    let effect = Effect::new(cell, before, after, step, 0, kind)?;
                    ram.write(effect)?;
                    if matches!(op, Opcode::LB | Opcode::SB) {
                        let tag = if op == Opcode::SB {
                            3
                        } else if reg as u8 == 0 {
                            2
                        } else {
                            1
                        };
                        let header = u64::from(step) | (tag << 32) | ((b & 0xffff) << 48);
                        byte_mem([header, a, if reg as u8 == 0 { 0 } else { result }, before])?;
                    }
                    (reg as usize, a, before, result)
                }
                Operands::Branch { left, right, offset } => {
                    let (l, r) = (regs[left as usize], regs[right as usize]);
                    if branch(op, l, r) {
                        next = pc.wrapping_add(sext(offset));
                    }
                    (left as usize, r, sext(offset), l)
                }
                Operands::Jump { destination, base, offset } => {
                    let link = next;
                    let (a, b) = if let Some(base) = base {
                        let a = regs[base as usize];
                        next = a.wrapping_add(sext(offset)) & !1;
                        (a, sext(offset))
                    } else {
                        next = pc.wrapping_add(sext(offset));
                        (link, 0)
                    };
                    (destination as usize, a, b, link)
                }
                Operands::PcRelative { destination, offset } => {
                    let value = pc.wrapping_add(sext(offset));
                    (destination as usize, value, sext(offset), value)
                }
                Operands::GuestCall => {
                    let (i, header) = calls.next().ok_or("missing RV64 ECALL")?;
                    if header.step != step || regs[5] != u64::from(header.selector) {
                        return Err("RV64 ECALL sequence mismatch");
                    }
                    if header.args != [regs[10], regs[11]] {
                        return Err("RV64 ECALL arguments");
                    }
                    call(i, regs, &mut ram)?;
                    if header.selector == SyscallCode::HALT as u32 {
                        if step + 1 != self.end.step {
                            return Err("early RV64 HALT");
                        }
                        next = 0;
                    } else if header.selector == SyscallCode::U256XU2048_MUL as u32 {
                        if extra.next() != Some(&[regs[12], regs[13]]) {
                            return Err("RV64 U256 arguments");
                        }
                        micro = Some([regs[12], regs[13], 0]);
                    }
                    let result = if header.selector == SyscallCode::HINT_LEN as u32 {
                        // The selector check above guarantees that x5 has no high bits.
                        // The VM returns a nonnegative frame length or u64::MAX.
                        const _: () = assert!(abi::consts::MAX_HINT_FRAME_BYTES <= i32::MAX as u64);
                        let len = *lengths.next().ok_or("RV64 missing HINT_LEN")?;
                        if len != u64::MAX && len > abi::consts::MAX_HINT_FRAME_BYTES {
                            return Err("RV64 invalid HINT_LEN");
                        }
                        hint = len << 32;
                        len
                    } else {
                        regs[5]
                    };
                    (5, regs[10], regs[11], result)
                }
                _ => return Err("nonexecuting RV64 opcode"),
            };
            if next & 3 != 0 {
                return Err("misaligned RV64 successor");
            }
            let after = if rd == 0 { 0 } else { value };
            cpu.next().ok_or("RV64 CPU count")?.write(Cpu {
                pc_and_micro: address,
                step,
                lhs,
                rhs_or_before,
                old: regs[rd] | hint,
            });
            if let Some([lhs, rhs_or_before, old]) = micro {
                cpu.next().ok_or("RV64 microstep count")?.write(Cpu {
                    pc_and_micro: address | 1,
                    step,
                    lhs,
                    rhs_or_before,
                    old,
                });
            }
            if rd != 0 && !matches!(inst.operands, Operands::Branch { .. } | Operands::Store { .. })
            {
                cut.registers[rd] = after;
            }
            cut.pc = next;
        }
        cut.step = self.end.step;
        if cut != self.end
            || old_words.len() != 0
            || calls.len() != 0
            || cpu.len() != 0
            || lengths.len() != 0
            || extra.len() != 0
            || shift_left != 0
            || lanes.iter().any(|bin| bin.len() != 0)
            || ram.bins.iter().any(|bin| bin.len() != 0)
        {
            return Err("RV64 replay boundary or record counts");
        }
        Ok(())
    }
}

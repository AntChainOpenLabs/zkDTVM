//! Fixed-window proof record ABI. Replay consumes saved words and completed
//! calls, with no access to guest memory or the host.

use rv32::{
    native_record::{
        AluRecord, CpuRomRecord, CpuStepRecord, RamEffectRecord, WriteKind, RAM_BUCKETS,
    },
    syscalls::SyscallCode,
    Opcode,
};
use rv32_vm::CallHeader;
use std::mem::MaybeUninit;

pub const WINDOW_STEPS: u32 = 1 << 17;
pub const ALU_FAMILIES: usize = 4;
pub const ALU_SHIFT: usize = 1;

pub const STOP_SHORT_BLOCK: u32 = 1;
pub const STOP_CALL: u32 = 2;

/// Native window state. The loop returns before a guest call or an insufficient block.
#[repr(C)]
#[derive(Default)]
pub struct ExecutorWindow {
    pub pc: u32,
    pub exit_message: u32,
    pub registers: [u32; 32],
    pub memory_offset: *mut u32,
    pub old_words: *mut u32,
    pub protection: *mut u64,
    pub bucket_counts: *mut u32,
    pub alu_counts: *mut u32,
    pub steps_left: u32,
    pub stop: u32,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<ExecutorWindow>() == 184 && align_of::<ExecutorWindow>() == 8);
    assert!(offset_of!(ExecutorWindow, exit_message) == 4);
    assert!(offset_of!(ExecutorWindow, memory_offset) == 136);
    assert!(offset_of!(ExecutorWindow, old_words) == 144);
    assert!(offset_of!(ExecutorWindow, steps_left) == 176);
};

/// `step` is the one-based step of the next guest instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct WindowBoundary {
    pub pc: u32,
    pub step: u32,
    pub registers: [u32; 32],
}

#[derive(Clone)]
#[repr(C)]
pub struct WindowCounts {
    pub cpu_rows: u32,
    pub alu: [u32; ALU_FAMILIES],
    pub ram: [u32; RAM_BUCKETS],
}

impl Default for WindowCounts {
    fn default() -> Self {
        Self { cpu_rows: 0, alu: [0; ALU_FAMILIES], ram: [0; RAM_BUCKETS] }
    }
}

pub const SHIFT_LANES: usize = 4;
const SHIFT_BUCKETS: usize = 3 * 32;
pub const EMPTY_SHIFT_SLOT: AluRecord = AluRecord { step: 0, a: 0, b: 0, sub_op: 0 };

pub struct ShiftTails {
    events: [[AluRecord; SHIFT_LANES - 1]; SHIFT_BUCKETS],
    lengths: [u8; SHIFT_BUCKETS],
}

const _: () = assert!(std::mem::size_of::<ShiftTails>() == 4704);

impl Default for ShiftTails {
    fn default() -> Self {
        Self {
            events: [[EMPTY_SHIFT_SLOT; SHIFT_LANES - 1]; SHIFT_BUCKETS],
            lengths: [0; SHIFT_BUCKETS],
        }
    }
}

impl ShiftTails {
    pub fn push(&mut self, record: AluRecord) -> Option<[AluRecord; SHIFT_LANES]> {
        let bucket =
            (record.sub_op as usize - Opcode::SLL as usize) * 32 + (record.b as usize & 31);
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

    pub fn records(&self) -> impl Iterator<Item = AluRecord> + '_ {
        self.events
            .iter()
            .zip(self.lengths)
            .flat_map(|(events, len)| events[..usize::from(len)].iter().copied())
    }

    pub fn padded_len(&self) -> usize {
        self.lengths.iter().filter(|&&len| len != 0).count() * SHIFT_LANES
    }

    pub fn drain_rows(&mut self) -> impl Iterator<Item = [AluRecord; SHIFT_LANES]> + '_ {
        self.events.iter().zip(&mut self.lengths).filter_map(|(events, len)| {
            let count = usize::from(std::mem::take(len));
            (count != 0).then(|| {
                let mut row = [EMPTY_SHIFT_SLOT; SHIFT_LANES];
                row[..count].copy_from_slice(&events[..count]);
                row
            })
        })
    }
}

pub struct ShiftBucketWriter {
    tails: ShiftTails,
    complete: Vec<AluRecord>,
}

impl ShiftBucketWriter {
    pub fn new(count: usize) -> Self {
        Self {
            tails: ShiftTails::default(),
            complete: Vec::with_capacity(count / SHIFT_LANES * SHIFT_LANES),
        }
    }

    pub fn finish(self) -> (Vec<AluRecord>, ShiftTails) {
        (self.complete, self.tails)
    }

    fn write(&mut self, record: AluRecord) {
        if let Some(row) = self.tails.push(record) {
            self.complete.extend(row);
        }
    }
}

pub struct Output<'a> {
    pub cpu: &'a mut [MaybeUninit<CpuStepRecord>],
    pub alu: [&'a mut [MaybeUninit<AluRecord>]; ALU_FAMILIES],
    pub ram: [&'a mut [MaybeUninit<RamEffectRecord>]; RAM_BUCKETS],
    pub shift: &'a mut ShiftBucketWriter,
    pub shift_count: u32,
}

/// Guest inputs for one independent replay, delimited by the first pass.
pub struct Replay<'a> {
    pub start: WindowBoundary,
    pub end: WindowBoundary,
    pub old_words: &'a [u32],
}

pub struct RamWriter<'a> {
    bins: [std::slice::IterMut<'a, MaybeUninit<RamEffectRecord>>; RAM_BUCKETS],
}

impl RamWriter<'_> {
    pub fn write(&mut self, bucket: usize, effect: RamEffectRecord) -> Result<(), &'static str> {
        self.bins[bucket].next().ok_or("window RAM count")?.write(effect);
        Ok(())
    }
}

/// Native output family, in the order used by WindowCounts and Output.
pub const fn alu_family(op: Opcode) -> Option<usize> {
    use Opcode::*;
    match op {
        XOR | OR | AND => Some(0),
        SLL | SRL | SRA => Some(1),
        MUL | MULH | MULHU | MULHSU => Some(2),
        DIV | DIVU | REM | REMU => Some(3),
        _ => None,
    }
}

impl Replay<'_> {
    pub fn write<'c>(
        &self,
        rom: &[CpuRomRecord],
        pc_base: u32,
        output: Output<'_>,
        calls: impl Iterator<Item = &'c CallHeader>,
        mut call_ram: impl FnMut(usize, &mut RamWriter<'_>) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let mut cut = self.start;
        let mut old_words = self.old_words.iter().copied();
        let mut calls = calls.enumerate();
        let mut cpu = output.cpu.iter_mut();
        let mut alu = output.alu.map(|bin| bin.iter_mut());
        let mut shift_left = output.shift_count;
        let mut ram = RamWriter { bins: output.ram.map(|bin| bin.iter_mut()) };
        for step in self.start.step..self.end.step {
            let pc_idx = (cut.pc - pc_base) / 4;
            let entry = rom[pc_idx as usize];
            let op = Opcode::from_u8(entry.opcode_and_rd as u8).expect("prepared ROM opcode");
            let rd = (entry.opcode_and_rd >> 8) as usize;
            let lhs = operand(entry.op_b, entry.flags & 1 != 0, &cut.registers);
            let rhs = operand(entry.op_c, entry.flags & 2 != 0, &cut.registers);
            let dest = cut.registers[rd];
            let mut next_pc = cut.pc.wrapping_add(4);
            let mut saved = 0;
            let mut flags = 0;
            let mut extra = None;
            let write = match op {
                Opcode::ADD => Some(lhs.wrapping_add(rhs)),
                Opcode::SUB => Some(lhs.wrapping_sub(rhs)),
                Opcode::SLT => Some(u32::from((lhs as i32) < (rhs as i32))),
                Opcode::SLTU => Some(u32::from(lhs < rhs)),
                Opcode::XOR | Opcode::OR | Opcode::AND => {
                    let record = AluRecord { step, a: lhs, b: rhs, sub_op: op as u32 };
                    if rd != 0 {
                        alu[0].next().ok_or("window ALU count")?.write(record);
                        saved = record.result();
                    }
                    Some(saved)
                }
                Opcode::SLL | Opcode::SRL | Opcode::SRA => {
                    let record = AluRecord { step, a: lhs, b: rhs, sub_op: op as u32 };
                    if rd != 0 {
                        shift_left = shift_left.checked_sub(1).ok_or("window Shift count")?;
                        output.shift.write(record);
                        saved = record.result();
                    }
                    Some(saved)
                }
                Opcode::MUL | Opcode::MULH | Opcode::MULHU | Opcode::MULHSU => {
                    let record = AluRecord { step, a: lhs, b: rhs, sub_op: op as u32 };
                    if rd != 0 {
                        alu[2].next().ok_or("window ALU count")?.write(record);
                        saved = record.result();
                    }
                    Some(saved)
                }
                Opcode::DIV | Opcode::DIVU | Opcode::REM | Opcode::REMU => {
                    let record = AluRecord { step, a: lhs, b: rhs, sub_op: op as u32 };
                    if rd != 0 {
                        alu[3].next().ok_or("window ALU count")?.write(record);
                        saved = record.result();
                    }
                    Some(saved)
                }
                Opcode::LB
                | Opcode::LBU
                | Opcode::LH
                | Opcode::LHU
                | Opcode::LW
                | Opcode::SB
                | Opcode::SH
                | Opcode::SW => {
                    let address = lhs.wrapping_add(rhs);
                    if op != Opcode::SW {
                        saved = old_words.next().ok_or("window old-word stream")?;
                    }
                    let (kind, after, value) = memory(op, address, saved, dest);
                    let (bucket, effect) =
                        RamEffectRecord::new(address & !3, step, 0, kind, saved, after)
                            .ok_or("window word address")?;
                    ram.write(bucket, effect)?;
                    value
                }
                Opcode::BEQ
                | Opcode::BNE
                | Opcode::BLT
                | Opcode::BGE
                | Opcode::BLTU
                | Opcode::BGEU => {
                    if branch(op, dest, lhs) {
                        next_pc = entry.static_target;
                    }
                    None
                }
                Opcode::JAL => {
                    next_pc = entry.static_target;
                    Some(entry.static_value)
                }
                Opcode::JALR => {
                    next_pc = lhs.wrapping_add(rhs) & !1;
                    Some(entry.static_value)
                }
                Opcode::AUIPC => Some(entry.static_value),
                Opcode::ECALL => {
                    let (index, call) = calls.next().ok_or("window call stream")?;
                    if call.guest_step != step {
                        return Err("window call step");
                    }
                    saved = call.returned;
                    next_pc = call.next_pc;
                    call_ram(index, &mut ram)?;
                    flags = (dest & 0x7f) << CpuStepRecord::ECALL_KIND_SHIFT;
                    if dest == SyscallCode::U256XU2048_MUL as u32 {
                        flags |= CpuStepRecord::U256_HEAD;
                        let [r0, r1] = call.u256_ptrs.ok_or("window U256 microstep")?;
                        extra = Some(CpuStepRecord {
                            pc_idx,
                            r0,
                            r1,
                            r2_before: 0,
                            mem_or_res: 0,
                            flags: CpuStepRecord::MICRO,
                        });
                    }
                    Some(saved)
                }
                Opcode::EBREAK | Opcode::UNIMP => return Err("nonexecuting opcode in window"),
            };

            cpu.next().ok_or("window CPU count")?.write(CpuStepRecord {
                pc_idx,
                r0: lhs,
                r1: rhs,
                r2_before: dest,
                mem_or_res: saved,
                flags,
            });
            if let Some(extra) = extra {
                cpu.next().ok_or("window microstep count")?.write(extra);
            }
            if rd != 0 {
                if let Some(word) = write {
                    cut.registers[rd] = word;
                }
            }
            cut.pc = next_pc;
        }
        cut.step = self.end.step;
        if cut != self.end
            || old_words.next().is_some()
            || calls.next().is_some()
            || cpu.next().is_some()
            || alu.iter().any(|items| items.len() != 0)
            || shift_left != 0
            || ram.bins.iter().any(|items| items.len() != 0)
        {
            return Err("window replay boundary or record counts");
        }
        Ok(())
    }
}

fn operand(word: u32, immediate: bool, registers: &[u32; 32]) -> u32 {
    if immediate {
        word
    } else {
        registers[word as usize]
    }
}

fn memory(op: Opcode, address: u32, before: u32, source: u32) -> (WriteKind, u32, Option<u32>) {
    use Opcode::*;
    let shift = (address & 3) * 8;
    let shifted = before >> shift;
    let value = match op {
        LB => (shifted as i8 as i32) as u32,
        LBU => u32::from(shifted as u8),
        LH => (shifted as i16 as i32) as u32,
        LHU => u32::from(shifted as u16),
        LW => before,
        SB => {
            return (
                WriteKind::SubWrite,
                (before & !(255 << shift)) | ((source & 255) << shift),
                None,
            )
        }
        SH => {
            return (
                WriteKind::SubWrite,
                (before & !(65535 << shift)) | ((source & 65535) << shift),
                None,
            )
        }
        SW => return (WriteKind::FullOverwrite, source, None),
        _ => unreachable!("non-memory opcode in window"),
    };
    (WriteKind::Read, before, Some(value))
}

fn branch(op: Opcode, left: u32, right: u32) -> bool {
    use Opcode::*;
    match op {
        BEQ => left == right,
        BNE => left != right,
        BLT => (left as i32) < (right as i32),
        BGE => (left as i32) >= (right as i32),
        BLTU => left < right,
        BGEU => left >= right,
        _ => unreachable!("non-branch opcode in window"),
    }
}

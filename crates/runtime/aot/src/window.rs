//! Fixed-window proof record ABI. Replay consumes saved words and completed
//! calls, with no access to guest memory or the host.

use ::rv64::{native_record::RAM_BUCKETS, Opcode};

pub mod rv64;

pub const WINDOW_STEPS: u32 = 1 << 17;
pub const ALU_FAMILIES: usize = 4;
pub const ALU_SHIFT: usize = 1;
pub const SHIFT_LANES: usize = 4;

pub const STOP_SHORT_BLOCK: u32 = 1;
pub const STOP_CALL: u32 = 2;
pub const STOP_HIGH_ADDRESS: u32 = 3;

/// Native window state shared with the generated executor.
#[repr(C)]
#[derive(Default)]
pub struct ExecutorWindow {
    pub pc: u64,
    pub exit_message: u32,
    pub registers: [u64; 32],
    pub memory_offset: *mut u64,
    pub old_words: *mut u64,
    pub protection: *mut u64,
    pub bucket_counts: *mut u32,
    pub alu_counts: *mut u32,
    pub steps_left: u32,
    pub stop: u32,
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(align_of::<ExecutorWindow>() == 8);
    assert!(offset_of!(ExecutorWindow, exit_message) == 8);
    assert!(size_of::<ExecutorWindow>() == 320);
    assert!(offset_of!(ExecutorWindow, memory_offset) == 272);
    assert!(offset_of!(ExecutorWindow, old_words) == 280);
    assert!(offset_of!(ExecutorWindow, registers) == 16);
    assert!(offset_of!(ExecutorWindow, steps_left) == 312);
};

/// `step` is the one-based step of the next guest instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct WindowBoundary {
    pub pc: u64,
    pub step: u32,
    pub registers: [u64; 32],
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

pub const fn alu_family(op: Opcode) -> Option<usize> {
    use Opcode::*;
    match op {
        XOR | OR | AND => Some(0),
        SLL | SRL | SRA | SLLW | SRLW | SRAW => Some(ALU_SHIFT),
        MUL | MULH | MULHU | MULHSU | MULW => Some(2),
        DIV | DIVU | REM | REMU | DIVW | DIVUW | REMW | REMUW => Some(3),
        _ => None,
    }
}

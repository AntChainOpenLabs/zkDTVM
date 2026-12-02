//! zkDTVM's native RV32 execution engine.
//!
//! The engine owns architectural state, guest services, capture, and replay.
//! Proof orchestration and proof-shard identity belong to upper layers.

#![allow(clippy::field_reassign_with_default)]

mod commitments;
mod context;
mod engine;
pub mod io;
mod memory;
mod report;
mod session;
pub mod syscalls;

pub use commitments::ExecutionCommitments;
pub use context::ExecutionConfig;
pub(crate) use engine::PlainRuntime;
pub use engine::{
    CallHeader, CapturePolicy, HintImportObservation, PortableRam, SnapshotCapture, WindowCall,
    WindowEdge, WindowGuest, WindowMemory, WitnessCapture,
};
pub use report::RunReport;
pub use rv32::{
    ArchitecturalRegister, Image, Inst, MemoryImage, Opcode, Operands, RunError, ValueSource,
};
pub use session::FastInterpreter;

// Test both execution entry points against the same fixture instructions.
#[cfg(test)]
mod guest_memory_address_errors;

#[cfg(test)]
pub(crate) trait TestImageExt {
    fn with_test_halt(self) -> Self;
}

#[cfg(test)]
impl TestImageExt for Image {
    fn with_test_halt(mut self) -> Self {
        self.instructions.extend([
            Inst::new(Opcode::ADD, 5, 0, abi::syscalls::HALT, false, true),
            Inst::new(Opcode::ADD, 10, 0, 0, false, true),
            Inst::new(Opcode::ECALL, 5, 10, 11, false, false),
        ]);
        self
    }
}

#[cfg(test)]
mod fp2_runtime;

#[cfg(test)]
mod integer_runtime;

#[cfg(test)]
mod keccak_runtime;

/// Used for testing.
#[cfg(test)]
pub mod programs {
    pub mod tests {
        use crate::{Image, Inst, Opcode};

        #[must_use]
        pub fn simple_program() -> Image {
            let instructions = vec![
                Inst::new(Opcode::ADD, 29, 0, 5, false, true),
                Inst::new(Opcode::ADD, 30, 0, 37, false, true),
                Inst::new(Opcode::ADD, 31, 30, 29, false, false),
            ];
            Image::new(instructions, 0, 0)
        }

        #[must_use]
        #[allow(clippy::unreadable_literal)]
        pub fn simple_memory_program() -> Image {
            let instructions = vec![
                Inst::new(Opcode::ADD, 29, 0, 0x12348765, false, true),
                // SW and LW
                Inst::new(Opcode::SW, 29, 0, 0x27654320, false, true),
                Inst::new(Opcode::LW, 28, 0, 0x27654320, false, true),
                // LBU
                Inst::new(Opcode::LBU, 27, 0, 0x27654320, false, true),
                Inst::new(Opcode::LBU, 26, 0, 0x27654321, false, true),
                Inst::new(Opcode::LBU, 25, 0, 0x27654322, false, true),
                Inst::new(Opcode::LBU, 24, 0, 0x27654323, false, true),
                // LB
                Inst::new(Opcode::LB, 23, 0, 0x27654320, false, true),
                Inst::new(Opcode::LB, 22, 0, 0x27654321, false, true),
                // LHU
                Inst::new(Opcode::LHU, 21, 0, 0x27654320, false, true),
                Inst::new(Opcode::LHU, 20, 0, 0x27654322, false, true),
                // LU
                Inst::new(Opcode::LH, 19, 0, 0x27654320, false, true),
                Inst::new(Opcode::LH, 18, 0, 0x27654322, false, true),
                // SB
                Inst::new(Opcode::ADD, 17, 0, 0x38276525, false, true),
                // Save the value 0x12348765 into address 0x43627530
                Inst::new(Opcode::SW, 29, 0, 0x43627530, false, true),
                Inst::new(Opcode::SB, 17, 0, 0x43627530, false, true),
                Inst::new(Opcode::LW, 16, 0, 0x43627530, false, true),
                Inst::new(Opcode::SB, 17, 0, 0x43627531, false, true),
                Inst::new(Opcode::LW, 15, 0, 0x43627530, false, true),
                Inst::new(Opcode::SB, 17, 0, 0x43627532, false, true),
                Inst::new(Opcode::LW, 14, 0, 0x43627530, false, true),
                Inst::new(Opcode::SB, 17, 0, 0x43627533, false, true),
                Inst::new(Opcode::LW, 13, 0, 0x43627530, false, true),
                // SH
                // Save the value 0x12348765 into address 0x43627530
                Inst::new(Opcode::SW, 29, 0, 0x43627530, false, true),
                Inst::new(Opcode::SH, 17, 0, 0x43627530, false, true),
                Inst::new(Opcode::LW, 12, 0, 0x43627530, false, true),
                Inst::new(Opcode::SH, 17, 0, 0x43627532, false, true),
                Inst::new(Opcode::LW, 11, 0, 0x43627530, false, true),
            ];
            Image::new(instructions, 0, 0)
        }
    }
}

//! Programs that can be executed by the zkDTVM.

use crate::instruction::Inst;
use serde::{Deserialize, Serialize};

/// Failure to construct the authoritative execution image from an ELF.
#[derive(Debug, thiserror::Error)]
pub enum ImageError {
    #[error(transparent)]
    Elf(#[from] elf::ParseError),
    #[error("ELF field exceeds the proof image format")]
    FieldWidth(#[from] std::num::TryFromIntError),
    #[error("{0}")]
    Layout(&'static str),
    #[error("unsupported instruction word {word:#010x} at index {index}, PC {pc:#010x}")]
    Instruction { index: usize, pc: u32, word: u32 },
}

/// A program image that can be executed by the VM.
///
/// This type intentionally contains execution data only. Proof-system commitments and shapes live
/// in the machine layer.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Image {
    /// The instructions of the program.
    pub instructions: Vec<Inst>,
    /// The start address of the program.
    pub pc_start: u32,
    /// The base address of the program.
    pub pc_base: u32,
}

impl Image {
    /// Create a new [`Image`].
    #[must_use]
    pub fn new(instructions: Vec<Inst>, pc_start: u32, pc_base: u32) -> Self {
        Self { instructions, pc_start, pc_base }
    }

    /// Load a little-endian RISC-V ELF64 executable without dynamic loading.
    /// LOAD segments start on four-byte boundaries. Nonempty segments must be
    /// ordered and disjoint. Executable file data forms one contiguous,
    /// non-writable range of whole instructions in the low 4 GiB containing
    /// the entry point. The program dictionary holds at most `2^23` instructions.
    /// The guest toolchain selects LP64. The loader does not check calling conventions.
    ///
    /// `max_words` limits the sum of `ceil(p_memsz / 4)` over LOAD segments.
    /// Initial RAM contains unique, strictly increasing eight-byte cell addresses
    /// aligned to eight bytes in `[32, 2^48)`, including explicitly mapped zeros.
    /// The guest allocator's heap limit only bounds its own allocations.
    pub fn from_rv64_elf_bytes(
        input: &[u8],
        max_words: Option<u64>,
    ) -> Result<(Self, Vec<(u64, u64)>), ImageError> {
        crate::loader::decode(input, max_words)
    }
}

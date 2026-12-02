//! Programs that can be executed by the zkDTVM.

use crate::{
    instruction::Inst,
    loader::{transpile, Elf},
    MemoryImage,
};
use serde::{Deserialize, Serialize};

/// Failure to construct the authoritative execution image from an ELF.
#[derive(Debug, thiserror::Error)]
pub enum ImageError {
    #[error(transparent)]
    Elf(#[from] elf::ParseError),
    #[error("ELF field exceeds the RV32 address space")]
    FieldWidth(#[from] std::num::TryFromIntError),
    #[error("{0}")]
    Layout(&'static str),
    #[error("ELF segment address {0:#010x} is not word-aligned")]
    SegmentAlignment(u32),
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
    /// The initial memory image, useful for global constants.
    pub memory_image: MemoryImage,
}

impl Image {
    /// Create a new [`Image`].
    #[must_use]
    pub fn new(instructions: Vec<Inst>, pc_start: u32, pc_base: u32) -> Self {
        Self { instructions, pc_start, pc_base, memory_image: MemoryImage::default() }
    }

    /// Disassemble a RV32IM ELF to a program that be executed by the VM.
    ///
    /// # Errors
    ///
    /// This function may return an error if the ELF is not valid.
    pub fn from_elf_bytes(input: &[u8]) -> Result<Self, ImageError> {
        Self::from_elf_bytes_with_max_words(input, None)
    }

    /// Parse an ELF with an optional host limit on expanded memory-image words.
    pub fn from_elf_bytes_with_max_words(
        input: &[u8],
        max_words: Option<u64>,
    ) -> Result<Self, ImageError> {
        let elf = Elf::decode(input, max_words)?;

        // Transpile the RV32IM instructions.
        let instructions = transpile(&elf.instructions, elf.pc_base)?;

        // Return the program.
        Ok(Image {
            instructions,
            pc_start: elf.pc_start,
            pc_base: elf.pc_base,
            memory_image: elf.memory_image,
        })
    }
}

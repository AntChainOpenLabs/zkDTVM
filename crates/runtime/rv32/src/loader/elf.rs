use crate::{semantics::is_valid_word_address, ImageError, MemoryImage, MemorySegment};
use abi::consts::{GUEST_IMAGE_BASE, KOALABEAR_PRIME, MAXIMUM_MEMORY_SIZE, WORD_BYTES};
use elf::{
    abi::{EM_RISCV, ET_EXEC, PF_W, PF_X, PT_LOAD},
    endian::LittleEndian,
    file::Class,
    ElfBytes,
};
use ImageError::Layout;

/// RISC-V 32IM ELF (Executable and Linkable Format) File.
///
/// This file represents a binary in the ELF format, specifically the RISC-V 32IM architecture
/// with the following extensions:
///
/// - Base Integer Inst Set (I)
/// - Integer Multiplication and Division (M)
///
/// This format is commonly used in embedded systems and is supported by many compilers.
#[derive(Debug, Clone)]
pub(crate) struct Elf {
    /// The instructions of the program encoded as 32-bits.
    pub(crate) instructions: Vec<u32>,
    /// The start address of the program.
    pub(crate) pc_start: u32,
    /// The base address of the program.
    pub(crate) pc_base: u32,
    /// The initial memory image, useful for global constants.
    pub(crate) memory_image: MemoryImage,
}

impl Elf {
    /// Parse the ELF file into a vector of 32-bit encoded instructions and the first memory
    /// address.
    ///
    /// # Errors
    ///
    /// This function may return an error if the ELF is not valid.
    ///
    /// Reference: [Executable and Linkable Format](https://en.wikipedia.org/wiki/Executable_and_Linkable_Format)
    #[allow(clippy::too_many_lines)]
    pub(crate) fn decode(input: &[u8], max_words: Option<u64>) -> Result<Self, ImageError> {
        // Parse the ELF file assuming that it is little-endian..
        let elf = ElfBytes::<LittleEndian>::minimal_parse(input)?;

        // Some sanity checks to make sure that the ELF file is valid.
        if elf.ehdr.class != Class::ELF32 {
            return Err(Layout("must be a 32-bit ELF"));
        } else if elf.ehdr.e_machine != EM_RISCV {
            return Err(Layout("must be a RISC-V machine"));
        } else if elf.ehdr.e_type != ET_EXEC {
            return Err(Layout("must be executable"));
        }

        // Get the entrypoint of the ELF file as an u32.
        let entry: u32 = elf.ehdr.e_entry.try_into()?;

        // Make sure the entrypoint is valid.
        if entry == MAXIMUM_MEMORY_SIZE || !entry.is_multiple_of(WORD_BYTES as u32) {
            return Err(Layout("invalid entrypoint"));
        }

        // Get the segments of the ELF file.
        let segments = elf.segments().ok_or(Layout("failed to get segments"))?;
        if segments.len() > 256 {
            return Err(Layout("too many program headers"));
        }

        let mut instructions: Vec<u32> = Vec::new();
        let mut base_address = None;
        let mut instruction_end = None;
        let mut entry_is_executable = false;
        let mut expanded_words = 0u64;

        // Data about the last segment.
        let mut prev_segment_end_addr = None;

        // Check that the segments are sorted and disjoint.
        // Only read segments that are executable instructions that are also PT_LOAD.
        for segment in segments.iter().filter(|x| x.p_type == PT_LOAD) {
            // Get the file size of the segment as an u32.
            let file_size: u32 = segment.p_filesz.try_into()?;
            if file_size == MAXIMUM_MEMORY_SIZE {
                return Err(Layout("invalid segment file size"));
            }

            // Get the memory size of the segment as an u32.
            let mem_size: u32 = segment.p_memsz.try_into()?;
            if mem_size == MAXIMUM_MEMORY_SIZE {
                return Err(Layout("invalid segment memory size"));
            }

            // Get the virtual address of the segment as an u32.
            let vaddr: u32 = segment.p_vaddr.try_into()?;
            if !vaddr.is_multiple_of(WORD_BYTES as u32) {
                return Err(ImageError::SegmentAlignment(vaddr));
            }
            if vaddr < GUEST_IMAGE_BASE {
                tracing::warn!(
                    "ELF segment below the guest image base; use zkdtvm build to place the image"
                );
                for sh in elf.section_headers().ok_or(Layout("failed to get section headers"))? {
                    let sec_start = sh.sh_addr;
                    let seg_start = segment.p_vaddr;
                    if sec_start < seg_start + segment.p_filesz
                        && seg_start < sec_start + sh.sh_size
                        && (sh.sh_type == 1 || sh.sh_type == 8)
                    {
                        return Err(Layout("program data overlaps ELF headers below 0x00200800"));
                    }
                }
            }

            if (segment.p_flags & PF_X) != 0 && (segment.p_flags & PF_W) != 0 {
                return Err(Layout("ELF has a segment that is both writable and executable"));
            }

            // Check that the ELF structure is supported.
            if prev_segment_end_addr.is_some_and(|last_addr| last_addr > vaddr) {
                return Err(Layout("unordered or overlapping ELF segments"));
            }
            prev_segment_end_addr =
                Some(vaddr.checked_add(mem_size).ok_or(Layout("last address overflow"))?);

            if file_size > mem_size {
                return Err(Layout("segment file size exceeds memory size"));
            }
            let file_end = segment
                .p_offset
                .checked_add(segment.p_filesz)
                .ok_or(Layout("file range overflow"))?;
            if file_end > input.len() as u64 {
                return Err(Layout("segment file range exceeds ELF"));
            }
            let words = u64::from(mem_size).div_ceil(WORD_BYTES as u64);
            if words != 0 {
                let last_word = u64::from(vaddr) + (words - 1) * WORD_BYTES as u64;
                if !is_valid_word_address(vaddr) || last_word >= u64::from(KOALABEAR_PRIME) {
                    return Err(Layout("invalid ELF memory range"));
                }
            }
            expanded_words =
                expanded_words.checked_add(words).ok_or(Layout("ELF word count overflow"))?;
            if max_words.is_some_and(|limit| expanded_words > limit) {
                return Err(Layout("ELF exceeds expanded memory-image budget"));
            }
            if (segment.p_flags & PF_X) != 0 && file_size != 0 {
                if instruction_end.is_some_and(|end| u64::from(vaddr) != end) {
                    return Err(Layout("non-contiguous executable segments are unsupported"));
                }
                base_address.get_or_insert(vaddr);
                entry_is_executable |= entry >= vaddr
                    && u64::from(entry) + 4 <= u64::from(vaddr) + u64::from(file_size);
                let end = u64::from(vaddr) + u64::from(file_size).div_ceil(4) * 4;
                if end > u64::from(KOALABEAR_PRIME) {
                    return Err(Layout("invalid ELF executable range"));
                }
                instruction_end = Some(end);
            }
        }
        if !entry_is_executable {
            return Err(Layout("entrypoint is outside executable file data"));
        }

        // All ranges and the expansion budget have been admitted before building the image.
        let mut image = Vec::new();
        for segment in segments.iter().filter(|x| x.p_type == PT_LOAD) {
            let mem_size = segment.p_memsz as u32;
            if mem_size == 0 {
                continue;
            }
            let start = segment.p_offset as usize;
            let end = start + segment.p_filesz as usize;
            let file_words = input[start..end]
                .chunks(WORD_BYTES)
                .map(|bytes| {
                    let mut word = [0u8; WORD_BYTES];
                    word[..bytes.len()].copy_from_slice(bytes);
                    u32::from_le_bytes(word)
                })
                .collect::<Vec<_>>();
            if (segment.p_flags & PF_X) != 0 {
                instructions.extend_from_slice(&file_words);
            }
            image.push(MemorySegment {
                start: segment.p_vaddr as u32,
                word_count: mem_size.div_ceil(WORD_BYTES as u32),
                file_words,
            });
        }

        Ok(Self {
            instructions,
            pc_start: entry,
            pc_base: base_address.ok_or(Layout("ELF has no executable segments"))?,
            memory_image: MemoryImage::new(image),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Small ELF32 headers, with real file bytes but independently chosen expansion sizes.
    fn elf(segments: &[(u32, u32, u32, u32)], entry: u32) -> Vec<u8> {
        let mut bytes = vec![0; 512];
        bytes[..7].copy_from_slice(b"\x7fELF\x01\x01\x01");
        bytes[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
        bytes[18..20].copy_from_slice(&EM_RISCV.to_le_bytes());
        bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
        bytes[24..28].copy_from_slice(&entry.to_le_bytes());
        bytes[28..32].copy_from_slice(&52u32.to_le_bytes());
        bytes[40..42].copy_from_slice(&52u16.to_le_bytes());
        bytes[42..44].copy_from_slice(&32u16.to_le_bytes());
        bytes[44..46].copy_from_slice(&(segments.len() as u16).to_le_bytes());
        for (index, &(address, file_size, memory_size, flags)) in segments.iter().enumerate() {
            let words = [
                PT_LOAD,
                256 + index as u32 * 32,
                address,
                address,
                file_size,
                memory_size,
                flags,
                4,
            ];
            for (word, value) in words.into_iter().enumerate() {
                let offset = 52 + index * 32 + word * 4;
                bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
            }
        }
        bytes
    }

    #[test]
    fn admits_layout_and_budget_before_expansion() {
        let base = 0x0020_1000;
        let bytes =
            elf(&[(base, 8, 8, PF_X), (base + 8, 4, 4, PF_X), (base + 16, 4, 16, PF_W)], base + 8);
        let loaded = Elf::decode(&bytes, Some(7)).unwrap();
        assert_eq!(loaded.instructions, vec![0; 3]);
        assert_eq!(loaded.memory_image.len(), 7);
        assert_eq!(loaded.memory_image[&(base + 28)], 0);
        assert!(Elf::decode(&bytes, Some(6)).is_err());
        for bad in [
            elf(&[(base, 8, 4, PF_X)], base),
            elf(&[(base, 300, 300, PF_X)], base),
            elf(&[(base, 4, 4, PF_X)], base + 4),
            elf(&[(base, 4, 4, PF_X), (base + 8, 4, 4, PF_X)], base + 8),
            elf(&[(base, 4, 0x7f00_0000, PF_X)], base),
        ] {
            assert!(Elf::decode(&bad, None).is_err());
        }
        // This is a tiny file, not a test that actually expands a huge BSS.
        assert!(Elf::decode(&elf(&[(base, 4, 1 << 28, PF_X)], base), Some(7)).is_err());
    }
}

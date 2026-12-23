use crate::{Image, ImageError};
use abi::consts::WORD_BYTES;
use elf::{
    abi::{EM_RISCV, ET_EXEC, PF_W, PF_X, PT_DYNAMIC, PT_INTERP, PT_LOAD},
    endian::LittleEndian,
    file::Class,
    ElfBytes,
};
use ImageError::Layout;

pub(crate) fn decode(
    input: &[u8],
    max_words: Option<u64>,
) -> Result<(Image, Vec<(u64, u64)>), ImageError> {
    let elf = ElfBytes::<LittleEndian>::minimal_parse(input)?;
    if elf.ehdr.class != Class::ELF64
        || elf.ehdr.e_machine != EM_RISCV
        || elf.ehdr.e_type != ET_EXEC
    {
        return Err(Layout("expected a little-endian RISC-V ELF64 executable"));
    }
    let entry = u32::try_from(elf.ehdr.e_entry)?;
    if !crate::semantics::decoded::valid_pc(u64::from(entry)) {
        return Err(Layout("invalid entrypoint"));
    }
    let segments = elf.segments().ok_or(Layout("failed to get segments"))?;
    if segments.len() > 256 {
        return Err(Layout("too many program headers"));
    }
    let mut previous_end = 0u64;
    let mut expanded_words = 0u64;
    let mut next_cell = 32 / 8;
    let mut gaps = 0u64;
    let mut code_base = None;
    let mut code_end = None;
    let mut cells = 0u64;
    for segment in segments.iter() {
        match segment.p_type {
            PT_DYNAMIC | PT_INTERP => return Err(Layout("dynamic ELF is unsupported")),
            PT_LOAD => (),
            _ => continue,
        }
        let start = segment.p_vaddr;
        if !start.is_multiple_of(WORD_BYTES as u64) {
            return Err(Layout("unaligned ELF segment"));
        }
        let end = start.checked_add(segment.p_memsz).ok_or(Layout("segment overflow"))?;
        if segment.p_filesz > segment.p_memsz
            || segment.p_offset.checked_add(segment.p_filesz).is_none_or(|n| n > input.len() as u64)
        {
            return Err(Layout("invalid segment file range"));
        }
        if segment.p_memsz == 0 {
            continue;
        }
        if start < 32 || end > 1 << 48 || start < previous_end {
            return Err(Layout("invalid or overlapping RV64 segment"));
        }
        expanded_words += segment.p_memsz.div_ceil(WORD_BYTES as u64);
        // Merge shared 8-byte cells across segments. Each contiguous hole adds
        // one catalog row, including holes before the first and after the last cell.
        gaps += u64::from(start / 8 > next_cell);
        cells += end.div_ceil(8) - (start / 8).max(next_cell);
        next_cell = end.div_ceil(8);
        previous_end = end;
        if segment.p_flags & PF_X != 0 {
            if segment.p_flags & PF_W != 0 || segment.p_filesz % 4 != 0 {
                return Err(Layout("invalid RV64 executable segment"));
            }
            if segment.p_filesz == 0 {
                continue;
            }
            if code_end.is_some_and(|last| last != start) || start + segment.p_filesz > 1 << 32 {
                return Err(Layout("invalid ELF executable range"));
            }
            code_base.get_or_insert(start);
            code_end = Some(start + segment.p_filesz);
        }
    }
    let base = code_base.ok_or(Layout("ELF has no executable segments"))?;
    let code_end = code_end.ok_or(Layout("missing executable extent"))?;
    if !(base..code_end).contains(&elf.ehdr.e_entry) {
        return Err(Layout("entrypoint is outside executable file data"));
    }
    if max_words.is_some_and(|limit| expanded_words > limit) {
        return Err(Layout("ELF exceeds expanded memory-image budget"));
    }
    gaps += u64::from(next_cell < 1 << 45);
    if cells + gaps > protocol::chip::MAX_STATIC_CATALOG_ROWS as u64 {
        return Err(Layout("Image exceeds static catalog capacity"));
    }
    let count = (code_end - base) / 4;
    if count > 1 << protocol::chip::PROGRAM_DICTIONARY_LOG_CAPACITY {
        return Err(Layout("Program exceeds dictionary capacity"));
    }
    let mut memory: Vec<(u64, u64)> = Vec::new();
    memory
        .try_reserve_exact(cells.try_into()?)
        .map_err(|_| Layout("ELF image allocation failed"))?;
    let mut instructions = Vec::with_capacity(count.try_into()?);
    for segment in segments.iter().filter(|s| s.p_type == PT_LOAD && s.p_memsz != 0) {
        let start = segment.p_vaddr;
        let end = start + segment.p_memsz;
        let file =
            &input[segment.p_offset as usize..(segment.p_offset + segment.p_filesz) as usize];
        if segment.p_flags & PF_X != 0 {
            for chunk in file.chunks_exact(4) {
                let word = u32::from_le_bytes(chunk.try_into().unwrap());
                let index = instructions.len();
                let instruction = super::rrs::decode(word).ok_or(ImageError::Instruction {
                    index,
                    pc: (base + index as u64 * 4) as u32,
                    word,
                })?;
                instructions.push(instruction);
            }
        }
        for address in ((start & !7)..end).step_by(8) {
            let mut bytes = [0; 8];
            let offset = address.saturating_sub(start) as usize;
            let first = start.saturating_sub(address) as usize;
            let count = (8 - first).min(file.len().saturating_sub(offset));
            if count != 0 {
                bytes[first..first + count].copy_from_slice(&file[offset..offset + count]);
            }
            let value = u64::from_le_bytes(bytes);
            if let Some((_, last)) = memory.last_mut().filter(|(a, _)| *a == address) {
                *last |= value;
            } else {
                memory.push((address, value));
            }
        }
    }
    Ok((Image::new(instructions, entry, base.try_into()?), memory))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn elf(segments: &[(u64, u64, u64, u32)], entry: u64) -> Vec<u8> {
        let mut bytes = vec![0; 512];
        bytes[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
        bytes[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
        bytes[18..20].copy_from_slice(&EM_RISCV.to_le_bytes());
        bytes[20..24].copy_from_slice(&1u32.to_le_bytes());
        bytes[24..32].copy_from_slice(&entry.to_le_bytes());
        bytes[32..40].copy_from_slice(&64u64.to_le_bytes());
        bytes[52..54].copy_from_slice(&64u16.to_le_bytes());
        bytes[54..56].copy_from_slice(&56u16.to_le_bytes());
        bytes[56..58].copy_from_slice(&(segments.len() as u16).to_le_bytes());
        for (i, &(address, file_size, memory_size, flags)) in segments.iter().enumerate() {
            let off = 64 + i * 56;
            bytes[off..off + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
            bytes[off + 4..off + 8].copy_from_slice(&flags.to_le_bytes());
            for (j, value) in [320 + i as u64 * 8, address, address, file_size, memory_size, 4]
                .into_iter()
                .enumerate()
            {
                let start = off + 8 + j * 8;
                bytes[start..start + 8].copy_from_slice(&value.to_le_bytes());
            }
        }
        bytes
    }

    #[test]
    fn data_segments_keep_high_bits_and_explicit_zero_cells() {
        let base = 0x201000u64;
        let high = (1u64 << 32) + base;
        let last = (1u64 << 48) - 8;
        let mut bytes = elf(
            &[(base, 4, 4, PF_X), (high, 1, 4, PF_W), (high + 4, 1, 12, PF_W), (last, 0, 8, PF_W)],
            base,
        );
        bytes[320] = 0x13;
        bytes[328] = 7;
        bytes[336] = 9;
        let (_, cells) = crate::Image::from_rv64_elf_bytes(&bytes, Some(7)).unwrap();
        assert_eq!(cells, [(base, 0x13), (high, (9 << 32) | 7), (high + 8, 0), (last, 0)]);
        assert!(decode(&bytes, Some(6)).is_err());
        let mut bad = bytes.clone();
        bad[64 + 56 + 16] |= 2;
        assert!(decode(&bad, None).is_err());
        for kind in [PT_DYNAMIC, PT_INTERP] {
            let mut bad = bytes.clone();
            bad[120..124].copy_from_slice(&kind.to_le_bytes());
            assert!(decode(&bad, None).is_err());
        }
        let mut huge = bytes.clone();
        huge[56..58].copy_from_slice(&2u16.to_le_bytes());
        let size = (protocol::chip::MAX_STATIC_CATALOG_ROWS as u64 - 1) * 8;
        huge[160..168].copy_from_slice(&size.to_le_bytes());
        assert!(matches!(
            decode(&huge, None),
            Err(Layout("Image exceeds static catalog capacity"))
        ));
        bytes[64 + 3 * 56 + 40] = 9;
        assert!(decode(&bytes, None).is_err());
    }

    #[test]
    fn admits_layout_and_budget_before_expansion() {
        let base = 0x0020_1000;
        let mut bytes =
            elf(&[(base, 8, 8, PF_X), (base + 8, 4, 4, PF_X), (base + 16, 4, 16, PF_W)], base + 8);
        for offset in [320, 324, 328] {
            bytes[offset] = 0x13;
        }
        let (loaded, memory) = decode(&bytes, Some(7)).unwrap();
        assert_eq!(
            loaded.instructions,
            [crate::Inst::new(crate::Opcode::ADD, 0, 0, 0, false, true); 3]
        );
        bytes[328..332].fill(0xff);
        assert!(matches!(
            decode(&bytes, Some(7)),
            Err(ImageError::Instruction { index: 2, pc: 0x0020_1008, word: u32::MAX })
        ));
        assert_eq!(memory.len(), 4);
        assert_eq!(memory.last(), Some(&(base + 24, 0)));
        assert!(decode(&bytes, Some(6)).is_err());
        for bad in [
            elf(&[(base, 4, 4, PF_X), (base + 6, 4, 4, PF_W)], base),
            elf(&[(base, 6, 8, PF_X)], base),
            elf(&[(base, 4, 4, PF_X | PF_W)], base),
            elf(&[(base, 8, 4, PF_X)], base),
            elf(&[(base, 300, 300, PF_X)], base),
            elf(&[(base, 4, 4, PF_X)], base + 4),
            elf(&[(base, 4, 4, PF_X), (base + 8, 4, 4, PF_X)], base + 8),
            elf(&[(0xffff_fffc, 8, 8, PF_X)], 0xffff_fffc),
            elf(&[(base, 4, 4, PF_X), ((1 << 48) - 4, 0, 8, PF_W)], base),
        ] {
            assert!(decode(&bad, None).is_err());
        }
        let big_bss = elf(&[(base, 4, 0x7f00_0000, PF_X)], base);
        assert!(matches!(
            decode(&big_bss, Some(7)),
            Err(Layout("ELF exceeds expanded memory-image budget"))
        ));
    }
}

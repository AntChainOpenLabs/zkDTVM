use super::GuestCallContext;
use crate::{
    memory::{check_byte_span, check_word_span},
    Opcode, RunError,
};
use abi::rlp_branch::{scan, OFFSETS, PREFIXES};

pub(super) fn execute<C: GuestCallContext>(
    context: &mut C,
    descriptor: u32,
    output: u32,
    immediate: u16,
) -> Result<Option<u32>, RunError> {
    check_word_span(descriptor, 4)?;
    let node = context.mr(descriptor);
    let begin = context.mr(descriptor + 4);
    let end = context.mr(descriptor + 8);
    let wide = immediate == 1;
    let output_bytes = if wide { 4 * OFFSETS } else { 2 * OFFSETS } as u32;
    if !output.is_multiple_of(if wide { 4 } else { 2 }) {
        return Err(RunError::InvalidMemoryAccess(Opcode::ECALL, output));
    }
    let mut reads = [0; PREFIXES];
    let mut read_count = 0;
    let mut last_word = None;
    let mut bad_access = None;
    let offsets = if wide || end <= u32::from(u16::MAX) {
        scan(begin, end, |offset| {
            let Some(address) = node.checked_add(offset) else {
                bad_access = Some(RunError::InvalidMemoryAccess(Opcode::ECALL, node));
                return 0;
            };
            let word_address = address & !3;
            if last_word != Some(word_address) {
                if let Err(error) = check_word_span(word_address, 1) {
                    bad_access = Some(error);
                    return 0;
                }
                reads[read_count] = context.mr(word_address);
                read_count += 1;
                last_word = Some(word_address);
            }
            (reads[read_count - 1] >> (8 * (address & 3))) as u8
        })
    } else {
        None
    };
    if let Some(error) = bad_access {
        return Err(error);
    }
    let mut edges = [0u32; 2];
    if let Some(offsets) = offsets {
        check_byte_span(output, output_bytes)?;
        if wide {
            context.mw_slice(output, &offsets);
        } else {
            let mut words = [0; OFFSETS / 2 + 1];
            let first_half = usize::from(output & 2 != 0);
            let word_base = output & !3;
            let count = OFFSETS / 2 + first_half;
            if first_half == 1 {
                edges[0] = context.read_word_untraced(word_base);
                edges[1] = context.read_word_untraced(word_base + 4 * (count as u32 - 1));
                words[0] = edges[0] & 0xffff;
                words[count - 1] = edges[1] & 0xffff_0000;
            }
            for (i, offset) in offsets.into_iter().enumerate() {
                let half = i + first_half;
                words[half / 2] |= offset << (16 * (half % 2));
            }
            context.mw_slice(word_base, &words[..count]);
        }
    }
    let matched = u32::from(offsets.is_some());
    context.mw(descriptor + 12, matched);
    context.record_words(&[&[node, begin, end, matched], &edges, &reads[..read_count]]);
    Ok(None)
}

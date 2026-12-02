use super::GuestCallContext;
use crate::{memory::check_word_span, Opcode, RunError};
use abi::k1_recover::{separated, INPUT_BYTES, INPUT_WORDS, OUTPUT_WORDS, ROOT_WORDS};
use curves::weierstrass::secp256k1::recovery;

pub(super) fn execute<C: GuestCallContext>(
    context: &mut C,
    output: u32,
    input: u32,
    parity: u16,
) -> Result<Option<u32>, RunError> {
    if !separated(output, input) {
        return Err(RunError::InvalidMemoryAccess(Opcode::ECALL, output));
    }
    check_word_span(input, INPUT_WORDS)?;
    check_word_span(output, OUTPUT_WORDS)?;

    let input_words = context.mr_slice(input, INPUT_WORDS);
    let input_bytes: [u8; INPUT_BYTES] =
        std::array::from_fn(|i| input_words[i / 4].to_le_bytes()[i % 4]);
    let recovery = recovery::recover(&input_bytes, parity != 0);
    let bytes = recovery.output();
    let output_words: [u32; OUTPUT_WORDS] =
        std::array::from_fn(|i| u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap()));
    context.mw_slice(output, &output_words);
    let (root, has_root) = recovery.witness_root();
    let root_words: [u32; ROOT_WORDS] =
        std::array::from_fn(|i| u32::from_le_bytes(root[4 * i..4 * i + 4].try_into().unwrap()));
    context.record_words(&[&input_words, &output_words, &root_words, &[u32::from(has_root)]]);
    Ok(None)
}

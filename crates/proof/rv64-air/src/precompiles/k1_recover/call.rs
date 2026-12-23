use crate::{
    numeric::span,
    ram::{CellEffect, WriteKind},
};
use abi::k1_recover::{EVENT_WORDS, INPUT_BYTES, INPUT_WORDS, OUTPUT_BYTES, OUTPUT_WORDS};
use curves::weierstrass::secp256k1::recovery;

const INPUT_CELLS: usize = INPUT_BYTES / 8;
const OUTPUT_CELLS: usize = OUTPUT_BYTES.div_ceil(8);

/// Complete RV64 call fact. The write of the four-byte success flag also
/// authenticates the adjacent, untouched four bytes in the last RAM cell.
#[derive(Clone, Debug)]
pub struct Call {
    pub(super) step: u32,
    pub(super) src: u64,
    pub(super) dst: u64,
    pub(super) parity: u16,
    pub(super) words: [u32; EVENT_WORDS],
    effects: Box<[CellEffect; INPUT_CELLS + OUTPUT_CELLS]>,
}

impl Call {
    /// Read a 96-byte digest/signature input and recover the uncompressed
    /// public key. The distinct 8-byte-aligned spans must lie in RV64 RAM.
    pub fn new(
        step: u32,
        dst: u64,
        src: u64,
        parity: u16,
        read_cell: impl FnMut(u64) -> u64,
    ) -> Result<Self, &'static str> {
        Self::from_capture(step, dst, src, parity, None, read_cell)
    }

    pub fn from_capture(
        step: u32,
        dst: u64,
        src: u64,
        parity: u16,
        capture: Option<recovery::CapturedRecovery>,
        mut read_cell: impl FnMut(u64) -> u64,
    ) -> Result<Self, &'static str> {
        if parity > 1 || (dst | src) & 7 != 0 {
            return Err("invalid RV64 K1 recovery arguments");
        }
        span::check_span(src, INPUT_BYTES)?;
        span::check_span(dst, OUTPUT_BYTES)?;
        if src < dst + OUTPUT_BYTES as u64 && dst < src + INPUT_BYTES as u64 {
            return Err("overlapping RV64 K1 recovery spans");
        }
        let input_cells: [u64; INPUT_CELLS] =
            core::array::from_fn(|i| read_cell(src + 8 * i as u64));
        let input = core::array::from_fn(|i| input_cells[i / 8].to_le_bytes()[i % 8]);
        let recovered = match capture {
            Some(saved) if saved.input == input && saved.odd == (parity != 0) => saved.result,
            Some(_) => return Err("K1 capture disagrees with replay input"),
            None => recovery::recover(&input, parity != 0),
        };
        let output = recovered.output();
        let (root, exists) = recovered.witness_root();
        let mut words = [0; EVENT_WORDS];
        for (word, bytes) in words.iter_mut().zip(
            [input.as_slice(), output.as_slice(), root.as_slice()]
                .into_iter()
                .flat_map(|bytes| bytes.chunks_exact(4)),
        ) {
            *word = u32::from_le_bytes(bytes.try_into().expect("complete u32"));
        }
        words[EVENT_WORDS - 1] = u32::from(exists);
        let effects = Box::new(core::array::from_fn(|site| {
            let (address, write_kind, before, after) = if site < INPUT_CELLS {
                let value = input_cells[site];
                (src + 8 * site as u64, WriteKind::Read, value, value)
            } else {
                let i = site - INPUT_CELLS;
                let address = dst + 8 * i as u64;
                if i + 1 == OUTPUT_CELLS {
                    let old = read_cell(address);
                    let status = words[INPUT_WORDS + OUTPUT_WORDS - 1];
                    (
                        address,
                        WriteKind::SubWrite,
                        old,
                        (old & !u64::from(u32::MAX)) | u64::from(status),
                    )
                } else {
                    let value = u64::from_le_bytes(output[8 * i..8 * i + 8].try_into().unwrap());
                    (address, WriteKind::FullOverwrite, 0, value)
                }
            };
            CellEffect { step, site: site as u16, address, write_kind, before, after }
        }));
        Ok(Self { step, src, dst, parity, words, effects })
    }

    pub fn effects(&self) -> &[CellEffect] {
        self.effects.as_slice()
    }

    pub fn owned_bytes(&self) -> usize {
        core::mem::size_of_val(&*self.effects)
    }

    // A root can exist even when the recovered public key is infinity.
    pub(super) fn has_root(&self) -> bool {
        self.words[EVENT_WORDS - 1] != 0
    }

    pub(super) fn tail_before(&self) -> u64 {
        self.effects[INPUT_CELLS + OUTPUT_CELLS - 1].before
    }
}

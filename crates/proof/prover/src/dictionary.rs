//! Catalog row order shared by setup and execution replay.

use p3_field::AbstractField;
use p3_matrix::dense::RowMajorMatrix;
use prover_core::{
    engine::trace::{CompressedMatrix, PaddingRow},
    protocol::Val as F,
    schema::static_provider::{CatalogKind, PROGRAM_ROM_PC_COLUMN},
};
use rv64_air::cpu::rom::RomRow;

const CELL_BYTES: u64 = 8;
const ADDRESS_LIMIT: u64 = 1 << 48;
const LAST_CELL_ADDRESS: u64 = ADDRESS_LIMIT - CELL_BYTES;
// Gaps exclude both endpoints. The first image cell can start at byte address 32.
const FIRST_GAP_LOWER: u64 = 32 - CELL_BYTES;

#[derive(Clone, Copy)]
pub(crate) struct ImageRow {
    pub gap: bool,
    pub lower: u64,
    pub upper: u64,
    pub value: u64,
}

impl ImageRow {
    pub fn contains(self, address: u64) -> bool {
        if self.gap {
            self.lower < address && address < self.upper
        } else {
            self.upper == address
        }
    }
}

/// Emit initialized cells and gaps in the order used to authenticate image rows.
pub(crate) fn image_rows(memory: &[(u64, u64)]) -> impl Iterator<Item = ImageRow> + '_ {
    let last = memory.last().map_or(FIRST_GAP_LOWER, |&(address, _)| address);
    let tail = (last < LAST_CELL_ADDRESS).then_some(ImageRow {
        gap: true,
        lower: last,
        upper: ADDRESS_LIMIT - 1,
        value: 0,
    });
    memory
        .iter()
        .scan(FIRST_GAP_LOWER, |lower, &(address, value)| {
            assert!(
                address > *lower
                    && address <= LAST_CELL_ADDRESS
                    && address.is_multiple_of(CELL_BYTES)
            );
            let gap = (address > *lower + CELL_BYTES).then_some(ImageRow {
                gap: true,
                lower: *lower,
                upper: address,
                value: 0,
            });
            let point = ImageRow { gap: false, lower: address, upper: address, value };
            *lower = address;
            Some((gap, point))
        })
        .flat_map(|(gap, point)| gap.into_iter().chain([point]))
        .chain(tail)
}

fn padded(values: Vec<F>, width: usize) -> CompressedMatrix<F> {
    let n = values.len() / width;
    CompressedMatrix::new(
        RowMajorMatrix::new(values, width),
        PaddingRow::Zero { width },
        n.max(1).next_power_of_two(),
    )
}

pub(crate) fn image_dictionary(memory: &[(u64, u64)]) -> CompressedMatrix<F> {
    let mut values = Vec::with_capacity(memory.len() * CatalogKind::Image.width());
    for ImageRow { gap, lower, upper, value } in image_rows(memory) {
        values.extend([F::one(), F::from_bool(gap)]);
        // Store both 48-bit bounds and the 64-bit value in little-endian 16-bit limbs.
        for addr in [lower, upper] {
            values.extend([0, 16, 32].map(|shift| F::from_canonical_u16((addr >> shift) as u16)));
        }
        values.extend([0, 16, 32, 48].map(|shift| F::from_canonical_u16((value >> shift) as u16)));
    }
    padded(values, CatalogKind::Image.width())
}

pub(crate) fn decode_rom(
    base: u32,
    instructions: &[rv64::Inst],
) -> Result<Vec<RomRow>, &'static str> {
    if instructions.len() > 1 << 23 {
        return Err("Program dictionary exceeds 2^23 static instructions");
    }
    instructions
        .iter()
        .enumerate()
        .map(|(index, &inst)| {
            let pc = base.checked_add(4 * index as u32).ok_or("Program PC exceeds u32")?;
            RomRow::new(pc, inst)
        })
        .collect()
}

pub(crate) fn rom_dictionary(rom: &[RomRow]) -> CompressedMatrix<F> {
    let mut values = Vec::with_capacity(rom.len() * CatalogKind::Program.width());
    for row in rom {
        let fields = row.preprocessed::<F>();
        assert!(
            fields[PROGRAM_ROM_PC_COLUMN] != F::zero(),
            "program dictionary entry matches the ROM sentinel"
        );
        values.extend(fields);
    }
    padded(values, CatalogKind::Program.width())
}

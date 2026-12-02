//! Catalog row order shared by setup and execution replay.
use p3_field::{AbstractField, PrimeField32};
use p3_matrix::dense::RowMajorMatrix;
use prover_core::{
    engine::trace::{CompressedMatrix, PaddingRow},
    protocol::Val as F,
    schema::static_provider::CatalogKind,
};

#[derive(Clone, Copy)]
pub(crate) struct ImageRow {
    pub gap: bool,
    pub lower: u32,
    pub upper: u32,
    pub value: u32,
}
impl ImageRow {
    pub fn contains(self, address: u32) -> bool {
        if self.gap {
            self.lower < address && address < self.upper
        } else {
            self.upper == address
        }
    }
}

/// The order here determines the authenticated catalogue row indices.
pub(crate) fn image_rows(memory: &[(u32, u32)]) -> impl Iterator<Item = ImageRow> + '_ {
    let last = memory.last().map_or(28, |&(address, _)| address);
    let tail = (last < F::ORDER_U32 - 1).then_some(ImageRow {
        gap: true,
        lower: last,
        upper: F::ORDER_U32,
        value: 0,
    });
    memory
        .iter()
        .scan(28, |lower, &(address, value)| {
            assert!((32..F::ORDER_U32).contains(&address) && address.is_multiple_of(4));
            let gap = (address > *lower + 4).then_some(ImageRow {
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
pub(crate) fn image_dictionary(memory: &[(u32, u32)]) -> CompressedMatrix<F> {
    let mut values = Vec::new();
    for ImageRow { gap, lower, upper, value } in image_rows(memory) {
        values.extend([F::one(), F::from_bool(gap)]);
        for w in [lower, upper, value] {
            values.push(F::from_canonical_u16(w as u16));
            values.push(F::from_canonical_u16((w >> 16) as u16));
        }
    }
    padded(values, CatalogKind::Image.width())
}
pub(crate) fn rom_dictionary(rom: &[rv32_air::cpu::RomRow]) -> CompressedMatrix<F> {
    let mut values = Vec::new();
    for row in rom {
        let fields = row.rom_fields::<F>();
        assert!(fields[0] != F::zero(), "program dictionary entry matches the ROM sentinel");
        values.push(F::one());
        values.extend(fields);
    }
    padded(values, CatalogKind::Program.width())
}

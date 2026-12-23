//! Sparse providers for application-authenticated Program and Image dictionaries.
use super::{relations, SourceProfile};
use ::protocol::chip::{ChipIdentity, HartChip};
use p3_air::BaseAir;
use p3_field::{AbstractField, PrimeField32};
use p3_matrix::{dense::RowMajorMatrix, Matrix};
use prover_core::KoalaBear as F;
use prover_core::{
    engine::trace::{CompressedMatrix, PaddingRow},
    ir::air::{AirSchema, NativeAir, NativeAirBuilder, RowColumn},
    schema::{manifest::tree::integer, static_provider::CatalogKind},
};

pub const fn log_capacity(kind: CatalogKind) -> usize {
    match kind {
        CatalogKind::Program => protocol::chip::PROGRAM_DICTIONARY_LOG_CAPACITY,
        CatalogKind::Image => 20,
    }
}
pub const ROOT: usize = 6;
pub const PUBLIC_WIDTH: usize = ROOT + 16;
pub const WIDTH: usize = 1;

pub fn kind(slot: usize) -> CatalogKind {
    if slot == 0 {
        CatalogKind::Program
    } else {
        CatalogKind::Image
    }
}

pub fn name(slot: usize) -> String {
    match kind(slot) {
        CatalogKind::Program => "ProgramDictionary".into(),
        CatalogKind::Image => "ImageDictionary".into(),
    }
}

#[derive(Clone)]
pub struct StaticAir {
    pub slot: usize,
}
impl StaticAir {
    pub fn source_profile(&self) -> SourceProfile {
        SourceProfile {
            mandatory: true,
            maximum_height: self.max_trace_log_height(),
            exact_height: None,
        }
    }
}
impl BaseAir<F> for StaticAir {
    fn width(&self) -> usize {
        WIDTH
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for StaticAir {
    fn width(&self) -> usize {
        WIDTH
    }
    fn num_public_values(&self) -> usize {
        PUBLIC_WIDTH
    }
    fn required_max_beta_power(&self) -> usize {
        match kind(self.slot) {
            CatalogKind::Program => super::cpu::ROM_TUPLE_WIDTH + 3,
            CatalogKind::Image => super::cpu::EFFECT_WIDTH + 2,
        }
    }
    fn build(&self, b: &mut AB) {
        {
            use ::protocol::bus::{BusTuple, RamEffectTuple, RomFetchTuple};
            let relation = match kind(self.slot) {
                CatalogKind::Program => relations::Relation::Rom,
                CatalogKind::Image => relations::Relation::Image,
            };
            let prep = b.preprocessed();
            let tuple: Vec<_> = if kind(self.slot) == CatalogKind::Image {
                let zero = AB::zero_maybe();
                RamEffectTuple {
                    step: [prep[1].clone(), zero.clone()],
                    site: zero.clone(),
                    address: [prep[2].clone(), prep[3].clone(), prep[4].clone()],
                    operation: zero.clone(),
                    before: [prep[5].clone(), prep[6].clone(), prep[7].clone(), zero],
                    after: [prep[8].clone(), prep[9].clone(), prep[10].clone(), prep[11].clone()],
                }
                .fields()
                .collect()
            } else {
                RomFetchTuple {
                    instruction: std::array::from_fn(|i| prep[1 + i].clone()),
                    register_selectors: std::array::from_fn(|i| prep[27 + i].clone()),
                }
                .fields()
                .collect()
            };
            b.retain_request_lookup(F::from_canonical_u16(relation as u16).into(), tuple);
        }
        {
            let reserved = b.project_columns(vec![RowColumn::Main(0), RowColumn::Prep(0)]);
            let row = reserved.row_slice(0);
            b.recv(row[0].clone());
        }
        {
            let reserved = b.project_columns(vec![RowColumn::Main(0), RowColumn::Prep(0)]);
            let row = reserved.row_slice(0);
            let count = row[0].clone();
            b.assert_zero((AB::one_maybe() - row[1].clone()) * count.clone());
            if kind(self.slot) == CatalogKind::Image {
                b.assert_zero(count.clone() * (count - AB::one_maybe()));
            }
        }
    }
}

pub struct StaticRecord {
    main: CompressedMatrix<F>,
    pub public: Vec<F>,
}
impl StaticRecord {
    pub fn into_trace(self) -> CompressedMatrix<F> {
        self.main
    }

    pub fn new(
        slot: usize,
        block: &CompressedMatrix<F>,
        counts: &[u32],
        index: u64,
        root: [F; 16],
    ) -> Result<Self, &'static str> {
        let max = match kind(slot) {
            CatalogKind::Program => F::ORDER_U32 - 1,
            CatalogKind::Image => 1,
        };
        if counts.is_empty()
            || counts.len() > 1 << log_capacity(kind(slot))
            || block.width() != kind(slot).width()
            || block.main.height() != counts.len()
            || counts.iter().any(|&count| count > max)
        {
            return Err("Static provider shape or frequency");
        }
        let public = statement(index, counts.len(), root);
        let values = counts.iter().copied().map(F::from_canonical_u32).collect();
        let main = CompressedMatrix::new(
            RowMajorMatrix::new(values, WIDTH),
            PaddingRow::Zero { width: WIDTH },
            counts.len().next_power_of_two(),
        );
        Ok(Self { main, public })
    }
}

pub fn statement(index: u64, rows: usize, root: [F; 16]) -> Vec<F> {
    let mut public = vec![F::zero(); PUBLIC_WIDTH];
    public[..4].copy_from_slice(&integer::<F>(index));
    public[4] = F::from_canonical_u16(rows as u16);
    public[5] = F::from_canonical_usize(rows >> 16);
    public[ROOT..].copy_from_slice(&root);
    public
}

impl AirSchema<F> for StaticAir {
    fn native_lookup_keys(&self) -> bool {
        true
    }
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Hart(match kind(self.slot) {
            CatalogKind::Program => HartChip::ProgramDictionary,
            CatalogKind::Image => HartChip::ImageDictionary,
        })
    }
    fn max_trace_log_height(&self) -> usize {
        log_capacity(kind(self.slot))
    }
    fn preprocessed_width(&self) -> usize {
        kind(self.slot).width()
    }
    fn external_preprocessed(&self) -> bool {
        true
    }
}

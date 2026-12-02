use crate::chips::RecursionAirRows;
use ::protocol::chip::{ChipIdentity, StaticChip};
use core::{
    borrow::{Borrow, BorrowMut},
    ops::Deref,
};

use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field, TwoAdicField};
use p3_matrix::Matrix;
use prover_core::{
    engine::trace::CompressedMatrix,
    ir::air::{AirSchema, NativeAir, NativeAirBuilder, RowColumn},
};

use crate::{
    chips::{
        interaction_full_air::RecursionNativeAirBus, interaction_registry::WHIR_TWIDDLE_POW_SCHEMA,
    },
    dsl::system::{RecursionProgram, RecursionRecord},
    seal::config::F,
};

use crate::chips::whir::common::compressed_values;

pub const WHIR_TWIDDLE_TABLES: usize = 3;
pub const WHIR_TWIDDLE_ROWS: usize = 256;

// Shared by the Compact WHIR group-fold and Merkle leaf rows.
pub const WHIR_UNIT_KEY_SLOT_STRIDE: usize = 32;
// Each IOPP oracle consumes at least one physical height bit.
pub const WHIR_UNIT_KEY_MAX_SLOT: usize =
    crate::chips::whir::compact::COMPOSITE_BATCHES + pcs::whir::paired::CORE_PHYSICAL_LOG_HEIGHT;

pub const fn whir_unit_key(slot: usize, codeword_log_height: usize) -> usize {
    assert!(slot < WHIR_UNIT_KEY_MAX_SLOT);
    assert!(codeword_log_height < WHIR_UNIT_KEY_SLOT_STRIDE);
    slot * WHIR_UNIT_KEY_SLOT_STRIDE + codeword_log_height
}

#[repr(C)]
#[derive(AlignedBorrow, Debug, Clone)]
pub struct WhirTwiddlePreprocessedCols<T> {
    pub byte: T,
    pub values: [T; WHIR_TWIDDLE_TABLES],
}

#[repr(C)]
#[derive(AlignedBorrow, Debug, Clone)]
pub struct WhirTwiddleCols<T> {
    pub mults: [T; WHIR_TWIDDLE_TABLES],
}

pub const NUM_WHIR_TWIDDLE_PREPROCESSED_COLS: usize = WhirTwiddlePreprocessedCols::<u8>::width();
pub const NUM_WHIR_TWIDDLE_COLS: usize = WhirTwiddleCols::<u8>::width();

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WhirTwiddlePowBus(RecursionNativeAirBus);

impl WhirTwiddlePowBus {
    pub const fn new() -> Self {
        Self(RecursionNativeAirBus::new(WHIR_TWIDDLE_POW_SCHEMA))
    }

    pub const fn required_max_beta_power_floor(&self) -> usize {
        self.0.required_max_beta_power_floor()
    }

    pub fn denominator<AB: NativeAirBuilder>(
        &self,
        builder: &AB,
        table_id: AB::VarMaybeExt,
        byte: AB::VarMaybeExt,
        value: AB::VarMaybeExt,
    ) -> AB::VarExt {
        self.0.denominator(builder, vec![table_id, byte, value])
    }
}

impl Default for WhirTwiddlePowBus {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WhirTwiddleTableAir {
    pub bus: WhirTwiddlePowBus,
}

impl<Fld: Field> BaseAir<Fld> for WhirTwiddleTableAir {
    fn width(&self) -> usize {
        NUM_WHIR_TWIDDLE_COLS
    }
}

impl<AB: NativeAirBuilder> NativeAir<AB> for WhirTwiddleTableAir {
    fn width(&self) -> usize {
        NUM_WHIR_TWIDDLE_COLS
    }

    fn required_max_beta_power(&self) -> usize {
        self.bus.required_max_beta_power_floor()
    }

    fn build(&self, builder: &mut AB) {
        {
            let denominators = {
                let prep = builder.preprocessed();
                let local: &WhirTwiddlePreprocessedCols<AB::VarMaybeExt> = prep.borrow();
                (0..WHIR_TWIDDLE_TABLES)
                    .map(|table_id| {
                        self.bus.denominator(
                            builder,
                            AB::VarMaybeExt::from(AB::F::from_canonical_usize(table_id)),
                            local.byte.clone(),
                            local.values[table_id].clone(),
                        )
                    })
                    .collect::<Vec<_>>()
            };
            for denominator in denominators {
                builder.retain_precomputed(denominator);
            }
        }
        {
            let reserved = builder.project_columns({
                (0..NUM_WHIR_TWIDDLE_PREPROCESSED_COLS)
                    .map(RowColumn::Prep)
                    .chain((0..NUM_WHIR_TWIDDLE_COLS).map(RowColumn::Main))
            });
            let local_binding = reserved.row_slice(0);
            let local: &[AB::VarMaybeExt] = local_binding.deref();
            // Order matches precompute_lc: table_id 0, 1, 2.
            for table_id in 0..WHIR_TWIDDLE_TABLES {
                builder.send(local[NUM_WHIR_TWIDDLE_PREPROCESSED_COLS + table_id].clone());
            }
        }
    }
}

impl AirSchema<F> for WhirTwiddleTableAir {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Static(StaticChip::WhirTwiddleTable)
    }

    fn preprocessed_width(&self) -> usize {
        NUM_WHIR_TWIDDLE_PREPROCESSED_COLS
    }
}

impl RecursionAirRows for WhirTwiddleTableAir {
    fn preprocessed_num_rows(
        &self,
        _program: &RecursionProgram<F>,
        _instrs_len: usize,
    ) -> Option<usize> {
        Some(WhirTwiddleTraceGenerator::trace_height())
    }

    fn generate_preprocessed_trace(
        &self,
        _program: &RecursionProgram<F>,
    ) -> Option<CompressedMatrix<F>> {
        Some(WhirTwiddleTraceGenerator::generate_preprocessed_trace())
    }

    fn num_rows(&self, _input: &RecursionRecord) -> Option<usize> {
        Some(WhirTwiddleTraceGenerator::trace_height())
    }

    fn generate_trace(&self, input: &RecursionRecord) -> CompressedMatrix<F> {
        WhirTwiddleTraceGenerator::generate_trace_compressed(input)
    }

    fn included(&self, _record: &RecursionRecord) -> bool {
        true
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct WhirTwiddleTraceGenerator;

impl WhirTwiddleTraceGenerator {
    pub const fn trace_height() -> usize {
        WHIR_TWIDDLE_ROWS
    }

    pub fn generate_preprocessed_trace() -> CompressedMatrix<F> {
        let mut values = vec![F::zero(); WHIR_TWIDDLE_ROWS * NUM_WHIR_TWIDDLE_PREPROCESSED_COLS];
        for (byte, trace_row) in
            values.chunks_exact_mut(NUM_WHIR_TWIDDLE_PREPROCESSED_COLS).enumerate()
        {
            fill_twiddle_preprocessed_row(trace_row, byte);
        }
        compressed_values(values, NUM_WHIR_TWIDDLE_PREPROCESSED_COLS, Self::trace_height())
    }

    pub fn generate_trace_compressed(record: &RecursionRecord) -> CompressedMatrix<F> {
        let mut values = vec![F::zero(); WHIR_TWIDDLE_ROWS * NUM_WHIR_TWIDDLE_COLS];
        for (byte, trace_row) in values.chunks_exact_mut(NUM_WHIR_TWIDDLE_COLS).enumerate() {
            fill_twiddle_main_row(trace_row, record, byte);
        }
        compressed_values(values, NUM_WHIR_TWIDDLE_COLS, Self::trace_height())
    }
}

fn fill_twiddle_preprocessed_row(values: &mut [F], byte: usize) {
    debug_assert_eq!(values.len(), NUM_WHIR_TWIDDLE_PREPROCESSED_COLS);
    let cols: &mut WhirTwiddlePreprocessedCols<F> = values.borrow_mut();
    cols.byte = F::from_canonical_usize(byte);
    cols.values = core::array::from_fn(|table_id| twiddle_value(table_id, byte));
}

pub fn twiddle_value(table_id: usize, byte: usize) -> F {
    debug_assert!(table_id < WHIR_TWIDDLE_TABLES);
    debug_assert!(byte < WHIR_TWIDDLE_ROWS);
    let exponent = (byte as u64) << (8 * table_id);
    F::two_adic_generator(24).exp_u64(exponent)
}

fn fill_twiddle_main_row(values: &mut [F], record: &RecursionRecord, byte: usize) {
    debug_assert_eq!(values.len(), NUM_WHIR_TWIDDLE_COLS);
    let cols: &mut WhirTwiddleCols<F> = values.borrow_mut();
    for proof in &record.proof_records {
        for table_id in 0..WHIR_TWIDDLE_TABLES {
            let mult = proof.whir.twiddle_mults.get(byte).map(|row| row[table_id]).unwrap_or(0);
            cols.mults[table_id] += F::from_canonical_u32(mult);
        }
    }
}

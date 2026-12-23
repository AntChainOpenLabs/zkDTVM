//! Seven-round BLAKE3 compression with hybrid CV storage. Source controllers
//! authenticate the input limbs, legal domain/flags, chunk coverage and ROOT;
//! this provider proves the complete compression tuple, including padding rows.
use crate::{
    byte::{
        bytes, pack, populate_rounds, project_rounds, ByteGCols, Bytes, Evaluator, XorByteBuses,
    },
    IV,
};
use core::{array, borrow::Borrow, mem::size_of};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field, PrimeField32};
use p3_matrix::Matrix;
use prover_core::ir::air::{NativeAir, NativeAirBuilder, RowColumn};

pub mod chunk;
pub mod controllers;
pub mod stream;
pub mod tree;

pub const ROUNDS: usize = 7;
pub const XOR_LOOKUPS: usize = 928;
pub const CARRIES: usize = 448;
pub const LOOKUPS: usize = XOR_LOOKUPS + 1;
pub const PAYLOAD_FIELDS: usize = 68;

const fn schedule() -> [[usize; 16]; ROUNDS] {
    let permutation = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];
    let mut rows = [[0; 16]; ROUNDS];
    let mut i = 0;
    while i < 16 {
        rows[0][i] = i;
        i += 1;
    }
    let mut round = 1;
    while round < ROUNDS {
        i = 0;
        while i < 16 {
            rows[round][i] = rows[round - 1][permutation[i]];
            i += 1;
        }
        round += 1;
    }
    rows
}
pub const SCHEDULE: [[usize; 16]; ROUNDS] = schedule();

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
pub struct CompressionInput {
    pub cv: [u32; 8],
    pub block: [u32; 16],
    /// Recursive sources certify n < p, hence their chunk counters fit in u32.
    pub counter: u32,
    pub block_len: u8,
    pub flags: u8,
}

#[repr(C)]
#[derive(AlignedBorrow, Debug, Clone)]
pub struct CompressionCols<T> {
    pub cv_low: [[T; 2]; 4],
    pub cv_high: [Bytes<T>; 4],
    pub message: [[T; 2]; 16],
    pub counter: Bytes<T>,
    pub block_len: T,
    pub flags: T,
    pub rounds: [[ByteGCols<T>; 8]; ROUNDS],
    pub output: [Bytes<T>; 8],
    pub multiplicity: T,
}
pub const WIDTH: usize = size_of::<CompressionCols<u8>>();
// The frozen native compression transitions use this witness geometry.
const _: () = assert!(WIDTH == 2335);

/// Exact native compression spans. Controllers and the witness writer share
/// the same XOR-demand owner; a backend never replays tuples to obtain counts.
pub trait NativeWitnessWriter: prover_core::engine::backend::TraceBackend {
    fn controllers(
        &self,
        sources: Vec<controllers::Sources<'_>>,
        placement: Option<controllers::Placement<'_>>,
        demand: &mut controllers::Demand,
    ) -> Result<[prover_core::engine::raw::BackendTrace<Self::Resident>; 4], &'static str>;
    fn providers(
        &self,
        demand: controllers::Demand,
    ) -> Result<[prover_core::engine::raw::BackendTrace<Self::Resident>; 3], &'static str>;

    fn compressions(
        &self,
        tuples: &[(CompressionInput, u32)],
        layout: prover_core::schema::compression::Layout,
        xor: &mut crate::byte::XorByteCounts,
    ) -> Result<
        Vec<(&'static str, prover_core::engine::raw::BackendTrace<Self::Resident>)>,
        &'static str,
    >;

    fn placed_quintic(
        &self,
        source: PlacedQuintic<'_>,
    ) -> Result<prover_core::engine::raw::BackendTrace<Self::Resident>, &'static str> {
        Ok(source.materialize().into())
    }

    fn placed_merkle_path(
        &self,
        source: prover_core::schema::virtual_prep::PlacedRows<'_, prover_core::protocol::Val>,
    ) -> Result<prover_core::engine::raw::BackendTrace<Self::Resident>, &'static str> {
        Ok(source.materialize_main().into())
    }
}

/// Final Main row coordinates for one regional arithmetic family. Piece
/// slices contain only actual lanes. Partial rows and filler are zero.
pub struct PlacedQuintic<'a> {
    pub placement: &'a prover_core::schema::virtual_prep::FamilyPlacement,
    pub pieces: &'a [&'a [prover_core::protocol::Challenge]],
    pub width: usize,
    pub stored: usize,
}

impl PlacedQuintic<'_> {
    pub fn materialize(&self) -> prover_core::engine::raw::HostTrace {
        use p3_field::AbstractExtensionField;
        use p3_matrix::dense::RowMajorMatrix;
        use p3_maybe_rayon::prelude::*;
        use prover_core::{
            engine::trace::{CompressedMatrix, PaddingRow},
            protocol::Val,
        };
        let limbs = self.width / 5;
        let mut fields = vec![Val::zero(); self.width * self.stored];
        fields.par_chunks_exact_mut(self.width).enumerate().for_each(|(row, out)| {
            if let Some((piece, local)) = self.placement.locate(row) {
                let start = local * limbs;
                let values = self.pieces[piece.slot];
                if let Some(values) = values.get(start..(start + limbs).min(values.len())) {
                    for (out, value) in out.chunks_exact_mut(5).zip(values) {
                        out.copy_from_slice(value.as_base_slice());
                    }
                }
            }
        });
        CompressedMatrix::new(
            RowMajorMatrix::new(fields, self.width),
            PaddingRow::Zero { width: self.width },
            1 << self.placement.log_height(),
        )
        .into()
    }
}

impl NativeWitnessWriter for prover_core::engine::backend::Cpu {
    fn controllers(
        &self,
        sources: Vec<controllers::Sources<'_>>,
        placement: Option<controllers::Placement<'_>>,
        demand: &mut controllers::Demand,
    ) -> Result<[prover_core::engine::raw::BackendTrace<Self::Resident>; 4], &'static str> {
        Ok(controllers::cpu_placed(sources, placement, demand)?.map(Into::into))
    }
    fn providers(
        &self,
        demand: controllers::Demand,
    ) -> Result<[prover_core::engine::raw::BackendTrace<Self::Resident>; 3], &'static str> {
        Ok(demand.providers().map(Into::into))
    }

    fn compressions(
        &self,
        tuples: &[(CompressionInput, u32)],
        layout: prover_core::schema::compression::Layout,
        xor: &mut crate::byte::XorByteCounts,
    ) -> Result<
        Vec<(&'static str, prover_core::engine::raw::BackendTrace<Self::Resident>)>,
        &'static str,
    > {
        Ok(layout
            .spans(tuples)
            .map(|(name, source, height)| {
                (name, compression_trace(source, height, Some(xor)).into())
            })
            .collect())
    }
}

pub fn compression_trace<F: PrimeField32>(
    source: &[(CompressionInput, u32)],
    height: usize,
    mut xor: Option<&mut crate::byte::XorByteCounts>,
) -> p3_matrix::compressed::CompressedMatrix<F> {
    use p3_matrix::{
        compressed::{CompressedMatrix, PaddingRow},
        dense::RowMajorMatrix,
    };
    use p3_maybe_rayon::prelude::*;
    use std::borrow::BorrowMut;
    let mut values = vec![F::zero(); source.len() * WIDTH];
    let step = source.len().div_ceil(current_num_threads()).max(256);
    fn fill<F: PrimeField32>(
        values: &mut [F],
        source: &[(CompressionInput, u32)],
        mut record: impl FnMut(u8, u8, usize),
    ) {
        for (row, (input, count)) in values.chunks_exact_mut(WIDTH).zip(source) {
            populate(row.borrow_mut(), input, F::from_canonical_u32(*count), &mut record);
        }
    }
    let counted = |values: &mut [F],
                   source: &[(CompressionInput, u32)],
                   counts: &mut crate::byte::XorByteCounts| {
        fill(values, source, |a, b, p| counts.record(a, b, p));
    };
    if source.len() <= step {
        if let Some(counts) = xor.as_deref_mut() {
            counted(&mut values, source, counts);
        } else {
            fill(&mut values, source, |_, _, _| {});
        }
    } else {
        let chunks = values.par_chunks_mut(step * WIDTH).zip(source.par_chunks(step));
        if let Some(xor) = xor.as_deref_mut() {
            let demands = chunks
                .map(|(values, source)| {
                    let mut demand = crate::byte::XorByteCounts::default();
                    counted(values, source, &mut demand);
                    demand
                })
                .collect::<Vec<_>>();
            for demand in demands {
                xor.merge(demand);
            }
        } else {
            chunks.for_each(|(values, source)| fill(values, source, |_, _, _| {}));
        }
    }
    let dummy = CompressionInput { cv: [0; 8], block: [0; 16], counter: 0, block_len: 0, flags: 0 };
    let mut padding = vec![F::zero(); WIDTH];
    populate(padding.as_mut_slice().borrow_mut(), &dummy, F::zero(), |a, b, p| {
        if let Some(counts) = xor.as_deref_mut() {
            counts.record_count(a, b, p, (height - source.len()) as u32);
        }
    });
    CompressedMatrix::new(RowMajorMatrix::new(values, WIDTH), PaddingRow::General(padding), height)
}

impl<T: AbstractField> CompressionCols<T> {
    pub fn payload(&self) -> Vec<T> {
        let mut values = Vec::with_capacity(PAYLOAD_FIELDS);
        values.extend(self.cv_low.iter().flatten().cloned());
        for word in &self.cv_high {
            values.extend([pack(word, 0), pack(word, 1)]);
        }
        values.extend(self.message.iter().flatten().cloned());
        values.extend([pack(&self.counter, 0), pack(&self.counter, 1)]);
        values.extend([self.block_len.clone(), self.flags.clone()]);
        for word in &self.output {
            values.extend([pack(word, 0), pack(word, 1)]);
        }
        values
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CompressionAir {
    pub xor: XorByteBuses,
    pub schema: u32,
}
impl<F: Field> BaseAir<F> for CompressionAir {
    fn width(&self) -> usize {
        WIDTH
    }
}
impl<AB: NativeAirBuilder> NativeAir<AB> for CompressionAir
where
    AB::F: PrimeField32,
{
    fn width(&self) -> usize {
        WIDTH
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        PAYLOAD_FIELDS + 1
    }
    fn build(&self, b: &mut AB) {
        {
            let q: &CompressionCols<AB::VarMaybeExt> = b.main().borrow();
            let q = q.clone();
            let mut e = Evaluator {
                builder: b,
                buses: self.xor,
                carries: Vec::with_capacity(CARRIES),
                limb_inverse: AB::F::from_canonical_u32(65536).inverse(),
            };
            let mut state: [Bytes<AB::VarMaybeExt>; 16] = array::from_fn(|i| match i {
                4..=7 => q.cv_high[i - 4].clone(),
                8..=11 => IV[i - 8]
                    .to_le_bytes()
                    .map(|v| AB::VarMaybeExt::from(AB::F::from_canonical_u8(v))),
                12 => q.counter.clone(),
                14 => [q.block_len.clone(), AB::zero_maybe(), AB::zero_maybe(), AB::zero_maybe()],
                15 => [q.flags.clone(), AB::zero_maybe(), AB::zero_maybe(), AB::zero_maybe()],
                _ => array::from_fn(|_| AB::zero_maybe()),
            });
            project_rounds(&mut e, &mut state, &q.rounds, Some(&q.cv_low), |r, j| {
                q.message[SCHEDULE[r][j]].clone()
            });
            for i in 0..8 {
                e.xor(&state[i], &state[i + 8], &q.output[i], None);
            }
            let carries = e.carries;
            let denominator = b.lookup_denominator(
                AB::VarMaybeExt::from(AB::F::from_canonical_u32(self.xor.kind)),
                core::iter::once(AB::VarMaybeExt::from(AB::F::from_canonical_u32(self.schema)))
                    .chain(q.payload()),
            );
            b.retain_precomputed(denominator);
            for carry in carries {
                b.retain_base_affine(carry);
            }
        }
        {
            if b.uses_request_byte() {
                for _ in 0..XOR_LOOKUPS {
                    b.send(AB::one_maybe());
                }
            } else {
                for _ in 0..XOR_LOOKUPS {
                    b.recv(AB::one_maybe());
                }
            }
            let reserved = b.project_columns(vec![RowColumn::Main(core::mem::offset_of!(
                CompressionCols<u8>,
                multiplicity
            ))]);
            let row = reserved.row_slice(0);
            b.send(row[0].clone());
        }
        {
            for group in 0..CARRIES / 8 {
                for (pair, inputs) in [3, 2, 3, 2].into_iter().enumerate() {
                    for half in 0..2 {
                        b.assert_retained_range(LOOKUPS + group * 8 + pair * 2 + half, inputs);
                    }
                }
            }
        }
    }
}

pub fn populate<F: Field>(
    q: &mut CompressionCols<F>,
    input: &CompressionInput,
    multiplicity: F,
    mut request: impl FnMut(u8, u8, usize),
) -> [u32; 8] {
    let limbs = |word: u32| {
        [F::from_canonical_u16(word as u16), F::from_canonical_u16((word >> 16) as u16)]
    };
    q.cv_low = array::from_fn(|i| limbs(input.cv[i]));
    q.cv_high = array::from_fn(|i| bytes(input.cv[i + 4]));
    q.message = input.block.map(limbs);
    q.counter = bytes(input.counter);
    q.block_len = F::from_canonical_u8(input.block_len);
    q.flags = F::from_canonical_u8(input.flags);
    q.multiplicity = multiplicity;
    let mut state = [0; 16];
    state[..8].copy_from_slice(&input.cv);
    state[8..12].copy_from_slice(&IV[..4]);
    state[12] = input.counter;
    state[14] = u32::from(input.block_len);
    state[15] = u32::from(input.flags);
    let mut record = |a: u32, b: u32, projection| {
        for (a, b) in a.to_le_bytes().into_iter().zip(b.to_le_bytes()) {
            request(a, b, projection);
        }
    };
    populate_rounds(&mut q.rounds, &mut state, &input.block, &SCHEDULE, &mut record);
    let output = array::from_fn(|i| {
        record(state[i], state[i + 8], 0);
        state[i] ^ state[i + 8]
    });
    q.output = output.map(bytes);
    output
}

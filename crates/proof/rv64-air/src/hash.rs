//! Hash controllers consume `NUMERIC_CALL` directly and emit `RAM_EFFECT` for `SortedRam`.
//!
//! Constraint specification
//! An active controller consumes one CPU call with the selected hash syscall code.
//! Unused pointer arguments must be zero.
//! Pointer bounds and address carries bind the controller memory footprint.
//! SHA rounds bind the same schedule pointer through their internal transition bus.
//! The schedule address checks use canonical RAM limbs to prevent field wraparound.
//! The round transcript starts and ends at the values committed by the controller.
//! Each memory read or write contributes one chronological RAM effect.
//! Byte lookups certify the data passed to and from the RAM effects.
//! Inactive rows contribute no calls, memory effects, or round links.

use crate::precompiles::direct::keccak;
use ::protocol::chip::{ChipIdentity, HartChip};
use p3_air::BaseAir;
use p3_field::{AbstractField, PrimeField32};
use p3_matrix::{dense::RowMajorMatrix, Matrix};
use p3_maybe_rayon::prelude::*;
use prover_core::KoalaBear as F;
use prover_core::{
    engine::{
        raw::{val_to_raw, HostTrace, Packed},
        trace::{CompressedMatrix, PaddingRow},
        working_set::Lease,
    },
    ir::air::{AirSchema, NativeAir, NativeAirBuilder},
};
use rv64::{native_record::KeccakPermRecord, syscalls::SyscallCode};
use std::sync::Arc;

pub mod sha256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Keccak,
    ShaExtend,
    ShaCompress,
}

const SHA_EXTEND_ACCESS_DELTAS: [usize; 5] = [15, 2, 16, 7, 0];
const KECCAK_STATE_WORDS: usize = 50;
const SHA_COMPRESS_STATE_WORDS: usize = 8;
const _: () = {
    use rv64::native_record::RAM_SITE_LIMIT;
    assert!(Kind::ShaExtend.rounds() * SHA_EXTEND_ACCESS_DELTAS.len() <= RAM_SITE_LIMIT);
    assert!(Kind::ShaCompress.rounds() + SHA_COMPRESS_STATE_WORDS <= RAM_SITE_LIMIT);
    assert!(KECCAK_STATE_WORDS <= RAM_SITE_LIMIT);
};

impl Kind {
    pub const ALL: [Self; 3] = [Self::Keccak, Self::ShaExtend, Self::ShaCompress];

    pub const fn rounds(self) -> usize {
        match self {
            Self::Keccak => 24,
            Self::ShaExtend => 48,
            Self::ShaCompress => 64,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Keccak => "Keccak",
            Self::ShaExtend => "ShaExtend",
            Self::ShaCompress => "ShaCompress",
        }
    }

    pub fn code(self) -> SyscallCode {
        match self {
            Self::Keccak => SyscallCode::KECCAK_PERMUTE,
            Self::ShaExtend => SyscallCode::SHA_EXTEND,
            Self::ShaCompress => SyscallCode::SHA_COMPRESS,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Kernel {
    pub kind: Kind,
    pub controller: bool,
}

pub type Profile = Kernel;

pub fn keccak_witness_layout() -> (rv64::witness::KeccakWitnessLayout, Vec<u8>) {
    (keccak::device_layout(), keccak::storage_widths())
}

impl Kernel {
    pub fn keccak_rounds(self) -> bool {
        self.kind == Kind::Keccak && !self.controller
    }

    pub fn rows_per_call(self) -> usize {
        if self.controller {
            1
        } else {
            if self.keccak_rounds() {
                self.kind.rounds() / 2
            } else {
                self.kind.rounds()
            }
        }
    }

    pub fn hart_chip(self) -> HartChip {
        match (self.kind, self.controller) {
            (Kind::Keccak, true) => HartChip::KeccakController,
            (Kind::Keccak, false) => HartChip::KeccakRounds,
            (Kind::ShaExtend, true) => HartChip::ShaExtendController,
            (Kind::ShaExtend, false) => HartChip::ShaExtendRounds,
            (Kind::ShaCompress, true) => HartChip::ShaCompressController,
            (Kind::ShaCompress, false) => HartChip::ShaCompressRounds,
        }
    }

    pub fn name(self) -> String {
        self.hart_chip().name().into()
    }
}

impl BaseAir<F> for Kernel {
    fn width(&self) -> usize {
        if self.keccak_rounds() {
            return keccak::WIDTH;
        }
        if self.kind == Kind::Keccak {
            return crate::numeric::keccak_controller::WIDTH;
        }
        sha256::width(*self)
    }
}

impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for Kernel {
    fn width(&self) -> usize {
        BaseAir::<F>::width(self)
    }
    fn required_max_beta_power(&self) -> usize {
        match self.kind {
            Kind::Keccak if self.controller => 33,
            Kind::Keccak => keccak::MAX_PAYLOAD + 1,
            Kind::ShaCompress => 1 + 2 + 3 + 1 + 16,
            Kind::ShaExtend => 16,
        }
    }
    fn build(&self, b: &mut AB) {
        if self.keccak_rounds() {
            keccak::precompute(b);
            keccak::lookup(b);
            keccak::eval(b);
        } else if self.kind == Kind::Keccak {
            crate::numeric::keccak_controller::build(b);
        } else {
            sha256::build(*self, b)
        }
    }
}

fn c<AB: NativeAirBuilder>(n: u32) -> AB::VarMaybeExt {
    AB::VarMaybeExt::from(AB::F::from_canonical_u32(n))
}

pub struct Record {
    kernel: Kernel,
    rows: CompressedMatrix<F>,
    bytes: Option<rv64::byte::ByteCounts>,
}

impl Record {
    pub fn into_proving_traces(
        self,
        packed_owner: Option<&Arc<Lease>>,
    ) -> (Vec<(String, HostTrace)>, Option<rv64::byte::ByteCounts>) {
        let rows = match packed_owner {
            Some(owner) => pack_keccak_arithmetic(self.rows, owner),
            None => self.rows.into(),
        };
        (vec![(self.kernel.name(), rows)], self.bytes)
    }

    pub fn into_traces(
        self,
    ) -> (Vec<(String, CompressedMatrix<F>)>, Option<rv64::byte::ByteCounts>) {
        (vec![(self.kernel.name(), self.rows)], self.bytes)
    }

    /// Build Keccak round rows. Controllers and SHA rounds have separate writers.
    pub fn from_keccak_chunks(
        profile: Profile,
        chunks: &[&[KeccakPermRecord]],
        collect_bytes: bool,
    ) -> Result<Self, &'static str> {
        if !profile.keccak_rounds() {
            return Err("expected Keccak rounds");
        }
        let width = keccak::WIDTH;
        let rows_per_call = profile.rows_per_call();
        let calls = chunks.iter().map(|chunk| chunk.len()).sum::<usize>();
        if calls == 0 || calls > (1 << 23) / rows_per_call {
            return Err("Keccak rounds capacity");
        }
        let used = calls * rows_per_call;
        let mut values = vec![F::zero(); used * width];
        let mut planes = values.chunks_exact_mut(calls * width).collect::<Vec<_>>();
        let work = chunks
            .iter()
            .flat_map(|chunk| chunk.chunks(64))
            .map(|records| {
                let rows = planes
                    .iter_mut()
                    .map(|plane| plane.split_off_mut(..records.len() * width).unwrap())
                    .collect::<Vec<_>>();
                (rows, records)
            })
            .collect::<Vec<_>>();
        fn fill(
            bytes: &mut impl rv64::byte::ByteRecord,
            rows: Vec<&mut [F]>,
            records: &[KeccakPermRecord],
        ) {
            let mut rounds = rows
                .into_iter()
                .map(|plane| plane.chunks_exact_mut(keccak::WIDTH))
                .collect::<Vec<_>>();
            for &record in records {
                keccak::populate(
                    rounds.iter_mut().map(|plane| plane.next().unwrap()),
                    record,
                    bytes,
                );
            }
        }
        let mut counts = collect_bytes.then(rv64::byte::ByteCounts::default);
        if let Some(bytes) = &mut counts {
            crate::bytes::fill_parallel(
                bytes,
                work.into_par_iter(),
                |bytes, _: &mut (), (rows, records)| fill(bytes, rows, records),
            );
        } else {
            work.into_par_iter()
                .for_each(|(rows, records)| fill(&mut crate::bytes::NoopByteRecord, rows, records));
        }
        let trace = CompressedMatrix::new(
            RowMajorMatrix::new(values, width),
            PaddingRow::Zero { width },
            used.next_power_of_two(),
        );
        Ok(Self { kernel: profile, rows: trace, bytes: counts })
    }
}

fn pack_keccak_arithmetic(matrix: CompressedMatrix<F>, owner: &Arc<Lease>) -> HostTrace {
    let started = std::time::Instant::now();
    let width = keccak::WIDTH;
    let stored = matrix.main.height();
    let height = matrix.total_height;
    let widths = keccak::storage_widths();

    let mut end = 0usize;
    let offsets = widths
        .iter()
        .map(|&bytes| {
            let bytes = usize::from(bytes);
            let offset = end.div_ceil(bytes) * bytes;
            end = offset + (stored + 1) * bytes;
            offset
        })
        .collect::<Vec<_>>();
    // Keccak arithmetic has one repeated zero row after the stored prefix.
    let mut values = vec![0; end];
    let mut remaining = values.as_mut_slice();
    let mut previous_end = 0;
    let mut columns = widths
        .iter()
        .zip(&offsets)
        .enumerate()
        .map(|(index, (&bytes, &offset))| {
            let bytes = usize::from(bytes);
            let gap = offset - previous_end;
            let (plane, rest) =
                std::mem::take(&mut remaining).split_at_mut(gap + (stored + 1) * bytes);
            remaining = rest;
            previous_end = offset + (stored + 1) * bytes;
            (index, bytes, &mut plane[gap..])
        })
        .collect::<Vec<_>>();
    columns.par_chunks_mut(16).for_each(|columns| {
        for (row_index, row) in matrix.main.values.chunks_exact(width).enumerate() {
            for (index, bytes, plane) in columns.iter_mut() {
                let value = row[*index];
                match *bytes {
                    1 => plane[row_index] = value.as_canonical_u32() as u8,
                    2 => plane[2 * row_index..2 * row_index + 2]
                        .copy_from_slice(&(value.as_canonical_u32() as u16).to_ne_bytes()),
                    4 => {
                        plane[4 * row_index..4 * row_index + 4].copy_from_slice(&val_to_raw(value))
                    }
                    _ => unreachable!("unsupported packed Keccak column width {bytes}"),
                }
            }
        }
    });
    if prover_core::diag_enabled() {
        tracing::debug!(
            target: "zkdtvm::diagnostics",
            "ZKDTVM_HART_KECCAK_PACKED rows={stored} row_width={width} raw_bytes={} packed_bytes={} pack_ms={}",
            matrix.main.values.len() * size_of::<F>(),
            values.len(),
            started.elapsed().as_millis(),
        );
    }
    HostTrace::Packed(Arc::new(Packed {
        id: prover_core::engine::raw::MatrixId::fresh(),
        bytes: prover_core::engine::raw::PackedBytes::Owned(Arc::new(values)),
        widths,
        offsets,
        stored,
        height,
        lease: Some(Arc::clone(owner)),
        decode: prover_core::engine::raw::val_from_raw,
    }))
}

#[derive(Clone)]
pub struct HashAir(pub Kernel);
impl HashAir {
    pub fn all(profile: Profile) -> Vec<Self> {
        vec![Self(profile)]
    }
    pub fn source_profile(&self) -> super::SourceProfile {
        super::SourceProfile {
            mandatory: true,
            maximum_height: self.max_trace_log_height(),
            exact_height: None,
        }
    }
}

impl BaseAir<F> for HashAir {
    fn width(&self) -> usize {
        BaseAir::<F>::width(&self.0)
    }
}

impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for HashAir {
    fn width(&self) -> usize {
        BaseAir::<F>::width(self)
    }
    fn required_max_beta_power(&self) -> usize {
        NativeAir::<AB>::required_max_beta_power(&self.0)
    }
    fn build(&self, b: &mut AB) {
        self.0.build(b)
    }
}

impl AirSchema<F> for HashAir {
    fn native_lookup_keys(&self) -> bool {
        true
    }

    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Hart(self.0.hart_chip())
    }
    fn max_trace_log_height(&self) -> usize {
        23
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prover_core::engine::working_set::WorkingSet;

    #[test]
    fn keccak_chunks_require_rounds_and_input() {
        let record = KeccakPermRecord { step: 1, addr: 0, state_in: [0; 25] };
        for kind in Kind::ALL {
            for controller in [false, true] {
                let profile = Kernel { kind, controller };
                if kind == Kind::Keccak && !controller {
                    assert!(Record::from_keccak_chunks(profile, &[], true).is_err());
                } else {
                    assert!(Record::from_keccak_chunks(profile, &[&[record]], true).is_err());
                }
            }
        }
    }

    #[test]
    fn packed_keccak_matches_dense_rows() {
        let profile = Kernel { kind: Kind::Keccak, controller: false };
        let permutation = KeccakPermRecord {
            step: 0x1234_5678,
            addr: 0,
            state_in: std::array::from_fn(|i| 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(i as u64 + 1)),
        };
        let trace = |permutation, owner| {
            let record = Record::from_keccak_chunks(profile, &[&[permutation]], true).unwrap();
            let (traces, counts) = record.into_proving_traces(owner);
            assert_eq!(traces.len(), 1);
            let (name, rows) = traces.into_iter().next().unwrap();
            assert_eq!(name, profile.name());
            let mut bins = Vec::new();
            counts.unwrap().visit_counts(|index, count| bins.push((index, count)));
            (rows, bins)
        };
        let (HostTrace::Compressed(dense), expected) = trace(permutation, None) else {
            panic!("expected dense Keccak trace");
        };
        let proof = Record::from_keccak_chunks(profile, &[&[permutation]], false).unwrap();
        assert!(proof.bytes.is_none());
        assert_eq!(dense.main.values, proof.rows.main.values);
        let stored = dense.main.height();
        assert!(stored < dense.total_height);
        let widths = keccak::storage_widths();
        assert!(dense.main.values.chunks_exact(keccak::WIDTH).any(|row| {
            row.iter()
                .zip(&widths)
                .any(|(value, &width)| width == 4 && value.as_canonical_u32() >= 65536)
        }));
        let owner = Arc::new(WorkingSet::new(1 << 30).reserve(0, "packed Keccak test").unwrap());
        // The reserved address slot must not affect round rows or byte counts.
        let reserved = KeccakPermRecord { addr: u32::MAX, ..permutation };
        let (HostTrace::Packed(packed), actual) = trace(reserved, Some(&owner)) else {
            panic!("expected packed Keccak trace");
        };
        assert_eq!(actual, expected);
        assert_eq!((packed.stored, packed.height), (stored, dense.total_height));
        for row in 0..dense.total_height {
            for col in 0..keccak::WIDTH {
                let expected = if row < stored {
                    dense.main.values[row * keccak::WIDTH + col]
                } else {
                    F::zero()
                };
                assert_eq!(packed.get(row, col), expected, "row {row}, column {col}");
            }
        }
    }
}

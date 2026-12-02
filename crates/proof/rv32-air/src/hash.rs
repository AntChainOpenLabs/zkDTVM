//! Hash controllers consume `NUMERIC_CALL` directly and emit `RAM_EFFECT` for `SortedRam`.
//!
//! Constraint specification
//! An active controller consumes one CPU call with the selected hash syscall code.
//! One-pointer calls constrain both limbs of their unused argument to zero.
//! Pointer bounds and address carries bind the controller memory footprint.
//! SHA rounds bind the same schedule pointer through their internal transition bus.
//! The schedule address checks use canonical RAM limbs to prevent field wraparound.
//! The round transcript starts and ends at the values committed by the controller.
//! Each memory read or write contributes one chronological RAM effect.
//! Byte lookups certify the data passed to and from the RAM effects.
//! Inactive rows contribute no calls, memory effects, or round links.

use super::ram;
use ::protocol::chip::{ChipIdentity, HartChip};
mod controller;

use crate::precompiles::{
    direct::keccak,
    ram::RamBindings,
    sha256::{
        compress::{compress_air::ShaCompressAir, ShaCompressCols},
        extend::{extend_air::ShaExtendAir, ShaExtendCols},
    },
};
use core::mem::offset_of;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field, PrimeField32};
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
use rv32::{
    byte::ByteRecord,
    native_record::{KeccakPermRecord, WriteKind},
    precompile_layout::CallRef,
    syscalls::SyscallCode,
};
use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock},
};

macro_rules! hash_air {
    ($kind:expr, $air:ident => $body:expr) => {
        match $kind {
            (Kind::ShaExtend, false) => {
                let $air = ShaExtendAir::default();
                $body
            }
            (Kind::ShaCompress, false) => {
                let $air = ShaCompressAir::default();
                $body
            }
            _ => unreachable!("native Keccak rounds use sliced rows"),
        }
    };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Kind {
    Keccak,
    ShaExtend,
    ShaCompress,
}
#[derive(Clone, Copy)]
pub struct Site {
    pub pointer: usize,
    pub word: usize,
    pub write_kind: WriteKind,
}
const SHA_EXTEND_ACCESS_DELTAS: [usize; 5] = [15, 2, 16, 7, 0];
const KECCAK_STATE_WORDS: usize = 50;
const SHA_COMPRESS_STATE_WORDS: usize = 8;
const SHA_SCHEDULE_LAST_WORD: u32 = 63;
const _: () = {
    use rv32::native_record::RAM_SITE_LIMIT;
    assert!(Kind::ShaExtend.rounds() * SHA_EXTEND_ACCESS_DELTAS.len() <= RAM_SITE_LIMIT);
    assert!(Kind::ShaCompress.rounds() + SHA_COMPRESS_STATE_WORDS <= RAM_SITE_LIMIT);
    assert!(KECCAK_STATE_WORDS <= RAM_SITE_LIMIT);
};

impl Kind {
    pub const fn rounds(self) -> usize {
        match self {
            Self::Keccak => 24,
            Self::ShaExtend => 48,
            Self::ShaCompress => 64,
        }
    }
    pub const ALL: [Self; 3] = [Self::Keccak, Self::ShaExtend, Self::ShaCompress];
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
    pub fn sites(self) -> &'static [Site] {
        static SITES: OnceLock<BTreeMap<Kind, Vec<Site>>> = OnceLock::new();
        &SITES.get_or_init(|| {
            Self::ALL
                .into_iter()
                .map(|kind| {
                    let sites = match kind {
                        Self::Keccak => (0..KECCAK_STATE_WORDS)
                            .map(|word| Site { pointer: 0, word, write_kind: WriteKind::SubWrite })
                            .collect(),
                        Self::ShaCompress => (0..kind.rounds())
                            .map(|word| Site { pointer: 0, word, write_kind: WriteKind::Read })
                            .chain((0..SHA_COMPRESS_STATE_WORDS).map(|word| Site {
                                pointer: 1,
                                word,
                                write_kind: WriteKind::SubWrite,
                            }))
                            .collect(),
                        Self::ShaExtend => (16..16 + kind.rounds())
                            .flat_map(|i| {
                                SHA_EXTEND_ACCESS_DELTAS.into_iter().map(move |delta| Site {
                                    pointer: 0,
                                    word: i - delta,
                                    write_kind: if delta == 0 {
                                        WriteKind::FullOverwrite
                                    } else {
                                        WriteKind::Read
                                    },
                                })
                            })
                            .collect(),
                    };
                    (kind, sites)
                })
                .collect()
        })[&self]
    }
    pub(crate) fn access_record(self, call: CallRef<'_>, site: &Site) -> [u32; 2] {
        let words = call.words;
        let i = site.word;
        match self {
            Self::Keccak => [words[i], words[50 + i]],
            Self::ShaCompress if site.pointer == 1 => [words[64 + i], words[72 + i]],
            _ => [words[i], words[i]],
        }
    }
}
struct Layout {
    width: usize,
    writes: &'static [WriteKind],
}
#[derive(Clone, Copy, Debug)]
pub struct Kernel {
    pub kind: Kind,
    pub controller: bool,
}
pub type Profile = Kernel;
fn limbs_f(v: u32) -> [F; 2] {
    [F::from_canonical_u16(v as u16), F::from_canonical_u16((v >> 16) as u16)]
}
impl Kernel {
    fn keccak_rounds(self) -> bool {
        self.kind == Kind::Keccak && !self.controller
    }

    pub fn keccak_witness_layout(self) -> Option<(rv32::witness::KeccakWitnessLayout, Vec<u8>)> {
        self.keccak_rounds().then(|| (keccak::device_layout(), keccak::storage_widths()))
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

    fn addr_hi_start(self) -> usize {
        self.layout().width
    }
    fn schedule_pointer(self) -> Option<usize> {
        match (self.kind, self.controller) {
            (Kind::ShaCompress, false) => Some(offset_of!(ShaCompressCols<u8>, w_ptr)),
            (Kind::ShaExtend, false) => Some(offset_of!(ShaExtendCols<u8>, w_ptr)),
            _ => None,
        }
    }

    fn populate_round_effects(
        self,
        step: u32,
        effects: impl IntoIterator<Item = ram::Effect>,
        bytes: &mut impl ByteRecord,
        row: &mut [F],
    ) {
        let [step_lo, step_hi, _] = self.metadata();
        let [s0, s1] = limbs_f(step);
        row[step_lo] = s0;
        row[step_hi] = s1;
        let pointer = self.schedule_pointer().unwrap();
        let schedule = i64::from(row[pointer].as_canonical_u32());
        let hi_start = self.addr_hi_start();
        for (dst, effect) in row[hi_start..].iter_mut().zip(effects) {
            *dst = F::from_canonical_u16((effect.address >> 16) as u16);
            let relative = schedule - i64::from(effect.address & 0xffff_0000);
            bytes
                .add_bit_range_check((relative / 4 + i64::from(SHA_SCHEDULE_LAST_WORD)) as u16, 15);
        }
    }
    fn metadata(self) -> [usize; 3] {
        macro_rules! fields {
            ($t:ty) => {
                [offset_of!($t, step_lo), offset_of!($t, step_hi), offset_of!($t, is_real)]
            };
        }
        match (self.kind, self.controller) {
            (Kind::ShaExtend, false) => fields!(ShaExtendCols<u8>),
            (Kind::ShaCompress, false) => fields!(ShaCompressCols<u8>),
            _ => unreachable!("specialized hash row"),
        }
    }
    fn layout(self) -> &'static Layout {
        static LAYOUTS: OnceLock<BTreeMap<(Kind, bool), Layout>> = OnceLock::new();
        &LAYOUTS.get_or_init(|| {
            Kind::ALL
                .into_iter()
                .filter(|&kind| kind != Kind::Keccak)
                .map(|kind| {
                    let controller = false;
                    let width = hash_air!((kind, controller), air => BaseAir::<F>::width(&air));
                    const SHA_EXTEND: &[WriteKind] = &[
                        WriteKind::Read,
                        WriteKind::Read,
                        WriteKind::Read,
                        WriteKind::Read,
                        WriteKind::FullOverwrite,
                    ];
                    let writes =
                        if kind == Kind::ShaExtend { SHA_EXTEND } else { &[WriteKind::Read] };
                    ((kind, controller), Layout { width, writes })
                })
                .collect()
        })[&(self.kind, self.controller)]
    }
}
impl BaseAir<F> for Kernel {
    fn width(&self) -> usize {
        if self.keccak_rounds() {
            return keccak::WIDTH;
        }
        if self.controller {
            return self.kind.controller_width();
        }
        self.layout().width + self.layout().writes.len()
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for Kernel {
    fn width(&self) -> usize {
        BaseAir::<F>::width(self)
    }
    fn required_max_beta_power(&self) -> usize {
        if self.keccak_rounds() {
            return keccak::MAX_PAYLOAD + 1;
        }
        if self.controller {
            return if self.kind == Kind::Keccak { 33 } else { 21 };
        }
        hash_air!((self.kind, self.controller), air =>
            air.required_max_beta_power()
        )
        .max(18)
    }
    fn build(&self, b: &mut AB) {
        (|| {
            if self.keccak_rounds() {
                return keccak::precompute(b);
            }
            if self.controller {
                return self.kind.precompute_controller(b);
            }
            let layout = self.layout();
            let main = b.main().to_vec();
            let full = &main[..layout.width];
            let [step_lo_raw, step_hi_raw, _] = self.metadata();
            let step_lo = full[step_lo_raw].clone();
            let step_hi = full[step_hi_raw].clone();

            let addr_hi = &main[self.addr_hi_start()..];
            if let Some(pointer) = self.schedule_pointer() {
                // The controller authenticates the aligned schedule pointer through the round link.
                // For each canonical RAM address the pointer can be at most 63 words below that
                // address's high-limb boundary. Taking the difference in words makes the whole
                // valid interval fit in one 15-bit lookup and rules out reduction modulo p.
                let quarter = AB::VarMaybeExt::from(AB::F::from_canonical_u32(4).inverse());
                for address_high in addr_hi {
                    let relative = quarter.clone()
                        * (full[pointer].clone() - c::<AB>(65536) * address_high.clone());
                    crate::bytes::air::bit_range_precompute_lc(
                        b,
                        relative + c::<AB>(SHA_SCHEDULE_LAST_WORD),
                        c::<AB>(15),
                    );
                }
            }

            let base = match (self.kind, self.controller) {
                (Kind::ShaExtend, false) => {
                    (full[offset_of!(ShaExtendCols<u8>, i)].clone() - c::<AB>(16)) * c::<AB>(5)
                }
                (Kind::ShaCompress, false) => {
                    crate::precompiles::sha256::compress::compress_air::round_index::<AB>(full)
                }
                _ => AB::zero_maybe(),
            };
            let mut ram =
                RamBindings::new([step_lo, step_hi], addr_hi, layout.writes).site_base(base);
            hash_air!((self.kind, self.controller), air => air.precompute_lc(b, full, &mut ram));
        })();
        (|| {
            if self.keccak_rounds() {
                return keccak::lookup(b);
            }
            if self.controller {
                return self.kind.lookup_controller(b);
            }
            let reserved = b.project_columns(
                hash_air!((self.kind, self.controller), air => air.projection_columns()),
            );
            let row = reserved.row_slice(0);
            let active = row[self.metadata()[2]].clone();
            crate::bytes::air::slice_u16_range_lookup(
                b,
                active.clone(),
                self.layout().writes.len(),
            );
            hash_air!((self.kind, self.controller), air => air.lookup(b, row.as_ref(), true));
        })();
        (|| {
            if self.keccak_rounds() {
                return keccak::eval(b);
            }
            if self.controller {
                return self.kind.eval_controller(b);
            }
            let reserved = b.project_columns(
                hash_air!((self.kind, self.controller), air => air.projection_columns()),
            );
            let row = reserved.row_slice(0);
            hash_air!((self.kind, self.controller), air => air.eval(b, row.as_ref(), &[]));
        })();
    }
}
fn c<AB: NativeAirBuilder>(n: u32) -> AB::VarMaybeExt {
    AB::VarMaybeExt::from(AB::F::from_canonical_u32(n))
}
pub struct Record {
    kernel: Kernel,
    rows: CompressedMatrix<F>,
    bytes: rv32::byte::ByteCounts,
}
impl Record {
    pub fn into_proving_traces(
        self,
        packed_owner: Option<&Arc<Lease>>,
    ) -> (Vec<(String, HostTrace)>, rv32::byte::ByteCounts) {
        let keccak = HashAir(Kernel { kind: Kind::Keccak, controller: false }).name();
        let (traces, counts) = self.into_traces();
        let traces = traces
            .into_iter()
            .map(|(name, matrix)| {
                let rows = match packed_owner {
                    Some(owner) if name == keccak => pack_keccak_arithmetic(matrix, owner),
                    _ => matrix.into(),
                };
                (name, rows)
            })
            .collect();
        (traces, counts)
    }

    pub fn into_traces(self) -> (Vec<(String, CompressedMatrix<F>)>, rv32::byte::ByteCounts) {
        (vec![(self.kernel.name(), self.rows)], self.bytes)
    }
    pub fn from_keccak_chunks(
        profile: Profile,
        chunks: &[&[KeccakPermRecord]],
    ) -> Result<Self, &'static str> {
        let width = keccak::WIDTH;
        let rows_per_call = profile.rows_per_call();
        let used = chunks.iter().map(|chunk| chunk.len()).sum::<usize>() * rows_per_call;
        if used == 0 || used > 1 << 23 {
            return Err("Keccak rounds capacity");
        }
        let calls = used / rows_per_call;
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
        let mut counts = rv32::byte::ByteCounts::default();
        crate::bytes::fill_parallel(
            &mut counts,
            work.into_par_iter(),
            |bytes, _: &mut (), (rows, records)| {
                let mut rounds =
                    rows.into_iter().map(|plane| plane.chunks_exact_mut(width)).collect::<Vec<_>>();
                for &record in records {
                    keccak::populate(
                        rounds.iter_mut().map(|plane| plane.next().unwrap()),
                        record,
                        bytes,
                    );
                }
            },
        );
        let trace = CompressedMatrix::new(
            RowMajorMatrix::new(values, width),
            PaddingRow::Zero { width },
            used.next_power_of_two(),
        );
        Ok(Self { kernel: profile, rows: trace, bytes: counts })
    }

    pub fn from_chunks(
        profile: Profile,
        chunks: &[super::numeric::CallBatch<'_>],
    ) -> Result<Self, &'static str> {
        let Kernel { kind, controller } = profile;
        let calls = chunks.iter().map(|&chunk| chunk.len()).sum::<usize>();
        if calls == 0
            || profile.keccak_rounds()
            || chunks.iter().flat_map(|chunk| chunk.calls()).any(|event| event.code != kind.code())
        {
            return Err("hash member call shape");
        }
        let width = BaseAir::<F>::width(&profile);
        let rows_per_call = profile.rows_per_call();
        let used = calls.checked_mul(rows_per_call).ok_or("hash member row count")?;
        let height = used.next_power_of_two();
        if height > 1 << 23 {
            return Err("hash member capacity");
        }
        let mut values = vec![F::zero(); used * width];
        let mut bytes = rv32::byte::ByteCounts::default();
        let call_width = width * rows_per_call;
        const GRAIN: usize = 64;
        let mut remaining = values.as_mut_slice();
        let work = chunks
            .iter()
            .copied()
            .flat_map(|chunk| chunk.groups(GRAIN))
            .map(|chunk| {
                let rows = remaining.split_off_mut(..chunk.len() * call_width).unwrap();
                (rows, chunk)
            })
            .collect::<Vec<_>>();
        let fill = |bytes: &mut crate::bytes::ByteBatch<'_, '_>,
                    _: &mut (),
                    (values, chunk): (&mut [F], crate::numeric::CallBatch<'_>)| {
            for (out, ev) in values.chunks_exact_mut(call_width).zip(chunk.calls()) {
                let step = ev.step;
                if controller {
                    kind.fill_controller(&ev, out, bytes);
                    continue;
                }
                match kind {
                    Kind::Keccak => unreachable!("Keccak rounds consume permutation records"),
                    Kind::ShaExtend => {
                        let air = ShaExtendAir::default();
                        air.call_to_rows(ev.0, out, width, bytes);
                        let mut effects = ev.hash_effects(kind);
                        for out in out.chunks_exact_mut(width) {
                            profile.populate_round_effects(
                                step,
                                effects.by_ref().take(5),
                                bytes,
                                out,
                            );
                        }
                    }
                    Kind::ShaCompress => {
                        let air = ShaCompressAir::default();
                        air.call_to_rows(ev.0, out, width, bytes);
                        for (out, eff) in out.chunks_exact_mut(width).zip(ev.hash_effects(kind)) {
                            profile.populate_round_effects(step, [eff], bytes, out);
                        }
                    }
                }
            }
        };
        if work.len() == 1 {
            fill(
                &mut crate::bytes::ByteBatch::Serial(&mut bytes),
                &mut (),
                work.into_iter().next().unwrap(),
            );
        } else {
            super::bytes::fill_parallel(&mut bytes, work.into_par_iter(), fill);
        }
        let trace = CompressedMatrix::new(
            RowMajorMatrix::new(values, width),
            PaddingRow::Zero { width },
            height,
        );
        Ok(Self { kernel: profile, rows: trace, bytes })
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
        tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_HART_KECCAK_PACKED rows={stored} row_width={width} raw_bytes={} packed_bytes={} pack_ms={}",
            matrix.main.values.len() * size_of::<F>(), values.len(), started.elapsed().as_millis());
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

#[cfg(test)]
mod tests {
    use super::*;
    use prover_core::engine::working_set::WorkingSet;

    #[test]
    fn packed_keccak_matches_dense_rows() {
        let profile = Kernel { kind: Kind::Keccak, controller: false };
        let permutation = KeccakPermRecord {
            step: 0x1234_5678,
            addr: 0x1020,
            state_in: std::array::from_fn(|i| 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(i as u64 + 1)),
        };
        let dense = Record::from_keccak_chunks(profile, &[&[permutation]]).unwrap().rows;
        let stored = dense.main.height();
        assert!(stored < dense.total_height);
        let widths = keccak::storage_widths();
        assert!(dense.main.values.chunks_exact(keccak::WIDTH).any(|row| {
            row.iter()
                .zip(&widths)
                .any(|(value, &width)| width == 4 && value.as_canonical_u32() >= 65536)
        }));
        let owner = Arc::new(WorkingSet::new(1 << 30).reserve(0, "packed Keccak test").unwrap());
        let HostTrace::Packed(packed) = pack_keccak_arithmetic(dense.clone(), &owner) else {
            panic!("expected packed Keccak trace");
        };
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

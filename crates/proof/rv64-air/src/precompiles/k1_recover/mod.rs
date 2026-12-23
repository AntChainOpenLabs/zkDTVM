//! Ethereum secp256k1 recovery as a collection of private rows in one Hart member.

mod call;
mod fused;
mod group;
mod head;
mod modular;
mod point;

use crate::bytes::{air::u16_range_precompute_lc, try_fill_parallel};
use curves::k256::ProjectivePoint;
use p3_field::AbstractField;
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;
use prover_core::{
    engine::trace::{CompressedMatrix, PaddingRow},
    ir::air::NativeAirBuilder,
    KoalaBear as F,
};
use rv64::byte::{ByteCounts, ByteRecord};
use std::sync::{
    atomic::{AtomicU32, Ordering},
    OnceLock,
};

use point::Point;

const GROUP_POINT: u32 = 32;
const ROUND_SPEC: u32 = 33;
const FIXED_SPEC: u32 = 34;
const SUBSET: u32 = 35;
const GENERATOR: u32 = 36;
const ACCUMULATOR: u32 = 37;
const WITH_VARIABLE: u32 = 39;

const ROUNDS: usize = 65;
const COMB_ROUNDS: usize = 32;
pub const GROUP_ROWS: usize = 11 + COMB_ROUNDS;
pub const FUSED_ROWS: usize = ROUNDS;

pub const HEAD_WIDTH: usize = head::WIDTH;
pub const GROUP_WIDTH: usize = group::WIDTH;
pub const FUSED_WIDTH: usize = fused::WIDTH;
pub const HEAD_LOG_HEIGHT: usize = 10;
pub const GROUP_LOG_HEIGHT: usize = 16;
pub const FUSED_LOG_HEIGHT: usize = 16;
pub const DICTIONARY: &str = ::protocol::chip::StaticChip::K1Comb.name();
pub const DICTIONARY_LOG_HEIGHT: usize = ::protocol::k1_comb::LOG_HEIGHT;
pub const DICTIONARY_ROWS: usize = ::protocol::k1_comb::ROWS;

pub use call::Call;
pub(crate) use fused::build as build_fused;
pub(crate) use group::build as build_group;
pub(crate) use head::build as build_head;

fn link<AB: NativeAirBuilder>(
    b: &mut AB,
    kind: u32,
    values: impl IntoIterator<Item = AB::VarMaybeExt>,
) {
    let denominator = b.lookup_denominator(modular::c::<AB>(kind), values);
    b.retain_precomputed(denominator);
}

fn fixed_points() -> &'static [(Point, ProjectivePoint); DICTIONARY_ROWS] {
    static POINTS: OnceLock<[(Point, ProjectivePoint); DICTIONARY_ROWS]> = OnceLock::new();
    POINTS.get_or_init(|| {
        core::array::from_fn(|i| {
            let data = &::protocol::k1_comb::COORDINATES[64 * i..][..64];
            let point = Point {
                x: data[..32].try_into().unwrap(),
                y: data[32..].try_into().unwrap(),
                infinity: i == 0,
            };
            (point, point.projective())
        })
    })
}

pub fn dictionary_prep() -> CompressedMatrix<F> {
    let width = ::protocol::k1_comb::WIDTH;
    let rows = (0..DICTIONARY_ROWS)
        .flat_map(|row| ::protocol::k1_comb::row(row).map(F::from_canonical_u16))
        .collect();
    CompressedMatrix::from_full_matrix_no_padding(RowMajorMatrix::new(rows, width))
}

pub(crate) fn build_dictionary<AB: NativeAirBuilder>(b: &mut AB) {
    let data = b.preprocessed().to_vec();
    let frequency = b.main()[0].clone();
    u16_range_precompute_lc(b, frequency.clone());
    b.send(AB::one_maybe());
    link(b, GENERATOR, data);
    b.recv(frequency);
}

fn fill_points(
    rows: &mut [F],
    rounds: &mut [F],
    witness: head::Witness,
    counts: &[AtomicU32; DICTIONARY_ROWS],
    bytes: &mut impl ByteRecord,
) {
    let mut rows = rows.chunks_exact_mut(GROUP_WIDTH);
    let w = witness;
    for i in 1usize..16 {
        let parent = i & (i - 1);
        if parent != 0 {
            group::populate(
                rows.next().unwrap(),
                w.step,
                i as u16,
                group::Phase::Subset,
                w.table[parent],
                w.table[i ^ parent],
                w.table[i],
                bytes,
            );
        }
    }
    let fixed = fixed_points();
    let table = w.table.map(Point::projective);
    let mut p = ProjectivePoint::IDENTITY;
    let mut affine = Point::INFINITY;
    for i in (0..ROUNDS).rev() {
        let mask = w.masks[i] as usize;
        let generator = w.generator.get(i).copied().unwrap_or(0);
        p = p.double() + table[mask];
        let output = Point::from_projective(p);
        fused::populate(
            &mut rounds[i * FUSED_WIDTH..][..FUSED_WIDTH],
            w.step,
            i as u16,
            mask as u8,
            generator,
            affine,
            w.table[mask],
            output,
            bytes,
        );
        affine = output;
        if i < COMB_ROUNDS {
            let index = usize::from(generator);
            let (g, projective) = fixed[index];
            counts[index].fetch_add(1, Ordering::Relaxed);
            p += projective;
            let next = Point::from_projective(p);
            group::populate(
                rows.next().unwrap(),
                w.step,
                i as u16,
                group::Phase::Fixed { generator },
                affine,
                g,
                next,
                bytes,
            );
            affine = next;
        }
    }
    assert!(rows.next().is_none() && affine.infinity);
}

pub fn packed_rows(
    events: &[Call],
) -> Result<(Vec<(String, prover_core::engine::raw::HostTrace)>, ByteCounts), &'static str> {
    use ::protocol::chip::HartChip;
    let (matrices, counts) = call_traces(events)?;
    let names = [
        crate::numeric::Kind::K1Recover.source_name(),
        HartChip::K1RecoverGroup.name().into(),
        HartChip::K1RecoverRound.name().into(),
        DICTIONARY.into(),
    ];
    Ok((names.into_iter().zip(matrices.map(Into::into)).collect(), counts))
}

fn call_traces(events: &[Call]) -> Result<([CompressedMatrix<F>; 4], ByteCounts), &'static str> {
    let count = events.len();
    let head_height = count.next_power_of_two();
    let group_height = (count * GROUP_ROWS).next_power_of_two();
    let fused_height = (count * FUSED_ROWS).next_power_of_two();
    if count == 0
        || head_height > 1 << HEAD_LOG_HEIGHT
        || group_height > 1 << GROUP_LOG_HEIGHT
        || fused_height > 1 << FUSED_LOG_HEIGHT
    {
        return Err("K1 recovery member capacity");
    }
    let mut heads = vec![F::zero(); count * HEAD_WIDTH];
    let mut groups = vec![F::zero(); count * GROUP_ROWS * GROUP_WIDTH];
    let mut rounds = vec![F::zero(); count * FUSED_ROWS * FUSED_WIDTH];
    let counts = core::array::from_fn(|_| AtomicU32::new(0));
    let mut bytes = ByteCounts::default();
    let jobs = heads
        .par_chunks_mut(HEAD_WIDTH)
        .zip(groups.par_chunks_mut(GROUP_ROWS * GROUP_WIDTH))
        .zip(rounds.par_chunks_mut(FUSED_ROWS * FUSED_WIDTH))
        .zip(events.par_iter());
    try_fill_parallel(&mut bytes, jobs, |bytes, _: &mut (), (((head, group), rounds), event)| {
        if let Some(witness) = head::populate(head, event, bytes) {
            fill_points(group, rounds, witness, &counts, bytes);
        }
        Ok::<_, &'static str>(())
    })?;
    let generator = counts.map(|counter| {
        let value = u16::try_from(counter.into_inner()).expect("bounded K1 comb demand");
        bytes.add_u16_range_check(value);
        F::from_canonical_u16(value)
    });
    let matrix = |vec, width, height| {
        CompressedMatrix::new(RowMajorMatrix::new(vec, width), PaddingRow::Zero { width }, height)
    };
    Ok((
        [
            matrix(heads, HEAD_WIDTH, head_height),
            matrix(groups, GROUP_WIDTH, group_height),
            matrix(rounds, FUSED_WIDTH, fused_height),
            matrix(generator.to_vec(), 1, DICTIONARY_ROWS),
        ],
        bytes,
    ))
}

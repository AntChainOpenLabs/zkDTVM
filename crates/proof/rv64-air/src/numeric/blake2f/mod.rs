//! BLAKE2F call and round traces for the RV64 numeric packet.
mod head;
mod round;

use super::{constant, span};
use crate::bytes::{fill_parallel, ByteBatch, NoopByteRecord};
use abi::blake2f::{compress_rounds, MAX_ROUNDS, ROUNDS_PER_ROW};
use p3_field::AbstractField;
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;
use prover_core::{
    engine::{
        raw::{val_from_raw, HostTrace, MatrixId, Packed, PackedBytes},
        trace::{CompressedMatrix, PaddingRow},
        working_set::Lease,
    },
    ir::air::NativeAirBuilder,
    protocol::Val,
};
use rv64::{
    byte::{ByteCounts, ByteRecord},
    witness::{Blake2fSegment, BLAKE2F_SEGMENT_MAX_ROWS},
};
use std::sync::Arc;

pub(crate) use head::build as build_head;
pub(crate) use round::build as build_round;
pub use round::{widths as round_widths, RoundRow};

pub const HEAD_WIDTH: usize = head::WIDTH;
pub const ROUND_WIDTH: usize = round::WIDTH;
pub const HEAD_LOG_HEIGHT: usize = 17;
pub const ROUND_LOG_HEIGHT: usize = 18;
pub const KEY_WIDTH: usize = 67;

pub(crate) use ::protocol::interaction::{
    BLAKE2F_MSG_BUS as MSG_BUS, BLAKE2F_STATE_BUS as STATE_BUS,
};

pub(crate) fn private_link<AB: NativeAirBuilder>(
    builder: &mut AB,
    bus: u32,
    values: impl IntoIterator<Item = AB::VarMaybeExt>,
    multiplicity: AB::VarMaybeExt,
    send: bool,
) {
    let denominator = builder.lookup_denominator(constant::<AB>(bus), values);
    builder.retain_precomputed(denominator);
    if send {
        builder.send(multiplicity);
    } else {
        builder.recv(multiplicity);
    }
}

#[derive(Clone, Debug)]
pub struct Call {
    step: u32,
    ptr: u64,
    rounds: u32,
    state: [u64; 16],
    message: [u64; 16],
    result: [u64; 16],
}

impl Call {
    pub fn from_capture(
        step: u32,
        ptr: u64,
        rounds: u64,
        state: [u64; 16],
        message: [u64; 16],
        result: [u64; 16],
    ) -> Result<Self, &'static str> {
        let rounds = u32::try_from(rounds).map_err(|_| "BLAKE2F round count")?;
        if !(1..=MAX_ROUNDS).contains(&rounds) || !ptr.is_multiple_of(8) {
            return Err("invalid BLAKE2F arguments");
        }
        span::check_span(ptr, 256)?;
        Ok(Self { step, ptr, rounds, state, message, result })
    }

    pub fn round_rows(&self) -> usize {
        (self.rounds as usize).div_ceil(ROUNDS_PER_ROW)
    }
}

pub fn head_trace(
    calls: &[&[Call]],
    collect_bytes: bool,
) -> Result<(HostTrace, Option<ByteCounts>), &'static str> {
    head::trace(calls, collect_bytes)
}

/// Compute checkpoints at multiples of a full round row, restarting at each call.
pub fn build_round_segments(
    chunks: &[&[Call]],
) -> Result<(Vec<Blake2fSegment>, usize), &'static str> {
    let mut total_rows = 0usize;
    let mut events = Vec::new();
    for call in chunks.iter().flat_map(|calls| calls.iter()) {
        events.push((call, total_rows));
        total_rows = total_rows.checked_add(call.round_rows()).ok_or("BLAKE2F round rows")?;
    }
    if total_rows == 0 || total_rows > 1 << ROUND_LOG_HEIGHT {
        return Err("BLAKE2F round source capacity");
    }
    let groups: Vec<_> = events
        .into_par_iter()
        .map(|(call, offset)| {
            let checkpoint_rows = usize::from(BLAKE2F_SEGMENT_MAX_ROWS);
            let total = call.round_rows();
            let mut segments = Vec::with_capacity(total.div_ceil(checkpoint_rows));
            let mut state = call.state;
            let mut row = 0;
            while row < total {
                let advance = (total - row).min(checkpoint_rows);
                let last = row + advance == total;
                let delta = if last {
                    1 + (call.rounds as usize - 1) % ROUNDS_PER_ROW
                } else {
                    ROUNDS_PER_ROW
                };
                segments.push(Blake2fSegment {
                    step: call.step,
                    row_offset: (offset + row) as u32,
                    round_blk: row as u16,
                    row_count: advance as u8,
                    last_delta: delta as u8,
                    pad: [0; 4],
                    v_start: state,
                    m: call.message,
                });
                if !last {
                    compress_rounds(&mut state, &call.message, (advance * ROUNDS_PER_ROW) as u32);
                }
                row += advance;
            }
            segments
        })
        .collect();
    Ok((groups.into_iter().flatten().collect(), total_rows))
}

#[test]
fn maximum_call_segment_geometry() {
    let call = Call::from_capture(1, 0x1000, 65_530, [0; 16], [0; 16], [0; 16]).unwrap();
    assert_eq!(call.round_rows(), 6_553);
    let (segments, rows) = build_round_segments(&[&[call]]).unwrap();
    assert_eq!(rows, 6_553);
    assert_eq!(segments.len(), 103);
    let tail = segments.last().unwrap();
    assert_eq!(tail.row_offset, 6_528);
    assert_eq!(tail.round_blk, 6_528);
    assert_eq!(tail.row_count, 25);
    assert_eq!(tail.row_offset + u32::from(tail.row_count) - 1, 6_552);
    assert_eq!(tail.last_delta, 10);
}

fn fill_round_rows(
    segments: &[Blake2fSegment],
    bytes: &mut impl ByteRecord,
    scratch: &mut Vec<u32>,
    mut write: impl FnMut(usize, &[u32]),
) {
    scratch.resize(ROUND_WIDTH, 0);
    let mut row_cursor = 0usize;
    for seg in segments {
        let mut v = seg.v_start;
        let m = seg.m;
        let n_rows = usize::from(seg.row_count);
        for local_r in 0..n_rows {
            let delta =
                if local_r + 1 == n_rows { usize::from(seg.last_delta) } else { ROUNDS_PER_ROW };
            let round_blk = seg.round_blk + local_r as u16;
            scratch.fill(0);
            let v_next = round::populate_u32(scratch, seg.step, round_blk, delta, &v, &m, bytes);
            write(row_cursor, scratch);
            v = v_next;
            row_cursor += 1;
        }
    }
}

fn fill_round_chunk(
    widths: &[u8],
    bytes: &mut impl ByteRecord,
    scratch: &mut Vec<u32>,
    (segments, _, mut planes): (&[Blake2fSegment], usize, Vec<&mut [u8]>),
) {
    fill_round_rows(segments, bytes, scratch, |row, values| {
        for ((plane, &width), &value) in planes.iter_mut().zip(widths).zip(values) {
            match width {
                1 => plane[row] = value as u8,
                2 => plane[2 * row..2 * row + 2].copy_from_slice(&(value as u16).to_le_bytes()),
                _ => unreachable!("Blake2fRound column width"),
            }
        }
    });
}

fn fill_compressed_chunk(
    bytes: &mut impl ByteRecord,
    scratch: &mut Vec<u32>,
    (segments, fields): (&[Blake2fSegment], &mut [Val]),
) {
    fill_round_rows(segments, bytes, scratch, |row, values| {
        for (field, &value) in fields[row * ROUND_WIDTH..][..ROUND_WIDTH].iter_mut().zip(values) {
            *field = Val::from_canonical_u32(value);
        }
    });
}

pub fn compressed_round_trace(
    segments: &[Blake2fSegment],
    total_rows: usize,
    collect_bytes: bool,
) -> (HostTrace, Option<ByteCounts>) {
    const SEGMENTS_PER_TASK: usize = 16;
    let mut values = vec![Val::zero(); total_rows * ROUND_WIDTH];
    let mut remaining = values.as_mut_slice();
    let chunks = segments
        .chunks(SEGMENTS_PER_TASK)
        .map(|segments| {
            let rows = segments.iter().map(|segment| usize::from(segment.row_count)).sum::<usize>();
            let fields = remaining.split_off_mut(..rows * ROUND_WIDTH).unwrap();
            (segments, fields)
        })
        .collect::<Vec<_>>();
    let counts = if collect_bytes {
        let mut counts = ByteCounts::default();
        if chunks.len() == 1 {
            fill_compressed_chunk(
                &mut ByteBatch::Serial(&mut counts),
                &mut Vec::new(),
                chunks.into_iter().next().unwrap(),
            );
        } else {
            fill_parallel(&mut counts, chunks.into_par_iter(), |bytes, scratch, chunk| {
                fill_compressed_chunk(bytes, scratch, chunk);
            });
        }
        Some(counts)
    } else {
        chunks.into_par_iter().for_each_init(Vec::new, |scratch, chunk| {
            fill_compressed_chunk(&mut NoopByteRecord, scratch, chunk);
        });
        None
    };
    let matrix = CompressedMatrix::new(
        RowMajorMatrix::new(values, ROUND_WIDTH),
        PaddingRow::Zero { width: ROUND_WIDTH },
        total_rows.next_power_of_two(),
    );
    (matrix.into(), counts)
}

pub struct RoundPlanes {
    pub data: Vec<u8>,
    pub widths: Vec<u8>,
    offsets: Vec<usize>,
    stored: usize,
}

impl RoundPlanes {
    pub fn into_trace(self, owner: Option<&Arc<Lease>>) -> HostTrace {
        HostTrace::Packed(Arc::new(Packed {
            id: MatrixId::fresh(),
            bytes: PackedBytes::Owned(Arc::new(self.data)),
            widths: self.widths,
            offsets: self.offsets,
            stored: self.stored,
            height: self.stored.next_power_of_two(),
            lease: owner.cloned(),
            decode: val_from_raw,
        }))
    }
}

pub fn packed_round_planes(
    segments: &[Blake2fSegment],
    total_rows: usize,
    collect_bytes: bool,
) -> (RoundPlanes, Option<ByteCounts>) {
    const MAX_SCATTER_CHUNKS: usize = 64;
    let widths = round_widths();
    let mut end = 0usize;
    let offsets = widths
        .iter()
        .map(|&bytes| {
            let bytes = usize::from(bytes);
            let offset = end.div_ceil(bytes) * bytes;
            end = offset + (total_rows + 1) * bytes;
            offset
        })
        .collect::<Vec<_>>();
    let mut data = vec![0u8; end];

    // Group contiguous segments into at most MAX_SCATTER_CHUNKS coarse tasks so column-plane
    // slice metadata stays bounded (< 5.86 MiB) even for 131,072 single-row segments.
    let segs_per_chunk = segments.len().div_ceil(MAX_SCATTER_CHUNKS);
    let mut chunk_planes: Vec<(&[Blake2fSegment], usize, Vec<&mut [u8]>)> = segments
        .chunks(segs_per_chunk)
        .map(|seg_group| {
            let group_rows = seg_group.iter().map(|s| usize::from(s.row_count)).sum();
            (seg_group, group_rows, Vec::with_capacity(ROUND_WIDTH))
        })
        .collect();
    let mut remaining = data.as_mut_slice();
    let mut previous = 0usize;
    for (&bytes, &offset) in widths.iter().zip(&offsets) {
        let bytes = usize::from(bytes);
        let gap = offset - previous;
        let (plane, rest) = remaining.split_at_mut(gap + (total_rows + 1) * bytes);
        remaining = rest;
        previous = offset + (total_rows + 1) * bytes;
        let mut plane = &mut plane[gap..];
        for (_, group_rows, cols) in &mut chunk_planes {
            let (part, rest) = plane.split_at_mut(*group_rows * bytes);
            cols.push(part);
            plane = rest;
        }
    }

    let round_counts = if collect_bytes {
        let mut counts = ByteCounts::default();
        if chunk_planes.len() == 1 {
            let mut scratch = Vec::with_capacity(ROUND_WIDTH);
            let mut batch = ByteBatch::Serial(&mut counts);
            fill_round_chunk(
                &widths,
                &mut batch,
                &mut scratch,
                chunk_planes.into_iter().next().unwrap(),
            );
        } else {
            fill_parallel(&mut counts, chunk_planes.into_par_iter(), |bytes, scratch, item| {
                fill_round_chunk(&widths, bytes, scratch, item);
            });
        }
        Some(counts)
    } else {
        chunk_planes.into_par_iter().for_each_init(
            || Vec::with_capacity(ROUND_WIDTH),
            |scratch, item| fill_round_chunk(&widths, &mut NoopByteRecord, scratch, item),
        );
        None
    };

    (RoundPlanes { data, widths, offsets, stored: total_rows }, round_counts)
}

//! Constraint specification
//! Row links carry the step, cursors, offsets and remaining byte count.
//! A 32-byte span touches at most five aligned cells. Source reads precede
//! destination writes. Each partial write takes the bytes outside the
//! destination span from the preceding cell value.

pub(super) mod reverse;
#[path = "stream/short_reverse.rs"]
pub(super) mod short;
use super::{span::*, *};
use core::mem::offset_of;
use prover_core::engine::global_rows::AdjacentRelation;
include!("stream_writer.rs");
const BYTES: usize = 32;
const CELLS: usize = BYTES / 8 + 1;
const LINKS: usize = 2 + 1 + 3 + 3 + 2 + 1;
const REVERSE_WRITE_SITE: usize = 9;
#[repr(C)]
#[derive(AlignedBorrow)]
struct Side<T> {
    address: Address<T, 4>,
    alignment: [T; 8],
    present: [T; CELLS],
    before: [[T; 8]; CELLS],
}
#[repr(C)]
#[derive(AlignedBorrow)]
struct Body<T> {
    active: T,
    step: [T; 2],
    live: [T; BYTES],
    src: Side<T>,
    dst: Side<T>,
    full: [T; CELLS],
    payload: [T; BYTES],
    delta: [T; BYTES],
    after: [[T; 4]; CELLS],
}
#[repr(C)]
#[derive(AlignedBorrow)]
struct StreamRow<T> {
    body: Body<T>,
    index: T,
    first: T,
    more: T,
    rest: T,
    incoming: [T; LINKS],
    outgoing: [T; LINKS],
}
pub(super) const STREAM_WIDTH: usize = size_of::<StreamRow<u8>>();

pub const ADJACENT: &[AdjacentRelation; LINKS + 1] =
    adjacent_columns!(StreamRow<u8>, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
fn span_byte<T: AbstractField>(side: &Side<T>, k: usize) -> T {
    side.alignment
        .iter()
        .enumerate()
        .map(|(off, sel)| sel.clone() * side.before[(off + k) / 8][(off + k) % 8].clone())
        .sum()
}
fn state<T>(step: [T; 2], index: T, src: [T; 3], dst: [T; 3], so: T, ds: T, left: T) -> [T; LINKS] {
    let [s0, s1] = step;
    let [a, b, c] = src;
    let [d, e, f] = dst;
    [s0, s1, index, a, b, c, d, e, f, so, ds, left]
}
pub(super) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let main = main_row(b.main(), STREAM_WIDTH);
    let z = AB::zero_maybe();
    let one = AB::one_maybe();
    let row: &StreamRow<_> = main.as_slice().borrow();
    let r = &row.body;
    let a = r.active.clone();
    boolean(b, a.clone());
    b.assert_eq(r.live[0].clone(), a.clone());
    for pair in r.live.windows(2) {
        b.assert_zero(pair[1].clone() * (pair[1].clone() - pair[0].clone()));
    }
    let n = r.live.iter().cloned().sum::<AB::VarMaybeExt>();
    let src_offset = onehot(b, &r.src.alignment, a.clone());
    let dst_offset = onehot(b, &r.dst.alignment, a.clone());
    boolean(b, row.first.clone());
    boolean(b, row.more.clone());
    b.assert_zero(row.first.clone() * (one.clone() - a.clone()));
    b.assert_zero(row.more.clone() * (one.clone() - r.live[BYTES - 1].clone()));
    b.assert_zero((one.clone() - row.more.clone()) * row.rest.clone());
    let cont = a.clone() - row.first.clone();
    b.assert_zero(b.is_first_row() * cont.clone());
    b.assert_zero(row.first.clone() * row.index.clone());
    byte_pair(b, row.rest.clone(), z.clone(), a.clone());
    let left = n.clone() + row.rest.clone();
    byte_pair(b, left.clone() - one.clone(), z.clone(), row.first.clone());
    let incoming = state(
        r.step.clone(),
        row.index.clone(),
        r.src.address.cell::<AB>(0),
        r.dst.address.cell::<AB>(0),
        src_offset.clone(),
        dst_offset.clone(),
        left.clone(),
    );
    let outgoing = state(
        r.step.clone(),
        row.index.clone() + one.clone(),
        r.src.address.cell::<AB>(4),
        r.dst.address.cell::<AB>(4),
        src_offset.clone(),
        dst_offset.clone(),
        row.rest.clone(),
    );
    for (x, y) in row.incoming.iter().zip(incoming) {
        b.assert_eq(x.clone(), cont.clone() * y);
    }
    for (x, y) in row.outgoing.iter().zip(outgoing) {
        b.assert_eq(x.clone(), row.more.clone() * y);
    }
    let mut src = register::<AB>(r.src.address.cell::<AB>(0));
    src[0] += src_offset;
    let mut dst = register::<AB>(r.dst.address.cell::<AB>(0));
    dst[0] += dst_offset;
    receive(
        b,
        r.step.clone(),
        SyscallCode::MEMCPY_STREAM_IMM,
        left - one.clone(),
        dst,
        src,
        row.first.clone(),
    );
    let mask = &r.live;
    for (j, side) in [&r.src, &r.dst].into_iter().enumerate() {
        side.address.eval(b, a.clone());
        for i in 0..CELLS {
            let p = side.present[i].clone();
            let expected = if i == 0 {
                a.clone()
            } else {
                side.alignment
                    .iter()
                    .enumerate()
                    .filter_map(|(off, f)| mask.get(8 * i - off).map(|x| x.clone() * f.clone()))
                    .sum()
            };
            b.assert_eq(p.clone(), expected);
            for pair in side.before[i].chunks_exact(2) {
                byte_pair(b, pair[0].clone(), pair[1].clone(), p.clone());
            }
            let addr = side.address.cell::<AB>(i);
            let site = row.index.clone() * constant::<AB>(CELLS as u32) + constant::<AB>(i as u32);
            let before = packed::<AB>(&side.before[i]);
            if j == 0 {
                send_cell(
                    b,
                    r.step.clone(),
                    site,
                    addr,
                    WriteKind::Read,
                    before.clone(),
                    before,
                    p,
                );
            } else {
                let full = side
                    .alignment
                    .iter()
                    .enumerate()
                    .filter(|(off, _)| i > 0 || *off == 0)
                    .filter_map(|(off, f)| mask.get(8 * i + 7 - off).map(|x| x.clone() * f.clone()))
                    .sum::<AB::VarMaybeExt>();
                b.assert_eq(r.full[i].clone(), full);
                for x in &side.before[i] {
                    b.assert_zero(r.full[i].clone() * x.clone());
                }
                let msg = RamEffectTuple {
                    step: r.step.clone(),
                    site: site + constant::<AB>(MEMORY_STREAM_WRITE_SITE as u32),
                    address: addr,
                    operation: one.clone() + r.full[i].clone(),
                    before,
                    after: r.after[i].clone(),
                };
                b.request_lookup(constant::<AB>(Relation::RamEffect as u32), msg.fields(), p, true);
            }
        }
    }
    for k in 0..BYTES {
        b.assert_eq(r.payload[k].clone(), span_byte(&r.src, k));
        let old = span_byte(&r.dst, k);
        let expected = r.live[k].clone() * (r.payload[k].clone() - old);
        b.assert_eq(r.delta[k].clone(), expected);
    }
    for i in 0..CELLS {
        let bytes = core::array::from_fn(|lane| {
            let pos = 8 * i + lane;
            r.dst.before[i][lane].clone()
                + r.dst
                    .alignment
                    .iter()
                    .enumerate()
                    .filter_map(|(off, f)| {
                        pos.checked_sub(off)
                            .and_then(|k| r.delta.get(k))
                            .map(|v| f.clone() * v.clone())
                    })
                    .sum::<AB::VarMaybeExt>()
        });
        for (x, y) in r.after[i].iter().zip(packed::<AB>(&bytes)) {
            b.assert_eq(x.clone(), y);
        }
    }
}

pub fn stream_storage_widths() -> Vec<u8> {
    let mut widths = vec![1; STREAM_WIDTH];
    let delta = offset_of!(Body<u8>, delta);
    widths[delta..delta + BYTES].fill(4);
    widths[offset_of!(Body<u8>, after)..].fill(2);
    let step = offset_of!(Body<u8>, step);
    widths[step..step + 2].fill(2);
    for side in [offset_of!(Body<u8>, src), offset_of!(Body<u8>, dst)] {
        widths[side..side + 3].fill(2);
    }
    widths
}

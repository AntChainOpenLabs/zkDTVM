//! Each active zero-fill row clears 1 to 256 bytes in eight-byte cells.
//! Interior writes clear whole cells. Boundary masks preserve bytes outside
//! the interval, including when the first and last cell coincide. Padding
//! contributes no live cells or call lookup.

use super::{span::*, *};

const CELLS: usize = 256 / 8 + 1;

#[derive(AlignedBorrow)]
#[repr(C)]
struct Edge<T> {
    before: [T; 8],
    after: [T; 4],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct Row<T> {
    active: T,
    step: [T; 2],
    len_minus_one: T,
    base: Address<T, { CELLS - 1 }>,
    end: [T; 3],
    align: [T; 8],
    pad: [T; 8],
    live: [T; CELLS],
    full: [T; CELLS],
    merged: T,
    edges: [Edge<T>; 2],
}

pub(super) const WIDTH: usize = size_of::<Row<u8>>();
pub(super) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let main = main_row(b.main(), WIDTH);
    let r: &Row<_> = main.as_slice().borrow();
    let a = r.active.clone();
    let z = AB::zero_maybe();
    let one = AB::one_maybe();
    boolean(b, a.clone());
    r.base.eval(b, a.clone());
    let offset = onehot(b, &r.align, a.clone());
    let padding = onehot(b, &r.pad, a.clone());
    let head = a.clone() - r.align[0].clone();
    let tail = a.clone() - r.pad[0].clone() - r.merged.clone();
    let count = r.live.iter().cloned().sum::<AB::VarMaybeExt>();
    b.assert_eq(r.live[0].clone(), a.clone());
    b.assert_eq(
        constant::<AB>(8) * count.clone(),
        r.len_minus_one.clone() + a.clone() + offset.clone() + padding,
    );
    byte_pair(b, r.len_minus_one.clone(), z.clone(), a.clone());
    let mut ptr = register::<AB>(r.base.cell::<AB>(0));
    ptr[0] += offset;
    receive(
        b,
        r.step.clone(),
        SyscallCode::MEMSET_ZERO,
        z.clone(),
        ptr,
        [r.len_minus_one.clone() + one.clone(), z.clone(), z.clone(), z.clone()],
        a.clone(),
    );
    let mut end = [z.clone(), z.clone(), z.clone()];
    for (i, live) in r.live.iter().enumerate() {
        let next = r.live.get(i + 1).cloned().unwrap_or_else(AB::zero_maybe);
        if i > 0 {
            b.assert_zero(live.clone() * (live.clone() - r.live[i - 1].clone()));
        }
        let last = live.clone() - next;
        let addr = r.base.cell::<AB>(i);
        for (e, v) in end.iter_mut().zip(&addr) {
            *e += last.clone() * v.clone();
        }
        let first = if i == 0 { head.clone() } else { z.clone() };
        if i == 0 {
            b.assert_eq(
                r.merged.clone(),
                head.clone() * last.clone() * (a.clone() - r.pad[0].clone()),
            );
        }
        b.assert_eq(r.full[i].clone(), live.clone() - first - tail.clone() * last);
        let zero = core::array::from_fn(|_| z.clone());
        send_cell(
            b,
            r.step.clone(),
            constant::<AB>((MEMORY_STREAM_WRITE_SITE + i) as u32),
            addr,
            WriteKind::FullOverwrite,
            zero.clone(),
            zero,
            r.full[i].clone(),
        );
    }
    for (x, y) in r.end.iter().zip(end) {
        b.assert_eq(x.clone(), y);
    }
    for (i, edge) in r.edges.iter().enumerate() {
        let (live, site, addr) = if i == 0 {
            (head.clone(), constant::<AB>(MEMORY_STREAM_WRITE_SITE as u32), r.base.cell::<AB>(0))
        } else {
            (
                tail.clone(),
                constant::<AB>(MEMORY_STREAM_WRITE_SITE as u32) + count.clone() - one.clone(),
                r.end.clone(),
            )
        };
        for pair in edge.before.chunks_exact(2) {
            byte_pair(b, pair[0].clone(), pair[1].clone(), live.clone());
        }
        let retained = core::array::from_fn(|k| {
            let suffix = r.pad[8 - k..].iter().cloned().sum::<AB::VarMaybeExt>();
            let keep = if i == 0 {
                r.align[k + 1..].iter().cloned().sum::<AB::VarMaybeExt>()
                    + r.merged.clone() * suffix
            } else {
                suffix
            };
            keep * edge.before[k].clone()
        });
        for (x, y) in edge.after.iter().zip(packed::<AB>(&retained)) {
            b.assert_eq(x.clone(), y);
        }
        send_cell(
            b,
            r.step.clone(),
            site,
            addr,
            WriteKind::SubWrite,
            packed::<AB>(&edge.before),
            edge.after.clone(),
            live,
        );
    }
}

pub(super) fn call(
    step: u32,
    dst: u64,
    len: u64,
    read: &mut impl FnMut(u64) -> u64,
) -> Result<CopyCall, &'static str> {
    if !(1..=256).contains(&len) {
        return Err("RV64 MEMSET_ZERO length");
    }
    check_span(dst, len as usize)?;
    let end = dst + len;
    let mut effects = Vec::new();
    for (i, address) in ((dst & !7)..end).step_by(8).enumerate() {
        let full = address >= dst && address + 8 <= end;
        let before = if full { 0 } else { read(address) };
        let after = u64::from_le_bytes(core::array::from_fn(|k| {
            if (dst..end).contains(&(address + k as u64)) {
                0
            } else {
                before.to_le_bytes()[k]
            }
        }));
        effects.push(CellEffect {
            address,
            step,
            site: (MEMORY_STREAM_WRITE_SITE + i) as u16,
            write_kind: if full { WriteKind::FullOverwrite } else { WriteKind::SubWrite },
            before,
            after,
        });
    }
    Ok(CopyCall { kind: Kind::MemsetZero, step, dst, src: len, len: len as usize, effects })
}

pub(super) fn fill(row: &mut [F], call: &CopyCall, bytes: &mut impl ByteRecord) {
    let r: &mut Row<F> = row.borrow_mut();
    r.active = F::one();
    r.step = limbs(call.step.into());
    r.len_minus_one = F::from_canonical_u8((call.src - 1) as u8);
    bytes.add_u8_range_check((call.src - 1) as u8, 0);
    r.base.fill(call.dst & !7, bytes);
    let len = call.effects.len();
    let first = &call.effects[0];
    let last = &call.effects[len - 1];
    r.end = limbs(last.address);
    let offset = (call.dst % 8) as usize;
    let padding = (-(call.dst as i64 + call.src as i64)).rem_euclid(8) as usize;
    r.align[offset] = F::one();
    r.pad[padding] = F::one();
    for (i, e) in call.effects.iter().enumerate() {
        r.live[i] = F::one();
        r.full[i] = F::from_bool(e.write_kind == WriteKind::FullOverwrite);
    }
    let merged = len == 1 && offset != 0 && padding != 0;
    r.merged = F::from_bool(merged);
    for (i, (enable, e)) in
        [(offset != 0, first), (padding != 0 && !merged, last)].into_iter().enumerate()
    {
        if enable {
            let before = e.before.to_le_bytes();
            for pair in before.chunks_exact(2) {
                bytes.add_u8_range_check(pair[0], pair[1]);
            }
            r.edges[i].before = before.map(F::from_canonical_u8);
            r.edges[i].after = limbs(e.after);
        }
    }
}

pub fn trace_rows(
    calls: &[CopyCall],
    packed: bool,
    owner: Option<&PlaneOwner>,
) -> Result<(HostTrace, ByteCounts), &'static str> {
    if calls.iter().any(|c| c.kind != Kind::MemsetZero) {
        return Err("mixed zero rows");
    }
    let mut widths = vec![1; WIDTH];
    let r: &mut Row<u8> = widths.as_mut_slice().borrow_mut();
    r.step.fill(2);
    r.base.quotient = 2;
    r.base.upper.fill(2);
    r.end.fill(2);
    for edge in &mut r.edges {
        edge.after.fill(2);
    }
    grouped_rows(
        calls,
        calls.len(),
        widths,
        packed,
        owner,
        |_| 1,
        |out, group, bytes| {
            for c in group {
                fill(out.row()?, c, bytes);
            }
            Ok(())
        },
    )
}

//! The byte dictionary builds the EVM jump destination bitmap and tracks the
//! remaining PUSH data bytes across rows.
//! Source reads precede bitmap writes, even when the spans share a cell.
//! Each write preserves the other half. Row links carry the step, cursors,
//! half selectors, remaining length and skip count.

use super::{span::*, *};
use crate::{bytes::air::u16_range_precompute_lc, precompiles::direct::jumpdest as dictionary};
use abi::memory_precompile::jumpdest_transition;
use core::mem::offset_of;
use prover_core::engine::global_rows::AdjacentRelation;

const LINKS: usize = 2 + 2 * 3 + 2 + 2;

#[repr(C)]
#[derive(AlignedBorrow)]
struct Row<T> {
    active: T,
    first: T,
    more: T,
    step: [T; 2],
    remaining: T,
    src: Address<T, 4>,
    dst: Address<T, 1>,
    desc: Address<T, 1>,
    src_half: T,
    dst_half: T,
    len: [T; 2],
    cells: [[T; 4]; 5],
    before: [T; 4],
    after: [T; 4],
    code: [T; 32],
    skip: [T; 33],
    bitmap: [T; 32],
    incoming: [T; LINKS],
    outgoing: [T; LINKS],
}

pub const WIDTH: usize = size_of::<Row<u8>>();

pub const ADJACENT: &[AdjacentRelation; LINKS + 1] =
    adjacent_columns!(Row<u8>, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
fn state<T>(
    step: [T; 2],
    src: [T; 3],
    dst: [T; 3],
    halves: [T; 2],
    remaining: T,
    skip: T,
) -> [T; LINKS] {
    let [a, b] = step;
    let [c, d, e] = src;
    let [f, g, h] = dst;
    let [i, j] = halves;
    [a, b, c, d, e, f, g, h, i, j, remaining, skip]
}

pub(crate) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let main = main_row(b.main(), WIDTH);
    let r: &Row<_> = main.as_slice().borrow();
    let a = r.active.clone();
    let f = r.first.clone();
    let m = r.more.clone();
    let z = AB::zero_maybe();
    let one = AB::one_maybe();
    for v in [&r.active, &r.first, &r.more, &r.src_half, &r.dst_half] {
        boolean(b, v.clone());
    }
    for v in [&r.first, &r.more, &r.src_half, &r.dst_half] {
        b.assert_zero(v.clone() * (one.clone() - a.clone()));
    }
    let cont = a.clone() - f.clone();
    b.assert_zero(b.is_first_row() * cont.clone());
    b.assert_zero((a.clone() - m.clone()) * (r.remaining.clone() - one.clone()));
    b.assert_zero(f.clone() * r.skip[0].clone());
    u16_range_precompute_lc(b, r.remaining.clone());
    b.send(a.clone());
    b.assert_zero(
        f.clone()
            * (constant::<AB>(32) * r.remaining.clone()
                - r.len[0].clone()
                - constant::<AB>(65536) * r.len[1].clone()),
    );
    // Five bits in the high limb keep the length equation from wrapping modulo p.
    bit_range_precompute_lc(b, r.len[1].clone(), constant::<AB>(5));
    b.send(f.clone());
    r.src.eval(b, a.clone());
    r.dst.eval(b, a.clone());
    r.desc.eval(b, f.clone());
    let src = r.src.cell::<AB>(0);
    let dst = r.dst.cell::<AB>(0);
    let desc = r.desc.cell::<AB>(0);
    let mut arg = register::<AB>(src.clone());
    arg[0] += constant::<AB>(4) * r.src_half.clone();
    receive(
        b,
        r.step.clone(),
        SyscallCode::JUMPDEST_SCAN,
        z.clone(),
        arg,
        register::<AB>(desc.clone()),
        f.clone(),
    );
    let mut bitmap = register::<AB>(dst.clone());
    bitmap[0] += constant::<AB>(4) * r.dst_half.clone();
    let length = [r.len[0].clone(), r.len[1].clone(), z.clone(), z.clone()];
    for (i, v) in [bitmap, length].into_iter().enumerate() {
        send_cell(
            b,
            r.step.clone(),
            constant::<AB>(i as u32),
            r.desc.cell::<AB>(i),
            WriteKind::Read,
            v.clone(),
            v,
            f.clone(),
        );
    }
    for (i, v) in r.cells.iter().enumerate() {
        send_cell(
            b,
            r.step.clone(),
            constant::<AB>(2 + i as u32),
            r.src.cell::<AB>(i),
            WriteKind::Read,
            v.clone(),
            v.clone(),
            if i == 4 { r.src_half.clone() } else { a.clone() },
        );
    }
    for (i, pair) in r.code.chunks_exact(2).enumerate() {
        let value = pair[0].clone() + constant::<AB>(256) * pair[1].clone();
        let low = r.cells[i / 4][i % 4].clone();
        let high = r.cells[(i + 2) / 4][(i + 2) % 4].clone();
        b.assert_eq(value, low.clone() + r.src_half.clone() * (high - low));
    }
    for i in 0..32 {
        let denominator = b.lookup_denominator(
            constant::<AB>(::protocol::interaction::JUMPDEST_FSM_BUS),
            [r.skip[i].clone(), r.code[i].clone(), r.skip[i + 1].clone(), r.bitmap[i].clone()],
        );
        b.retain_precomputed(denominator);
        b.send(a.clone());
    }
    let bits = |start: usize| {
        r.bitmap[start..start + 16]
            .iter()
            .enumerate()
            .map(|(i, x)| constant::<AB>(1 << i) * x.clone())
            .sum::<AB::VarMaybeExt>()
    };
    for i in 0..4 {
        let insert = bits(16 * (i % 2));
        let enable = if i < 2 { a.clone() - r.dst_half.clone() } else { r.dst_half.clone() };
        b.assert_eq(
            r.after[i].clone(),
            r.before[i].clone() + enable * (insert - r.before[i].clone()),
        );
    }
    send_cell(
        b,
        r.step.clone(),
        constant::<AB>(10) + r.dst_half.clone(),
        dst.clone(),
        WriteKind::SubWrite,
        r.before.clone(),
        r.after.clone(),
        a,
    );
    let incoming = state(
        r.step.clone(),
        src,
        dst.clone(),
        [r.src_half.clone(), r.dst_half.clone()],
        r.remaining.clone(),
        r.skip[0].clone(),
    );
    let next = r.dst.cell::<AB>(1);
    // outgoing[9] is independently constrained to more * (1 - dst_half).
    let move_cell = m.clone() - r.outgoing[9].clone();
    let gated_dst: [_; 3] = core::array::from_fn(|i| {
        m.clone() * dst[i].clone() + move_cell.clone() * (next[i].clone() - dst[i].clone())
    });
    let outgoing = state(
        r.step.clone(),
        r.src.cell::<AB>(4),
        dst,
        [r.src_half.clone(), one.clone() - r.dst_half.clone()],
        r.remaining.clone() - one,
        r.skip[32].clone(),
    );
    for (v, x) in r.incoming.iter().zip(incoming) {
        b.assert_eq(v.clone(), cont.clone() * x);
    }
    for (i, (v, x)) in r.outgoing.iter().zip(outgoing).enumerate() {
        if (5..8).contains(&i) {
            b.assert_eq(v.clone(), gated_dst[i - 5].clone());
        } else {
            b.assert_eq(v.clone(), m.clone() * x);
        }
    }
}

pub struct Call {
    step: u32,
    code: u64,
    descriptor: u64,
    bitmap: u64,
    chunks: usize,
    effects: Vec<CellEffect>,
}

impl Call {
    pub fn new(
        step: u32,
        immediate: u16,
        code: u64,
        descriptor: u64,
        mut read_cell: impl FnMut(u64) -> u64,
    ) -> Result<Self, &'static str> {
        if immediate != 0 || !descriptor.is_multiple_of(8) || !code.is_multiple_of(4) {
            return Err("invalid Jumpdest alignment or immediate");
        }
        check_span(descriptor, 16)?;
        let bitmap = read_cell(descriptor);
        let length = read_cell(descriptor + 8);
        if !bitmap.is_multiple_of(4)
            || !length.is_multiple_of(32)
            || !(1..=65535).contains(&(length / 32))
        {
            return Err("invalid Jumpdest bitmap or length");
        }
        let chunks = (length / 32) as usize;
        check_span(code, length as usize)?;
        check_span(bitmap, 4 * chunks)?;
        let reads = 4 + usize::from(code & 4 != 0);
        let mut effects = Vec::with_capacity(2 + chunks * (reads + 1));
        let read = |address, site, value| CellEffect {
            address,
            step,
            site,
            write_kind: WriteKind::Read,
            before: value,
            after: value,
        };
        effects.push(read(descriptor, 0, bitmap));
        effects.push(read(descriptor + 8, 1, length));
        let offset = (code & 4) as usize;
        let mut skip = 0;
        let mut previous = None;
        // Keep all reads before any update, including aliased code and bitmap.
        let stores = 2 + reads * chunks;
        effects.resize(stores + chunks, read(0, 0, 0));
        for i in 0..chunks {
            let base = (code & !7) + 32 * i as u64;
            let mut raw = [0u8; 40];
            for j in 0..reads {
                let addr = base + 8 * j as u64;
                let value = read_cell(addr);
                raw[8 * j..8 * j + 8].copy_from_slice(&value.to_le_bytes());
                effects[2 + reads * i + j] = read(addr, 2 + j as u16, value);
            }
            let mut word = 0u32;
            for (k, &byte) in raw[offset..offset + 32].iter().enumerate() {
                let (next, bit) = jumpdest_transition(skip, byte);
                skip = next;
                word |= u32::from(bit) << k;
            }
            let dst = bitmap + 4 * i as u64;
            let addr = dst & !7;
            let before =
                previous.filter(|(p, _)| *p == addr).map_or_else(|| read_cell(addr), |(_, v)| v);
            let shift = 8 * (dst & 4);
            let after = (before & !(u64::from(u32::MAX) << shift)) | (u64::from(word) << shift);
            effects[stores + i] = CellEffect {
                address: addr,
                step,
                site: 10 + (dst & 4) as u16 / 4,
                write_kind: WriteKind::SubWrite,
                before,
                after,
            };
            previous = Some((addr, after));
        }
        Ok(Self { step, code, descriptor, bitmap, chunks, effects })
    }
    pub fn effects(&self) -> &[CellEffect] {
        &self.effects
    }
    pub fn row_count(&self) -> usize {
        self.chunks
    }
    pub fn owned_bytes(&self) -> usize {
        self.effects.capacity() * size_of::<CellEffect>()
    }
}

pub fn trace(calls: &[Call]) -> Result<(HostTrace, ByteCounts, HostTrace), &'static str> {
    trace_rows(calls, false, None)
}

pub fn trace_rows(
    calls: &[Call],
    packed: bool,
    owner: Option<&PlaneOwner>,
) -> Result<(HostTrace, ByteCounts, HostTrace), &'static str> {
    let n = calls
        .iter()
        .try_fold(0usize, |n, c| n.checked_add(c.chunks))
        .ok_or("Jumpdest row count")?;
    if n == 0 || n > 1 << 23 {
        return Err("Jumpdest trace height");
    }
    use std::sync::atomic::{AtomicU32, Ordering};
    let mut widths = vec![2; WIDTH];
    let r: &mut Row<u8> = widths.as_mut_slice().borrow_mut();
    r.code.fill(1);
    r.bitmap.fill(1);
    r.skip.fill(1);
    let counts = (0..dictionary::DICTIONARY_ROWS).map(|_| AtomicU32::new(0)).collect::<Vec<_>>();
    let (trace, bytes) = grouped_rows(
        calls,
        n,
        widths,
        packed,
        owner,
        |c| c.chunks,
        |output, group, bytes| {
            // Skip carries only within a call. One histogram per group, with
            // at most 32 * 2^23 increments over all groups.
            let mut histogram = vec![0u32; dictionary::DICTIONARY_ROWS];
            for c in group {
                let (reads, writes) = c.effects.split_at(c.effects.len() - c.chunks);
                let mut effects = reads[2..].iter();
                let mut skip = 0;
                let step = limbs::<2>(u64::from(c.step));
                for i in 0..c.chunks {
                    let row: &mut Row<F> = output.row()?.borrow_mut();
                    let src = c.code + 32 * i as u64;
                    let dst = c.bitmap + 4 * i as u64;
                    let rem = c.chunks - i;
                    let so = (src & 4) as usize;
                    let dh = (dst & 4) != 0;
                    row.active = F::one();
                    row.first = F::from_bool(i == 0);
                    row.more = F::from_bool(rem > 1);
                    row.step = step;
                    row.remaining = F::from_canonical_usize(rem);
                    bytes.add_u16_range_check(rem as u16);
                    row.src.fill(src, bytes);
                    row.dst.fill(dst, bytes);
                    row.src_half = F::from_bool(so != 0);
                    row.dst_half = F::from_bool(dh);
                    if i == 0 {
                        row.desc.fill(c.descriptor, bytes);
                        row.len = limbs((32 * c.chunks) as u64);
                        bytes.add_bit_range_check(((32 * c.chunks) >> 16) as u16, 5);
                    }
                    let mut raw = [0u8; 40];
                    for j in 0..(4 + usize::from(so != 0)) {
                        let v = effects.next().unwrap().before;
                        raw[8 * j..8 * j + 8].copy_from_slice(&v.to_le_bytes());
                        row.cells[j] = limbs(v);
                    }
                    let write = &writes[i];
                    row.before = limbs(write.before);
                    row.after = limbs(write.after);
                    let start = F::from_canonical_u8(skip);
                    for (j, &byte) in raw[so..so + 32].iter().enumerate() {
                        row.code[j] = F::from_canonical_u8(byte);
                        row.skip[j] = F::from_canonical_u8(skip);
                        histogram[usize::from(skip) * 256 + usize::from(byte)] += 1;
                        let (next, bit) = jumpdest_transition(skip, byte);
                        row.bitmap[j] = F::from_bool(bit);
                        skip = next;
                    }
                    row.skip[32] = F::from_canonical_u8(skip);
                    if i > 0 {
                        row.incoming = state(
                            step,
                            limbs(src & !7),
                            limbs(dst & !7),
                            [row.src_half, row.dst_half],
                            row.remaining,
                            start,
                        );
                    }
                    if rem > 1 {
                        row.outgoing = state(
                            step,
                            limbs((src + 32) & !7),
                            limbs((dst + 4) & !7),
                            [row.src_half, F::from_bool(!dh)],
                            row.remaining - F::one(),
                            row.skip[32],
                        );
                    }
                }
            }
            for (bin, n) in counts.iter().zip(histogram) {
                if n != 0 {
                    bin.fetch_add(n, Ordering::Relaxed);
                }
            }
            Ok(())
        },
    )?;
    let histogram = counts.into_iter().map(|v| F::from_canonical_u32(v.into_inner())).collect();
    Ok((trace, bytes, dictionary::trace(histogram).into()))
}

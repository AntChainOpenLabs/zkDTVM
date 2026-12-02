//! One row per bounded zero-fill call, with two optional partial-word edges.
use super::*;

const WORDS: usize = 64;

#[derive(AlignedBorrow)]
#[repr(C)]
struct Row<T> {
    active: T,
    step: [T; 2],
    base: Address<T>,
    last: EndAddress<T>,
    last_full: WordAddress<T>,
    alignment: [T; 3],
    end_padding: [T; 3],
    len_minus_one: T,
    merged_edge: T,
    full: [T; WORDS],
    carry: [T; WORDS],
    before: [[T; 4]; 2],
    after: [[T; 2]; 2],
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct WordAddress<T> {
    lo: T,
    hi: T,
}

pub const WIDTH: usize = size_of::<Row<u8>>();
const _: () = assert!(WIDTH == 163);

pub(crate) fn storage_widths() -> Vec<u8> {
    let mut widths = vec![1; WIDTH];
    widths[offset_of!(Row<u8>, step)..offset_of!(Row<u8>, alignment)].fill(2);
    address_widths(&mut widths[offset_of!(Row<u8>, base)..]);
    end_address_widths(&mut widths[offset_of!(Row<u8>, last)..]);
    widths[offset_of!(Row<u8>, after)..].fill(2);
    widths
}

fn weighted<AB: NativeAirBuilder>(flags: &[AB::VarMaybeExt]) -> AB::VarMaybeExt {
    flags.iter().enumerate().map(|(i, flag)| c::<AB>(i as u32 + 1) * flag.clone()).sum()
}

pub fn reserved() -> Vec<RowColumn> {
    (0..WIDTH).map(RowColumn::Main).collect()
}

pub fn precompute<AB: NativeAirBuilder>(b: &mut AB) {
    let main = b.main().to_vec();
    let r: &Row<AB::VarMaybeExt> = main.as_slice().borrow();
    let code = c::<AB>(SyscallCode::MEMSET_ZERO as u32);
    let z = AB::zero_maybe();
    let [lo, hi] = r.base.limbs::<AB>();
    b.retain_request_lookup(
        c::<AB>(relations::Relation::NumericCall as u32),
        [
            r.step[0].clone(),
            r.step[1].clone(),
            code.clone(),
            z.clone(),
            lo.clone() + weighted::<AB>(&r.alignment),
            hi.clone(),
            r.len_minus_one.clone() + AB::one_maybe(),
            z.clone(),
            code,
            z.clone(),
        ],
    );
    range(b, r.len_minus_one.clone(), z);
    r.base.precompute(b);
    r.last.precompute(b);
    bit_range_precompute_lc(b, r.last_full.lo.clone(), c::<AB>(14));
    bit_range_precompute_lc(b, r.last_full.hi.clone(), c::<AB>(15));
    for edge in &r.before {
        for pair in edge.chunks_exact(2) {
            range(b, pair[0].clone(), pair[1].clone());
        }
    }
    let site = c::<AB>(MEMORY_STREAM_WRITE_SITE as u32);
    let left = sum(&r.alignment);
    ram(
        b,
        &r.step,
        site.clone(),
        [lo.clone(), hi.clone()],
        WriteKind::SubWrite,
        limbs::<AB>(&r.before[0]),
        r.after[0].clone(),
    );
    ram(
        b,
        &r.step,
        site.clone() + left.clone() + sum(&r.full),
        r.last.limbs::<AB>(),
        WriteKind::SubWrite,
        limbs::<AB>(&r.before[1]),
        r.after[1].clone(),
    );
    for (i, carry) in r.carry.iter().enumerate() {
        let index = left.clone() + c::<AB>(i as u32);
        let address = [
            lo.clone() + c::<AB>(4) * index.clone() - c::<AB>(65536) * carry.clone(),
            hi.clone() + carry.clone(),
        ];
        ram(
            b,
            &r.step,
            site.clone() + index,
            address,
            WriteKind::FullOverwrite,
            zero::<AB>(),
            zero::<AB>(),
        );
    }
}

pub fn eval<AB: NativeAirBuilder>(b: &mut AB, main: &[AB::VarMaybeExt]) {
    let r: &Row<AB::VarMaybeExt> = main.borrow();
    let one = AB::one_maybe();
    for flag in [&r.active, &r.merged_edge]
        .into_iter()
        .chain(&r.alignment)
        .chain(&r.end_padding)
        .chain(&r.full)
        .chain(&r.carry)
    {
        b.assert_zero(flag.clone() * (flag.clone() - one.clone()));
    }
    for offset in [&r.alignment, &r.end_padding] {
        let aligned = r.active.clone() - sum(offset);
        b.assert_zero(aligned.clone() * (aligned - one.clone()));
    }
    r.base.eval(b, r.active.clone());
    r.last.eval(b, r.active.clone());
    b.assert_zero(r.full[0].clone() * (one.clone() - r.active.clone()));
    for pair in r.full.windows(2) {
        b.assert_zero(pair[1].clone() * (one.clone() - pair[0].clone()));
    }
    let left = sum(&r.alignment);
    let padding = sum(&r.end_padding);
    let right = padding.clone() - r.merged_edge.clone();
    let full = sum(&r.full);
    b.assert_zero(r.merged_edge.clone() * (one.clone() - left.clone()));
    b.assert_zero(r.merged_edge.clone() * (one.clone() - padding));
    b.assert_zero(r.merged_edge.clone() * (right.clone() + full.clone()));
    let words = left.clone() + full.clone() + right;
    b.assert_zero(
        r.active.clone()
            * (c::<AB>(4) * words.clone()
                - r.len_minus_one.clone()
                - one.clone()
                - weighted::<AB>(&r.alignment)
                - weighted::<AB>(&r.end_padding)),
    );
    let base = r.base.index::<AB>();
    b.assert_zero(r.active.clone() * (r.last.index::<AB>() - base.clone() - words + one.clone()));
    b.assert_zero(
        r.full[0].clone()
            * (r.last_full.lo.clone() + c::<AB>(16384) * r.last_full.hi.clone()
                - base
                - left.clone()
                - full
                + one.clone()),
    );

    let mut previous = AB::zero_maybe();
    for i in 0..WORDS {
        let carry = r.carry[i].clone();
        b.assert_zero(previous.clone() * (one.clone() - carry.clone()));
        b.assert_zero(
            (carry.clone() - previous)
                * (r.base.word_lo.clone() + left.clone() + c::<AB>(i as u32) - c::<AB>(16384)),
        );
        let next = r.full.get(i + 1).cloned().unwrap_or_else(AB::zero_maybe);
        b.assert_zero(
            (r.full[i].clone() - next)
                * (r.last_full.hi.clone() - r.base.hi.clone() - carry.clone()),
        );
        previous = carry;
    }
    for edge in 0..2 {
        let after = core::array::from_fn(|byte| {
            let post = sum(&r.end_padding[3 - byte..]);
            let retain = if edge == 0 {
                sum(&r.alignment[byte.min(3)..]) + r.merged_edge.clone() * post
            } else {
                post
            };
            retain * r.before[edge][byte].clone()
        });
        for (output, expected) in r.after[edge].iter().zip(limbs::<AB>(&after)) {
            b.assert_eq(output.clone(), expected);
        }
    }
}

pub fn lookup<AB: NativeAirBuilder>(b: &mut AB, main: &[AB::VarMaybeExt]) {
    let r: &Row<AB::VarMaybeExt> = main.borrow();
    let left = sum(&r.alignment);
    let right = sum(&r.end_padding) - r.merged_edge.clone();
    b.recv(r.active.clone());
    for _ in 0..8 {
        b.send(r.active.clone());
    }
    for _ in 0..2 {
        b.send(r.full[0].clone());
    }
    for edge in [&left, &right] {
        for _ in 0..2 {
            b.send(edge.clone());
        }
    }
    b.send(left);
    b.send(right);
    for full in &r.full {
        b.send(full.clone());
    }
}

pub(crate) fn populate<T: WitnessValue>(
    values: &mut [T],
    event: &Event,
    bytes: &mut impl ByteRecord,
) {
    let span = event_view(event).unwrap();
    let r: &mut Row<T> = values.borrow_mut();
    let base = span.dst & !3;
    let offset = span.dst & 3;
    let padding = (4 - ((offset + span.len) & 3)) & 3;
    let words = covered_words(span.dst, span.len);
    let left = usize::from(offset != 0);
    let merged = words == 1 && left != 0 && padding != 0;
    let right = usize::from(padding != 0 && !merged);
    let full = words - left - right;
    r.active = T::integer(1);
    r.step = [f(event.step & 65535), f(event.step >> 16)];
    if offset != 0 {
        r.alignment[offset as usize - 1] = T::integer(1);
    }
    if padding != 0 {
        r.end_padding[padding as usize - 1] = T::integer(1);
    }
    r.merged_edge = T::flag(merged);
    r.len_minus_one = f(span.len - 1);
    bytes.add_u8_range_check((span.len - 1) as u8, 0);
    fill_address(&mut r.base, base, true, bytes);
    fill_end_address(&mut r.last, base + 4 * (words as u32 - 1), true, bytes);
    if full != 0 {
        let last = base + 4 * ((left + full) as u32 - 1);
        let lo = (last as u16) >> 2;
        let hi = (last >> 16) as u16;
        r.last_full.lo = f(u32::from(lo));
        r.last_full.hi = f(u32::from(hi));
        bytes.add_bit_range_check(lo, 14);
        bytes.add_bit_range_check(hi, 15);
        r.full[..full].fill(T::integer(1));
        for i in 0..WORDS {
            let at = base + 4 * (left + i.min(full - 1)) as u32;
            r.carry[i] = T::flag(at >> 16 != base >> 16);
        }
    }
    for (edge, index, enabled) in [(0, 0, left != 0), (1, words - 1, right != 0)] {
        if !enabled {
            continue;
        }
        let old = span.old[edge];
        let before = old.to_le_bytes();
        bytes.add_u8_range_checks(&before);
        r.before[edge] = before.map(T::byte);
        r.after[edge] = packed(span.overwrite(index, old));
    }
}

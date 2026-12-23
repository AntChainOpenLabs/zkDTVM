//! Each row reverses a 32-byte span and preserves bytes outside the destination span.
use super::*;

#[repr(C)]
#[derive(AlignedBorrow)]
struct FixedReverseRow<T> {
    active: T,
    step: [T; 2],
    src: Side<T>,
    dst: Side<T>,
    full: [T; CELLS],
    payload: [T; BYTES],
    delta: [T; BYTES],
    after: [[T; 4]; CELLS],
}

pub(crate) const WIDTH: usize = size_of::<FixedReverseRow<u8>>();
pub(crate) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let main = main_row(b.main(), WIDTH);
    let r: &FixedReverseRow<_> = main.as_slice().borrow();
    let active = r.active.clone();
    boolean(b, active.clone());
    let src_offset = onehot(b, &r.src.alignment, active.clone());
    let dst_offset = onehot(b, &r.dst.alignment, active.clone());
    let mut src = register::<AB>(r.src.address.cell::<AB>(0));
    let mut dst = register::<AB>(r.dst.address.cell::<AB>(0));
    src[0] += src_offset;
    dst[0] += dst_offset;
    receive(
        b,
        r.step.clone(),
        SyscallCode::REVERSE_COPY32,
        AB::zero_maybe(),
        dst,
        src,
        active.clone(),
    );

    // A 32-byte span covers four cells when aligned and five otherwise.
    for (is_write, side) in [(false, &r.src), (true, &r.dst)] {
        side.address.eval(b, active.clone());
        for i in 0..CELLS {
            let present = side.present[i].clone();
            let expected = if i == CELLS - 1 {
                active.clone() - side.alignment[0].clone()
            } else {
                active.clone()
            };
            b.assert_eq(present.clone(), expected);
            for pair in side.before[i].chunks_exact(2) {
                byte_pair(b, pair[0].clone(), pair[1].clone(), present.clone());
            }
            let address = side.address.cell::<AB>(i);
            let before = packed::<AB>(&side.before[i]);
            if is_write {
                let full = match i {
                    0 => side.alignment[0].clone(),
                    4 => AB::zero_maybe(),
                    _ => active.clone(),
                };
                b.assert_eq(r.full[i].clone(), full);
                for value in &side.before[i] {
                    b.assert_zero(r.full[i].clone() * value.clone());
                }
                let msg = RamEffectTuple {
                    step: r.step.clone(),
                    site: constant::<AB>((REVERSE_WRITE_SITE + i) as u32),
                    address,
                    operation: AB::one_maybe() + r.full[i].clone(),
                    before,
                    after: r.after[i].clone(),
                };
                b.request_lookup(
                    constant::<AB>(Relation::RamEffect as u32),
                    msg.fields(),
                    present,
                    true,
                );
            } else {
                send_cell(
                    b,
                    r.step.clone(),
                    constant::<AB>(i as u32),
                    address,
                    WriteKind::Read,
                    before.clone(),
                    before,
                    present,
                );
            }
        }
    }

    for k in 0..BYTES {
        b.assert_eq(r.payload[k].clone(), span_byte(&r.src, k));
        b.assert_eq(r.delta[k].clone(), r.payload[BYTES - 1 - k].clone() - span_byte(&r.dst, k));
    }
    for i in 0..CELLS {
        let bytes = core::array::from_fn(|lane| {
            let pos = 8 * i + lane;
            r.dst.before[i][lane].clone()
                + r.dst
                    .alignment
                    .iter()
                    .enumerate()
                    .filter_map(|(off, selector)| {
                        pos.checked_sub(off)
                            .and_then(|k| r.delta.get(k))
                            .map(|v| selector.clone() * v.clone())
                    })
                    .sum::<AB::VarMaybeExt>()
        });
        for (v, packed) in r.after[i].iter().zip(packed::<AB>(&bytes)) {
            b.assert_eq(v.clone(), packed);
        }
    }
}

pub(crate) fn storage_widths() -> Vec<u8> {
    let mut widths = vec![1; WIDTH];
    let row: &mut FixedReverseRow<u8> = widths.as_mut_slice().borrow_mut();
    row.step.fill(2);
    for side in [&mut row.src, &mut row.dst] {
        side.address.quotient = 2;
        side.address.upper.fill(2);
    }
    // Differences can be negative. Keep native field storage.
    row.delta.fill(4);
    row.after.fill([2; 4]);
    widths
}

pub(crate) fn fill(main: &mut [F], call: &CopyCall, bytes: &mut ByteCounts) {
    let r: &mut FixedReverseRow<F> = main.borrow_mut();
    r.active = F::one();
    r.step = limbs(u64::from(call.step));
    let src_offset = r.src.fill_address(call.src, bytes);
    let dst_offset = r.dst.fill_address(call.dst, bytes);
    for e in &call.effects {
        let site = usize::from(e.site);
        if site < REVERSE_WRITE_SITE {
            r.src.fill_cell(site, e.before, bytes);
        } else {
            let i = site - REVERSE_WRITE_SITE;
            r.dst.fill_cell(i, e.before, bytes);
            r.full[i] = F::from_bool(e.write_kind == WriteKind::FullOverwrite);
            r.after[i] = limbs(e.after);
        }
    }
    for k in 0..BYTES {
        r.payload[k] = r.src.byte_at(src_offset + k);
    }
    for k in 0..BYTES {
        r.delta[k] = r.payload[BYTES - 1 - k] - r.dst.byte_at(dst_offset + k);
    }
}

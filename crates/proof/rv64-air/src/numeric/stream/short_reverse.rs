//! Short reverse writes four complete cells. The source span can straddle five.
use super::*;
use p3_field::PrimeField32;
use prover_core::engine::working_set::Lease;
use std::sync::Arc;

const N: usize = BYTES - 1;

#[repr(C)]
#[derive(AlignedBorrow)]
struct ShortRow<T> {
    live: [T; N],
    step: [T; 2],
    src: Side<T>,
    dst: BlockAddress<T>,
    payload: [T; N],
    after: [[T; 4]; 4],
}

pub(crate) const WIDTH: usize = size_of::<ShortRow<u8>>();
pub(crate) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let main = main_row(b.main(), WIDTH);
    let row: &ShortRow<_> = main.as_slice().borrow();
    let active = row.live[0].clone();
    boolean(b, active.clone());
    for pair in row.live.windows(2) {
        boolean(b, pair[1].clone());
        b.assert_zero(pair[1].clone() * (AB::one_maybe() - pair[0].clone()));
    }
    let n = row.live.iter().cloned().sum::<AB::VarMaybeExt>();
    let offset = onehot(b, &row.src.alignment, active.clone());
    row.src.address.eval(b, active.clone());
    row.dst.eval(b, active.clone());
    let mut src = register::<AB>(row.src.address.cell::<AB>(0));
    src[0] += offset;
    receive(
        b,
        row.step.clone(),
        SyscallCode::REVERSE_COPY32,
        constant::<AB>(32) - n,
        register::<AB>(row.dst.cell::<AB>(0)),
        src,
        active.clone(),
    );
    for i in 0..CELLS {
        let present = row.src.present[i].clone();
        let expected = if i == 0 {
            active.clone()
        } else {
            row.src
                .alignment
                .iter()
                .enumerate()
                .filter_map(|(off, flag)| {
                    row.live.get(8 * i - off).map(|bit| flag.clone() * bit.clone())
                })
                .sum()
        };
        b.assert_eq(present.clone(), expected);
        for pair in row.src.before[i].chunks_exact(2) {
            byte_pair(b, pair[0].clone(), pair[1].clone(), present.clone());
        }
        let value = packed::<AB>(&row.src.before[i]);
        send_cell(
            b,
            row.step.clone(),
            constant::<AB>(i as u32),
            row.src.address.cell::<AB>(i),
            WriteKind::Read,
            value.clone(),
            value,
            present,
        );
    }
    for (k, byte) in row.payload.iter().enumerate() {
        b.assert_eq(byte.clone(), span_byte(&row.src, k));
    }
    // One selected last source byte. The sum vanishes beyond the short length.
    let last: [_; N] = core::array::from_fn(|j| {
        row.live[j].clone() - row.live.get(j + 1).cloned().unwrap_or_else(AB::zero_maybe)
    });
    let reversed = |k: usize| -> AB::VarMaybeExt {
        (k..N).map(|j| last[j].clone() * row.payload[j - k].clone()).sum()
    };
    for (i, word) in row.after.iter().enumerate() {
        for (j, limb) in word.iter().enumerate() {
            let k = 8 * i + 2 * j;
            b.assert_eq(limb.clone(), reversed(k) + constant::<AB>(256) * reversed(k + 1));
        }
        send_cell(
            b,
            row.step.clone(),
            constant::<AB>((REVERSE_WRITE_SITE + i) as u32),
            row.dst.cell::<AB>(i),
            WriteKind::FullOverwrite,
            core::array::from_fn(|_| AB::zero_maybe()),
            word.clone(),
            active.clone(),
        );
    }
}

pub(crate) fn fill(main: &mut [F], call: &CopyCall, bytes: &mut ByteCounts) {
    let r: &mut ShortRow<F> = main.borrow_mut();
    r.live[..call.len].fill(F::one());
    r.step = limbs(u64::from(call.step));
    r.dst.fill(call.dst, bytes);
    let offset = r.src.fill_address(call.src, bytes);
    for effect in call.effects() {
        let site = usize::from(effect.site);
        if site >= REVERSE_WRITE_SITE {
            r.after[site - REVERSE_WRITE_SITE] = limbs(effect.after);
        } else {
            r.src.fill_cell(site, effect.before, bytes);
        }
    }
    for k in 0..N {
        r.payload[k] = r.src.byte_at(offset + k);
    }
}

pub(crate) fn storage_widths() -> Vec<u8> {
    let mut widths = vec![1u8; WIDTH];
    let layout: &mut ShortRow<u8> = widths.as_mut_slice().borrow_mut();
    layout.step.fill(2);
    layout.src.address.quotient = 2;
    layout.src.address.upper.fill(2);
    layout.dst.block_lo = 2;
    layout.dst.upper.fill(2);
    layout.after.fill([2; 4]);
    widths
}

/// Pack short reverse-copy rows into one- and two-byte columns with a shared zero row.
/// The packed trace retains the optional lease for its storage.
pub fn packed_short_trace(
    calls: &[CopyCall],
    owner: Option<&Arc<Lease>>,
) -> Result<(HostTrace, ByteCounts), &'static str> {
    use prover_core::engine::raw::{val_from_raw, MatrixId, Packed, PackedBytes};
    let stored = calls.len();
    if stored == 0 || stored > (1 << 23) || calls.iter().any(|c| c.kind() != Kind::ShortReverse) {
        return Err("invalid RV64 ShortReverse packed inventory");
    }
    let widths = storage_widths();
    let mut end = 0usize;
    let offsets = widths
        .iter()
        .map(|&width| {
            let w = usize::from(width);
            let offset = end.div_ceil(w) * w;
            end = offset + (stored + 1) * w;
            offset
        })
        .collect::<Vec<_>>();
    let mut data = vec![0; end];
    let mut counts = ByteCounts::default();
    let mut scratch = [F::zero(); WIDTH];
    for (i, call) in calls.iter().enumerate() {
        scratch.fill(F::zero());
        fill(&mut scratch, call, &mut counts);
        for (c, value) in scratch.iter().enumerate() {
            let v = value.as_canonical_u32();
            let w = usize::from(widths[c]);
            let start = offsets[c] + i * w;
            if w == 1 {
                data[start] = u8::try_from(v).map_err(|_| "short reverse u8 field")?;
            } else {
                let v = u16::try_from(v).map_err(|_| "short reverse u16 field")?;
                data[start..start + 2].copy_from_slice(&v.to_ne_bytes());
            }
        }
    }
    Ok((
        HostTrace::Packed(Arc::new(Packed {
            id: MatrixId::fresh(),
            bytes: PackedBytes::Owned(Arc::new(data)),
            widths,
            offsets,
            stored,
            height: stored.next_power_of_two(),
            lease: owner.cloned(),
            decode: val_from_raw,
        })),
        counts,
    ))
}

//! Connect one BLAKE2F call and its RV64 RAM cells to the round trace.
use super::{private_link, Call, MSG_BUS, STATE_BUS};
use crate::bytes::air::u16_range_precompute_lc;
use crate::numeric::*;
use abi::blake2f::{MAX_ROUNDS, MSG_WORDS, STATE_WORDS, TOTAL_WORDS};

#[repr(C)]
#[derive(AlignedBorrow)]
struct Row<T> {
    active: T,
    step: [T; 2],
    address: span::Address<T, { TOTAL_WORDS - 1 }>,
    rounds: T,
    state: [[T; 4]; STATE_WORDS],
    message: [[T; 4]; MSG_WORDS],
    result: [[T; 4]; STATE_WORDS],
}

pub(crate) const WIDTH: usize = size_of::<Row<u8>>();

pub(crate) fn build<AB: NativeAirBuilder>(b: &mut AB) {
    let main = main_row(b.main(), WIDTH);
    let r: &Row<_> = main.as_slice().borrow();
    let active = r.active.clone();
    let zero = AB::zero_maybe();
    span::boolean(b, active.clone());
    r.address.eval(b, active.clone());
    receive(
        b,
        r.step.clone(),
        SyscallCode::BLAKE2B_ROUNDS,
        zero.clone(),
        register::<AB>(r.address.cell::<AB>(0)),
        [r.rounds.clone(), zero.clone(), zero.clone(), zero.clone()],
        active.clone(),
    );
    u16_range_precompute_lc(b, r.rounds.clone() - active.clone());
    b.send(active.clone());
    u16_range_precompute_lc(b, constant::<AB>(MAX_ROUNDS) * active.clone() - r.rounds.clone());
    b.send(active.clone());
    for limb in r.state.iter().chain(&r.message).chain(&r.result).flatten() {
        u16_range_precompute_lc(b, limb.clone());
        b.send(active.clone());
    }
    for (i, (before, after)) in r.state.iter().zip(&r.result).enumerate() {
        send_cell(
            b,
            r.step.clone(),
            constant::<AB>(i as u32),
            r.address.cell::<AB>(i),
            WriteKind::SubWrite,
            before.clone(),
            after.clone(),
            active.clone(),
        );
    }
    for (i, value) in r.message.iter().enumerate() {
        let site = STATE_WORDS + i;
        send_cell(
            b,
            r.step.clone(),
            constant::<AB>(site as u32),
            r.address.cell::<AB>(site),
            WriteKind::Read,
            value.clone(),
            value.clone(),
            active.clone(),
        );
    }
    for (bus, round, words, send) in [
        (STATE_BUS, zero.clone(), &r.state, true),
        (STATE_BUS, r.rounds.clone(), &r.result, false),
        (MSG_BUS, zero, &r.message, true),
        (MSG_BUS, r.rounds.clone(), &r.message, false),
    ] {
        let key = r.step.iter().cloned().chain([round]).chain(words.iter().flatten().cloned());
        private_link(b, bus, key, active.clone(), send);
    }
}

pub(crate) fn trace(
    calls: &[&[Call]],
    collect_bytes: bool,
) -> Result<(HostTrace, Option<ByteCounts>), &'static str> {
    let n = calls.iter().map(|calls| calls.len()).sum::<usize>();
    if n == 0 || n > (1 << super::HEAD_LOG_HEIGHT) {
        return Err("BLAKE2F head source capacity");
    }
    let mut counts = collect_bytes.then(ByteCounts::default);
    let mut noop = super::NoopByteRecord;
    let mut values = vec![F::zero(); n.checked_mul(WIDTH).ok_or("BLAKE2F head trace size")?];
    for (fields, call) in
        values.chunks_exact_mut(WIDTH).zip(calls.iter().flat_map(|calls| calls.iter()))
    {
        let row: &mut Row<F> = fields.borrow_mut();
        if let Some(record) = &mut counts {
            populate(row, call, record);
        } else {
            populate(row, call, &mut noop);
        }
    }
    Ok((
        CompressedMatrix::new(
            RowMajorMatrix::new(values, WIDTH),
            PaddingRow::Zero { width: WIDTH },
            n.next_power_of_two(),
        )
        .into(),
        counts,
    ))
}

fn populate(row: &mut Row<F>, call: &Call, record: &mut impl ByteRecord) {
    row.active = F::one();
    row.step = limbs(u64::from(call.step));
    row.address.fill(call.ptr, record);
    row.rounds = F::from_canonical_u32(call.rounds);
    record.add_u16_range_check((call.rounds - 1) as u16);
    record.add_u16_range_check((MAX_ROUNDS - call.rounds) as u16);
    for (values, word) in row
        .state
        .iter_mut()
        .chain(&mut row.message)
        .chain(&mut row.result)
        .zip(call.state.iter().chain(&call.message).chain(&call.result))
    {
        *values = limbs(*word);
        for i in 0..4 {
            record.add_u16_range_check((word >> (16 * i)) as u16);
        }
    }
}

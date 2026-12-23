//! Both shift layouts bind their byte ranges to the same RAM cell format.
use super::*;
use crate::precompiles::direct::fixed256::aligned::shift::{self as math, short as short_math};

pub(super) fn width(kind: Kind) -> usize {
    size_of::<Header<u8>>()
        + 4
        + match kind {
            Kind::ShortShift => size_of::<short_math::Math<u8>>(),
            _ => size_of::<math::Math<u8>>(),
        }
}

pub(super) fn build<AB: NativeAirBuilder<F = F>>(b: &mut AB, kind: Kind) {
    let row = b.main().to_vec();
    let (head, body) = row.split_at(size_of::<Header<u8>>());
    let h: &Header<_> = head.borrow();
    let (argument, rest) = body.split_at(4);
    let arg: [_; 4] = core::array::from_fn(|i| argument[i].clone());
    let active = h.active.clone();
    let upper = arg[1..].iter().cloned().sum();
    let (modes, shifts, input, output): (&[_; 5], Vec<_>, &[_; 32], Vec<_>) =
        if kind == Kind::ShortShift {
            let m: &short_math::Math<_> = rest.borrow();
            short_math::eval_math(b, m, active.clone(), arg[0].clone(), upper);
            (
                &m.modes,
                m.shift.iter().flatten().cloned().collect(),
                &m.input,
                m.output.iter().flatten().cloned().collect(),
            )
        } else {
            let m: &math::Math<_> = rest.borrow();
            math::byte_keys(b, m);
            let memory = active.clone() - math::scalar(m);
            for _ in 0..16 {
                b.send(memory.clone());
            }
            for _ in 0..34 {
                b.send(active.clone());
            }
            math::eval_math(b, m, active.clone(), arg[0].clone(), upper);
            let out = m.output.to_vec();
            (&m.modes, m.shift_input.to_vec(), &m.input, out)
        };
    let op = modes
        .iter()
        .enumerate()
        .map(|(i, v)| constant::<AB>(i as u32) * v.clone())
        .sum::<AB::VarMaybeExt>();
    let memory = active.clone() - modes[3].clone() - modes[4].clone();
    h.bind(b, constant::<AB>(Shift256::Left as u32) + op, AB::zero_maybe(), arg, memory.clone());
    for i in 0..4 {
        let source = core::array::from_fn(|j| shifts[i * 4 + j].clone());
        send_cell(
            b,
            h.step.clone(),
            constant::<AB>(i as u32),
            h.src.cell::<AB>(i),
            WriteKind::Read,
            source.clone(),
            source,
            memory.clone(),
        );
        send_cell(
            b,
            h.step.clone(),
            constant::<AB>(4 + i as u32),
            h.dst.cell::<AB>(i),
            WriteKind::SubWrite,
            packed::<AB>(input, i),
            core::array::from_fn(|j| output[i * 4 + j].clone()),
            active.clone(),
        );
    }
}

pub(super) fn full_widths(rest: &mut [u8]) {
    let (argument, body) = rest.split_at_mut(4);
    argument.fill(2);
    let m: &mut math::Math<u8> = body.borrow_mut();
    m.high_inverse = 4;
    m.shift_input.fill(2);
    m.output.fill(2);
}

pub(super) fn short_widths(rest: &mut [u8]) {
    let (argument, math) = rest.split_at_mut(4);
    argument.fill(2);
    let m: &mut short_math::Math<u8> = math.borrow_mut();
    m.inverse = 4;
    m.shift.fill([2; 2]);
    m.output.fill([2; 2]);
}

pub(super) fn fill(main: &mut [F], call: &Call, bytes: &mut ByteCounts) {
    let (prefix, rest) = main.split_at_mut(size_of::<Header<u8>>());
    let h: &mut Header<F> = prefix.borrow_mut();
    let (arg, rest) = rest.split_at_mut(4);
    let op = Shift256::from_code(call.code as u32).expect("fixed shift");
    h.fill(call, !op.scalar(), bytes);
    arg.copy_from_slice(&limbs::<4>(call.src));
    let [shift, input] = call.words.as_chunks::<8>().0 else { unreachable!("fixed shift inputs") };
    if call.kind == Kind::ShortShift {
        short_math::fill_math(rest.borrow_mut(), op, call.src, shift, input, bytes);
    } else {
        math::fill_math(rest.borrow_mut(), op, call.src, shift, input, bytes);
    }
}

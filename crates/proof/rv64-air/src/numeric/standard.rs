//! Constraint specification
//! The CPU request binds the operation and its register arguments.
//! The memory adapter resolves 48-bit addresses and pairs consecutive
//! 32-bit words in 64-bit cells. The arithmetic constraints consume these
//! words in the original limb order.

use super::{constant, limbs, register, span};
use crate::{numeric::*, precompiles::ram::RamBindings, ram::CellEffect, relations::Relation};
use ::protocol::bus::{BusTuple, EffectTuple, RamEffectTuple};
use core::{borrow::Borrow, mem::size_of};
use derive::AlignedBorrow;
use p3_matrix::{dense::RowMajorMatrix, Matrix};
use prover_core::engine::raw::HostTrace;
use prover_core::engine::trace::{CompressedMatrix, PaddingRow};
use rv64::byte::ByteCounts;
mod cells;
pub(in crate::numeric) use cells::Segment;
const CALL_METADATA: [usize; 3] = [0, 1, 2];

include!("standard_writer.rs");

#[cfg(test)]
#[test]
fn wide_quotient_and_zero_modulus() {
    let dst = 0x1_0000_fffcu64;
    let src = 0x2_0000_fffcu64;
    for modulus in [0u32, 1] {
        let x = [0u32, 0, 0, 0, 1, 0, 0, 0];
        let mut y = [0u32; 16];
        y[..8].copy_from_slice(&x);
        y[8] = modulus;
        let mut cells = std::collections::BTreeMap::new();
        for (base, words) in [(dst, &x[..]), (src, &y[..])] {
            for (i, &word) in words.iter().enumerate() {
                let ptr = base + 4 * i as u64;
                *cells.entry(ptr & !7).or_insert(0u64) |= u64::from(word) << (8 * (ptr & 4));
            }
        }
        let call = || {
            Call::from_execution(65537, SyscallCode::UINT256_MUL, 0, dst, src, None, &[0; 8], |p| {
                cells.get(&p).copied().unwrap_or(0)
            })
            .unwrap()
        };
        let a = call();
        assert_eq!(a.words, [&x[..], &y[..], &[0; 8]].concat());
        for effect in a.effects().iter().filter(|e| e.address >= (dst & !7) && e.address < dst + 32)
        {
            assert_eq!(effect.before, cells[&effect.address]);
            assert_eq!(effect.after, 0);
        }
        let (q, r) = ::curves::uint256::mul_div_rem(&x, &x, y[8..].try_into().unwrap());
        assert_eq!(q[if modulus == 1 { 4 } else { 0 }], 1);
        assert_eq!(r, [0; 8]);
        let (HostTrace::Compressed(t), _) = trace(Kind::Uint256, &[a, call(), call()]).unwrap()
        else {
            panic!()
        };
        use p3_field::AbstractExtensionField;
        use prover_core::{
            ir::program::{Known, Source},
            Challenge as E, Chip,
        };
        let chip = Chip::<_, F>::new_terminal(NumericAir::Kernel(Kernel(Kind::Uint256)));
        let p = chip.terminal_program();
        let valid = |row: &[F]| {
            let mut v = Vec::new();
            p.evaluate(
                |s| match s {
                    Source::Main(i) => E::from_base(row[i]),
                    _ => unreachable!(),
                },
                |k| match k {
                    Known::BetaPower(i) => E::from_canonical_u32(17).exp_u64(i as u64),
                    _ => E::two(),
                },
                &mut v,
            );
            p.gates.iter().all(|&g| v[g] == E::zero())
        };
        for row in t.main.values.chunks_exact(p.main_width) {
            assert!(valid(row));
            if modulus == 1 {
                let mut bad = row.to_vec();
                bad[crate::precompiles::uint256::HIGH_QUOTIENT] += F::one();
                assert!(!valid(&bad));
            }
        }
        assert!(valid(&t.cached_padding_row));
    }
}

#[derive(AlignedBorrow)]
#[repr(C)]
struct Pointer<T> {
    limbs: [T; 3],
    high_half: T,
}

fn pointer_count(kind: Kind) -> usize {
    match kind {
        Kind::U256 => 4,
        k if k.single_argument() => 1,
        _ => 2,
    }
}

pub fn width(kind: Kind) -> usize {
    kind.raw_width()
        + pointer_count(kind) * size_of::<Pointer<u8>>()
        + kind.layout().segments.iter().map(Segment::width).sum::<usize>()
}

pub(crate) fn build<AB: NativeAirBuilder<F = F>>(b: &mut AB, kind: Kind) {
    let layout = kind.layout();
    let cols = b.main().to_vec();
    let (raw, binding) = cols.split_at(kind.raw_width());
    let (ptrs, aux) = binding.split_at(pointer_count(kind) * size_of::<Pointer<u8>>());
    let ptrs = ptrs
        .chunks_exact(size_of::<Pointer<u8>>())
        .map(|p| -> &Pointer<_> { p.borrow() })
        .collect::<Vec<_>>();
    let [active, lo, hi] = CALL_METADATA.map(|i| raw[i].clone());
    let step = [lo, hi];
    span::boolean(b, active.clone());
    for p in &ptrs {
        b.assert_zero(p.high_half.clone() * (p.high_half.clone() - active.clone()));
    }
    let mut words: Vec<_> = (0..layout.evaluator_sites.len()).map(|_| None).collect();
    let check_before = kind.check_ram_before_bytes();
    let mut ram = RamBindings::<AB>::new(&mut words, &layout.evaluator_sites, check_before);
    let id = numerical_air!(kind, air => air.precompute_lc(b, raw, &mut ram));
    let code = id + constant::<AB>(256);
    let arithmetic = ram.arithmetic;
    let words = words.into_iter().map(|w| w.expect("unbound operand")).collect::<Vec<_>>();
    let weights = cells::retain_cells(b, kind, &ptrs, aux, &words, &step, &active);
    let reg = |i: usize| register::<AB>(ptrs[i].limbs.clone());
    let zero = AB::zero_maybe;
    let rhs = if ptrs.len() > 1 { reg(1) } else { core::array::from_fn(|_| zero()) };
    b.retain_request_lookup(
        constant::<AB>(Relation::NumericCall as u32),
        EffectTuple::rv64(step.clone(), code.clone(), reg(0), rhs, [code, zero(), zero(), zero()])
            .fields(),
    );
    if kind == Kind::U256 {
        let mut payload: [_; 13] = core::array::from_fn(|_| zero());
        payload[..4].clone_from_slice(&reg(2));
        payload[4..8].clone_from_slice(&reg(3));
        b.retain_request_lookup(
            constant::<AB>(Relation::U256ExtraCall as u32),
            EffectTuple { step, payload }.fields(),
        );
    }
    for v in arithmetic {
        b.retain_precomputed(v);
    }
    let projection = numerical_air!(kind, air => air.projection_columns());
    let reserved = b.project_columns(projection);
    let row = reserved.row_slice(0);
    numerical_air!(kind, air => air.lookup(b,&row,check_before));
    for weight in weights {
        b.send(weight);
    }
    for _ in 0..if kind == Kind::U256 { 2 } else { 1 } {
        b.recv(active.clone());
    }
    let computed = b.precomputed();
    let values = computed.row_slice(0);
    numerical_air!(kind, air => air.eval(b,&row,&values));
}

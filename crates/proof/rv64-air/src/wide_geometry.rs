use crate::{hash, numeric};
use p3_field::{AbstractExtensionField, AbstractField};
use prover_core::{engine::raw::HostTrace, ir::program::Source, Challenge as E, Chip, Val as F};

#[test]
fn execution_chip_layouts_compile() {
    macro_rules! compile {
        ($air:expr) => {
            Chip::<_, F>::new_terminal($air);
        };
    }
    use crate::{alu, cpu, ram};
    compile!(cpu::Air::default());
    compile!(cpu::Air { full: true, ..Default::default() });
    compile!(alu::bitwise::Air::default());
    compile!(alu::shift::Air::default());
    compile!(alu::mul::Air { log_capacity: 21 });
    compile!(alu::divrem::Air::default());
    compile!(ram::Air::default());
    compile!(ram::Air { origin: true, ..Default::default() });
    for kind in numeric::Kind::ALL {
        for air in numeric::NumericAir::all(kind) {
            compile!(air);
        }
    }
    for kind in hash::Kind::ALL {
        for controller in [false, true] {
            compile!(hash::HashAir(hash::Kernel { kind, controller }));
        }
    }
}

#[test]
fn wide_cpu_residuals() {
    use crate::cpu::{
        self, full_columns,
        witness::{Fact, MainFact},
    };
    use prover_core::ir::program::Known;
    use rv64::{semantics::decoded::load, Inst, Opcode::*};
    for full in [false, true] {
        let chip = Chip::<_, F>::new_terminal(cpu::Air { full, ..Default::default() });
        let p = chip.terminal_program();
        let mut v = Vec::new();
        let mut run = |pc, instruction, reads, after, memory_before| {
            let fact = MainFact { instruction, pc, step: 65535, reads, after, memory_before };
            let raw = Fact::Main(fact).main_row::<F>(full, &mut Vec::new()).unwrap();
            let mut row =
                if full { full_columns(&raw).to_vec() } else { cpu::tail_columns(&raw).to_vec() };
            let mut check = |row: &[F]| {
                p.evaluate(
                    |s| match s {
                        Source::Main(c) => E::from_base(row[c]),
                        _ => unreachable!(),
                    },
                    |k| match k {
                        Known::First | Known::Last => E::zero(),
                        _ => E::two(),
                    },
                    &mut v,
                );
                p.gates.iter().position(|&g| v[g] != E::zero())
            };
            assert_eq!(check(&row), None, "{fact:?}");
            for i in (47..51).chain([5]) {
                row[i] += F::one();
                assert!(check(&row).is_some(), "{fact:?} after limb {i}");
                row[i] -= F::one();
            }
        };
        let data = [
            0u64,
            1,
            65536,
            1 << 32,
            1 << 48,
            0x7fff_ffff_ffff_ffff,
            0x8000_1234_ffff_abcd,
            u64::MAX,
        ];
        for a in data {
            for b in data {
                for (op, out) in [
                    (ADD, a.wrapping_add(b)),
                    (SUB, a.wrapping_sub(b)),
                    (ADDW, a.wrapping_add(b) as i32 as u64),
                    (SUBW, a.wrapping_sub(b) as i32 as u64),
                    (SLT, ((a as i64) < (b as i64)) as u64),
                    (SLTU, (a < b) as u64),
                ] {
                    run(0x20_0800, Inst::new(op, 3, 6, 7, false, false), [a, b, 0], out, None);
                    run(0x20_0800, Inst::new(op, 0, 6, 7, false, false), [a, b, 0], 0, None);
                }
                for op in [BEQ, BNE, BLT, BGE, BLTU, BGEU] {
                    run(0x20_0800, Inst::new(op, 3, 6, 8, false, true), [a, 0, b], b, None);
                }
            }
        }
        for (op, size) in [
            (LB, 1),
            (LBU, 1),
            (LH, 2),
            (LHU, 2),
            (LW, 4),
            (LWU, 4),
            (LD, 8),
            (SB, 1),
            (SH, 2),
            (SW, 4),
            (SD, 8),
        ] {
            for offset in (0..8).step_by(size) {
                let base = 0x1_ffff_fff8;
                let old = 0xff00_0011_2233_aabb;
                let mem = 0x89ab_cdef_0123_4567;
                let addr = base + offset as u64;
                let out = if matches!(op, SB | SH | SW | SD) {
                    old
                } else {
                    load(op, addr, mem).unwrap()
                };
                run(
                    0x20_0800,
                    Inst::new(op, 3, 6, offset, false, true),
                    [base, 0, old],
                    out,
                    Some(mem),
                );
            }
        }
        run(0x20_0800, Inst::new(JAL, 3, 8, 0, true, true), [0; 3], 0x20_0804, None);
        run(0x20_0800, Inst::new(JALR, 3, 6, 4, false, true), [0x20_0801, 0, 0], 0x20_0804, None);
        run(
            0x9000_0000,
            Inst::new(AUIPC, 3, 0x7000_0000, 0x7000_0000, true, true),
            [0; 3],
            1 << 32,
            None,
        );
        run(0xffff_fffc, Inst::new(JAL, 3, -4i32 as u32, 0, true, true), [0; 3], 1 << 32, None);
        run(0xffff_fffc, Inst::new(JALR, 3, 6, 0, false, true), [0xffff_fff9, 0, 0], 1 << 32, None);
    }
}
fn physical(full: bool, i: usize) -> usize {
    if !full {
        return i;
    }
    (0..crate::cpu::FULL_WIDTH).find(|&col| crate::cpu::full_source(col) == i).unwrap()
}
#[test]
fn comparison_inverse_and_arithmetic_carry() {
    use crate::cpu::{
        self, full_columns,
        witness::{Fact, MainFact},
        Row,
    };
    use core::mem::offset_of;
    use prover_core::ir::program::Known;
    use rv64::{Inst, Opcode::*};
    let s = offset_of!(Row<u8>, scratch);
    let e = offset_of!(Row<u8>, effect);
    for full in [false, true] {
        let chip = Chip::<_, F>::new_terminal(cpu::Air { full, ..Default::default() });
        let p = chip.terminal_program();
        let mut v = Vec::new();
        let mut run = |op, a, b, after, bad: &[usize], free: &[usize]| {
            let fact = MainFact {
                instruction: Inst::new(op, 3, 6, 7, false, false),
                pc: 0x20_0800,
                step: 65535,
                reads: [a, b, 0],
                after,
                memory_before: None,
            };
            let raw = Fact::Main(fact).main_row::<F>(full, &mut Vec::new()).unwrap();
            let mut row =
                if full { full_columns(&raw).to_vec() } else { cpu::tail_columns(&raw).to_vec() };
            let mut valid = |row: &[F]| {
                p.evaluate(
                    |src| match src {
                        Source::Main(i) => E::from_base(row[i]),
                        _ => unreachable!(),
                    },
                    |k| match k {
                        Known::First | Known::Last => E::zero(),
                        _ => E::two(),
                    },
                    &mut v,
                );
                p.gates.iter().all(|&g| v[g] == E::zero())
            };
            assert!(valid(&row));
            for &i in bad.iter().chain(free) {
                let j = physical(full, i);
                row[j] += F::two();
                assert_eq!(valid(&row), free.contains(&i), "{fact:?} index {i} full {full}");
                row[j] -= F::two();
            }
        };
        for limb in 0..4 {
            run(
                SLTU,
                0,
                1u64 << (16 * limb),
                1,
                &[s + limb, e, s + 4, s + 5, s + 6, e + 5, e + 6, e + 11],
                &[],
            );
        }
        run(SUB, 0, 1, u64::MAX, &[s, s + 1, s + 2, s + 3], &[]);
        run(SUBW, 1u64 << 48, 1, u64::MAX, &[s, s + 1, s + 4], &[s + 2, s + 3]);
        run(ADDW, 0x7fff_ffff, 1, 0xffff_ffff_8000_0000, &[s, s + 1, s + 4], &[s + 2, s + 3]);
    }
}
#[test]
fn rom_rejects_store_outside_memory() {
    use crate::cpu::{
        self, full_columns,
        rom::RomRow,
        witness::{Fact, MainFact},
        Row,
    };
    use core::borrow::BorrowMut;
    use prover_core::ir::program::Known;
    use rv64::{Inst, Opcode::*};
    let pc = 0x20_0800;
    for full in [false, true] {
        let chip = Chip::<_, F>::new_terminal(cpu::Air { full, ..Default::default() });
        let p = chip.terminal_program();
        let l = &p.lookups[0];
        let mut v = Vec::new();
        let mut request = |raw| {
            let row =
                if full { full_columns(&raw).to_vec() } else { cpu::tail_columns(&raw).to_vec() };
            p.evaluate(
                |s| match s {
                    Source::Main(i) => E::from_base(row[i]),
                    _ => unreachable!(),
                },
                |k| match k {
                    Known::First | Known::Last => E::zero(),
                    Known::BetaPower(i) => E::from_canonical_u32(37).exp_u64(i as u64),
                    _ => E::two(),
                },
                &mut v,
            );
            (v[l.denominator], v[l.multiplicity])
        };
        for op in [SB, SH, SW, SD] {
            let instruction = Inst::new(op, 3, 6, 0, false, true);
            let dict = RomRow::new(pc, instruction).unwrap().preprocessed::<F>();
            let fact = MainFact {
                instruction,
                pc,
                step: 65535,
                reads: [0x1_ffff_fff8, 0, 7],
                after: 7,
                memory_before: Some(8),
            };
            let mut raw = Fact::Main(fact).main_row::<F>(full, &mut Vec::new()).unwrap();
            let (valid_key, m) = request(raw);
            assert_ne!(m, E::zero());
            let row: &mut Row<F> = raw.as_mut_slice().borrow_mut();
            assert_eq!(&dict[1..], &row.rom_fields());
            if op == SB {
                assert_eq!(
                    (row.is_store, row.is_mem, row.is_ext),
                    (F::zero(), F::zero(), F::one())
                );
                assert_eq!(
                    row.ext_bus,
                    F::from_canonical_u32(crate::relations::Relation::ByteMem as u32)
                );
                row.is_ext = F::zero();
            } else {
                assert_eq!((row.is_store, row.is_mem), (F::one(), F::one()));
                row.is_mem = F::zero();
            }
            assert_ne!(&dict[1..], &row.rom_fields());
            let (bad_key, bad_m) = request(raw);
            assert_eq!(bad_m, m);
            assert_ne!(bad_key, valid_key);
        }
    }
}
#[test]
fn call_effect_offsets() {
    use crate::cpu::{self, ecall_main, full_columns, witness::Fact};
    use prover_core::ir::program::Known;
    use rv64::syscalls::SyscallCode::*;
    let pc = 0x20_0800;
    let args = [0x123_4567_89ab, 0xfedc_ba98_7654_3210];
    for full in [false, true] {
        let chip = Chip::<_, F>::new_terminal(cpu::Air { full, ..Default::default() });
        let p = chip.terminal_program();
        let mut v = Vec::new();
        let mut check = |raw, numeric: bool| {
            let mut row =
                if full { full_columns(&raw).to_vec() } else { cpu::tail_columns(&raw).to_vec() };
            let mut valid = |row: &[F]| {
                p.evaluate(
                    |s| match s {
                        Source::Main(c) => E::from_base(row[c]),
                        _ => unreachable!(),
                    },
                    |k| match k {
                        Known::First | Known::Last => E::zero(),
                        _ => E::two(),
                    },
                    &mut v,
                );
                p.gates.iter().all(|&g| v[g] == E::zero())
            };
            assert!(valid(&row));
            for i in 75..89 {
                let j = physical(full, i);
                row[j] += F::two();
                assert!(!valid(&row), "effect or selector {i}");
                row[j] -= F::two();
            }
            if numeric {
                for i in 0..4 {
                    row[47 + i] += F::one();
                    row[physical(full, 85 + i)] += F::one();
                    assert!(!valid(&row), "x5 {i}");
                    row[47 + i] -= F::one();
                    row[physical(full, 85 + i)] -= F::one();
                }
            }
        };
        for code in [HALT, HINT_LEN, UINT256_MUL, U256XU2048_MUL] {
            if full && code == U256XU2048_MUL {
                continue;
            }
            let val = code as u64;
            let r = ecall_main::<F>(
                pc,
                65535,
                val,
                if code == HALT { [0; 2] } else { args },
                if code == HINT_LEN { 42 } else { val },
                &mut Vec::new(),
            )
            .unwrap();
            check(r, val >> 8 == 1);
        }
        if !full {
            check(
                Fact::U256Micro { pc, step: 65535, values: args }
                    .main_row(false, &mut Vec::new())
                    .unwrap(),
                false,
            );
        }
    }
}

#[test]
fn ram_compiled() {
    use crate::ram::*;
    use p3_field::{AbstractExtensionField, AbstractField};
    use prover_core::{
        ir::program::{Known, Source},
        Challenge as E, Chip, Val as F,
    };
    for origin in [false, true] {
        let chip = Chip::<_, F>::new_terminal(Air { origin, ..Air::default() });
        let p = chip.terminal_program();
        if origin {
            continue;
        }
        let start = access::INITIAL_CUT;
        let addr = (1u64 << 47) + 32;
        let val = 0x8000_ffff_1234_fedc;
        let first = CutState {
            addr,
            after: val,
            step: 65535,
            site: 255,
            has_prev: true,
            accessed: true,
            upper: 1,
            ..Default::default()
        };
        let event = |step, site, before, after, write_kind| {
            AccessFact::Later(CellEffect { address: addr, step, site, before, after, write_kind })
        };
        let facts = [
            AccessFact::First(first),
            event(65536, 0, val, val, WriteKind::Read),
            event(65536, 1, val, val - 1, WriteKind::SubWrite),
            event(65536, 2, 0, 1, WriteKind::FullOverwrite),
        ];
        let mut v = Vec::new();
        for n in 1..=4 {
            let rec = Record::access(&facts[..n], start).unwrap();
            let row = &rec.main.main.values[..p.main_width];
            let mut check = |row: &[F]| {
                p.evaluate(
                    |s| match s {
                        Source::Main(c) => E::from_base(row[c]),
                        _ => unreachable!(),
                    },
                    |k| match k {
                        Known::Public(i) => E::from_base(rec.public[i]),
                        Known::First | Known::Last => E::one(),
                        _ => E::two(),
                    },
                    &mut v,
                );
                p.gates.iter().all(|&i| v[i] == E::zero())
            };
            assert!(check(row));
            // Change an interior padded state, leaving both public endpoints alone.
            for slot in n + 1..4 {
                for limb in access::CLOCK {
                    let mut bad = row.to_vec();
                    bad[slot * access::CUT + limb] += F::one();
                    assert!(!check(&bad), "padded clock {n} {slot} {limb}");
                }
            }
            for slot in n..4 {
                for field in [3, 4] {
                    let mut bad = row.to_vec();
                    bad[50 + 9 * slot + field] += F::one();
                    assert!(!check(&bad), "padded q/delta {n} {slot} {field}");
                }
            }
            for i in 0..4 {
                for j in 0..4 {
                    let mut bad = row.to_vec();
                    bad[50 + i * 9 + 5 + j] += F::one();
                    assert!(!check(&bad), "before {n} {i} {j}");
                }
            }
            for i in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 86] {
                let mut bad = row.to_vec();
                bad[i] += F::one();
                assert!(!check(&bad), "endpoint {n} {i}");
            }
        }
    }
}

#[test]
fn ram_first_chain() {
    use crate::ram::*;
    use prover_core::ir::program::Known;
    use std::sync::atomic::Ordering;
    let base = 0x1_ffff_fff0u64;
    let gap = ImageEntry { is_gap: true, lower: base - 8, upper: base + 32, value: 0 };
    let fixed = ImageEntry {
        is_gap: false,
        lower: base + 32,
        upper: base + 32,
        value: 0x8020_5555_aaaa_1234,
    };
    let origin = |address, entry, image_reuse, effect| OriginFact::First {
        init: RowFact::Init { address, entry, image_reuse },
        effect,
    };
    let first = origin(base, gap, false, RowFact::Import { address: base, step: 65535, value: 7 });
    let second = origin(
        base + 16,
        gap,
        true,
        RowFact::Access(CellEffect {
            address: base + 16,
            step: 9,
            site: 0,
            write_kind: WriteKind::FullOverwrite,
            before: 0,
            after: 55,
        }),
    );
    let third = origin(
        base + 32,
        fixed,
        false,
        RowFact::Access(CellEffect {
            address: base + 32,
            step: 11,
            site: 0,
            write_kind: WriteKind::Read,
            before: fixed.value,
            after: fixed.value,
        }),
    );
    let mut o = CutState::default();
    let mut a = access::INITIAL_CUT;
    let mut keys = Vec::new();
    let mut cuts = vec![a];
    let evaluate = |origin, rec: &Record, bad: &[usize]| {
        let chip = Chip::<_, F>::new_terminal(Air { origin, ..Air::default() });
        let p = chip.terminal_program();
        let mut v = Vec::new();
        let mut row = rec.main.main.values[..p.main_width].to_vec();
        let mut check = |r: &[F]| {
            p.evaluate(
                |s| match s {
                    Source::Main(i) => E::from_base(r[i]),
                    _ => unreachable!(),
                },
                |k| match k {
                    Known::Public(i) => E::from_base(rec.public[i]),
                    Known::First | Known::Last => E::one(),
                    Known::BetaPower(i) => E::from_canonical_u32(37).exp_u64(i as u64),
                    _ => E::two(),
                },
                &mut v,
            );
            let l = &p.lookups[if origin { 2 } else { 0 }];
            (p.gates.iter().all(|&g| v[g] == E::zero()), v[l.denominator], v[l.multiplicity])
        };
        let (ok, key, m) = check(&row);
        assert!(ok);
        for &i in bad {
            row[i] += F::one();
            assert!(!check(&row).0, "origin={origin} col={i}");
            row[i] -= F::one();
        }
        (key, m)
    };
    for (i, fact) in [first, second, OriginFact::GapExit, third].into_iter().enumerate() {
        let rec = Record::origin(&[fact], o).unwrap();
        let mut bad = vec![10, 42];
        if i != 2 {
            bad.extend(31..35);
        }
        if i == 0 {
            bad.push(43);
        }
        let (k, m) = evaluate(true, &rec, &bad);
        o = rec.end;
        if i == 2 {
            assert_eq!(m, E::zero());
            continue;
        }
        assert_eq!(m, E::one());
        let mut sorted = Record::access(&[AccessFact::First(o)], a).unwrap();
        assert!(sorted.bytes.atomic_bins().iter().all(|n| n.load(Ordering::Relaxed) == 0));
        let (got, count) = evaluate(false, &sorted, &[53, 54, 55, 56, 57, 58]);
        assert_eq!((got, count), (k, m));
        keys.push(k);
        a = sorted.end;
        cuts.push(a);
    }
    // Restart a shard from each incorrect predecessor. Its local row can
    // satisfy the gates, but no emitted RamFirst key may match it.
    for &next in &cuts[1..] {
        for &prev in &cuts {
            if (prev.addr, next.addr) == (0, base)
                || (prev.addr, next.addr) == (base, base + 16)
                || (prev.addr, next.addr) == (base + 16, base + 32)
            {
                continue;
            }
            let rec = Record::access(&[AccessFact::First(next)], prev).unwrap();
            let (key, _) = evaluate(false, &rec, &[]);
            assert!(!keys.contains(&key));
        }
    }
}

#[test]
fn arithmetic() {
    use crate::alu::{mul, shift};
    use p3_field::{AbstractExtensionField, AbstractField};
    use prover_core::{ir::program::Source, Challenge as E, Chip, Val as F};
    use rv64::Opcode::*;
    let data = [0u64, u64::MAX, 0x80000000ffffffff, 0x7fff12348000abcd];
    macro_rules! validate {
        ($air:expr,$rows:expr,$answers:expr,$offset:expr,$stride:expr) => {{
            let chip = Chip::<_, F>::new_terminal($air);
            let p = chip.terminal_program();
            let mut v = Vec::new();
            let mut check = |row: &[F]| {
                p.evaluate(
                    |s| match s {
                        Source::Main(c) => E::from_base(row[c]),
                        _ => unreachable!(),
                    },
                    |_| E::two(),
                    &mut v,
                );
                p.gates.iter().all(|&i| v[i] == E::zero())
            };
            let rows = &$rows.main.main.values;
            assert_eq!(rows.len() / p.main_width * 4, $answers.len());
            for (r, row) in rows.chunks_exact(p.main_width).enumerate() {
                assert!(check(row), "row {r}");
                for l in 0..4 {
                    let ans = $answers[4 * r + l];
                    for j in 0..4 {
                        let k = $offset + l * $stride + j;
                        assert_eq!(row[k], F::from_canonical_u16((ans >> (j * 16)) as u16));
                        let mut corrupt = row.to_vec();
                        corrupt[k] += F::one();
                        assert!(!check(&corrupt), "r={r} l={l} j={j}");
                    }
                }
            }
        }};
    }
    let mut facts = Vec::new();
    let mut ans = Vec::new();
    for op in [MUL, MULH, MULHU, MULHSU, MULW] {
        for a in data {
            for b in data {
                facts.push(mul::Fact::new(70000, op, a, b).unwrap());
                ans.push(match op {
                    MUL => a.wrapping_mul(b),
                    MULH => ((a as i64 as i128 * b as i64 as i128) >> 64) as u64,
                    MULHU => ((a as u128 * b as u128) >> 64) as u64,
                    MULHSU => ((a as i64 as i128 * b as i128) >> 64) as u64,
                    MULW => a.wrapping_mul(b) as i32 as u64,
                    _ => unreachable!(),
                });
            }
        }
    }
    let m = mul::Record::trace(&[&facts]).unwrap();
    validate!(mul::Air { log_capacity: 21 }, m, ans, 23, 41);
    let mut rows = Vec::new();
    ans.clear();
    for op in [SLL, SRL, SRA, SLLW, SRLW, SRAW] {
        for n in 0..64 {
            rows.push(data.map(|a| {
                ans.push(match op {
                    SLL => a << n,
                    SRL => a >> n,
                    SRA => ((a as i64) >> n) as u64,
                    SLLW => ((a as i32) << (n & 31)) as u64,
                    SRLW => ((a as u32) >> (n & 31)) as i32 as u64,
                    SRAW => ((a as i32) >> (n & 31)) as u64,
                    _ => unreachable!(),
                });
                Some(shift::Fact::new(90000, op, a, 0x8000000000000000 | n).unwrap())
            }));
        }
    }
    let s = shift::Record::trace(&rows).unwrap();
    validate!(
        shift::Air::default(),
        s,
        ans,
        core::mem::size_of::<shift::Head<u8>>() + core::mem::offset_of!(shift::Lane<u8>, result),
        core::mem::size_of::<shift::Lane<u8>>()
    );
}

#[test]
fn wide_division() {
    use crate::alu::divrem::*;
    use core::mem::offset_of;
    use rv64::Opcode::*;
    let mut expected = Vec::new();
    let mut facts = Vec::new();
    let data =
        [0u64, 1, 7, u64::MAX, 1 << 63, 1 << 31, 0x8000_ffff_ffff_ffff, 0x1234_5678_0000_0000];
    for op in OPCODES {
        for x in data {
            for y in data {
                facts.push(Fact::new(65536, op, x, y).unwrap());
                let result = match op {
                    DIV => {
                        if y == 0 {
                            u64::MAX
                        } else {
                            (x as i64).wrapping_div(y as i64) as u64
                        }
                    }
                    REM => {
                        if y == 0 {
                            x
                        } else {
                            (x as i64).wrapping_rem(y as i64) as u64
                        }
                    }
                    DIVU => x.checked_div(y).unwrap_or(u64::MAX),
                    REMU => x.checked_rem(y).unwrap_or(x),
                    DIVW => {
                        if y as i32 == 0 {
                            u64::MAX
                        } else {
                            (x as i32).wrapping_div(y as i32) as u64
                        }
                    }
                    REMW => {
                        if y as i32 == 0 {
                            x as i32 as u64
                        } else {
                            (x as i32).wrapping_rem(y as i32) as u64
                        }
                    }
                    DIVUW => (x as u32).checked_div(y as u32).unwrap_or(u32::MAX) as i32 as u64,
                    REMUW => (x as u32).checked_rem(y as u32).unwrap_or(x as u32) as i32 as u64,
                    _ => unreachable!(),
                };
                expected.push(result);
            }
        }
    }
    let rec = Record::trace(&[&facts]).unwrap();
    let chip = Chip::<_, F>::new_terminal(Air::default());
    let p = chip.terminal_program();
    let mut v = Vec::new();
    let mut check = |row: &[F]| {
        p.evaluate(
            |s| match s {
                Source::Main(i) => E::from_base(row[i]),
                _ => unreachable!(),
            },
            |_| E::two(),
            &mut v,
        );
        p.gates.iter().all(|&g| v[g] == E::zero())
    };
    for (n, row) in rec.main.main.values.chunks_exact(p.main_width).enumerate() {
        assert!(check(row), "{n}");
        let mut bad = row.to_vec();
        for j in 0..4 {
            let k = offset_of!(Row<u8>, result) + j;
            assert_eq!(row[k], F::from_canonical_u16((expected[n] >> (16 * j)) as u16));
            bad[k] += F::one();
            assert!(!check(&bad), "{n} {j}");
            bad[k] -= F::one();
        }
    }
}

#[test]
fn fixed_wide_residuals() {
    use crate::numeric::{fixed, Kernel, Kind, NumericAir};
    use rv64::syscalls::SyscallCode::*;
    let dst = 0x1_ffff_ffc0u64;
    let src = 0x2_0010_0000u64;
    let mut pools = std::collections::BTreeMap::new();
    let mut push = |call: fixed::Call| pools.entry(call.kind()).or_insert_with(Vec::new).push(call);
    for op in [UINT256_SHL, UINT256_SHR, UINT256_SAR, UINT256_SHL_IMM, UINT256_SHR_IMM] {
        for amount in (0..=256u64).chain([65536, 1 << 32, 1 << 48, u64::MAX]) {
            let arg = if matches!(op, UINT256_SHL_IMM | UINT256_SHR_IMM) { amount } else { src };
            push(
                fixed::Call::new(65536, op, 0, dst, arg, |p| {
                    if p == src {
                        amount
                    } else if p > src {
                        0
                    } else {
                        0x8fff_00aa_1234_abcd ^ p
                    }
                })
                .unwrap(),
            );
        }
    }
    for op in [
        UINT256_ADD,
        UINT256_REVERSE_SUB,
        UINT256_LT,
        UINT256_GT,
        UINT256_SLT,
        UINT256_SGT,
        UINT256_DIVREM,
        UINT256_ADDMOD,
    ] {
        for x in [2u64, 1 << 63, u64::MAX] {
            for y in [1u64, 1 << 63, u64::MAX] {
                for imm in 0..=if op == UINT256_DIVREM { 4 } else { 0 } {
                    push(
                        fixed::Call::new(65536, op, imm, dst, src, |p| if p < src { x } else { y })
                            .unwrap(),
                    );
                }
            }
        }
    }
    for (kind, calls) in pools {
        let chip = Chip::<_, F>::new_terminal(NumericAir::Kernel(Kernel(kind)));
        let p = chip.terminal_program();
        let (HostTrace::Compressed(t), _) = fixed::trace(kind, &calls).unwrap() else { panic!() };
        let mut v = Vec::new();
        let mut check = |r: &[F]| {
            p.evaluate(
                |s| match s {
                    Source::Main(i) => E::from_base(r[i]),
                    _ => unreachable!(),
                },
                |_| E::two(),
                &mut v,
            );
            p.gates.iter().position(|&g| v[g] != E::zero())
        };
        for (i, row) in t.main.values.chunks_exact(p.main_width).enumerate() {
            assert_eq!(check(row), None, "{kind:?} {i}");
            if matches!(kind, Kind::Shift256 | Kind::ShortShift) {
                let mut bad = row.to_vec();
                let j = p.main_width - 16 + i % 16;
                bad[j] += F::one();
                assert!(check(&bad).is_some());
            }
        }
        assert_eq!(check(&vec![F::zero(); p.main_width]), None);
    }
}

#[test]
fn rlp_modes() {
    use crate::numeric::{rlp, Kernel, Kind, NumericAir};
    let descriptor = 0x1_ffff_fff8;
    let node = 0x2_0010_0007;
    let mut calls = Vec::new();
    for wide in [0, 1] {
        for offset in (0..8).step_by(if wide == 0 { 2 } else { 4 }) {
            for end in [0, 16, 17, 18, 49, 65536] {
                calls.push(
                    rlp::Call::new(65536, wide, descriptor, 0x3_0000_0000 + offset, |p| {
                        if p == descriptor {
                            node
                        } else if p == descriptor + 8 {
                            end << 32
                        } else if p == node - 7 && end == 49 {
                            0xa080_8080_8080_8080
                        } else {
                            0x8080_8080_8080_8080
                        }
                    })
                    .unwrap(),
                );
            }
        }
    }
    let chip = Chip::<_, F>::new_terminal(NumericAir::Kernel(Kernel(Kind::RlpBranchScan)));
    let p = chip.terminal_program();
    let (HostTrace::Compressed(t), _) = rlp::trace(&calls).unwrap() else { panic!() };
    let mut v = Vec::new();
    for (i, row) in t.main.values.chunks_exact(p.main_width).enumerate() {
        p.evaluate(
            |s| match s {
                Source::Main(j) => E::from_base(row[j]),
                _ => unreachable!(),
            },
            |_| E::two(),
            &mut v,
        );
        assert_eq!(p.gates.iter().position(|&g| v[g] != E::zero()), None, "RLP {i}");
    }
}

#[test]
fn wide_sha() {
    for kind in [hash::Kind::ShaExtend, hash::Kind::ShaCompress] {
        for base in [0x1_ffff_fff8u64, 0x1_ffff_fffc] {
            let state = if kind == hash::Kind::ShaExtend { 0 } else { base + 0x10000 };
            let call = hash::sha256::Call::new(0x10001, kind.code(), 0, base, state, |p| {
                p.wrapping_mul(0xf102abcf1234567)
            })
            .unwrap();
            let calls = [call];
            for controller in [false, true] {
                let k = hash::Kernel { kind, controller };
                let chip = Chip::<_, F>::new_terminal(hash::HashAir(k));
                let p = chip.terminal_program();
                let (HostTrace::Compressed(t), Some(_)) =
                    hash::sha256::trace_chunks(k, &[&calls], true).unwrap()
                else {
                    panic!()
                };
                let (HostTrace::Compressed(rebuilt), None) =
                    hash::sha256::trace_chunks(k, &[&calls], false).unwrap()
                else {
                    panic!()
                };
                assert_eq!(t.total_height, rebuilt.total_height);
                assert_eq!(t.main.width, rebuilt.main.width);
                assert_eq!(t.main.values, rebuilt.main.values);
                let mut v = Vec::new();
                for (i, row) in t.main.values.chunks_exact(p.main_width).enumerate() {
                    p.evaluate(
                        |s| match s {
                            Source::Main(c) => E::from_base(row[c]),
                            _ => unreachable!(),
                        },
                        |_| E::two(),
                        &mut v,
                    );
                    for (g, &root) in p.gates.iter().enumerate() {
                        assert_eq!(
                            v[root],
                            E::zero(),
                            "{kind:?} {controller} {base} row {i} gate {g}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn shift_limbs_and_ranges() {
    use crate::alu::shift::*;
    use core::mem::{offset_of, size_of};
    use p3_field::PrimeField32;
    use prover_core::ir::program::Known;
    use rv64::Opcode::*;
    let chip = Chip::<_, F>::new_terminal(Air::default());
    let p = chip.terminal_program();
    assert_eq!(
        (p.main_width, p.gate_degree(), p.lookups.len(), p.native_request_poles()),
        (139, 3, 48, 48)
    );
    assert_eq!(p.request_byte_sends_by_class(), [32, 0, 44, 0, 0]);
    let inputs = [0x8000_0000_7fff_ffffu64, 0xffff_0001_8000_8000, 0x7fff_ffff_ffff_ffff, 0];
    let mut groups = Vec::new();
    for (slot, op) in [SLL, SRL, SRA, SLLW, SRLW, SRAW].into_iter().enumerate() {
        for n in 0..64 {
            let row = core::array::from_fn(|i| {
                (i < 1 + n % 4).then(|| {
                    Fact::new(
                        (slot * 65536 + n * 4 + i) as u32,
                        op,
                        inputs[i],
                        0xffff_ffff_ffff_ffc0 | n as u64,
                    )
                    .unwrap()
                })
            });
            groups.push(row);
        }
    }
    let first = groups[0][0];
    assert!(Record::trace(&[[None; 4]]).is_err());
    assert!(Record::trace(&[[first, None, first, None]]).is_err());
    assert!(Record::trace(&[[first, groups[1][0], None, None]]).is_err());
    let rec = Record::trace(&groups).unwrap();
    let raw = &rec.main.main.values;
    let eval = |row: &[F], power: usize| {
        let mut v = Vec::new();
        p.evaluate(
            |src| match src {
                Source::Main(i) => E::from_base(row[i]),
                _ => unreachable!(),
            },
            |k| match k {
                Known::BetaPower(i) if i == power => E::one(),
                _ => E::zero(),
            },
            &mut v,
        );
        v
    };
    let valid = |row: &[F]| {
        let v = eval(row, 0);
        p.gates.iter().all(|&i| v[i] == E::zero())
    };
    assert!(valid(&vec![F::zero(); WIDTH]));
    let mut bins = std::collections::BTreeMap::<usize, usize>::new();
    for (idx, row) in raw.chunks_exact(WIDTH).enumerate() {
        assert!(valid(row));
        let v = eval(row, 0);
        let fields: Vec<_> = (2..=6).map(|i| eval(row, i)).collect();
        for (j, l) in p.lookups.iter().enumerate() {
            let active = groups[idx][j / 12].is_some();
            assert_eq!(v[l.multiplicity], E::from_bool(active));
            if j % 12 == 0 || !active {
                continue;
            }
            let read = |k: usize| {
                let x = fields[k][l.denominator] - v[l.denominator];
                let z: F = x.as_base_slice()[0];
                assert_eq!(x, E::from_base(z));
                z.as_canonical_u32() as usize
            };
            let (opcode, x, bits) = (read(0), read(1), read(3));
            assert_eq!((read(2), read(4)), (0, 0));
            let key = match opcode {
                6 => {
                    assert!(bits < 16 && x < (1 << bits));
                    (1 << bits) + x
                }
                7 => {
                    assert!(bits == 0 && x < 65536);
                    x
                }
                _ => panic!("invalid range opcode"),
            };
            *bins.entry(rv64::byte::BYTE_STRIDE * key + opcode).or_default() += 1;
        }
        let mut bad = row.to_vec();
        bad[idx % 17] += F::one();
        assert!(!valid(&bad));
    }
    rec.bytes.visit_counts(|i, n| assert_eq!(bins.remove(&i), Some(n)));
    assert!(bins.is_empty());
    // A forged high quotient wraps 65025 * 32768 modulo KoalaBear.
    // Keep the returned word valid by using a discarded top limb of SLL.
    let f = Fact::new(1, SLL, 32767u64 << 48, 1).unwrap();
    let mut fake = Record::trace(&[[Some(f), None, None, None]]).unwrap().main.main.values;
    let start = size_of::<Head<u8>>();
    fake[start + offset_of!(Lane<u8>, quotient) + 3] = F::from_canonical_u32(65025);
    fake[start + offset_of!(Lane<u8>, remainder) + 3] = F::zero();
    fake[start + offset_of!(Lane<u8>, result) + 3] = F::zero();
    assert!(valid(&fake));
    let q = p.lookups[10].denominator;
    let z = eval(&fake, 0)[q];
    assert_eq!(eval(&fake, 2)[q] - z, E::from_canonical_u32(6));
    assert_eq!(eval(&fake, 3)[q] - z, E::from_canonical_u32(65025));
    assert_eq!(eval(&fake, 5)[q] - z, E::one());
}

#[test]
fn bitwise_transport_and_authenticated_opcode() {
    use crate::{
        alu::bitwise as bw,
        cpu::{
            self, full_columns,
            witness::{Fact, MainFact},
        },
    };
    use prover_core::ir::program::Known;
    use rv64::{Inst, Opcode::*};
    let chip = Chip::<_, F>::new_terminal(bw::Air::default());
    let p = chip.terminal_program();
    assert_eq!((p.main_width, p.gate_degree(), p.lookups.len()), (112, 2, 36));
    let mut facts = Vec::new();
    let mut bins = std::collections::BTreeMap::<usize, usize>::new();
    for i in 0..1027u64 {
        let op = [AND, OR, XOR][i as usize % 3];
        let a = 0x9e3779b97f4a7c15u64.wrapping_mul(i);
        let b = 0x9a3404d8e8bd212du64 ^ (i << 32) ^ i;
        let f = bw::Fact::new(65532 + i as u32, op, a, b).unwrap();
        assert_eq!(f.device_record().slot, i as u32 % 3);
        for (x, y) in a.to_le_bytes().into_iter().zip(b.to_le_bytes()) {
            *bins
                .entry((x as usize * 256 + y as usize) * rv64::byte::BYTE_STRIDE + i as usize % 3)
                .or_default() += 1;
        }
        facts.push(f);
    }
    assert!(bw::Fact::new(0, SLL, 0, 0).is_err());
    let rec =
        bw::Record::trace(&[&facts[..1], &facts[1..17], &facts[17..1022], &facts[1022..]]).unwrap();
    rec.bytes.visit_counts(|i, n| assert_eq!(bins.remove(&i), Some(n)));
    assert!(bins.is_empty());
    let raw = &rec.main.main.values;
    let eval = |row: &[F], power: usize| {
        let mut v = Vec::new();
        p.evaluate(
            |s| match s {
                Source::Main(i) => E::from_base(row[i]),
                _ => unreachable!(),
            },
            |k| match k {
                Known::BetaPower(i) if i == power => E::one(),
                _ => E::zero(),
            },
            &mut v,
        );
        v
    };
    for (r, row) in raw.chunks_exact(112).enumerate() {
        let v = eval(row, 0);
        assert!(p.gates.iter().all(|&k| v[k] == E::zero()));
        for lane in 0..4 {
            let i = r * 4 + lane;
            for l in &p.lookups[lane * 9..lane * 9 + 9] {
                assert_eq!(v[l.multiplicity], E::from_bool(i < facts.len()));
            }
            let Some(f) = facts.get(i) else { continue };
            let x = f.device_record();
            let z = match i % 3 {
                0 => x.left & x.right,
                1 => x.left | x.right,
                _ => x.left ^ x.right,
            };
            assert_eq!(
                &row[lane * 28 + 4..lane * 28 + 12],
                &z.to_le_bytes().map(F::from_canonical_u8)
            );
        }
    }
    let mut pad = vec![F::zero(); 112];
    pad[3] = F::one();
    let v = eval(&pad, 0);
    assert!(p.gates.iter().any(|&k| v[k] != E::zero()));
    // Compare all coefficients of the actual 15-field request and receiver.
    let mut allowed = Vec::new();
    for full in [false, true] {
        let cpu = Chip::<_, F>::new_terminal(cpu::Air { full, ..Default::default() });
        let prog = cpu.terminal_program();
        for (i, op) in [AND, OR, XOR].into_iter().enumerate() {
            let x = facts[i].device_record();
            let after = match i {
                0 => x.left & x.right,
                1 => x.left | x.right,
                _ => x.left ^ x.right,
            };
            let fact = MainFact {
                instruction: Inst::new(op, 3, 6, 7, false, false),
                pc: 0x20_0800,
                step: x.step,
                reads: [x.left, x.right, 0],
                after,
                memory_before: None,
            };
            let cpu_row = Fact::Main(fact).main_row::<F>(full, &mut Vec::new()).unwrap();
            let row = if full {
                full_columns(&cpu_row).to_vec()
            } else {
                cpu::tail_columns(&cpu_row).to_vec()
            };
            for power in 0..=17 {
                let mut v = Vec::new();
                prog.evaluate(
                    |s| match s {
                        Source::Main(k) => E::from_base(row[k]),
                        _ => unreachable!(),
                    },
                    |k| match k {
                        Known::BetaPower(i) if i == power => E::one(),
                        Known::IndexLimb { high, .. } => {
                            E::from_canonical_u32(if high { x.step >> 16 } else { x.step & 65535 })
                        }
                        _ => E::zero(),
                    },
                    &mut v,
                );
                let q = &prog.lookups[1];
                assert_eq!(v[q.multiplicity], E::one());
                let sent = v[q.denominator];
                assert_eq!(sent, eval(&raw[..112], power)[p.lookups[9 * i].denominator]);
                if power == 4 {
                    allowed.push(sent);
                }
            }
        }
    }
    let mut bad = raw[..112].to_vec();
    for op in [3, 4, 6, 7, 16, 255, 0x7f000000] {
        bad[3] = F::from_canonical_u32(op);
        let v = eval(&bad, 4);
        assert!(p.gates.iter().all(|&k| v[k] == E::zero()));
        assert!(!allowed.contains(&v[p.lookups[0].denominator]));
    }
}

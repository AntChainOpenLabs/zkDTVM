mod common;
use common::{eval, relation_sites};
use p3_field::AbstractField;
use protocol::interaction::native_request::Relation;
use prover_core::{
    protocol::{Challenge as E, Val as F},
    Chip,
};
use rv64::{byte::ByteCounts, Inst, Opcode};
use rv64_air::{
    alu::wide_high as h,
    cpu::{
        self, full_columns,
        witness::{Fact, MainFact},
    },
};
#[test]
fn compiled_high_range_and_interactions() {
    let cpu = Chip::<_, F>::new_terminal(cpu::Air { full: true, ..Default::default() });
    let tail = Chip::<_, F>::new_terminal(cpu::Air::default());
    let high = Chip::<_, F>::new_terminal(h::Air);
    let p = cpu.terminal_program();
    let t = tail.terminal_program();
    let q = high.terminal_program();
    assert_eq!((p.main_width, t.main_width, q.main_width), (80, 104, 40));
    assert_eq!((p.lookups.len(), t.lookups.len(), q.lookups.len()), (4, 7, 24));
    assert_eq!(
        (p.request_byte_sends(), t.request_byte_sends(), q.request_byte_sends()),
        (2, 5, 16)
    );
    assert_eq!(relation_sites(q, Relation::WideHigh), 8);
    for (op, a, b, dst, ib, ic) in [
        (Opcode::ADD, 0xffffffffu64, 1u64, 0, false, false),
        (Opcode::SUB, 0, 1, 0, false, false),
        (Opcode::ADD, 0, 0xffff_ffff_8000_0000, 5, true, true),
        (Opcode::ADD, 0, u64::MAX, 5, false, true),
        (Opcode::ADD, u64::MAX, 1, 5, false, false),
        (Opcode::SUB, 0, 1, 5, false, false),
        (Opcode::ADDW, 0x7fffffff, 1, 5, false, false),
        (Opcode::SUBW, 0, 1, 0, false, false),
    ] {
        let wide = matches!(op, Opcode::ADD | Opcode::SUB) && !ib;
        let r = if matches!(op, Opcode::SUB | Opcode::SUBW) {
            a.wrapping_sub(b)
        } else {
            a.wrapping_add(b)
        };
        for step in [1, 65535, 65536, 0x7f00_0000] {
            let fact = Fact::Main(MainFact {
                instruction: Inst::new(
                    op,
                    dst,
                    if ib { 0 } else { 1 },
                    if ic { b as u32 } else { 2 },
                    ib,
                    ic,
                ),
                pc: 0x200800,
                step,
                reads: [a, b, 0],
                after: if dst == 0 {
                    0
                } else if wide {
                    r
                } else {
                    r as i32 as u64
                },
                memory_before: None,
            });
            let row = fact.main_row::<F>(true, &mut ByteCounts::default()).unwrap();
            let full = full_columns(&row);
            let tail_row = fact.main_row::<F>(false, &mut ByteCounts::default()).unwrap();
            for beta in [3, 11, 43] {
                let v = eval(p, &full, step, beta);
                assert!(p.gates.iter().all(|i| v[*i] == E::zero()), "bad cpu {op:?}");
                assert_eq!(v[p.lookups[1].multiplicity], E::from_bool(wide));
                let tail = eval(t, &cpu::tail_columns(&tail_row), step, beta);
                assert_eq!(tail[t.lookups[1].multiplicity], E::zero());
                for j in [4, 5] {
                    assert_eq!(tail[t.lookups[j].multiplicity], E::from_bool(wide));
                }
                if !wide {
                    continue;
                }
                let mut lookups = Vec::new();
                let actual = h::lane(u64::from(step) | (r & 0xffff_ffff_0000_0000), &mut lookups);
                assert_eq!(lookups.len(), 2);
                assert_eq!([lookups[0].a1, lookups[1].a1], [(r >> 32) as u16, (r >> 48) as u16]);
                for j in 0..8 {
                    let mut recv = [F::zero(); h::WIDTH];
                    for (k, x) in
                        [1, step & 65535, step >> 16, (r >> 32) as u32 & 65535, (r >> 48) as u32]
                            .into_iter()
                            .enumerate()
                    {
                        recv[5 * j + k] = F::from_canonical_u32(x)
                    }
                    assert_eq!(actual, recv[5 * j..5 * j + 5]);
                    let w = eval(q, &recv, step, beta);
                    assert!(q.gates.iter().all(|i| w[*i] == E::zero()));
                    for (i, l) in q.lookups.iter().enumerate() {
                        assert_eq!(w[l.multiplicity], E::from_bool(i / 3 == j));
                        assert_eq!(l.send, i % 3 != 0);
                    }
                    let msg = q.lookups[j * 3].denominator;
                    assert_eq!(w[msg], v[p.lookups[1].denominator]);
                    for k in 0..2 {
                        assert_eq!(
                            w[q.lookups[j * 3 + 1 + k].denominator],
                            tail[t.lookups[4 + k].denominator]
                        );
                    }
                    for k in 0..5 {
                        let mut bad = recv;
                        bad[5 * j + k] += F::one();
                        let u = eval(q, &bad, step, beta);
                        if k == 0 {
                            assert!(q.gates.iter().any(|i| u[*i] != E::zero()))
                        } else {
                            assert_ne!(u[msg], w[msg]);
                        }
                    }
                    let mut bad = full;
                    bad[10] += F::one();
                    assert_ne!(eval(p, &bad, step, beta)[p.lookups[1].denominator], w[msg]);
                }
            }
        }
    }
}

#[test]
fn certified_addi_copies() {
    use rv64::semantics::decoded::{copy_wide, static_wide_result};
    use rv64_air::cpu::{rom::RomRow, tail_columns, Row};
    use std::borrow::Borrow;
    for other in [
        Inst::new(Opcode::ADD, 0, 1, 0, false, true),
        Inst::new(Opcode::ADD, 1, 0, 0, false, true),
        Inst::new(Opcode::ADD, 1, 1, 0, false, false),
        Inst::new(Opcode::ADD, 1, 1, 1, false, true),
        Inst::new(Opcode::ADD, 1, 0, 0, true, true),
        Inst::new(Opcode::ADDW, 1, 1, 0, false, true),
        Inst::new(Opcode::SUB, 1, 1, 0, false, false),
    ] {
        assert!(!copy_wide(other));
    }
    for full in [true, false] {
        let chip = Chip::<_, F>::new_terminal(cpu::Air { full, ..Default::default() });
        let program = chip.terminal_program();
        assert_eq!(program.gate_degree(), 3);
        let pc = 0x20_0800;
        let step = 65535;
        for rd in 1..32 {
            for rs in 1..32 {
                let instruction = Inst::new(Opcode::ADD, rd, rs, 0, false, true);
                assert!(copy_wide(instruction));
                assert_eq!(static_wide_result(instruction), None);
                let rom = RomRow::new(pc, instruction).unwrap();
                let device = rom.device_record();
                assert_eq!((device.b, device.c, device.target), (0, 0, pc / 4 + 1));
                assert_eq!(device.ports, (32 + rs) | ((32 + u32::from(rd)) << 12));
                assert_eq!(device.flags, (1 << 15) | (1 << 2));
                let lhs = [0, u64::MAX, 0x8000_0001_0002_0003, 0x7fff_ffff_8000_0000]
                    [(rd as usize + rs as usize) & 3];
                let old = if u32::from(rd) == rs { lhs } else { !lhs };
                let fact = Fact::Main(MainFact {
                    instruction,
                    pc,
                    step,
                    reads: [lhs, 0, old],
                    after: lhs,
                    memory_before: None,
                });
                let mut bytes = Vec::new();
                let raw = fact.main_row::<F>(full, &mut bytes).unwrap();
                assert_eq!(bytes.len(), usize::from(!full));
                let row: &Row<F> = raw.as_slice().borrow();
                assert_eq!(&rom.preprocessed::<F>()[1..], &row.rom_fields());
                assert_eq!(row.registers.reads[0].word, row.registers.after);
                assert_eq!(row.registers.reads[1].word, [F::zero(); 4]);
                let mut data =
                    if full { full_columns(&raw).to_vec() } else { tail_columns(&raw).to_vec() };
                let v = eval(program, &data, step, 43);
                assert!(program.gates.iter().all(|&g| v[g] == E::zero()));
                assert_eq!(data[60], F::zero());
                for site in &program.lookups[1..if full { 4 } else { 6 }] {
                    assert_eq!(v[site.multiplicity], E::zero());
                }
                for c in [5, 18, 19, 20, 21, 47, 48, 49, 50] {
                    data[c] += F::one();
                    let bad = eval(program, &data, step, 43);
                    assert!(program.gates.iter().any(|&g| bad[g] != E::zero()));
                    data[c] -= F::one();
                }
            }
        }
    }
}

#[test]
fn authenticated_constants() {
    use rv64::semantics::decoded::static_wide_result as fixed;
    use rv64_air::cpu::{rom::RomRow, Row};
    use std::borrow::{Borrow, BorrowMut};
    let main = Chip::<_, F>::new_terminal(cpu::Air { full: true, ..Default::default() });
    let tail = Chip::<_, F>::new_terminal(cpu::Air::default());
    let pc = 0x200800;
    let step = 65536;
    for rd in [0, 1, 5] {
        for (op, b, c, ib, ic, value, ans) in [
            (Opcode::ADD, 0, 0x8000_0000, true, true, 0, 0xffff_ffff_8000_0000u64),
            (Opcode::ADD, 0, 0x7fff_f000, true, true, 0, 0x7fff_f000),
            (Opcode::ADD, 0, 0xffff_ffff, false, true, 0, u64::MAX),
            (Opcode::ADD, 0, 0x7ff, false, true, 0, 0x7ff),
            (Opcode::SUB, 1, 1, false, false, 0x8000_0001_dead_beefu64, 0),
            (Opcode::SUB, 0, 0, false, false, 0, 0),
        ] {
            let inst = Inst::new(op, rd, b, c, ib, ic);
            assert_eq!(fixed(inst), Some(ans));
            let rom = RomRow::new(pc, inst).unwrap();
            let device = rom.device_record();
            assert_eq!((device.b, device.target), (ans, pc / 4 + 1));
            assert_eq!((device.flags >> 2) & 1, 1);
            assert_eq!(device.flags >> 15, u32::from(rd != 0));
            let canonical = op == Opcode::SUB && rd != 0 && b != 0;
            assert_eq!(
                device.ports,
                (if ib || canonical { 0 } else { 32 + b })
                    | ((if ic { 0 } else { 32 + c }) << 6)
                    | (u32::from(rd) + 32) << 12
            );
            let old = if rd == 1 {
                value
            } else if rd == 0 {
                0
            } else {
                13
            };
            let fact = Fact::Main(MainFact {
                instruction: inst,
                pc,
                step,
                reads: [value, value, old],
                after: if rd == 0 { 0 } else { ans },
                memory_before: None,
            });
            for full in [false, true] {
                let mut a = fact.main_row::<F>(full, &mut ByteCounts::default()).unwrap();
                let row: &Row<F> = a.as_slice().borrow();
                assert_eq!(&rom.preprocessed::<F>()[1..], &row.rom_fields());
                let pg = if full { main.terminal_program() } else { tail.terminal_program() };
                let project = |x: &[_; 104]| {
                    if full {
                        full_columns(x).to_vec()
                    } else {
                        cpu::tail_columns(x).to_vec()
                    }
                };
                let v = eval(pg, &project(&a), step, 11);
                assert!(pg.gates.iter().all(|&j| v[j] == E::zero()));
                for i in 1..if full { 4 } else { 6 } {
                    assert_eq!(v[pg.lookups[i].multiplicity], E::zero());
                }
                let row: &mut Row<F> = a.as_mut_slice().borrow_mut();
                row.registers.after[0] += F::one();
                let bad = eval(pg, &project(&a), step, 11);
                assert!(pg.gates.iter().any(|&j| bad[j] != E::zero()));
                let row: &mut Row<F> = a.as_mut_slice().borrow_mut();
                row.registers.after[0] -= F::one();
                row.next_pc += F::from_canonical_u32(4);
                let bad = eval(pg, &project(&a), step, 11);
                assert!(pg.gates.iter().any(|&j| bad[j] != E::zero()));
            }
        }
    }
    for i in [
        Inst::new(Opcode::ADD, 2, 1, 0, false, true),
        Inst::new(Opcode::ADD, 2, 1, 0, false, false),
        Inst::new(Opcode::SUB, 2, 1, 3, false, false),
        Inst::new(Opcode::ADDW, 2, 0, 1, false, true),
        Inst::new(Opcode::SUBW, 2, 1, 1, false, false),
        Inst::new(Opcode::ADD, 2, 1, 2, true, true),
    ] {
        assert_eq!(fixed(i), None);
    }
}

mod common;
use common::{eval, relation_sites};
use p3_field::AbstractField;
use protocol::interaction::native_request::Relation;
use prover_core::{
    protocol::{Challenge as E, Val as F},
    Chip,
};
use rv64::{Inst, Opcode};
use rv64_air::alu::byte_mem as m;
use rv64_air::cpu::{
    self, full_columns,
    witness::{Fact, MainFact},
};

fn lane(tag: u32, step: u32, addr: u64, before: u64, reg: u64, off: i16) -> [F; 36] {
    let mut r = [F::zero(); 36];
    let limb = |v: u64, i: usize| F::from_canonical_u16((v >> (16 * i)) as u16);
    let b = addr.wrapping_sub(off as u64);
    let q = (addr & 7) as usize;
    let old = (before >> (q * 8)) as u8;
    let byte = if tag == 3 { reg as u8 } else { old };
    let after = (before & !(255u64 << (q * 8))) | ((byte as u64) << (q * 8));
    r[tag as usize - 1] = F::one();
    r[3] = limb(step.into(), 0);
    r[4] = limb(step.into(), 1);
    r[9] = limb(off as u64, 0);
    r[10] = F::from_bool(off < 0);
    for i in 0..4 {
        r[5 + i] = limb(b, i);
        r[11 + i] = limb(reg, i);
        let mask = u64::MAX >> (48 - 16 * i);
        r[15 + i] = F::from_bool(b & mask > mask - (off as u64 & mask));
        if i < 3 {
            r[19 + i] = F::from_bool(q & (1 << i) != 0);
        }
        r[23 + i] = limb(before, i);
        r[27 + i] = limb(after, i);
    }
    r[22] = r[20] * r[21];
    for i in 0..2 {
        r[31 + i] = F::from_canonical_u8((before >> (8 * ((q & !1) + i))) as u8);
    }
    r[33] = F::from_bool(tag != 3 && old >= 128);
    r[34] = F::from_canonical_u8(byte);
    if tag == 3 {
        r[35] = F::from_canonical_u8((reg >> 8) as u8);
    }
    r
}

#[test]
fn byte_mem_layout() {
    let recv = Chip::<_, F>::new_terminal(m::Air);
    let p = recv.terminal_program();
    assert_eq!(
        (
            p.main_width,
            p.lookups.len(),
            p.request_byte_sends(),
            relation_sites(p, Relation::ByteMem)
        ),
        (72, 8, 4, 2)
    );
    assert_eq!(p.gates.len(), 58);
    assert!(p.gate_degree() <= 3);
}

#[test]
fn binding() {
    let recv = Chip::<_, F>::new_terminal(m::Air);
    let p = recv.terminal_program();
    for full in [false, true] {
        let cpu = Chip::<_, F>::new_terminal(cpu::Air { full, ..Default::default() });
        let t = cpu.terminal_program();
        for step in [65535, 65536] {
            for tag in 1..=3 {
                for q in 0..8 {
                    for before in [0u64, 0x80ff_7f01_0011_fedc, u64::MAX] {
                        let addr: u64 = 0x1_0000_0000 + q;
                        let off: i16 = if step == 65535 { -2048 } else { 2047 };
                        let base = addr.wrapping_sub(off as u64);
                        let old = if tag == 2 { 0 } else { 0x5612_80a5_4321_12ab };
                        let reg = if tag == 1 { (before >> (8 * q)) as i8 as u64 } else { old };
                        let op = if tag == 3 { Opcode::SB } else { Opcode::LB };
                        let fact = Fact::Main(MainFact {
                            instruction: Inst::new(
                                op,
                                if tag == 2 { 0 } else { 3 },
                                6,
                                off as u32,
                                false,
                                true,
                            ),
                            pc: 0x200800,
                            step,
                            reads: [base, 0, old],
                            after: reg,
                            memory_before: Some(before),
                        });
                        let mut bytes = vec![];
                        let raw = fact.main_row::<F>(full, &mut bytes).unwrap();
                        let row = if full { full_columns(&raw).to_vec() } else { raw.to_vec() };
                        assert_eq!(bytes.len(), if full { 0 } else { 1 });
                        let cpuv = eval(t, &row, step, 11);
                        assert!(t.gates.iter().all(|i| cpuv[*i] == E::zero()));
                        let header =
                            u64::from(step) | (u64::from(tag) << 32) | ((off as u64) << 48);
                        let mut lookups = Vec::new();
                        let actual = m::lane([header, base, reg, before], &mut lookups).unwrap();
                        assert_eq!(actual, lane(tag, step, addr, before, reg, off));
                        assert_eq!(lookups.len(), 2);
                        assert_eq!(lookups[0].opcode, rv64::ByteOpcode::U8Range);
                        assert_eq!(
                            lookups[1].opcode,
                            if tag == 3 {
                                rv64::ByteOpcode::U8Range
                            } else {
                                rv64::ByteOpcode::MSB
                            }
                        );
                        for j in 0..2 {
                            let mut w = [F::zero(); 72];
                            w[36 * j..36 * j + 36].copy_from_slice(&actual);
                            let v = eval(p, &w, step, 11);
                            assert!(p.gates.iter().all(|i| v[*i] == E::zero()));
                            for (k, l) in p.lookups.iter().enumerate() {
                                assert_eq!(l.send, k % 4 != 0);
                                assert_eq!(v[l.multiplicity], E::from_bool(k / 4 == j));
                            }
                            assert_eq!(
                                v[p.lookups[4 * j].denominator],
                                cpuv[t.lookups[1].denominator]
                            );
                            for i in 0..36 {
                                let mut bad = w;
                                bad[36 * j + i] += F::one();
                                let d = eval(p, &bad, step, 11);
                                assert!(
                                    p.gates.iter().any(|g| d[*g] != E::zero())
                                        || p.lookups
                                            .iter()
                                            .any(|l| v[l.multiplicity] != d[l.multiplicity]
                                                || v[l.denominator] != d[l.denominator]),
                                    "missed {i}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

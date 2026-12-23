use p3_field::{AbstractField, Field};
use prover_core::{
    engine::raw::HostTrace,
    ir::program::{Known, Program, Source},
    protocol::{Challenge as E, Val as F},
    Chip,
};
use rv64::{byte::ByteCounts, syscalls::SyscallCode::*};
use rv64_air::{
    hash::{HashAir, Kernel, Kind, Record},
    numeric::{self, keccak_controller, sponge},
};
fn values(p: &Program<E>, r: &[F]) -> Vec<E> {
    let mut out = vec![];
    p.evaluate(
        |s| match s {
            Source::Main(i) => E::from(r[i]),
            _ => panic!(),
        },
        |k| match k {
            Known::BetaPower(i) => E::from_canonical_u32(12971).exp_u64(i as u64),
            Known::Alpha => E::from_canonical_u32(321678),
            _ => E::two(),
        },
        &mut out,
    );
    out
}
fn checked(p: &Program<E>, r: &[F]) -> Vec<(bool, E)> {
    let out = values(p, r);
    assert!(p.gates.iter().all(|&g| out[g] == E::zero()));
    p.lookups
        .iter()
        .filter_map(|l| (!out[l.multiplicity].is_zero()).then_some((l.send, out[l.denominator])))
        .collect()
}
fn total(x: &ByteCounts) -> usize {
    let mut t = 0;
    x.visit_counts(|_, v| t += v);
    t
}
#[test]
fn links() {
    let k = Kernel { kind: Kind::Keccak, controller: false };
    let round = Chip::<_, F>::new_terminal(HashAir(k));
    let direct = Chip::<_, F>::new_terminal(HashAir(Kernel { controller: true, ..k }));
    let sp = Chip::<_, F>::new_terminal(numeric::NumericAir::Kernel(numeric::Kernel(
        numeric::Kind::KeccakSponge,
    )));
    let p = round.terminal_program();
    assert_eq!((p.main_width, p.lookups.len()), (2065, 980));
    let trace = |rec| {
        let (m, b) = Record::from_keccak_chunks(k, &[&[rec]], true).unwrap().into_traces();
        assert_eq!(total(&b.unwrap()), 968 * 12);
        let rows = m[0].1.main.values.chunks_exact(2065).collect::<Vec<_>>();
        let mut previous = vec![];
        let mut first = vec![];
        for (i, r) in rows.iter().enumerate() {
            let a = checked(p, r);
            assert_eq!(a.len(), 976);
            let ins = (0..4).map(|j| a[j * 2].1).collect::<Vec<_>>();
            if i == 0 {
                first = ins
            } else {
                assert_eq!(ins, previous)
            }
            previous = (0..4).map(|j| a[2 * j + 1].1).collect();
            let mut bad = r.to_vec();
            bad[496] += F::one();
            let badv = values(p, &bad);
            assert!(p.gates.iter().any(|&g| badv[g] != E::zero()));
            for col in [412, 413, 491, 492, 493, 494, 495] {
                let mut bad = r.to_vec();
                bad[col] += F::one();
                let alt = checked(p, &bad);
                assert!((0..4).any(|j| alt[2 * j + 1] != a[2 * j + 1]));
            }
        }
        (first, previous)
    };
    let check = |p: &Program<E>, t: HostTrace, input: &[E], output: &[E]| {
        let HostTrace::Compressed(m) = t else { panic!() };
        let a = checked(p, &m.main.values[..p.main_width]);
        for x in input {
            assert_eq!(a.iter().filter(|(s, d)| *s && d == x).count(), 1);
        }
        for x in output {
            assert_eq!(a.iter().filter(|(s, d)| !*s && d == x).count(), 1);
        }
    };
    for dst in [0x200800u64, 0x200804] {
        for seed in [0, 0xfedcba9876543210u64, u64::MAX] {
            let call =
                keccak_controller::Call::new(65537, dst, 0, |a| seed.wrapping_mul(a)).unwrap();
            let (input, output) = trace(call.permutation());
            let calls = std::slice::from_ref(&call);
            let (t, counts) = keccak_controller::trace_chunks(&[calls], true).unwrap();
            assert!(total(&counts.unwrap()) > 0);
            let (uncounted, counts) = keccak_controller::trace_chunks(&[calls], false).unwrap();
            assert!(counts.is_none());
            check(direct.terminal_program(), uncounted, &input, &output);
            check(direct.terminal_program(), t, &input, &output);
        }
        let mut state = sponge::Sessions::default();
        for (i, (code, n)) in [
            (KECCAK256_SHORT, 0),
            (KECCAK256_SHORT, 135),
            (KECCAK256_INIT, 0),
            (KECCAK256_MID, 0),
            (KECCAK256_FINAL, 31),
        ]
        .into_iter()
        .enumerate()
        {
            let step = 100 + i as u32;
            let call = sponge::Call::new(step, code, n, dst, 0x500003, &mut state, |addr| {
                if addr == dst & !7 {
                    u64::from(step - 1) << (8 * (dst & 7))
                } else {
                    u64::MAX - addr
                }
            })
            .unwrap();
            let (input, output) = trace(call.permutation());
            let (t, _) = sponge::trace(&[call], None).unwrap();
            check(sp.terminal_program(), t, &input, &output);
        }
        assert!(state.is_empty());
    }
}

#[test]
fn session_edges_across_packets() {
    use numeric::{SpongeLink, SpongeLinks};
    let chip = Chip::<_, F>::new_terminal(numeric::NumericAir::Kernel(numeric::Kernel(
        numeric::Kind::KeccakSponge,
    )));
    let p = chip.terminal_program();
    let a = (1u64 << 40) + 0x2000;
    let b = a + 4;
    let mut sessions = sponge::Sessions::new();
    let mut rows = Vec::new();
    // Each call is a separate packet. The two destinations share a RAM cell.
    // The higher address opens first in execution order.
    for (step, dst, code, token, closed, has_successor) in [
        (1, b, KECCAK256_INIT, 0, (a, 65537), false),
        (2, a, KECCAK256_INIT, 0, (0, 0), false),
        (3, b, KECCAK256_FINAL, 1, (0, 0), false),
        (65535, a, KECCAK256_FINAL, 2, (0, 0), true),
        (65537, a, KECCAK256_SHORT, 0, (a, 65535), true),
    ] {
        let call = sponge::Call::new(step, code, 0, dst, 0x8000, &mut sessions, |at| {
            if at == a {
                (token as u64) << (8 * (dst & 7))
            } else {
                0
            }
        })
        .unwrap();
        let link = SpongeLink { closed, has_successor, ..Default::default() };
        let links = SpongeLinks::from([(step, link)]);
        let device = call.device_record(Some(&links)).unwrap();
        let (trace, _) = sponge::trace(&[call], Some(&links)).unwrap();
        let HostTrace::Compressed(m) = trace else { panic!() };
        let row = m.main.values.clone();
        checked(p, &row);
        let suffix = &row[p.main_width - 12..];
        assert_eq!(suffix[..5], device.closed.map(F::from_canonical_u16));
        assert_eq!(suffix[5], F::from_canonical_u16(device.delta));
        for i in 0..5 {
            assert_eq!(suffix[6 + i], F::from_bool(i == usize::from(device.differs)));
        }
        assert_eq!(suffix[11], F::from_canonical_u16(device.has_successor));
        rows.push(row);
    }
    assert!(sessions.is_empty());
    // The first two sites receive and send idle edges. Match across all
    // packets with one root supplied by the unique HALT.
    let root = values(p, &rows[1])[p.lookups[0].denominator];
    let balanced = |packets: &[Vec<F>]| {
        let mut sent = vec![root];
        let mut received = Vec::new();
        for row in packets {
            let out = values(p, row);
            if p.gates.iter().any(|&gate| !out[gate].is_zero()) {
                return false;
            }
            for site in &p.lookups[..2] {
                if !out[site.multiplicity].is_zero() {
                    let key = out[site.denominator];
                    if site.send {
                        sent.push(key)
                    } else {
                        received.push(key)
                    }
                }
            }
        }
        for key in received {
            let Some(i) = sent.iter().position(|&k| k == key) else { return false };
            sent.swap_remove(i);
        }
        sent.is_empty()
    };
    assert!(balanced(&rows));
    // Exercise the compiled constraints directly, without writer checks.
    let mut bad = rows.clone();
    bad[1][p.main_width - 1] = F::one();
    assert!(!balanced(&bad), "an open session cannot issue an idle edge");
    let mut bad = rows.clone();
    // A later INIT is locally valid in a fresh packet. Its destination
    // is still active in the request, so no second idle edge is available.
    let second =
        sponge::Call::new(4, KECCAK256_INIT, 0, a, 0x8000, &mut sponge::Sessions::new(), |_| 0)
            .unwrap();
    let (trace, _) = sponge::trace(&[second], None).unwrap();
    let HostTrace::Compressed(m) = trace else { panic!() };
    checked(p, &m.main.values);
    bad.push(m.main.values.clone());
    assert!(!balanced(&bad), "a second INIT cannot consume the root again");
    let mut bad = rows.clone();
    bad[4][p.main_width - 12..].copy_from_slice(&rows[1][p.main_width - 12..]);
    assert!(!balanced(&bad), "SHORT cannot restart from the root");
    for i in 0..12 {
        let mut bad = rows.clone();
        bad[4][p.main_width - 12 + i] += F::one();
        assert!(!balanced(&bad), "session field {i}");
    }
}

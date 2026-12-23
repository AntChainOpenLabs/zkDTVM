//! The native recovery rows reconstruct and check an independently known public key.
use curves::{
    k256::{
        elliptic_curve::{ff::PrimeField, sec1::ToEncodedPoint},
        AffinePoint, FieldElement, ProjectivePoint, Scalar,
    },
    weierstrass::secp256k1::recovery,
};
use p3_field::{AbstractExtensionField, AbstractField, PrimeField32};
use p3_matrix::Matrix;
use prover_core::engine::raw::HostTrace;
use prover_core::{
    ir::air::AirSchema,
    ir::program::{Known, Source},
    protocol::Challenge,
    Chip, KoalaBear as F,
};

use rv64_air::{
    numeric::{Kind, NumericAir},
    precompiles::k1_recover,
};
use std::collections::HashMap;

fn check_rows(
    input: &[u8; abi::k1_recover::INPUT_BYTES],
    parity: u8,
    recovered: recovery::Recovery,
) {
    let output = recovered.output();
    // The input crosses a 64 KiB boundary. The status write occupies only the low half of its cell.
    let src = 0x1_fff8;
    let dst = 0x3_0000;
    let original_status_cell = 0xa17e_8001_1234_5678u64;
    let read = |addr: u64| {
        if addr == dst + 64 {
            return original_status_cell;
        }
        let offset = (addr - src) as usize;
        u64::from_le_bytes(input[offset..offset + 8].try_into().unwrap())
    };
    let captured =
        recovery::CapturedRecovery { input: *input, odd: parity != 0, result: recovered };
    let make_call = |snapshot| {
        k1_recover::Call::from_capture(100, dst, src, parity.into(), Some(snapshot), read)
    };
    let mut mismatched = recovery::CapturedRecovery { result: captured.result.clone(), ..captured };
    mismatched.input[0] ^= 1;
    assert!(make_call(mismatched).is_err());
    let call = make_call(captured).unwrap();
    let writes = &call.effects()[input.len() / 8..];
    assert_eq!(writes.len(), output.len().div_ceil(8));
    for (i, cell) in writes.iter().enumerate() {
        assert_eq!(cell.address, dst + 8 * i as u64);
        let start = 8 * i;
        let bytes = &output[start..(start + 8).min(output.len())];
        assert_eq!(&cell.after.to_le_bytes()[..bytes.len()], bytes);
    }
    let status = writes.last().unwrap();
    assert_eq!(status.before, original_status_cell);
    assert_eq!(status.after >> 32, original_status_cell >> 32);
    let (traces, _) = k1_recover::packed_rows(&[call]).unwrap();
    assert_eq!(traces.len(), NumericAir::all(Kind::K1Recover).len());

    let beta = Challenge::from_base_slice(&[
        F::from_canonical_u32(3),
        F::one(),
        F::zero(),
        F::one(),
        F::zero(),
    ]);
    let generator = k1_recover::dictionary_prep();
    let mut private = HashMap::<Vec<u32>, i64>::new();
    for (air, (name, trace)) in NumericAir::all(Kind::K1Recover).into_iter().zip(traces) {
        let HostTrace::Compressed(trace) = trace else { panic!("expected RV64 recovery rows") };
        let chip = Chip::<_, F>::new_terminal(air);
        let program = chip.terminal_program();
        assert_eq!(chip.name(), name);
        let mut values = Vec::new();
        for i in 0..trace.height() {
            let row = trace.row_slice(i);
            program.evaluate(
                |source| match source {
                    Source::Main(j) => Challenge::from(row[j]),
                    Source::Prep(j) => Challenge::from(generator.row_slice(i)[j]),
                },
                |known| match known {
                    Known::Alpha => beta,
                    Known::BetaPower(i) => beta.exp_u64(i as u64),
                    other => panic!("unexpected constant {other:?}"),
                },
                &mut values,
            );
            assert!(
                program.gates.iter().all(|&id| values[id] == Challenge::zero()),
                "{name} row {i}",
            );
            for lookup in program.lookups.iter().filter(|l| !l.request && !l.request_byte) {
                let m = <Challenge as AbstractExtensionField<F>>::as_base_slice(
                    &values[lookup.multiplicity],
                );
                assert!(m[1..].iter().all(|v| *v == F::zero()));
                let count = i64::from(m[0].as_canonical_u32());
                if count == 0 {
                    continue;
                }
                let tuple = <Challenge as AbstractExtensionField<F>>::as_base_slice(
                    &values[lookup.denominator],
                );
                let key = tuple.iter().map(|v| v.as_canonical_u32()).collect();
                *private.entry(key).or_default() += if lookup.send { count } else { -count };
            }
        }
    }
    assert!(private.into_values().all(|frequency| frequency == 0));
}

#[test]
fn generator_signature_fills_arithmetic_rows() {
    // With z=1, r=G.x and s=r+1, the parity of G recovers G.
    let point = AffinePoint::GENERATOR.to_encoded_point(false);
    let x = point.x().unwrap();
    let y = point.y().unwrap();
    let mut input = [0; abi::k1_recover::INPUT_BYTES];
    for (i, &coordinate) in x.iter().rev().enumerate() {
        input[32 + i] = coordinate;
        input[64 + i] = coordinate;
    }
    input[31] = 1;
    input[64] += 1;
    let parity = y[31] & 1;
    let recovered = recovery::recover(&input, parity != 0);
    let output = recovered.output();
    assert_eq!(&output[..64], &point.as_bytes()[1..]);
    assert_eq!(&output[64..], &[1, 0, 0, 0]);
    check_rows(&input, parity, recovered);

    // With z = s = r = G.x and the generator parity, Q is infinity.
    input[..32].copy_from_slice(x);
    input[64] -= 1;
    let recovered = recovery::recover(&input, parity != 0);
    assert!(matches!(recovered, recovery::Recovery::Resolved { public: None, .. }));
    check_rows(&input, parity, recovered);

    // A digest of n + 1 reduces to 1 and recovers the same generator.
    let mut digest = recovery::ORDER_LE;
    digest[0] += 1;
    digest.reverse();
    input[..32].copy_from_slice(&digest);
    input[64] += 1;
    let recovered = recovery::recover(&input, parity != 0);
    assert_eq!(recovered.output(), output);
    check_rows(&input, parity, recovered);

    let original = input;
    input[32..64].fill(0);
    let recovered = recovery::recover(&input, parity != 0);
    assert!(matches!(recovered, recovery::Recovery::InvalidScalar));
    check_rows(&input, parity, recovered);

    input = original;
    input[64..].copy_from_slice(&recovery::ORDER_LE);
    let recovered = recovery::recover(&input, parity != 0);
    assert!(matches!(recovered, recovery::Recovery::InvalidScalar));
    check_rows(&input, parity, recovered);

    input = original;
    input[32..64].fill(0);
    input[32] = 5; // x^3 + 7 is a nonresidue for x = 5.
    let recovered = recovery::recover(&input, parity != 0);
    assert!(matches!(recovered, recovery::Recovery::NonResidue(_)));
    check_rows(&input, parity, recovered);
}

#[test]
fn fixed_comb_and_endomorphism_match_the_generator() {
    let mut power = -ProjectivePoint::GENERATOR;
    let basis: [_; 8] = std::array::from_fn(|_| {
        let previous = power;
        for _ in 0..32 {
            power = power.double();
        }
        previous
    });
    for i in 0..::protocol::k1_comb::ROWS {
        let point = basis
            .iter()
            .enumerate()
            .filter(|(bit, _)| i >> bit & 1 != 0)
            .map(|(_, point)| point)
            .fold(ProjectivePoint::IDENTITY, |sum, point| sum + point);
        let blob = &::protocol::k1_comb::COORDINATES[64 * i..][..64];
        if i == 0 {
            assert_eq!(point, ProjectivePoint::IDENTITY);
            assert_eq!(blob, &[0; 64]);
            continue;
        }
        let result = AffinePoint::from(point).to_encoded_point(false);
        for (actual, expected) in blob.chunks_exact(32).zip(result.as_bytes()[1..].chunks_exact(32))
        {
            assert!(actual.iter().rev().copied().eq(expected.iter().copied()));
        }
    }
    let mut lambda = recovery::LAMBDA_LE;
    let mut beta = recovery::ENDO_LE;
    lambda.reverse();
    beta.reverse();
    let lambda = Scalar::from_repr(lambda.into()).unwrap();
    let beta = FieldElement::from_bytes(&beta.into()).unwrap();
    let g = AffinePoint::GENERATOR.to_encoded_point(false);
    let x = FieldElement::from_bytes(g.x().unwrap()).unwrap();
    let expected = AffinePoint::from(ProjectivePoint::GENERATOR * lambda).to_encoded_point(false);
    assert_eq!(&(x * beta).normalize().to_bytes(), expected.x().unwrap());
    assert_eq!(g.y(), expected.y());
}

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
use prover_core::{
    ir::air::AirSchema,
    ir::program::{Known, Source},
    protocol::Challenge,
    Chip, KoalaBear as F,
};
use rv32::{precompile_layout::CallRef, syscalls::SyscallCode};
use rv32_air::{
    numeric::{CallBatch, Kind, NumericAir, Record},
    precompiles::k1_recover,
};
use std::collections::HashMap;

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

fn check_rows(
    input: &[u8; abi::k1_recover::INPUT_BYTES],
    parity: u8,
    recovered: recovery::Recovery,
) {
    let output = recovered.output();
    let (root, exists) = recovered.witness_root();
    let mut words = [0u32; abi::k1_recover::EVENT_WORDS];
    for (word, chunk) in words
        .iter_mut()
        .zip([&input[..], &output, &root].into_iter().flat_map(|x| x.chunks_exact(4)))
    {
        *word = u32::from_le_bytes(chunk.try_into().unwrap());
    }
    *words.last_mut().unwrap() = u32::from(exists);
    // Exercise an 8-byte-aligned input crossing a 64 KiB page and the
    // affine coordinate and infinity encodings across the point link.
    let headers = [CallRef {
        step: 100,
        code: SyscallCode::SECP256K1_RECOVER,
        imm16: u16::from(parity),
        arg0: 0x3_0000,
        arg1: 0x1_fff8,
        u256_ptrs: None,
        words: &words,
    }
    .header()];
    let (traces, _) = Record::from_chunks(
        Kind::K1Recover,
        &[CallBatch::Flat { headers: &headers, offsets: &[0], words: &words, links: None }],
    )
    .unwrap()
    .into_traces();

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

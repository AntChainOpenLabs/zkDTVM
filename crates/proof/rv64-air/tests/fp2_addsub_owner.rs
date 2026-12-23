//! Memory-owned output preserves the raw signed-carry AIR relation.

use curves::weierstrass::{
    bls12_381::Bls12381BaseField, bn254::Bn254BaseField, FieldType, FpOpField,
};
use num::{BigUint, One, Zero};
use p3_field::{AbstractExtensionField, AbstractField, Field};
use p3_matrix::Matrix;
use prover_core::engine::raw::HostTrace;
use prover_core::KoalaBear as F;
use prover_core::{
    ir::program::{Known, Source},
    protocol::Challenge as EF,
};
use rv64::{field_op::FieldOperation, syscalls::SyscallCode};
use rv64_air::{
    numeric::{standard, Kernel, Kind, NumericAir},
    precompiles::fptower::Fp2AddSubAssignCols,
};

fn kind<P: FpOpField>() -> Kind {
    match P::FIELD_TYPE {
        FieldType::Bn254 => Kind::BnFp2AddSub,
        FieldType::Bls12381 => Kind::BlsFp2AddSub,
    }
}

fn gates(air: &NumericAir, row: &[F]) -> Vec<EF> {
    let chip = prover_core::Chip::<_, F>::new_terminal(air.clone());
    let program = chip.terminal_program();
    let beta =
        EF::from_base_slice(&[F::from_canonical_u32(3), F::one(), F::zero(), F::one(), F::zero()]);
    let mut values = Vec::new();
    program.evaluate(
        |source| match source {
            Source::Main(i) => EF::from(row[i]),
            Source::Prep(_) => panic!("unexpected fixed column"),
        },
        |known| match known {
            Known::Alpha => beta,
            Known::BetaPower(i) => beta.exp_u64(i as u64),
            _ => panic!("unexpected constant {known:?}"),
        },
        &mut values,
    );
    program.gates.iter().map(|&id| values[id]).collect()
}

fn check<P: FpOpField>() {
    let air = NumericAir::Kernel(Kernel(kind::<P>()));
    let n = P::NB_LIMBS;
    assert_eq!(std::mem::size_of::<Fp2AddSubAssignCols<u8, P>>(), 5 * n + 4);
    let p = P::modulus();
    let max = (BigUint::one() << (8 * n)) - 1u32;
    for op in [FieldOperation::Add, FieldOperation::Sub] {
        let mut cases = vec![
            (BigUint::zero(), BigUint::one()),
            (&p - 1u32, &p - 1u32),
            (&p + 1u32, BigUint::from(2u32)),
        ];
        if op == FieldOperation::Sub {
            cases.push((max.clone(), &max - 1u32));
        }
        for (a, b) in cases {
            let result =
                if op == FieldOperation::Add { (&a + &b) % &p } else { (&p + &a - &b) % &p };
            let words = |v: &BigUint| {
                let mut w = v.to_u32_digits();
                w.resize(n / 4, 0);
                [w.clone(), w].concat()
            };
            let x = words(&a);
            let y = words(&b);
            let out = words(&result);
            let (row, padding) = trace_row::<P>(op, &[x, y, out].concat());
            assert!(gates(&air, &row).iter().all(|v| v.is_zero()), "valid raw/add/sub relation");
            assert!(gates(&air, &padding).iter().all(|v| v.is_zero()));
            let certificate = 4 + 3 * n;
            // Memory output, quotient and radix witness must each stay constrained.
            for col in [6, certificate, certificate + 1] {
                let mut bad = row.clone();
                bad[col] += F::one();
                assert!(
                    gates(&air, &bad).iter().any(|v| !v.is_zero()),
                    "missing constraint on column {col}"
                );
            }
        }
    }
}

fn trace_row<P: FpOpField>(op: FieldOperation, words: &[u32]) -> (Vec<F>, Vec<F>) {
    let code = match (P::FIELD_TYPE, op) {
        (FieldType::Bn254, FieldOperation::Add) => SyscallCode::BN254_FP2_ADD,
        (FieldType::Bn254, _) => SyscallCode::BN254_FP2_SUB,
        (FieldType::Bls12381, FieldOperation::Add) => SyscallCode::BLS12381_FP2_ADD,
        (FieldType::Bls12381, _) => SyscallCode::BLS12381_FP2_SUB,
    };
    let operand_words = P::NB_LIMBS / 2;
    let (inputs, output) = words.split_at(2 * operand_words);
    let (lhs, rhs) = inputs.split_at(operand_words);
    // Replay the two independent input snapshots. Keep the test's BigUint result.
    let call = |step| {
        standard::Call::from_execution(step, code, 0, 0x1000, 0x2000, None, output, |addr| {
            let (base, operand) = if addr < 0x2000 { (0x1000, lhs) } else { (0x2000, rhs) };
            let word_index = ((addr - base) / 4) as usize;
            u64::from(operand[word_index]) | (u64::from(operand[word_index + 1]) << 32)
        })
        .unwrap()
    };
    // Three rows force the production writer to materialize a fourth, padding row.
    let (HostTrace::Compressed(trace), _) =
        standard::trace(kind::<P>(), &[call(16), call(17), call(18)]).unwrap()
    else {
        panic!("expected RV64 arithmetic rows")
    };
    let row = trace.row_slice(0).to_vec();
    assert_eq!(trace.height(), 4);
    let padding = trace.row_slice(3).to_vec();
    (row, padding)
}

#[test]
fn memory_output_and_certificate_constraints() {
    check::<Bn254BaseField>();
    check::<Bls12381BaseField>();
}

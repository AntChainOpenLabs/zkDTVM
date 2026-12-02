use p3_field::AbstractField;
use p3_matrix::Matrix;
use protocol::interaction::NativeLookupKey;
use prover_core::{
    ir::program::{Known, Source},
    protocol::{Challenge, Val as F},
    Chip,
};
use rv32::{precompile_layout::CallRef, syscalls::SyscallCode};
use rv32_air::numeric::{CallBatch, Kernel, Kind, NumericAir, Record};

#[test]
fn arithmetic_consumers_keep_same_value_rewrite_predecessors_and_domain() {
    let addr = 0x0001_0008;
    let arg1 = 0x2000;
    let x = vec![17, 0, 0, 0, 0, 0, 0, 0];
    let y = vec![1, 0, 0, 0, 0, 0, 0, 0];
    let modulus = vec![0; 8];
    let words = [x.clone(), y, modulus, x].concat();
    let kind = Kind::Uint256;
    let chip = Chip::<_, F>::new_terminal(NumericAir::Kernel(Kernel(kind)));
    let program = chip.terminal_program();
    for step in [8, 9] {
        let headers = [CallRef {
            step,
            code: SyscallCode::UINT256_MUL,
            imm16: 0,
            arg0: addr,
            arg1,
            u256_ptrs: None,
            words: &words,
        }
        .header()];
        let chunk =
            CallBatch::Flat { headers: &headers, offsets: &[0], words: &words, links: None };
        let (traces, _) = Record::from_chunks(kind, &[chunk]).unwrap().into_traces();
        let row = traces[0].1.row_slice(0);
        let expected = [step, 0, 16, 8, 1, 1, 17, 0, 17, 0];
        let effect_kind = rv32_air::relations::Relation::RamEffect as u32;
        for generator in [3, 11] {
            let alpha = Challenge::from_canonical_u32(19);
            let beta = Challenge::from_canonical_u32(generator);
            let denominator = expected
                .into_iter()
                .chain([NativeLookupKey::Request as u32])
                .zip(beta.powers().skip(2))
                .fold(alpha + F::from_canonical_u32(effect_kind), |key, (value, power)| {
                    key + power * F::from_canonical_u32(value)
                });
            let mut values = Vec::new();
            program.evaluate(
                |source| match source {
                    Source::Main(column) => Challenge::from(row[column]),
                    Source::Prep(_) => unreachable!("integer AIR has no fixed columns"),
                },
                |known| match known {
                    Known::Alpha => alpha,
                    Known::BetaPower(i) => beta.exp_u64(i as u64),
                    _ => unreachable!("unexpected constant {known:?}"),
                },
                &mut values,
            );
            assert!(program.lookups.iter().any(|lookup| lookup.request
                && lookup.send
                && values[lookup.denominator] == denominator
                && values[lookup.multiplicity] == Challenge::one()));
        }
    }
}

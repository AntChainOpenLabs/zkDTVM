use p3_field::AbstractField;
use p3_matrix::Matrix;
use protocol::interaction::NativeLookupKey;
use prover_core::engine::raw::HostTrace;
use prover_core::{
    ir::program::{Known, Source},
    protocol::{Challenge, Val as F},
    Chip,
};
use rv64::syscalls::SyscallCode;
use rv64_air::numeric::{standard, Kernel, Kind, NumericAir};

#[test]
fn arithmetic_consumers_keep_same_value_rewrite_predecessors_and_domain() {
    let dst = 0x0001_0008;
    let rhs = 0x2000;
    let kind = Kind::Uint256;
    let chip = Chip::<_, F>::new_terminal(NumericAir::Kernel(Kernel(kind)));
    let program = chip.terminal_program();
    for step in [8, 9] {
        // 17 * 1 with zero modulus rewrites the original value.
        let call = standard::Call::from_execution(
            step,
            SyscallCode::UINT256_MUL,
            0,
            dst,
            rhs,
            None,
            &[17, 0, 0, 0, 0, 0, 0, 0],
            |address| {
                if address == dst {
                    17
                } else if address == rhs {
                    1
                } else {
                    0
                }
            },
        )
        .unwrap();
        let effect = call.effects().iter().find(|e| e.address == dst).unwrap();
        assert_eq!((effect.step, effect.site, effect.before, effect.after), (step, 16, 17, 17));
        let (HostTrace::Compressed(trace), _) = standard::trace(kind, &[call]).unwrap() else {
            panic!("expected RV64 arithmetic rows")
        };
        let row = trace.row_slice(0);
        // The RAM key contains two step limbs, the site, three address limbs,
        // the operation, and four limbs each for the old and new cell values.
        let expected = [step, 0, 16, 8, 1, 0, 1, 17, 0, 0, 0, 17, 0, 0, 0];
        let effect_kind = rv64_air::relations::Relation::RamEffect as u32;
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

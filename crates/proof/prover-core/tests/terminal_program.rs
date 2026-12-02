use p3_field::AbstractField;
use prover_core::{
    ir::{program::compile, symbolic::SymbolicAirBuilder},
    protocol::Val as F,
};

#[test]
fn terminal_structural_sharing_preserves_repeated_obligations_and_order() {
    use p3_field::AbstractExtensionField;
    use prover_core::{
        ir::{
            program::{Known, Source},
            symbolic::{LookupInfo, SymbolicExpression, SymbolicVar},
        },
        protocol::Challenge as EF,
    };
    let mut builder = SymbolicAirBuilder::<F>::new_empty();
    builder.with_main_width(2);
    let source = |i| SymbolicExpression::Variable(SymbolicVar::Main(i));
    let constant = EF::from_base_fn(|i| F::from_canonical_usize(17 + 19 * i));
    // Independently built trees, including commuted Add/Mul and ordered Sub.
    builder.gate.push(source(0) * source(1) + SymbolicExpression::ConstantExt(constant));
    builder.gate.push(source(1) * source(0) + SymbolicExpression::ConstantExt(constant));
    builder.gate.push(source(0) - source(1));
    builder.gate.push(source(1) - source(0));
    for send in [true, false, true] {
        builder
            .precomputed_lc_output
            .push(SymbolicExpression::Variable(SymbolicVar::Alpha) + source(0));
        builder.lookup_infos.push(LookupInfo { multiplicity: source(1), is_send: send });
    }
    let program = compile(&builder).unwrap();
    assert_eq!(program.gates.len(), 4);
    assert_eq!(program.gates[0], program.gates[1]);
    assert_ne!(program.gates[2], program.gates[3]);
    assert_eq!(program.lookups.len(), 3);
    assert!(program.lookups.iter().all(|l| l.denominator == program.lookups[0].denominator));
    assert_eq!(program.lookups.iter().map(|l| l.send).collect::<Vec<_>>(), [true, false, true]);
    let inputs = [EF::from_base_fn(|i| F::from_canonical_usize(7 + 11 * i)), constant];
    let alpha = constant + EF::one();
    let mut values = Vec::new();
    program.evaluate(
        |s| match s {
            Source::Main(i) => inputs[i],
            _ => unreachable!(),
        },
        |k| match k {
            Known::Alpha => alpha,
            _ => unreachable!(),
        },
        &mut values,
    );
    assert_eq!(values[program.gates[0]], inputs[0] * inputs[1] + constant);
    assert_eq!(values[program.gates[2]], inputs[0] - inputs[1]);
    assert_eq!(values[program.gates[3]], inputs[1] - inputs[0]);
    assert_eq!(values[program.lookups[0].denominator], alpha + inputs[0]);
    assert_eq!(program.info[program.gates[0]].row_degree, 2);
    assert_eq!(program.info[program.gates[0]].witness_degree, 2);
    assert_eq!(program.info[program.gates[0]].depth, 1);
    let repeated = compile(&builder).unwrap();
    assert_eq!(program.nodes, repeated.nodes);
    assert_eq!(program.gates, repeated.gates);
}

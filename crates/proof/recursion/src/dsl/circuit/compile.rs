use super::{
    replay::{using_arena, Arena},
    Binding, Gate, Operation, Program, ReplayTape, Witness,
};
use std::collections::HashMap;

/// The caller checks the returned Program against the setup-owned program before
/// using the witness. Program identity contains operations and binding positions,
/// never these private values.
pub fn compile<R>(f: impl FnOnce() -> R) -> (Program, Witness, R) {
    let (program, witness, result, _) = compile_with_tape(false, f);
    (program, witness, result)
}

pub(super) fn compile_with_tape<R>(
    record: bool,
    f: impl FnOnce() -> R,
) -> (Program, Witness, R, ReplayTape) {
    let mut a = Arena {
        plan: None,
        tape: record.then(ReplayTape::default),
        decision_cursor: 0,
        folding_binary: false,
        binding_cursor: 0,
        first_failed_assertion: None,
        gates: Vec::new(),
        values: Vec::new(),
        constants: HashMap::new(),
        expressions: HashMap::new(),
        bindings: Vec::new(),
        limb_wires: HashMap::new(),
    };
    let result = using_arena(&mut a, f);
    count_uses(&mut a.gates, &a.bindings);
    (
        Program { gates: a.gates, bindings: a.bindings, catalogue: Vec::new() },
        Witness { values: a.values, first_failed_assertion: a.first_failed_assertion },
        result,
        a.tape.unwrap_or_default(),
    )
}

fn count_uses(gates: &mut [Gate], bindings: &[Binding]) {
    // Bindings and assertions root the proof graph. Keep original wire IDs
    // for prepared replay, and count only the edges that materialize on the bus.
    fn use_wire(gates: &mut [Gate], wire: usize) {
        gates[wire].uses = gates[wire].uses.checked_add(1).unwrap();
    }
    for binding in bindings {
        use_wire(gates, binding.multiplicity);
        for &wire in &binding.wires {
            use_wire(gates, wire);
        }
    }
    for i in (0..gates.len()).rev() {
        if !gates[i].constrained() {
            continue;
        }
        match gates[i].operation {
            Operation::Add(x, y)
            | Operation::Sub(x, y)
            | Operation::Multiply(x, y)
            | Operation::BaseMul(x, y)
            | Operation::BaseExtMul(x, y)
            | Operation::AssertSumZero(x, y)
            | Operation::AssertEqual(x, y)
            | Operation::AssertBaseProductZero(x, y) => {
                use_wire(gates, x);
                use_wire(gates, y);
            }
            // ScaleBase reads the constant directly from preprocessing.
            Operation::AssertZero(x) | Operation::ScaleBase(x, _) => use_wire(gates, x),
            _ => {}
        }
    }
}

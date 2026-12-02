use super::{
    compile::compile_with_tape, ir::base_constant, Binding, BindingKind, Gate, Input, Operation,
    Program, Witness,
};
use crate::seal::config::{EF, F};
use p3_field::{AbstractExtensionField, AbstractField, Field};
use prover_core::engine::arithmetic::VerifierArithmetic;
use std::{
    cell::Cell,
    collections::HashMap,
    iter::{Product, Sum},
    ops::*,
    ptr,
    sync::Arc,
};

/// Ordered decisions made while compiling the setup closure. These are
/// witness-generation data and are kept outside the trusted Program.
#[derive(Default)]
pub struct ReplayTape(Vec<u32>);

#[derive(Clone, Copy)]
enum Decision {
    Constant,
    Binary,
    Limbs,
}

impl Decision {
    const WIRE_BITS: u32 = 30;
    const WIRE_MASK: u32 = (1 << Self::WIRE_BITS) - 1;

    fn encode(self, wire: usize) -> u32 {
        assert!(wire <= Self::WIRE_MASK as usize, "verifier replay wire range");
        ((self as u32) << Self::WIRE_BITS) | wire as u32
    }

    fn decode(self, value: u32) -> usize {
        debug_assert_eq!(value >> Self::WIRE_BITS, self as u32, "prepared decision kind");
        (value & Self::WIRE_MASK) as usize
    }
}

/// Proving fills the authorized wires in order while the closure reads prior
/// witness values and emits its dynamic inputs and assertions.
pub struct ExecutionPlan {
    pub program: Arc<Program>,
    tape: ReplayTape,
}
impl ExecutionPlan {
    pub fn activation_bytes(program: &Program, tape: &ReplayTape) -> usize {
        let program_bytes = program.gates.len() * size_of::<Gate>()
            + program.catalogue.len() * size_of::<[F; 5]>()
            + program.bindings.len() * size_of::<Binding>()
            + program.bindings.iter().map(|b| b.wires.len() * size_of::<usize>()).sum::<usize>();
        2 * program_bytes + tape.0.capacity() * size_of::<u32>() + (1 << 16)
    }
    pub fn new(program: Arc<Program>, tape: ReplayTape) -> Self {
        Self { program, tape }
    }
}

pub(super) struct Arena {
    pub(super) plan: Option<Arc<ExecutionPlan>>,
    pub(super) tape: Option<ReplayTape>,
    pub(super) decision_cursor: usize,
    pub(super) folding_binary: bool,
    pub(super) binding_cursor: usize,
    pub(super) first_failed_assertion: Option<usize>,
    pub(super) gates: Vec<Gate>,
    pub(super) values: Vec<EF>,
    pub(super) constants: HashMap<EF, usize>,
    pub(super) expressions: HashMap<(u8, usize, usize), usize>,
    pub(super) bindings: Vec<Binding>,
    pub(super) limb_wires: HashMap<usize, [Variable; 5]>,
}
impl Arena {
    fn gates(&self) -> &[Gate] {
        self.plan.as_ref().map_or(self.gates.as_slice(), |p| p.program.gates.as_slice())
    }

    fn decision(&mut self, kind: Decision) -> Option<usize> {
        self.plan.as_ref().map(|plan| {
            let wire = kind.decode(plan.tape.0[self.decision_cursor]);
            self.decision_cursor += 1;
            wire
        })
    }

    fn replay_pure(&mut self, wire: usize) -> Variable {
        let next = self.values.len();
        if wire >= next {
            debug_assert_eq!(wire, next, "prepared decision wire");
            let op = self.gates()[wire].operation;
            let v = &self.values;
            let base = |i: usize| {
                let limbs: &[F] = v[i].as_base_slice();
                limbs[0]
            };
            let value = match op {
                Operation::Constant(c) => c,
                Operation::Add(a, b) => v[a] + v[b],
                Operation::Sub(a, b) => v[a] - v[b],
                Operation::Multiply(a, b) => v[a] * v[b],
                Operation::BaseMul(a, b) => EF::from_base(base(a) * base(b)),
                Operation::BaseExtMul(a, b) => v[b] * base(a),
                Operation::ScaleBase(a, b) => v[a] * base(b),
                _ => panic!("prepared verifier decision is not a pure operation"),
            };
            self.values.push(value);
        }
        Variable(wire)
    }
}
thread_local! { static ACTIVE: Cell<*mut Arena> = const { Cell::new(ptr::null_mut()) }; }

struct Active<'a>(&'a Cell<*mut Arena>, *mut Arena);

impl Drop for Active<'_> {
    fn drop(&mut self) {
        self.0.set(self.1);
    }
}

pub(super) fn using_arena<R>(arena: &mut Arena, f: impl FnOnce() -> R) -> R {
    ACTIVE.with(|active| {
        assert!(active.get().is_null(), "verifier compiler cannot be nested");
        active.set(arena);
        let _reset = Active(active, ptr::null_mut());
        f()
    })
}

/// A handle exists only while its owning verifier program is being compiled.
#[derive(Clone, Copy, Debug)]
pub struct Variable(pub usize);

fn arena<R>(f: impl FnOnce(&mut Arena) -> R) -> R {
    ACTIVE.with(|active| {
        let pointer = active.replace(ptr::null_mut());
        assert!(!pointer.is_null(), "active verifier compiler or reentrant borrow");
        let _restore = Active(active, pointer);
        // using_arena keeps this allocation live. Temporarily removing its
        // address prevents overlapping mutable borrows on this thread.
        f(unsafe { &mut *pointer })
    })
}
/// The callback may read completed wires while the current replay is paused.
pub(crate) fn with_replayed_values<R>(f: impl FnOnce(&[EF], usize) -> R) -> R {
    arena(|a| f(&a.values, a.binding_cursor))
}

fn append(a: &mut Arena, operation: Operation, value: EF) -> Variable {
    let wire = a.values.len();
    if let Some(_plan) = &a.plan {
        debug_assert_eq!(
            _plan.program.gates.get(wire).map(|g| &g.operation),
            Some(&operation),
            "prepared operation at wire {wire}"
        );
        a.values.push(value);
        return Variable(wire);
    }
    let base = operation.base(a.gates());
    let result = Variable(a.gates.len());
    a.gates.push(Gate { operation, uses: 0, base });
    a.values.push(value);
    result
}

impl Variable {
    pub fn limbs(self) -> [Self; 5] {
        use p3_field::AbstractExtensionField;
        if let Some(limbs) = arena(|a| {
            if let Some(start) = a.decision(Decision::Limbs) {
                debug_assert!(start <= a.values.len(), "prepared limb wire");
                return (start < a.values.len())
                    .then(|| core::array::from_fn(|i| Variable(start + i)));
            }
            let limbs = a.limb_wires.get(&self.0).copied();
            let first = limbs.map_or(a.values.len(), |wires| wires[0].0);
            if let Some(tape) = &mut a.tape {
                tape.0.push(Decision::Limbs.encode(first));
            }
            limbs
        }) {
            return limbs;
        }
        let literal = self.value();
        let base: &[crate::seal::config::F] = literal.as_base_slice();
        let limbs = core::array::from_fn(|i| Self::input_base(base[i]));
        let reconstructed = (0..5)
            .map(|i| {
                limbs[i]
                    * Self::constant(EF::from_base_fn(|j| {
                        crate::seal::config::F::from_bool(i == j)
                    }))
            })
            .sum::<Self>();
        (self - reconstructed).assert_zero();
        arena(|a| {
            if a.plan.is_none() {
                a.limb_wires.insert(self.0, limbs);
            }
        });
        limbs
    }
    pub fn input(value: EF, source: Input) -> Self {
        let op = if matches!(source, Input::Transcript { limbs: 1, .. }) {
            assert!(base_constant(value).is_some(), "base transcript input");
            Operation::BaseInput
        } else {
            Operation::Input
        };
        let variable = arena(|a| append(a, op, value));
        if let Input::Transcript { proof, event, kind, limbs } = source {
            let prefix = [
                Self::from_canonical_usize(proof),
                Self::from_canonical_usize(event),
                Self::from_canonical_u8(kind),
            ];
            if limbs == 5 {
                bind_transcript(Self::one(), prefix, variable);
            } else {
                assert_eq!(limbs, 1, "transcript input limb width");
                bind(
                    crate::chips::interaction_registry::BLAKE_TRANSCRIPT_EVENT_SCHEMA,
                    false,
                    1,
                    prefix.into_iter().chain([Self::zero(), variable]),
                );
            }
        }
        variable
    }
    pub fn input_base(value: F) -> Self {
        arena(|a| append(a, Operation::BaseInput, EF::from_base(value)))
    }
    pub fn value(self) -> EF {
        arena(|a| a.values[self.0])
    }
    #[track_caller]
    pub fn assert_zero(self) {
        let location = std::panic::Location::caller();
        arena(|a| {
            if matches!(a.gates()[self.0].operation, Operation::Constant(c) if c.is_zero()) {
                return;
            }
            if a.first_failed_assertion.is_none() && !a.values[self.0].is_zero() {
                if a.plan.is_some() && prover_core::diag_enabled() {
                    tracing::debug!(target: "zkdtvm::diagnostics",
                        "ZKDTVM_FOLD_REPLAY_ASSERTION {location} wire={} residual={:?}",
                        a.values.len(),
                        a.values[self.0]
                    );
                }
                a.first_failed_assertion = Some(a.values.len());
            }
            // The original expression remains available to replay. These
            // assertions constrain its operands directly in the proof.
            let check = match a.gates()[self.0].operation {
                Operation::Add(x, y) => Operation::AssertSumZero(x, y),
                Operation::Sub(x, y) => Operation::AssertEqual(x, y),
                Operation::BaseMul(x, y) => Operation::AssertBaseProductZero(x, y),
                _ => Operation::AssertZero(self.0),
            };
            append(a, check, EF::zero());
        });
    }
    pub fn constant(value: EF) -> Self {
        arena(|a| {
            if let Some(wire) = a.decision(Decision::Constant) {
                debug_assert_eq!(
                    a.gates()[wire].operation,
                    Operation::Constant(value),
                    "prepared constant"
                );
                return a.replay_pure(wire);
            }
            let v = if let Some(&wire) = a.constants.get(&value) {
                Variable(wire)
            } else {
                let v = append(a, Operation::Constant(value), value);
                a.constants.insert(value, v.0);
                v
            };
            if !a.folding_binary {
                if let Some(tape) = &mut a.tape {
                    tape.0.push(Decision::Constant.encode(v.0));
                }
            }
            v
        })
    }
    pub fn inverse_witness(self) -> Self {
        let inverse =
            Self::input(self.value().try_inverse().unwrap_or_else(EF::zero), Input::Private);
        (self * inverse - Self::one()).assert_zero();
        inverse
    }
    fn binary(self, other: Self, kind: u8) -> Self {
        if let Some(result) = arena(|a| {
            if let Some(wire) = a.decision(Decision::Binary) {
                return Some(a.replay_pure(wire));
            }
            a.folding_binary = true;
            None
        }) {
            return result;
        }
        let result = self.compile_binary(other, kind);
        arena(|a| {
            a.folding_binary = false;
            if let Some(tape) = &mut a.tape {
                tape.0.push(Decision::Binary.encode(result.0));
            }
        });
        result
    }

    fn compile_binary(self, other: Self, kind: u8) -> Self {
        let folded =
            arena(|a| match (&a.gates()[self.0].operation, &a.gates()[other.0].operation) {
                (Operation::Constant(x), Operation::Constant(y)) => Some(match kind {
                    0 => *x + *y,
                    1 => *x - *y,
                    _ => *x * *y,
                }),
                _ => None,
            });
        if let Some(value) = folded {
            return Self::constant(value);
        }
        if kind == 1 && self.0 == other.0 {
            return Self::zero();
        }
        if kind == 2 {
            let identity = arena(|a| {
                if matches!(a.gates()[self.0].operation, Operation::Constant(c) if c == EF::one()) {
                    Some(other)
                } else if matches!(a.gates()[other.0].operation, Operation::Constant(c) if c == EF::one())
                {
                    Some(self)
                } else {
                    None
                }
            });
            if let Some(value) = identity {
                return value;
            }
        }
        if kind == 2 && (self.known_zero() || other.known_zero()) {
            return Self::zero();
        }
        if kind == 0 && self.known_zero() {
            return other;
        }
        if kind <= 1 && other.known_zero() {
            return self;
        }
        arena(|a| {
            let (mut left, mut right) = (self.0, other.0);
            if kind != 1 && right < left {
                std::mem::swap(&mut left, &mut right);
            }
            let key = (kind, left, right);
            // Reuse only identical pure operations on the same wire IDs.
            // Inputs and assertions retain their separate occurrences; neither
            // witness values nor transcript contents decide program identity.
            if let Some(&wire) = a.expressions.get(&key) {
                return Variable(wire);
            }
            let (x, y) = (a.values[left], a.values[right]);
            let (operation, value) = match kind {
                0 => (Operation::Add(left, right), x + y),
                1 => (Operation::Sub(left, right), x - y),
                _ => {
                    let gates = a.gates();
                    let constant =
                        |id: usize| matches!(gates[id].operation, Operation::Constant(_));
                    let base = |value: EF| {
                        let fields: &[crate::seal::config::F] = value.as_base_slice();
                        fields[0]
                    };
                    match (gates[left].base, gates[right].base) {
                        (true, true) => {
                            (Operation::BaseMul(left, right), EF::from_base(base(x) * base(y)))
                        }
                        (true, false) if constant(left) => {
                            (Operation::ScaleBase(right, left), y * base(x))
                        }
                        (false, true) if constant(right) => {
                            (Operation::ScaleBase(left, right), x * base(y))
                        }
                        (true, false) => (Operation::BaseExtMul(left, right), y * base(x)),
                        (false, true) => (Operation::BaseExtMul(right, left), x * base(y)),
                        (false, false) => (Operation::Multiply(left, right), x * y),
                    }
                }
            };
            let result = append(a, operation, value);
            a.expressions.insert(key, result.0);
            result
        })
    }
}

impl VerifierArithmetic for Variable {
    fn known_zero(self) -> bool {
        arena(|a| matches!(a.gates()[self.0].operation, Operation::Constant(c) if c.is_zero()))
    }
}
impl Default for Variable {
    fn default() -> Self {
        Self::zero()
    }
}
impl Add for Variable {
    type Output = Self;
    fn add(self, b: Self) -> Self {
        self.binary(b, 0)
    }
}
impl Sub for Variable {
    type Output = Self;
    fn sub(self, b: Self) -> Self {
        self.binary(b, 1)
    }
}
impl Mul for Variable {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        self.binary(b, 2)
    }
}
impl Neg for Variable {
    type Output = Self;
    fn neg(self) -> Self {
        Self::zero() - self
    }
}
impl AddAssign for Variable {
    fn add_assign(&mut self, b: Self) {
        *self = *self + b;
    }
}
impl SubAssign for Variable {
    fn sub_assign(&mut self, b: Self) {
        *self = *self - b;
    }
}
impl MulAssign for Variable {
    fn mul_assign(&mut self, b: Self) {
        *self = *self * b;
    }
}
impl Sum for Variable {
    fn sum<I: Iterator<Item = Self>>(i: I) -> Self {
        i.fold(Self::zero(), |a, b| a + b)
    }
}
impl Product for Variable {
    fn product<I: Iterator<Item = Self>>(i: I) -> Self {
        i.fold(Self::one(), |a, b| a * b)
    }
}
impl AbstractField for Variable {
    type F = EF;
    fn zero() -> Self {
        Self::constant(EF::zero())
    }
    fn one() -> Self {
        Self::constant(EF::one())
    }
    fn two() -> Self {
        Self::constant(EF::two())
    }
    fn neg_one() -> Self {
        Self::constant(EF::neg_one())
    }
    fn from_f(f: EF) -> Self {
        Self::constant(f)
    }
    fn from_bool(b: bool) -> Self {
        Self::constant(EF::from_bool(b))
    }
    fn from_canonical_u8(n: u8) -> Self {
        Self::constant(EF::from_canonical_u8(n))
    }
    fn from_canonical_u16(n: u16) -> Self {
        Self::constant(EF::from_canonical_u16(n))
    }
    fn from_canonical_u32(n: u32) -> Self {
        Self::constant(EF::from_canonical_u32(n))
    }
    fn from_canonical_u64(n: u64) -> Self {
        Self::constant(EF::from_canonical_u64(n))
    }
    fn from_canonical_usize(n: usize) -> Self {
        Self::constant(EF::from_canonical_usize(n))
    }
    fn from_wrapped_u32(n: u32) -> Self {
        Self::constant(EF::from_wrapped_u32(n))
    }
    fn from_wrapped_u64(n: u64) -> Self {
        Self::constant(EF::from_wrapped_u64(n))
    }
    fn generator() -> Self {
        Self::constant(EF::generator())
    }
}

pub fn execute<R, E>(
    plan: Option<&Arc<ExecutionPlan>>,
    f: impl FnOnce() -> Result<R, E>,
) -> (Arc<Program>, Witness, Result<R, E>) {
    let (program, witness, result, _) = execute_recording(plan, false, f);
    (program, witness, result)
}

pub fn execute_recording<R, E>(
    plan: Option<&Arc<ExecutionPlan>>,
    record: bool,
    f: impl FnOnce() -> Result<R, E>,
) -> (Arc<Program>, Witness, Result<R, E>, ReplayTape) {
    let Some(plan) = plan else {
        let (program, witness, result, tape) = compile_with_tape(record, f);
        return (Arc::new(program), witness, result, tape);
    };
    let mut a = Arena {
        plan: Some(Arc::clone(plan)),
        tape: None,
        decision_cursor: 0,
        folding_binary: false,
        binding_cursor: 0,
        first_failed_assertion: None,
        gates: vec![],
        values: Vec::with_capacity(plan.program.gates.len()),
        constants: HashMap::new(),
        expressions: HashMap::new(),
        bindings: vec![],
        limb_wires: HashMap::new(),
    };
    let result = using_arena(&mut a, f);
    // A reader error is the original failure. Its partial witness is discarded
    // by the caller; do not replace that error with an inventory panic.
    if result.is_ok() {
        assert_eq!(a.values.len(), plan.program.gates.len(), "prepared gate inventory");
        assert_eq!(a.binding_cursor, plan.program.bindings.len(), "prepared binding inventory");
        assert_eq!(a.decision_cursor, plan.tape.0.len(), "prepared decision inventory");
    }
    (
        Arc::clone(&plan.program),
        Witness { values: a.values, first_failed_assertion: a.first_failed_assertion },
        result,
        ReplayTape::default(),
    )
}

/// Both source facts and dynamic verifier claims use this same wire binding.
/// A consumer cannot replace a value without changing a constrained wire.
pub fn bind(
    schema: crate::chips::interaction_registry::RecursionInteractionSchema,
    send: bool,
    multiplicity: u32,
    values: impl IntoIterator<Item = Variable>,
) {
    bind_when(schema, send, Variable::from_canonical_u32(multiplicity), values)
}
/// Bind replay results to the outer proof's actual public statement.
pub fn bind_public(index: usize, value: Variable) {
    assert!(index < prover_core::schema::statement::WIDTH);
    bind(
        crate::chips::interaction_registry::PUBLIC_VALUE_SCHEMA,
        false,
        1,
        [Variable::from_canonical_usize(index), value],
    );
}
pub fn bind_when(
    schema: crate::chips::interaction_registry::RecursionInteractionSchema,
    send: bool,
    multiplicity: Variable,
    values: impl IntoIterator<Item = Variable>,
) {
    bind_operands(schema, send, multiplicity, BindingKind::Base, values);
}

pub fn bind_whole(
    schema: crate::chips::interaction_registry::RecursionInteractionSchema,
    send: bool,
    multiplicity: Variable,
    prefix: impl IntoIterator<Item = Variable>,
    value: Variable,
) {
    bind_operands(
        schema,
        send,
        multiplicity,
        BindingKind::Whole,
        prefix.into_iter().chain([value]),
    );
}

pub fn bind_transcript(multiplicity: Variable, prefix: [Variable; 3], value: Variable) {
    bind_operands(
        crate::chips::interaction_registry::BLAKE_TRANSCRIPT_EVENT_SCHEMA,
        false,
        multiplicity,
        BindingKind::Transcript,
        prefix.into_iter().chain([value]),
    );
}

fn bind_operands(
    schema: crate::chips::interaction_registry::RecursionInteractionSchema,
    send: bool,
    multiplicity: Variable,
    kind: BindingKind,
    values: impl IntoIterator<Item = Variable>,
) {
    // Fast release replay path: consume `values` iterator BEFORE entering `arena`
    // (preserving any gate-generation side effects), keep the zero-multiplicity skip,
    // and advance `binding_cursor` consistently without building a temporary wire slice.
    #[cfg(not(debug_assertions))]
    {
        if arena(|a| a.plan.is_some()) {
            for _ in values {}
            arena(|a| {
                if matches!(a.gates()[multiplicity.0].operation, Operation::Constant(c) if c.is_zero())
                {
                    return;
                }
                a.binding_cursor += 1;
            });
            return;
        }
    }
    let arity = schema.payload_arity + schema.proof_idx_arity();
    let width = match kind {
        BindingKind::Base => arity,
        BindingKind::Whole => arity - 4,
        BindingKind::Transcript => 4,
    };
    let mut inline = [0; 32];
    let mut wide;
    let wires = if width <= inline.len() {
        &mut inline[..width]
    } else {
        wide = vec![0; width];
        wide.as_mut_slice()
    };
    let mut values = values.into_iter();
    for wire in &mut *wires {
        *wire = values.next().expect("prepared binding arity").0;
    }
    assert!(values.next().is_none(), "prepared binding arity");
    arena(|a| {
        if matches!(a.gates()[multiplicity.0].operation, Operation::Constant(c) if c.is_zero()) {
            return;
        }
        if let Some(plan) = &a.plan {
            let binding = &plan.program.bindings[a.binding_cursor];
            debug_assert!(
                binding.schema == schema.interaction_idx.0
                    && binding.send == send
                    && binding.multiplicity == multiplicity.0
                    && binding.kind == kind
                    && &*wires == binding.wires.as_slice(),
                "prepared binding {}",
                a.binding_cursor
            );
            a.binding_cursor += 1;
            return;
        }
        a.bindings.push(Binding {
            schema: schema.interaction_idx.0,
            send,
            multiplicity: multiplicity.0,
            wires: wires.to_vec(),
            kind,
        });
    });
}

#[cfg(test)]
mod plan_tests {
    use super::*;
    fn record(a: u16, b: u16) -> EF {
        let x = Variable::input(EF::from_canonical_u16(a), Input::Private);
        let y = Variable::input(EF::from_canonical_u16(b), Input::Private);
        let product = x * y;
        let duplicate = y * x;
        (product - duplicate).assert_zero();
        let expected =
            Variable::input(EF::from_canonical_u32(u32::from(a) * u32::from(b)), Input::Private);
        (product - expected).assert_zero();
        bind_public(0, product);
        product.value()
    }
    #[test]
    fn prepared_plan_reuses_wires_and_bindings_with_new_private_values() {
        let (program, witness, _, tape) = compile_with_tape(true, || record(3, 7));
        assert_eq!(program.first_failed_equation(&witness), None);
        let plan = Arc::new(ExecutionPlan::new(Arc::new(program), tape));
        for (a, b) in [(0, 9), (31, 11)] {
            let (program, witness, value) = execute(Some(&plan), || Ok::<_, ()>(record(a, b)));
            assert!(Arc::ptr_eq(&program, &plan.program));
            assert_eq!(value.unwrap(), EF::from_canonical_u32(u32::from(a) * u32::from(b)));
            assert_eq!(program.first_failed_equation(&witness), None);
        }
        let (_, _, result) = execute(Some(&plan), || {
            Variable::input(EF::zero(), Input::Private);
            Err::<(), _>("source reader failure")
        });
        assert_eq!(result, Err("source reader failure"));
    }
}

use crate::seal::config::{EF, F};
use p3_field::{AbstractExtensionField, Field};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Input {
    Private,
    Transcript { proof: usize, event: usize, kind: u8, limbs: usize },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Operation {
    Constant(EF),
    Input,
    BaseInput,
    Add(usize, usize),
    Sub(usize, usize),
    Multiply(usize, usize),
    ScaleBase(usize, usize),
    BaseMul(usize, usize),
    BaseExtMul(usize, usize),
    AssertZero(usize),
    AssertSumZero(usize, usize),
    AssertEqual(usize, usize),
    AssertBaseProductZero(usize, usize),
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Gate {
    pub operation: Operation,
    pub uses: u32,
    pub base: bool,
}

impl Gate {
    pub(crate) fn constrained(&self) -> bool {
        self.uses != 0 || self.operation.is_assertion()
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Program {
    pub gates: Vec<Gate>,
    pub bindings: Vec<Binding>,
    pub catalogue: Vec<[F; 5]>,
}

/// Setup-owned lookup identity and direction. A whole operand, when present,
/// follows the scalar operands and names one degree-five wire.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Binding {
    pub schema: usize,
    pub send: bool,
    pub multiplicity: usize,
    pub wires: Vec<usize>,
    pub kind: BindingKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum BindingKind {
    Base,
    Whole,
    Transcript,
}

impl BindingKind {
    pub fn record_key(self, schema: usize) -> usize {
        if self == Self::Transcript {
            schema + (1 << 16)
        } else {
            schema
        }
    }
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Witness {
    pub values: Vec<EF>,
    pub first_failed_assertion: Option<usize>,
}

pub(super) fn base_constant(value: EF) -> Option<F> {
    let limbs: &[F] = value.as_base_slice();
    limbs[1..].iter().all(Field::is_zero).then_some(limbs[0])
}

impl Operation {
    pub fn is_assertion(self) -> bool {
        matches!(
            self,
            Self::AssertZero(_)
                | Self::AssertSumZero(..)
                | Self::AssertEqual(..)
                | Self::AssertBaseProductZero(..)
        )
    }

    pub(super) fn base(self, gates: &[Gate]) -> bool {
        match self {
            Self::Constant(c) => base_constant(c).is_some(),
            Self::BaseInput | Self::BaseMul(..) | Self::AssertBaseProductZero(..) => true,
            Self::Add(a, b)
            | Self::Sub(a, b)
            | Self::AssertSumZero(a, b)
            | Self::AssertEqual(a, b) => gates[a].base && gates[b].base,
            Self::AssertZero(a) => gates[a].base,
            _ => false,
        }
    }
}

impl Program {
    pub fn constrained_gates(&self) -> impl Iterator<Item = (usize, &Gate)> + '_ {
        self.gates.iter().enumerate().filter(|(_, gate)| gate.constrained())
    }

    pub fn arithmetic_counts(&self) -> [usize; crate::chips::machine::ArithmeticAir::ALL.len()] {
        use crate::chips::machine::ArithmeticAir;
        let mut counts = [0; ArithmeticAir::ALL.len()];
        for (_, gate) in self.constrained_gates() {
            counts[ArithmeticAir::family(gate) as usize] += 1;
        }
        counts
    }
    pub fn record_bytes(&self) -> usize {
        let [affine, multiply, scale, base_mul, base_ext, base_affine] = self.arithmetic_counts();
        (15 * affine + 20 * multiply + 15 * scale + 8 * base_mul + 16 * base_ext + 4 * base_affine)
            * size_of::<F>()
            + self
                .bindings
                .iter()
                .map(|b| {
                    size_of::<Vec<F>>()
                        + (b.wires.len() + 2 + if b.kind == BindingKind::Base { 0 } else { 4 })
                            * size_of::<F>()
                })
                .sum::<usize>()
    }
    pub fn first_failed_equation(&self, witness: &Witness) -> Option<usize> {
        if self.gates.len() != witness.values.len() {
            return Some(0);
        }
        self.gates.iter().enumerate().find_map(|(i, g)| {
            let expected = match g.operation {
                Operation::Constant(v) => v,
                Operation::Input => return None,
                Operation::BaseInput => {
                    return base_constant(witness.values[i]).is_none().then_some(i)
                }
                Operation::Add(a, b) => witness.values[a] + witness.values[b],
                Operation::Sub(a, b) => witness.values[a] - witness.values[b],
                Operation::Multiply(a, b)
                | Operation::ScaleBase(a, b)
                | Operation::BaseMul(a, b)
                | Operation::BaseExtMul(a, b) => witness.values[a] * witness.values[b],
                Operation::AssertZero(a) => witness.values[a],
                Operation::AssertSumZero(a, b) => witness.values[a] + witness.values[b],
                Operation::AssertEqual(a, b) => witness.values[a] - witness.values[b],
                Operation::AssertBaseProductZero(a, b) => witness.values[a] * witness.values[b],
            };
            if g.operation.is_assertion() && !expected.is_zero() {
                return Some(i);
            }
            (expected != witness.values[i]).then_some(i)
        })
    }
}

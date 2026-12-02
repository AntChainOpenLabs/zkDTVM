#[cfg(any(feature = "catalog", test))]
use alloc::{vec, vec::Vec};

use whir_verify::Ext5;
#[cfg(any(feature = "catalog", test))]
use whir_verify::KoalaBear;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Source {
    Prep(u16),
    Main(u16),
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Known {
    Public(u8),
    Alpha,
    BetaPower(u16),
    First,
    Last,
    Index,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Operation {
    Source(Source),
    Known(Known),
    Constant(Ext5),
    Add(u16, u16),
    Sub(u16, u16),
    Neg(u16),
    Mul(u16, u16),
}

/// One node of the compiled AIR, in topological order.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Node {
    pub operation: Operation,
    pub row_degree: u8,
    pub witness_degree: u8,
    pub multiplication_depth: u8,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Lookup {
    pub denominator: u16,
    pub multiplicity: u16,
    pub send: bool,
}

/// Authenticated AIR metadata and the exact compiled DAG.
pub struct Chip<'a> {
    pub name: &'a str,
    pub stable_id: u32,
    pub prep_width: u16,
    pub main_width: u16,
    pub joint_degree: u8,
    pub nodes: &'a [Node],
    pub gates: &'a [u16],
    pub lookups: &'a [Lookup],
}

#[cfg(any(feature = "catalog", test))]
pub(crate) fn small(value: u32) -> Ext5 {
    Ext5::from_base(KoalaBear::from_canonical(value).unwrap())
}

#[cfg(any(feature = "catalog", test))]
fn pow(mut base: Ext5, mut exponent: u16) -> Ext5 {
    let mut value = Ext5::ONE;
    while exponent != 0 {
        if exponent & 1 == 1 {
            value *= base;
        }
        base *= base;
        exponent >>= 1;
    }
    value
}

#[cfg(any(feature = "catalog", test))]
pub(crate) struct Constants<'a> {
    pub public: &'a [KoalaBear],
    pub alpha: Ext5,
    pub beta: Ext5,
    pub first: Ext5,
    pub last: Ext5,
    pub index: Ext5,
}

#[cfg(any(feature = "catalog", test))]
impl Constants<'_> {
    pub fn evaluate(&self, known: Known) -> Ext5 {
        match known {
            Known::Public(i) => Ext5::from_base(self.public[usize::from(i)]),
            Known::Alpha => self.alpha,
            Known::BetaPower(i) => pow(self.beta, i),
            Known::First => self.first,
            Known::Last => self.last,
            Known::Index => self.index,
        }
    }
}

#[cfg(any(feature = "catalog", test))]
impl Chip<'_> {
    pub(crate) fn constants(&self, known: &Constants<'_>) -> Vec<Ext5> {
        let mut values = Vec::<Ext5>::with_capacity(self.nodes.len());
        for node in self.nodes {
            values.push(match node.operation {
                Operation::Source(_) => Ext5::ZERO,
                Operation::Known(k) => known.evaluate(k),
                Operation::Constant(value) => value,
                Operation::Add(a, b) => values[usize::from(a)] + values[usize::from(b)],
                Operation::Sub(a, b) => values[usize::from(a)] - values[usize::from(b)],
                Operation::Neg(a) => -values[usize::from(a)],
                Operation::Mul(a, b) => values[usize::from(a)] * values[usize::from(b)],
            });
        }
        values
    }

    pub(crate) fn lookup_affine(
        &self,
        roots: &[(u16, Ext5)],
        known: &Constants<'_>,
        mut source: impl FnMut(Source, Ext5),
    ) -> Ext5 {
        let values = self.constants(known);
        let mut weights = vec![Ext5::ZERO; self.nodes.len()];
        for &(node, weight) in roots {
            weights[usize::from(node)] += weight;
        }
        let mut constant = Ext5::ZERO;
        for (i, node) in self.nodes.iter().enumerate().rev() {
            let weight = weights[i];
            if weight == Ext5::ZERO {
                continue;
            }
            match node.operation {
                Operation::Source(s) => source(s, weight),
                Operation::Known(_) | Operation::Constant(_) => constant += weight * values[i],
                Operation::Add(a, b) => {
                    weights[usize::from(a)] += weight;
                    weights[usize::from(b)] += weight;
                }
                Operation::Sub(a, b) => {
                    weights[usize::from(a)] += weight;
                    weights[usize::from(b)] -= weight;
                }
                Operation::Neg(a) => weights[usize::from(a)] -= weight,
                Operation::Mul(a, b) => {
                    if self.nodes[usize::from(a)].row_degree == 0 {
                        weights[usize::from(b)] += weight * values[usize::from(a)];
                    } else {
                        weights[usize::from(a)] += weight * values[usize::from(b)];
                    }
                }
            }
        }
        constant
    }
}

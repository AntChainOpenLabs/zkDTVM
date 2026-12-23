//! Sparse nonlinear-layer descent, retaining every affine residual.

use crate::engine::arithmetic::VerifierArithmetic;
use p3_field::Field;
use serde::{Deserialize, Serialize};

use crate::{
    engine::{
        multilinear::{eq_table, expand_eq, fold},
        sumcheck::{Cubic, SumcheckTranscript},
    },
    ir::program::{Known, Node, Program, Source},
};

#[derive(Clone, Debug)]
pub enum Wire<E> {
    Source(usize),
    Constant(E),
    Add(usize, usize),
    Sub(usize, usize),
    Neg(usize),
    Scale(usize, E),
    Product(usize, usize),
}

pub struct Circuit<E> {
    pub wires: Vec<Wire<E>>,
    pub layers: Vec<Vec<usize>>,
    pub sources: usize,
}

impl<E: VerifierArithmetic> Circuit<E> {
    pub fn new(sources: usize) -> Self {
        Self { wires: (0..sources).map(Wire::Source).collect(), layers: Vec::new(), sources }
    }

    /// Known-value substitution follows static dependency classification,
    /// never a sampled coefficient's numerical value.
    pub fn append(
        &mut self,
        program: &Program<E>,
        source: impl Fn(Source) -> usize,
        known: impl Fn(Known) -> E,
    ) -> Vec<usize> {
        let mut constants = Vec::new();
        program.evaluate(|_| E::zero(), &known, &mut constants);
        let offset = self.wires.len();
        for (id, node) in program.nodes.iter().enumerate() {
            let wire = if program.info[id].witness_degree == 0 {
                Wire::Constant(constants[id])
            } else {
                match *node {
                    Node::Source(s) => Wire::Source(source(s)),
                    Node::Add(a, b) => Wire::Add(offset + a, offset + b),
                    Node::Sub(a, b) => Wire::Sub(offset + a, offset + b),
                    Node::Neg(a) => Wire::Neg(offset + a),
                    Node::Mul(a, b) => {
                        if program.info[a].witness_degree == 0 {
                            Wire::Scale(offset + b, constants[a])
                        } else if program.info[b].witness_degree == 0 {
                            Wire::Scale(offset + a, constants[b])
                        } else {
                            let depth = program.info[id].depth;
                            self.layers.resize_with(self.layers.len().max(depth), Vec::new);
                            self.layers[depth - 1].push(offset + id);
                            Wire::Product(offset + a, offset + b)
                        }
                    }
                    _ => unreachable!("known-only node has zero witness degree"),
                }
            };
            self.wires.push(wire);
        }
        (offset..self.wires.len()).collect()
    }

    pub fn weights(&self) -> Vec<E> {
        vec![E::zero(); self.wires.len()]
    }

    pub fn evaluate(&self, sources: &[E]) -> Vec<E> {
        assert_eq!(sources.len(), self.sources);
        let mut values: Vec<E> = Vec::with_capacity(self.wires.len());
        for wire in &self.wires {
            values.push(match *wire {
                Wire::Source(i) => sources[i],
                Wire::Constant(c) => c,
                Wire::Add(a, b) => values[a] + values[b],
                Wire::Sub(a, b) => values[a] - values[b],
                Wire::Neg(a) => -values[a],
                Wire::Scale(a, c) => values[a] * c,
                Wire::Product(a, b) => values[a] * values[b],
            });
        }
        values
    }

    fn transpose_affine(&self, weights: &mut [E]) {
        for i in (0..self.wires.len()).rev() {
            let w = weights[i];
            if w.known_zero() {
                continue;
            }
            match self.wires[i] {
                Wire::Add(a, b) => {
                    weights[i] = E::zero();
                    weights[a] += w;
                    weights[b] += w;
                }
                Wire::Sub(a, b) => {
                    weights[i] = E::zero();
                    weights[a] += w;
                    weights[b] -= w;
                }
                Wire::Neg(a) => {
                    weights[i] = E::zero();
                    weights[a] -= w;
                }
                Wire::Scale(a, c) => {
                    weights[i] = E::zero();
                    weights[a] += w * c;
                }
                _ => {}
            }
        }
    }

    fn finish(&self, weights: &[E], mut claim: E) -> (Vec<E>, E) {
        let mut coefficients = vec![E::zero(); self.sources];
        for (wire, &w) in self.wires.iter().zip(weights) {
            match *wire {
                Wire::Source(i) => coefficients[i] += w,
                Wire::Constant(c) => claim -= w * c,
                _ => assert!(w.known_zero(), "untransposed endpoint residual"),
            }
        }
        (coefficients, claim)
    }

    pub fn layer_widths(&self) -> Vec<usize> {
        self.layers.iter().map(Vec::len).collect()
    }

    pub fn prove(
        &self,
        mut coefficients: Vec<E>,
        mut claim: E,
        values: &[E],
        transcript: &mut impl SumcheckTranscript<E>,
    ) -> (EndpointProof<E>, Vec<E>, E)
    where
        E: Field,
    {
        assert_eq!(coefficients.len(), self.wires.len());
        let mut proof = EndpointProof { layers: Vec::new() };
        for gates in self.layers.iter().rev() {
            self.transpose_affine(&mut coefficients);
            let len = gates.len().next_power_of_two();
            let mut w = vec![E::zero(); len];
            let mut a = w.clone();
            let mut b = w.clone();
            for (j, &gate) in gates.iter().enumerate() {
                let Wire::Product(left, right) = self.wires[gate] else { unreachable!() };
                w[j] = coefficients[gate];
                a[j] = values[left];
                b[j] = values[right];
            }
            let subtotal = w.iter().zip(&a).zip(&b).map(|((&w, &a), &b)| w * a * b).sum();
            transcript.observe(subtotal);
            let mut running = subtotal;
            let mut rounds = Vec::new();
            let mut point = Vec::new();
            while w.len() > 1 {
                let mut evals = [E::zero(); 3];
                for i in 0..w.len() / 2 {
                    for (slot, t) in [0, 2, 3].into_iter().enumerate() {
                        let t = E::from_canonical_usize(t);
                        let at = |x: &[E]| x[2 * i] + t * (x[2 * i + 1] - x[2 * i]);
                        evals[slot] += at(&w) * at(&a) * at(&b);
                    }
                }
                let round = Cubic(evals);
                let r = round.bind(&mut running, transcript);
                fold(&mut w, r);
                fold(&mut a, r);
                fold(&mut b, r);
                rounds.push(round);
                point.push(r);
            }
            assert_eq!(running, w[0] * a[0] * b[0], "endpoint subtotal");
            let children = [a[0], b[0]];
            for child in children {
                transcript.observe(child);
            }
            let rho = transcript.sample();
            claim = claim - subtotal + rho * children[0] + rho * rho * children[1];
            // Folding samples low bits first. Reuse the folded weights for the table.
            let mut eq = w;
            eq[0] = E::one();
            for r in point {
                expand_eq(&mut eq, r);
            }
            for (j, &gate) in gates.iter().enumerate() {
                let Wire::Product(left, right) = self.wires[gate] else { unreachable!() };
                coefficients[gate] = E::zero();
                coefficients[left] += rho * eq[j];
                coefficients[right] += rho * rho * eq[j];
            }
            proof.layers.push(EndpointLayer { subtotal, rounds, children });
        }
        self.transpose_affine(&mut coefficients);
        let (coefficients, claim) = self.finish(&coefficients, claim);
        (proof, coefficients, claim)
    }

    pub fn verify_equations(
        &self,
        mut coefficients: Vec<E>,
        mut claim: E,
        proof: &EndpointProof<E>,
        transcript: &mut impl SumcheckTranscript<E>,
        mut assert_zero: impl FnMut(E),
    ) -> Result<(Vec<E>, E), &'static str> {
        if coefficients.len() != self.wires.len() || proof.layers.len() != self.layers.len() {
            return Err("endpoint layer inventory");
        }
        for (gates, layer) in self.layers.iter().rev().zip(&proof.layers) {
            let rounds = (gates.len().next_power_of_two().ilog2()) as usize;
            if layer.rounds.len() != rounds {
                return Err("endpoint round count");
            }
            self.transpose_affine(&mut coefficients);
            transcript.observe(layer.subtotal);
            let mut running = layer.subtotal;
            let mut point = Vec::with_capacity(rounds);
            for round in &layer.rounds {
                point.push(round.bind(&mut running, transcript));
            }
            point.reverse();
            let eq = eq_table(&point);
            let weight: E = gates.iter().enumerate().map(|(j, &i)| eq[j] * coefficients[i]).sum();
            assert_zero(running - weight * layer.children[0] * layer.children[1]);
            for child in layer.children {
                transcript.observe(child);
            }
            let rho = transcript.sample();
            claim =
                claim - layer.subtotal + rho * layer.children[0] + rho * rho * layer.children[1];
            for (j, &gate) in gates.iter().enumerate() {
                let Wire::Product(left, right) = self.wires[gate] else { unreachable!() };
                coefficients[gate] = E::zero();
                coefficients[left] += rho * eq[j];
                coefficients[right] += rho * rho * eq[j];
            }
        }
        self.transpose_affine(&mut coefficients);
        Ok(self.finish(&coefficients, claim))
    }

    pub fn verify(
        &self,
        coefficients: Vec<E>,
        claim: E,
        proof: &EndpointProof<E>,
        transcript: &mut impl SumcheckTranscript<E>,
    ) -> Result<(Vec<E>, E), &'static str>
    where
        E: Field,
    {
        let mut valid = true;
        let result = self.verify_equations(coefficients, claim, proof, transcript, |residual| {
            valid &= residual.is_zero();
        })?;
        if valid {
            Ok(result)
        } else {
            Err("endpoint product claim")
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EndpointLayer<E> {
    pub subtotal: E,
    pub rounds: Vec<Cubic<E>>,
    pub children: [E; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EndpointProof<E> {
    pub layers: Vec<EndpointLayer<E>>,
}

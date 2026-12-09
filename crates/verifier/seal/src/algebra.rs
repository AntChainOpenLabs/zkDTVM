//! Terminal algebra replay in the same order as prover-core's row protocol.
//!
//! 1. Bind the Main root and ordered active AIR inventory before sampling.
//! 2. Check the lookup nonce, sample fingerprints, and verify the lookup ladder.
//! 3. Bind gates and jointly verify the row relations at one evaluation point.
//! 4. Verify the endpoint reduction and return the original opening obligations.

use alloc::{vec, vec::Vec};
use core::cmp::Reverse;

use protocol::pins::{ACTIVE_SHAPE_TAG as SHAPE_TAG, SEAL_TRANSCRIPT_DOMAIN};
use whir_verify::{Challenger, Digest, Ext5, KoalaBear, Reader, VerifyError};

use crate::{
    program::{small, Chip, Constants, Operation, Source},
    seal::MAX_CHIPS,
};

const MAX_HEIGHT: u8 = whir_verify::MAX_ORIGINAL_LOG_HEIGHT;

#[derive(Clone, Copy)]
pub struct ActiveChip<'a> {
    pub chip: &'a Chip<'a>,
    pub log_height: u8,
}

#[derive(Clone, Copy)]
pub struct PreparedChip<'a> {
    pub chip: &'a Chip<'a>,
    pub log_height: u8,
}

pub struct AlgebraClaims {
    pub preprocessing: Vec<(u8, Vec<Ext5>)>,
    pub main: Vec<(u8, Vec<Ext5>)>,
    pub point: Vec<Ext5>,
    pub target: Ext5,
}

struct Site {
    chip: usize,
    lookup: usize,
    offset: u32,
}

struct Layout {
    sites: Vec<Site>,
    height: usize,
    depth: usize,
    degree: usize,
    prep_indices: Vec<Option<usize>>,
    prep_offsets: Vec<usize>,
    main_offsets: Vec<usize>,
    sources: usize,
}

impl Layout {
    fn new(
        active: &[ActiveChip<'_>],
        preprocessing: &[PreparedChip<'_>],
    ) -> Result<Self, VerifyError> {
        if active.is_empty()
            || active.len() > MAX_CHIPS
            || preprocessing.len() > MAX_CHIPS
            || active
                .iter()
                .any(|entry| entry.log_height > MAX_HEIGHT || entry.chip.main_width == 0)
            || preprocessing
                .iter()
                .any(|entry| entry.log_height > MAX_HEIGHT || entry.chip.prep_width == 0)
            || active.windows(2).any(|pair| {
                (Reverse(pair[0].log_height), pair[0].chip.name)
                    >= (Reverse(pair[1].log_height), pair[1].chip.name)
            })
            || preprocessing.windows(2).any(|pair| {
                (Reverse(pair[0].log_height), pair[0].chip.name)
                    >= (Reverse(pair[1].log_height), pair[1].chip.name)
            })
        {
            return Err(VerifyError::Shape);
        }
        let mut sites = Vec::new();
        let mut prep_indices = Vec::with_capacity(active.len());
        let mut sources = 0;
        let mut prep_offsets = Vec::with_capacity(preprocessing.len());
        let mut main_offsets = Vec::with_capacity(active.len());
        for entry in preprocessing {
            prep_offsets.push(sources);
            sources += usize::from(entry.chip.prep_width);
        }
        let mut leaves = 0u32;
        let mut degree = 0;
        for (i, entry) in active.iter().enumerate() {
            let chip = entry.chip;
            if active[..i].iter().any(|other| other.chip.stable_id == chip.stable_id) {
                return Err(VerifyError::Shape);
            }
            let prep = preprocessing.iter().position(|item| item.chip.stable_id == chip.stable_id);
            if chip.prep_width != 0
                && prep.is_none_or(|index| {
                    preprocessing[index].chip.prep_width != chip.prep_width
                        || preprocessing[index].log_height != entry.log_height
                })
            {
                return Err(VerifyError::Shape);
            }
            prep_indices.push(prep);
            main_offsets.push(sources);
            sources += usize::from(chip.main_width);
            degree = degree.max(usize::from(chip.joint_degree));
            for lookup in 0..chip.lookups.len() {
                sites.push(Site { chip: i, lookup, offset: leaves });
                leaves = leaves
                    .checked_add(1 << entry.log_height)
                    .filter(|&count| count < KoalaBear::ORDER)
                    .ok_or(VerifyError::Shape)?;
            }
        }
        if leaves == 0 || degree == 0 {
            return Err(VerifyError::Shape);
        }
        Ok(Self {
            sites,
            height: usize::from(active[0].log_height),
            depth: leaves.next_power_of_two().ilog2() as usize,
            degree,
            prep_indices,
            prep_offsets,
            main_offsets,
            sources,
        })
    }

    fn source(&self, chip: usize, source: Source) -> usize {
        match source {
            Source::Prep(column) => {
                self.prep_offsets[self.prep_indices[chip].unwrap()] + usize::from(column)
            }
            Source::Main(column) => self.main_offsets[chip] + usize::from(column),
        }
    }
}

fn eq_factor(left: Ext5, right: Ext5) -> Ext5 {
    left * right + (Ext5::ONE - left) * (Ext5::ONE - right)
}

/// Interpolate an evaluation form at the verifier's sampled coordinate.
fn interpolate(values: &[Ext5], point: Ext5) -> Ext5 {
    values
        .iter()
        .enumerate()
        .map(|(i, &value)| {
            let xi = KoalaBear::from_canonical(i as u32).unwrap();
            let mut numerator = Ext5::ONE;
            let mut denominator = KoalaBear::ONE;
            for j in 0..values.len() {
                if i != j {
                    let xj = KoalaBear::from_canonical(j as u32).unwrap();
                    numerator *= point - Ext5::from_base(xj);
                    denominator *= xi - xj;
                }
            }
            (value * numerator).scale(denominator.inverse().unwrap())
        })
        .sum()
}

struct InputClaim {
    point: Vec<Ext5>,
    weights: [Ext5; 2],
    claim: Ext5,
}

fn gkr(
    reader: &mut Reader<'_>,
    depth: usize,
    tape: &mut Challenger,
) -> Result<InputClaim, VerifyError> {
    let root = reader.extension()?;
    if root == Ext5::ZERO {
        return Err(VerifyError::Sumcheck);
    }

    tape.observe(root);
    let mut claims = [Ext5::ZERO, root];
    let mut weights = [tape.sample(), tape.sample()];
    let mut r = Vec::with_capacity(depth);
    for layer in 0..depth {
        let mut running = claims[0] * weights[0] + claims[1] * weights[1];
        let mut point = Vec::with_capacity(layer + 1);
        for &z in r.iter().rev() {
            let [c1, c2] = reader.fixed(Reader::extension)?;
            let c0 = running - z * (c1 + c2);
            let evaluate =
                |x: Ext5| (Ext5::ONE - z + (z + z - Ext5::ONE) * x) * (c0 + x * (c1 + x * c2));
            let first = (Ext5::ONE - z) * c0;
            for value in [first, running - first, evaluate(small(2)), evaluate(small(3))] {
                tape.observe(value);
            }
            let challenge = tape.sample();
            point.push(challenge);
            running = evaluate(challenge);
        }
        point.reverse();
        let children: [Ext5; 4] = reader.fixed(Reader::extension)?;
        let [a, b, c, d] = children;
        let relation = (a * d + c * b) * weights[0] + b * d * weights[1];
        let equality: Ext5 = r.iter().zip(&point).map(|(&x, &y)| eq_factor(x, y)).product();
        if running != equality * relation {
            return Err(VerifyError::Sumcheck);
        }
        for value in children {
            tape.observe(value);
        }
        let branch = tape.sample();
        claims = [a + branch * (c - a), b + branch * (d - b)];
        weights = [tape.sample(), tape.sample()];
        point.push(branch);
        r = point;
    }
    Ok(InputClaim { point: r, weights, claim: claims[0] * weights[0] + claims[1] * weights[1] })
}

fn verify_rows(
    reader: &mut Reader<'_>,
    layout: &Layout,
    mut claim: Ext5,
    tape: &mut Challenger,
) -> Result<(Vec<Ext5>, Ext5), VerifyError> {
    let mut point = Vec::with_capacity(layout.height);
    for _ in 0..layout.height {
        let mut values = reader.items(layout.degree, 20, Reader::extension)?;
        values.insert(1, claim - values[0]);
        for &value in &values {
            tape.observe(value);
        }
        let challenge = tape.sample();
        claim = interpolate(&values, challenge);
        point.push(challenge);
    }
    point.reverse();
    Ok((point, claim))
}

#[derive(Clone, Copy)]
enum Wire {
    Source(usize),
    Constant(Ext5),
    Add(usize, usize),
    Sub(usize, usize),
    Neg(usize),
    Scale(usize, Ext5),
    Product(usize, usize),
}

#[derive(Default)]
struct Circuit {
    wires: Vec<Wire>,
    layers: Vec<Vec<usize>>,
}

impl Circuit {
    fn append(&mut self, chip: &Chip<'_>, known: &Constants<'_>, source: impl Fn(Source) -> usize) {
        let constants = chip.constants(known);
        let shift = self.wires.len();
        for (i, node) in chip.nodes.iter().enumerate() {
            let wire = if node.witness_degree == 0 {
                Wire::Constant(constants[i])
            } else {
                match node.operation {
                    Operation::Source(s) => Wire::Source(source(s)),
                    Operation::Add(a, b) => Wire::Add(shift + a as usize, shift + b as usize),
                    Operation::Sub(a, b) => Wire::Sub(shift + a as usize, shift + b as usize),
                    Operation::Neg(a) => Wire::Neg(shift + a as usize),
                    Operation::Mul(a, b) => {
                        let (a, b) = (a as usize, b as usize);
                        if chip.nodes[a].witness_degree == 0 {
                            Wire::Scale(shift + b, constants[a])
                        } else if chip.nodes[b].witness_degree == 0 {
                            Wire::Scale(shift + a, constants[b])
                        } else {
                            let depth = usize::from(node.multiplication_depth);
                            self.layers.resize_with(self.layers.len().max(depth), Vec::new);
                            self.layers[depth - 1].push(shift + i);
                            Wire::Product(shift + a, shift + b)
                        }
                    }
                    Operation::Known(_) | Operation::Constant(_) => unreachable!("baked degree"),
                }
            };
            self.wires.push(wire);
        }
    }

    fn transpose(&self, weights: &mut [Ext5]) {
        for (i, wire) in self.wires.iter().enumerate().rev() {
            let weight = weights[i];
            if weight == Ext5::ZERO {
                continue;
            }
            match *wire {
                Wire::Add(a, b) => {
                    weights[a] += weight;
                    weights[b] += weight;
                }
                Wire::Sub(a, b) => {
                    weights[a] += weight;
                    weights[b] -= weight;
                }
                Wire::Neg(a) => weights[a] -= weight,
                Wire::Scale(a, c) => weights[a] += weight * c,
                _ => continue,
            }
            weights[i] = Ext5::ZERO;
        }
    }

    fn endpoint(
        &self,
        reader: &mut Reader<'_>,
        mut weights: Vec<Ext5>,
        mut claim: Ext5,
        columns: &mut [Ext5],
        tape: &mut Challenger,
    ) -> Result<Ext5, VerifyError> {
        for layer in self.layers.iter().rev() {
            self.transpose(&mut weights);
            let subtotal = reader.extension()?;
            tape.observe(subtotal);
            let rounds = layer.len().next_power_of_two().ilog2() as usize;

            let mut running = subtotal;
            let mut point = Vec::with_capacity(rounds);
            for _ in 0..rounds {
                let [first, third, fourth] = reader.fixed(Reader::extension)?;
                let values = [first, running - first, third, fourth];
                for value in values {
                    tape.observe(value);
                }
                let challenge = tape.sample();
                running = interpolate(&values, challenge);
                point.push(challenge);
            }
            point.reverse();
            let mut basis = vec![Ext5::ONE];
            for coordinate in point {
                basis = basis
                    .into_iter()
                    .flat_map(|weight| [weight * (Ext5::ONE - coordinate), weight * coordinate])
                    .collect();
            }
            let [left, right] = reader.fixed(Reader::extension)?;
            let factor: Ext5 =
                layer.iter().zip(&basis).map(|(&id, &weight)| weights[id] * weight).sum();
            if running != factor * left * right {
                return Err(VerifyError::Sumcheck);
            }
            tape.observe(left);
            tape.observe(right);
            let rho = tape.sample();
            claim += rho * left + rho * rho * right - subtotal;
            for (&id, weight) in layer.iter().zip(basis) {
                let Wire::Product(a, b) = self.wires[id] else { unreachable!() };
                weights[id] = Ext5::ZERO;
                weights[a] += rho * weight;
                weights[b] += rho * rho * weight;
            }
        }
        self.transpose(&mut weights);
        for (&wire, weight) in self.wires.iter().zip(weights) {
            match wire {
                Wire::Source(i) => columns[i] += weight,
                Wire::Constant(value) => claim -= value * weight,
                _ if weight != Ext5::ZERO => return Err(VerifyError::Sumcheck),
                _ => {}
            }
        }
        Ok(claim)
    }
}

/// Verify the terminal equations and return the original-source PCS obligations.
///
/// The AIR programs, schema bounds and preprocessing geometry must come from the authenticated
/// mode. The caller starts the transcript with the authenticated key and public statement.
pub fn verify_algebra(
    active: &[ActiveChip<'_>],
    preprocessing: &[PreparedChip<'_>],
    public: &[KoalaBear],
    main_commit: &Digest,
    reader: &mut Reader<'_>,
    tape: &mut Challenger,
) -> Result<AlgebraClaims, VerifyError> {
    if active.iter().any(|entry| {
        entry.chip.nodes.iter().any(|node| {
            matches!(
                node.operation,
                Operation::Known(crate::program::Known::Public(i))
                    if usize::from(i) >= public.len()
            )
        })
    }) {
        return Err(VerifyError::Shape);
    }
    let layout = Layout::new(active, preprocessing)?;
    tape.observe_bytes(main_commit);
    let mut observe = |word| tape.observe_base(KoalaBear::from_canonical(word).unwrap());
    for word in [SHAPE_TAG, 1, active.len() as u32] {
        observe(word);
    }
    for (index, entry) in active.iter().enumerate() {
        for word in [
            entry.chip.stable_id & 0xffff,
            entry.chip.stable_id >> 16,
            u32::from(entry.log_height),
            u32::from(entry.chip.main_width),
            index as u32,
        ] {
            observe(word);
        }
    }
    observe(SEAL_TRANSCRIPT_DOMAIN);
    if !tape.check_work(::protocol::pins::LOCAL_LOOKUP_POW_BITS as u8, reader.base()?) {
        return Err(VerifyError::ProofOfWork);
    }
    let (alpha, beta) = (tape.sample(), tape.sample());
    let input = gkr(reader, layout.depth, tape)?;
    let gate_alpha = tape.sample();
    let gate_point: Vec<_> = (0..layout.height).map(|_| tape.sample()).collect();
    let eta = tape.sample();
    let start = input.claim - input.weights[1];
    let (point, mut claim) = verify_rows(reader, &layout, start, tape)?;

    let scale =
        eta * gate_point.iter().zip(&point).map(|(&x, &y)| eq_factor(x, y)).product::<Ext5>();
    let mut roots = vec![Vec::new(); active.len()];
    let mut neutral = vec![Ext5::ZERO; active.len()];
    for site in &layout.sites {
        let height = usize::from(active[site.chip].log_height);
        let lookup = active[site.chip].chip.lookups[site.lookup];
        let prefix: Ext5 = input.point[..layout.depth - height]
            .iter()
            .enumerate()
            .map(|(i, &q)| {
                let shift = layout.depth - 1 - i;
                if site.offset >> shift & 1 == 1 {
                    q
                } else {
                    Ext5::ONE - q
                }
            })
            .product();
        neutral[site.chip] += prefix * input.weights[1];
        let sign = if lookup.send { input.weights[0] } else { -input.weights[0] };
        roots[site.chip].push((lookup.multiplicity, prefix * sign));
        roots[site.chip].push((lookup.denominator, prefix * input.weights[1]));
    }
    let mut columns = vec![Ext5::ZERO; layout.sources];
    let mut circuit = Circuit::default();
    let mut weights = Vec::new();
    let mut power = Ext5::ONE;
    for (i, entry) in active.iter().enumerate() {
        let chip = entry.chip;
        let height = usize::from(entry.log_height);
        let up = &point[..height];
        let mut known = Constants {
            public,
            alpha,
            beta,
            first: up.iter().map(|&r| Ext5::ONE - r).product(),
            last: up.iter().copied().product(),
            index: up.iter().fold(Ext5::ZERO, |index, &bit| index + index + bit),
        };
        let density = KoalaBear::from_canonical(1 << (layout.height - height))
            .and_then(KoalaBear::inverse)
            .unwrap();
        if !roots[i].is_empty() {
            let factor = input.point[layout.depth - height..]
                .iter()
                .zip(up)
                .map(|(&x, &y)| eq_factor(x, y))
                .product::<Ext5>()
                .scale(density);
            let constant = chip.lookup_affine(&roots[i], &known, |source, weight| {
                columns[layout.source(i, source)] += factor * weight;
            });
            claim -= factor * (constant - neutral[i]);
        }
        known.alpha = Ext5::ZERO;
        let first = circuit.wires.len();
        circuit.append(chip, &known, |source| layout.source(i, source));
        weights.resize(circuit.wires.len(), Ext5::ZERO);
        for &gate in chip.gates {
            weights[first + usize::from(gate)] += scale * power;
            power *= gate_alpha;
        }
    }
    let target = circuit.endpoint(reader, weights, claim, &mut columns, tape)?;
    let preprocessing = preprocessing
        .iter()
        .zip(&layout.prep_offsets)
        .map(|(entry, &offset)| {
            let width = usize::from(entry.chip.prep_width);
            (entry.log_height, columns[offset..offset + width].to_vec())
        })
        .collect();
    let main = active
        .iter()
        .zip(&layout.main_offsets)
        .map(|(entry, &offset)| {
            let width = usize::from(entry.chip.main_width);
            (entry.log_height, columns[offset..offset + width].to_vec())
        })
        .collect();
    Ok(AlgebraClaims { preprocessing, main, point, target })
}

//! Joint mixed-height row relation. Short sources contribute before activation.

mod rounds;
pub use rounds::*;

use p3_field::{AbstractExtensionField, AbstractField, ExtensionField, Field, PackedValue};
use p3_matrix::{compressed::CompressedMatrix, Matrix};
use p3_maybe_rayon::prelude::*;
use pcs::utils::eqpoly::EqPolynomial;
use serde::{Deserialize, Serialize};

use crate::{
    engine::{
        auxiliary::{self, CpuRowTracks, CpuSource, LocalLayout, RowMix, SourceLayout},
        raw::Rows as MainRows,
        sumcheck::evaluate,
    },
    ir::program::{Affine, Known, Node, Program, RowVar, Source},
};

pub(crate) struct LinearProjection<F: Field, E: ExtensionField<F>, K, const N: usize> {
    constants: [E::ExtensionPacking; N],
    terms: Vec<(K, Vec<(usize, E::ExtensionPacking)>)>,
}
impl<F: Field, E: ExtensionField<F>, K: Copy + Sync, const N: usize> LinearProjection<F, E, K, N> {
    pub(crate) fn new(constants: [E; N], terms: &[(K, [E; N])]) -> Self {
        Self {
            constants: constants.map(E::ExtensionPacking::from_f),
            terms: terms
                .iter()
                .map(|&(key, coefficients)| {
                    (
                        key,
                        coefficients
                            .into_iter()
                            .enumerate()
                            .filter(|(_, c)| !c.is_zero())
                            .map(|(i, c)| (i, E::ExtensionPacking::from_f(c)))
                            .collect(),
                    )
                })
                .collect(),
        }
    }
    fn values(
        &self,
        start: usize,
        len: usize,
        read: &impl Fn(usize, K) -> F,
    ) -> [E::ExtensionPacking; N] {
        let mut values = self.constants;
        for (key, coefficients) in &self.terms {
            let base =
                F::Packing::from_fn(
                    |lane| {
                        if lane < len {
                            read(start + lane, *key)
                        } else {
                            F::zero()
                        }
                    },
                );
            for &(i, c) in coefficients {
                values[i] += c * base;
            }
        }
        values
    }
    fn pack(&self, start: usize, out: &mut [[E; N]], read: &impl Fn(usize, K) -> F) {
        unpack_rows::<F, E, N>(&self.values(start, out.len(), read), out);
    }
    /// Already inside an outer tile worker; do not spawn a nested Rayon task.
    pub(crate) fn tile(
        &self,
        start: usize,
        len: usize,
        read: impl Fn(usize, K) -> F,
    ) -> Vec<[E; N]> {
        let mut rows = vec![[E::zero(); N]; len];
        for (block, out) in rows.chunks_mut(F::Packing::WIDTH).enumerate() {
            self.pack(start + block * F::Packing::WIDTH, out, &read);
        }
        rows
    }
}
impl<F: Field, E: ExtensionField<F>, K: Copy + Sync> LinearProjection<F, E, K, 1> {
    pub(crate) fn add_tile(&self, start: usize, rows: &mut [E], read: impl Fn(usize, K) -> F) {
        for (block, out) in rows.chunks_mut(F::Packing::WIDTH).enumerate() {
            let [value] = self.values(start + block * F::Packing::WIDTH, out.len(), &read);
            let limbs =
                <E::ExtensionPacking as AbstractExtensionField<F::Packing>>::as_base_slice(&value);
            for (lane, out) in out.iter_mut().enumerate() {
                *out += E::from_base_fn(|c| limbs[c].as_slice()[lane]);
            }
        }
    }
}
fn unpack_rows<F: Field, E: ExtensionField<F>, const N: usize>(
    values: &[E::ExtensionPacking; N],
    out: &mut [[E; N]],
) {
    for (lane, row) in out.iter_mut().enumerate() {
        *row = core::array::from_fn(|i| {
            E::from_base_fn(|c| {
                <E::ExtensionPacking as AbstractExtensionField<F::Packing>>::as_base_slice(
                    &values[i],
                )[c]
                    .as_slice()[lane]
            })
        });
    }
}
pub(crate) fn sum_lanes<F: Field, E: ExtensionField<F>>(value: E::ExtensionPacking) -> E {
    let coefficients =
        <E::ExtensionPacking as AbstractExtensionField<F::Packing>>::as_base_slice(&value);
    E::from_base_fn(|c| coefficients[c].as_slice().iter().copied().sum())
}

/// Worker-local scratch and shared per-source replay weights.
fn gate_workspace_parts<F: Field, E: ExtensionField<F>>(program: &Program<E>) -> (usize, usize) {
    let packed = std::mem::size_of::<E::ExtensionPacking>();
    let nodes = program.nodes.len();
    let degree = program.gate_degree();
    let replay_weights =
        if (2..=4).contains(&degree) { (degree + 1) * program.gates.len() * packed } else { 0 };
    let workers = p3_maybe_rayon::prelude::current_num_threads()
        * (nodes * (std::mem::size_of::<F::Packing>() + 3 * packed) + (degree + 1) * packed);
    (workers, (nodes + program.gates.len()) * packed + replay_weights)
}

pub fn gate_workspace<F: Field, E: ExtensionField<F>>(program: &Program<E>) -> usize {
    let (workers, replay_weights) = gate_workspace_parts::<F, E>(program);
    workers + replay_weights
}

fn delayed_lift(degree: usize, height: usize, base_gates: bool) -> bool {
    base_gates && height >= 2 && (2..=4).contains(&degree)
}

fn gate_fold_peak(initial: u128, first: u128, second: u128, third: u128, delay: bool) -> u128 {
    if delay {
        (initial + second).max(second + third)
    } else {
        (initial + first).max(first + second)
    }
}

fn frontier_workspace<F: Field, E: ExtensionField<F>>(
    stored: usize,
    base: usize,
    extension: usize,
    delay: bool,
) -> u128 {
    let stored = stored as u128;
    let forms = (base + extension) as u128;
    let packed_rows = 2 * F::Packing::WIDTH as u128;
    let ext = std::mem::size_of::<E>() as u128;
    let initial =
        (stored + 1) * (base as u128 * std::mem::size_of::<F>() as u128 + extension as u128 * ext);
    let folded =
        |divisor| stored.div_ceil(divisor).div_ceil(packed_rows) * packed_rows * forms * ext;
    gate_fold_peak(initial, folded(2), folded(4), folded(8), delay) + 128 * forms
}

fn track_workspace<E>(start: usize, len: usize, capacity: usize, scalar: usize) -> u128 {
    let half = ((start + len).div_ceil(2) - start / 2) as u128;
    let ext = std::mem::size_of::<E>() as u128;
    (capacity as u128 * scalar as u128 + half * ext).max((half + half.div_ceil(2) + 1) * ext)
}

fn gate_plan_workspace<E>(program: &Program<E>) -> u128 {
    // The compiled plans stay alive together: node array, needed indices,
    // two slot/classification layouts, and the weighted roots.
    (program.nodes.len()
        * (std::mem::size_of::<GateNode<E>>()
            + 3 * std::mem::size_of::<usize>()
            + 2 * std::mem::size_of::<bool>())
        + program.gates.len() * std::mem::size_of::<(usize, E)>()) as u128
}

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct RowWorkspace {
    buffers: u128,
    evaluator: usize,
}
impl RowWorkspace {
    pub(crate) fn add(&mut self, source: Self) {
        // Per-source data coexists. Each Rayon worker evaluates one tile at a time.
        self.buffers += source.buffers;
        self.evaluator = self.evaluator.max(source.evaluator);
    }
    pub(crate) fn bytes(self) -> u128 {
        self.buffers + self.evaluator as u128
    }
    pub(crate) fn evaluator(self) -> usize {
        self.evaluator
    }
}

// Count each reachable nonlinear node once, stopping at affine inputs.
fn gate_operations<E>(program: &Program<E>, degree: usize, mut linear: impl FnMut(usize)) -> usize {
    if degree <= 1 {
        return 0;
    }
    let mut needed = vec![false; program.nodes.len()];
    for &i in &program.gates {
        needed[i] = program.info[i].row_degree > 1;
    }
    let mut operations = 0;
    for i in (0..needed.len()).rev() {
        if !needed[i] {
            continue;
        }
        if program.info[i].row_degree <= 1 {
            if program.info[i].row_degree == 1 {
                linear(i);
            }
            continue;
        }
        operations += 1;
        match program.nodes[i] {
            Node::Add(a, b) | Node::Sub(a, b) | Node::Mul(a, b) => {
                needed[a] = true;
                needed[b] = true;
            }
            Node::Neg(a) => needed[a] = true,
            _ => unreachable!("nonlinear gate inventory"),
        }
    }
    operations
}

pub(crate) fn weighted_row_ops(operations: usize, degree: usize, height: usize) -> u128 {
    height as u128 * (operations.max(1) * degree.max(1)) as u128
}

pub fn row_ops<E>(program: &Program<E>, degree: usize, height: usize) -> u128 {
    weighted_row_ops(gate_operations(program, degree, |_| {}), degree, height)
}

/// Challenge-independent gate frontier bound. The concrete compiler may
/// merge inputs or eliminate forms, never introduces more cut vertices.
#[derive(Clone, Copy, Debug, Default)]
pub struct RowShape {
    base: usize,
    extension: usize,
    binding: bool,
    count: bool,
    pub operations: usize,
    pub degree: usize,
    base_gates: bool,
    plan: u128,
    scratch: usize,
}
impl RowShape {
    pub fn from_program<F: Field, E: ExtensionField<F>>(
        program: &Program<E>,
        base: &[bool],
    ) -> Self {
        let (scratch, shared) = gate_workspace_parts::<F, E>(program);
        let mut result = Self {
            binding: !program.lookups.is_empty(),
            count: program.step_count.as_ref().is_some_and(|(_, c)| !c.is_empty()),
            degree: program.gate_degree(),
            base_gates: program.gates.iter().all(|&i| program.info[i].row_degree <= 1 || base[i]),
            plan: gate_plan_workspace(program) + shared as u128,
            scratch,
            ..Self::default()
        };
        result.operations = gate_operations(program, result.degree, |i| {
            if base[i] {
                result.base += 1;
            } else {
                result.extension += 1;
            }
        });
        result
    }

    pub(crate) fn workspace<F: Field, E: ExtensionField<F>>(self, height: usize) -> RowWorkspace {
        let binding = if self.binding {
            track_workspace::<E>(0, height, height, std::mem::size_of::<E>())
        } else {
            0
        };
        let count = if self.count {
            track_workspace::<E>(0, height, height, std::mem::size_of::<F>())
        } else {
            0
        };
        RowWorkspace {
            buffers: frontier_workspace::<F, E>(
                height,
                self.base,
                self.extension,
                delayed_lift(self.degree, height.ilog2() as usize, self.base_gates),
            ) + binding
                + count
                + self.plan
                + 3 * height as u128 * std::mem::size_of::<E>() as u128,
            evaluator: self.scratch,
        }
    }
}
pub(crate) fn structurally_base<F: Field, E: ExtensionField<F>>(program: &Program<E>) -> Vec<bool> {
    let mut result = Vec::with_capacity(program.nodes.len());
    for node in &program.nodes {
        let base = match *node {
            Node::Source(_)
            | Node::Known(
                Known::Public(_)
                | Known::First
                | Known::Last
                | Known::Index
                | Known::IndexLimb { .. }
                | Known::Scope
                | Known::BetaPower(0),
            ) => true,
            Node::Known(_) => false,
            Node::Constant(x) => x.as_base_slice()[1..].iter().all(Field::is_zero),
            Node::Add(a, b) | Node::Sub(a, b) | Node::Mul(a, b) => result[a] && result[b],
            Node::Neg(a) => result[a],
        };
        result.push(base);
    }
    result
}

pub struct GatePlan<E> {
    nodes: Vec<GateNode<E>>,
    needed: Vec<usize>,
    roots: Vec<(usize, E)>,
    frontier: Vec<Affine<E>>,
    first_layout: GateLayout,
    later_layout: GateLayout,
    base_gates: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, std::hash::Hash)]
pub enum GateNode<E> {
    Input(usize, E),
    Constant(E),
    Add(usize, usize),
    Sub(usize, usize),
    Neg(usize),
    Mul(usize, usize),
    ShiftProduct(usize, E),
}

struct GateLayout {
    base: Vec<bool>,
    slots: Vec<usize>,
    base_len: usize,
    extension_len: usize,
}

struct Scratch<F, E> {
    base: Vec<F>,
    extension: Vec<E>,
}

impl<E: Field> GatePlan<E> {
    pub fn joint<F: Field>(program: &Program<E>, weights: &[E], beta: E, public: &[F]) -> Self
    where
        E: ExtensionField<F>,
    {
        Self::compile::<F>(program, weights, beta, public, true)
    }

    fn compile<F: Field>(
        program: &Program<E>,
        weights: &[E],
        beta: E,
        public: &[F],
        omit_affine_roots: bool,
    ) -> Self
    where
        E: ExtensionField<F>,
    {
        let roots = program
            .gates
            .iter()
            .copied()
            .zip(weights.iter().copied())
            .filter(|&(i, _)| !omit_affine_roots || program.info[i].row_degree > 1)
            .collect::<Vec<_>>();
        let mut values = Vec::new();
        program.evaluate(
            |_| E::zero(),
            |k| {
                crate::engine::row_protocol::known(
                    public,
                    E::zero(),
                    beta,
                    k,
                    E::zero(),
                    E::zero(),
                    E::zero(),
                )
            },
            &mut values,
        );
        let base = |v: E| v.as_base_slice()[1..].iter().all(Field::is_zero);
        let mut frontier = Vec::new();
        let mut nodes = vec![GateNode::Constant(E::zero()); program.nodes.len()];
        let mut needed = vec![false; nodes.len()];
        for &(i, _) in &roots {
            needed[i] = true;
        }
        let mut dedup = std::collections::HashMap::new();
        for i in (0..nodes.len()).rev() {
            if !needed[i] {
                continue;
            }
            if program.info[i].row_degree <= 1 {
                let mut form = program.affine_with_values(&[(i, E::one())], &values);
                nodes[i] = if form.terms.is_empty() {
                    GateNode::Constant(form.constant)
                } else {
                    let offset = core::mem::replace(&mut form.constant, E::zero());
                    let slot = *dedup.entry(form.clone()).or_insert_with(|| {
                        let slot = frontier.len();
                        frontier.push(form);
                        slot
                    });
                    GateNode::Input(slot, offset)
                };
                continue;
            }
            let mut visit = |i| {
                needed[i] = true;
                i
            };
            nodes[i] = match program.nodes[i] {
                Node::Add(a, b) => GateNode::Add(visit(a), visit(b)),
                Node::Sub(a, b) => GateNode::Sub(visit(a), visit(b)),
                Node::Mul(a, b) => GateNode::Mul(visit(a), visit(b)),
                Node::Neg(a) => GateNode::Neg(visit(a)),
                _ => unreachable!("nonlinear gate node"),
            };
        }
        // The common range-gate factors x and x-k share a folded input.
        // Its first product can use a square and a base-field correction.
        for i in 0..nodes.len() {
            if let GateNode::Mul(a, b) = nodes[i] {
                if let (GateNode::Input(x, k), GateNode::Input(y, l)) = (nodes[a], nodes[b]) {
                    if x == y {
                        nodes[i] = GateNode::ShiftProduct(a, l - k);
                    }
                }
            }
        }
        // The frontier has already bound the dynamic coefficients. Share
        // identical executable definitions and attach each accumulated weight
        // only to its canonical producer.
        let mut canonical = (0..nodes.len()).collect::<Vec<_>>();
        let mut definitions = std::collections::HashMap::new();
        let ordered = |a, b| if a <= b { (a, b) } else { (b, a) };
        for i in 0..nodes.len() {
            if !needed[i] {
                continue;
            }
            let node = match nodes[i] {
                GateNode::Add(a, b) => {
                    let (a, b) = ordered(canonical[a], canonical[b]);
                    GateNode::Add(a, b)
                }
                GateNode::Mul(a, b) => {
                    let (a, b) = ordered(canonical[a], canonical[b]);
                    GateNode::Mul(a, b)
                }
                GateNode::Sub(a, b) => GateNode::Sub(canonical[a], canonical[b]),
                GateNode::Neg(a) => GateNode::Neg(canonical[a]),
                GateNode::ShiftProduct(a, d) => GateNode::ShiftProduct(canonical[a], d),
                node => node,
            };
            canonical[i] = *definitions.entry(node).or_insert(i);
            nodes[i] = node;
        }
        let mut shared_weights = std::collections::BTreeMap::new();
        for (i, weight) in roots {
            *shared_weights.entry(canonical[i]).or_insert_with(E::zero) += weight;
        }
        let roots =
            shared_weights.into_iter().filter(|(_, weight)| !weight.is_zero()).collect::<Vec<_>>();
        needed.fill(false);
        for &(i, _) in &roots {
            needed[i] = true;
        }
        for i in (0..nodes.len()).rev() {
            if !needed[i] {
                continue;
            }
            match nodes[i] {
                GateNode::Add(a, b) | GateNode::Sub(a, b) | GateNode::Mul(a, b) => {
                    needed[a] = true;
                    needed[b] = true;
                }
                GateNode::Neg(a) | GateNode::ShiftProduct(a, _) => needed[a] = true,
                _ => {}
            }
        }
        let needed =
            needed.iter().enumerate().filter_map(|(i, &n)| n.then_some(i)).collect::<Vec<_>>();
        let mut live_frontier = vec![false; frontier.len()];
        for &i in &needed {
            if let GateNode::Input(slot, _) = nodes[i] {
                live_frontier[slot] = true;
            }
        }
        let mut next_slot = 0;
        let mut translation = Vec::with_capacity(frontier.len());
        for &live in &live_frontier {
            translation.push(next_slot);
            next_slot += usize::from(live);
        }
        let frontier = frontier
            .into_iter()
            .zip(live_frontier)
            .filter_map(|(form, live)| live.then_some(form))
            .collect::<Vec<_>>();
        for &i in &needed {
            if let GateNode::Input(slot, offset) = nodes[i] {
                nodes[i] = GateNode::Input(translation[slot], offset);
            }
        }
        let first_base = frontier
            .iter()
            .map(|form| base(form.constant) && form.terms.iter().all(|&(_, c)| base(c)))
            .collect::<Vec<_>>();
        let classify = |first: bool| {
            let mut is_base = vec![false; nodes.len()];
            let mut slots = vec![usize::MAX; nodes.len()];
            let mut base_len = 0;
            let mut extension_len = 0;
            for &i in &needed {
                is_base[i] = match nodes[i] {
                    GateNode::Input(j, offset) => first && first_base[j] && base(offset),
                    GateNode::Constant(c) => base(c),
                    GateNode::Add(a, b) | GateNode::Sub(a, b) | GateNode::Mul(a, b) => {
                        is_base[a] && is_base[b]
                    }
                    GateNode::Neg(a) => is_base[a],
                    GateNode::ShiftProduct(a, delta) => is_base[a] && base(delta),
                };
                let slot = if is_base[i] { &mut base_len } else { &mut extension_len };
                slots[i] = *slot;
                *slot += 1;
            }
            GateLayout { base: is_base, slots, base_len, extension_len }
        };
        let first_layout = classify(true);
        let later_layout = classify(false);
        let structural = structurally_base::<F, E>(program);
        // A base public coefficient can collapse the entire frontier.
        let base_gates = !frontier.is_empty() && roots.iter().all(|&(root, _)| structural[root]);
        debug_assert!(!base_gates || first_layout.extension_len == 0);
        Self { nodes, needed, roots, frontier, first_layout, later_layout, base_gates }
    }

    fn run<F: Field, B: AbstractField<F = F> + Copy, P: AbstractExtensionField<B> + Copy>(
        &self,
        base_input: impl Fn(usize) -> B,
        input: impl Fn(usize) -> P,
        layout: &GateLayout,
        constants: &[P],
        weights: &[P],
        s: &mut Scratch<B, P>,
    ) -> P
    where
        E: ExtensionField<F>,
    {
        let base = &layout.base;
        let slots = &layout.slots;
        for &i in &self.needed {
            if base[i] {
                s.base[slots[i]] = match self.nodes[i] {
                    GateNode::Input(v, offset) => {
                        if offset.is_zero() {
                            base_input(v)
                        } else {
                            base_input(v) + constants[i].as_base_slice()[0]
                        }
                    }
                    GateNode::Constant(_) => constants[i].as_base_slice()[0],
                    GateNode::Add(a, b) => s.base[slots[a]] + s.base[slots[b]],
                    GateNode::Sub(a, b) => s.base[slots[a]] - s.base[slots[b]],
                    GateNode::Mul(a, b) => s.base[slots[a]] * s.base[slots[b]],
                    GateNode::Neg(a) => -s.base[slots[a]],
                    GateNode::ShiftProduct(a, _) => {
                        let x = s.base[slots[a]];
                        x * (x + constants[i].as_base_slice()[0])
                    }
                };
            } else {
                let read = |i| {
                    if base[i] {
                        P::from_base(s.base[slots[i]])
                    } else {
                        s.extension[slots[i]]
                    }
                };
                s.extension[slots[i]] = match self.nodes[i] {
                    GateNode::Input(v, offset) => {
                        if offset.is_zero() {
                            input(v)
                        } else {
                            input(v) + constants[i]
                        }
                    }
                    GateNode::Constant(_) => constants[i],
                    GateNode::Add(a, b) => read(a) + read(b),
                    GateNode::Sub(a, b) => read(a) - read(b),
                    GateNode::Mul(a, b) if base[a] => s.extension[slots[b]] * s.base[slots[a]],
                    GateNode::Mul(a, b) if base[b] => s.extension[slots[a]] * s.base[slots[b]],
                    GateNode::Mul(a, b) => s.extension[slots[a]] * s.extension[slots[b]],
                    GateNode::Neg(a) => -read(a),
                    GateNode::ShiftProduct(a, delta) => {
                        let x = read(a);
                        if delta == -E::one() {
                            x.square() - x
                        } else if delta.is_zero() {
                            x.square()
                        } else if delta.as_base_slice()[1..].iter().all(Field::is_zero) {
                            x.square() + x * constants[i].as_base_slice()[0]
                        } else {
                            x.square() + x * constants[i]
                        }
                    }
                };
            }
        }
        self.roots
            .iter()
            .zip(weights)
            .map(
                |(&(i, _), &w)| {
                    if base[i] {
                        w * s.base[slots[i]]
                    } else {
                        w * s.extension[slots[i]]
                    }
                },
            )
            .sum()
    }
}

const GATE_TILE: usize = 512;
enum Projection<F, E> {
    Base(Affine<F>),
    Extension(Affine<E>),
}
struct GateTile<F, E> {
    base: Vec<F>,
    extension: Vec<E>,
}
struct GateFrontier<F, E> {
    tiles: Vec<GateTile<F, E>>,
    padding: GateTile<F, E>,
    slots: Vec<(bool, usize)>,
    stride: (usize, usize),
    stored: usize,
    total: usize,
}
impl<F: Field, E: ExtensionField<F>> GateFrontier<F, E> {
    fn at(&self, row: usize) -> (&GateTile<F, E>, usize) {
        if row >= self.stored {
            (&self.padding, 0)
        } else {
            (&self.tiles[row / GATE_TILE], row % GATE_TILE)
        }
    }
    fn padding(&self, column: usize) -> E {
        let (base, i) = self.slots[column];
        if base {
            E::from_base(self.padding.base[i])
        } else {
            self.padding.extension[i]
        }
    }
    fn pair(
        &self,
        column: usize,
        start: usize,
        step: usize,
        len: usize,
    ) -> ([F::Packing; 2], [E::ExtensionPacking; 2]) {
        let (base, i) = self.slots[column];
        if base {
            let b = [0, 1].map(|side| {
                F::Packing::from_fn(|lane| {
                    let row = start + step * lane + side;
                    if lane >= len || row >= self.total {
                        return F::zero();
                    }
                    let (tile, offset) = self.at(row);
                    tile.base[offset * self.stride.0 + i]
                })
            });
            (b, [E::ExtensionPacking::zero(); 2])
        } else {
            let e = [0, 1].map(|side| {
                crate::engine::gkr::pack_rows::<F, E, 1>(len, |lane| {
                    let row = start + step * lane + side;
                    if row >= self.total {
                        return [E::zero()];
                    }
                    let (tile, offset) = self.at(row);
                    [tile.extension[offset * self.stride.1 + i]]
                })[0]
            });
            ([F::Packing::zero(); 2], e)
        }
    }

    fn base_quad(&self, column: usize, start: usize, step: usize, len: usize) -> [F::Packing; 4] {
        let (base, i) = self.slots[column];
        debug_assert!(base);
        core::array::from_fn(|side| {
            F::Packing::from_fn(|lane| {
                let row = start + step * lane + side;
                if lane >= len || row >= self.total {
                    return F::zero();
                }
                let (tile, offset) = self.at(row);
                tile.base[offset * self.stride.0 + i]
            })
        })
    }
}

/// Values outside the exact support are a single scalar pad. Folding only
/// transports the delta; the pad's EQ mass stays one.
struct Delta<T> {
    start: usize,
    values: Vec<T>,
    pad: T,
}
impl<T: Field> Delta<T> {
    fn value(&self, row: usize) -> T {
        row.checked_sub(self.start)
            .and_then(|i| self.values.get(i))
            .copied()
            .unwrap_or_else(T::zero)
    }
    fn fold<F: Field, E: ExtensionField<F>>(&self, r: E, base: impl Fn(T) -> E + Sync) -> Delta<E> {
        if self.values.is_empty() {
            return Delta { start: 0, values: Vec::new(), pad: base(self.pad) };
        }
        let start = self.start / 2;
        let end = (self.start + self.values.len()).div_ceil(2);
        let values = (start..end)
            .into_par_iter()
            .map(|i| {
                let a = self.value(2 * i);
                base(a) + r * base(self.value(2 * i + 1) - a)
            })
            .collect();
        Delta { start, values, pad: base(self.pad) }
    }
    fn endpoints(&self, pairs: usize) -> [T; 2] {
        let pad = T::from_canonical_usize(pairs) * self.pad;
        self.values
            .par_iter()
            .enumerate()
            .fold(
                || [T::zero(); 2],
                |mut sum, (i, &v)| {
                    sum[(i + self.start) & 1] += v;
                    sum
                },
            )
            .reduce(|| [T::zero(); 2], |a, b| [a[0] + b[0], a[1] + b[1]])
            .map(|v| v + pad)
    }
}

use crate::engine::raw::row_extent;
fn padding<F: Field>(matrix: &CompressedMatrix<F>, column: usize) -> F {
    let extent = row_extent(matrix);
    if extent.len() == matrix.total_height {
        return F::zero();
    }
    matrix.get(if extent.start != 0 { 0 } else { matrix.total_height - 1 }, column)
}

#[derive(Clone, Copy)]
pub enum PrepRows<'a, F> {
    Original(crate::engine::raw::DenseRows<'a, F>),
    Virtual(crate::schema::virtual_prep::PlacedRows<'a, F>),
}

impl<F: Field> PrepRows<'_, F> {
    pub(crate) fn dimensions(self) -> p3_matrix::Dimensions {
        match self {
            Self::Original(m) => p3_matrix::Dimensions { width: m.width(), height: m.total_height },
            Self::Virtual(m) => {
                p3_matrix::Dimensions { width: m.width(), height: 1 << m.placement().log_height() }
            }
        }
    }
}

/// One Boolean row source for lookup leaves and the joint row frontier.
/// Main uses physical regional addresses. Prep and positional polynomials
/// use the original coordinates recovered from the same family placement.
pub struct RowSources<'a, F, R = std::convert::Infallible> {
    main: MainRows<'a, F, R>,
    prep: Option<PrepRows<'a, F>>,
    placement: Option<&'a crate::schema::virtual_prep::FamilyPlacement>,
    index_origin: Option<(usize, u32)>,
}

impl<F: Copy, R> Copy for RowSources<'_, F, R> {}
impl<F: Copy, R> Clone for RowSources<'_, F, R> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, F: Field, R> RowSources<'a, F, R> {
    pub fn new(main: &'a CompressedMatrix<F>, prep: Option<PrepRows<'a, F>>) -> Self {
        Self::with_main(MainRows::Compressed(main.into()), prep)
    }
    pub fn with_main(main: MainRows<'a, F, R>, prep: Option<PrepRows<'a, F>>) -> Self {
        let placement = match prep {
            Some(PrepRows::Virtual(rows)) => Some(rows.placement()),
            _ => None,
        };
        if let Some(p) = placement {
            assert_eq!(main.height(), 1 << p.log_height());
        }
        Self { main, prep, placement, index_origin: None }
    }

    pub(crate) fn with_index_origin(mut self, origin: Option<(usize, u32)>) -> Self {
        self.index_origin = origin;
        self
    }

    pub fn index_start(self, origin: usize) -> u32 {
        let (field, start) = self.index_origin.expect("native index origin");
        assert_eq!(field, origin);
        start
    }

    pub(crate) fn with_placement(
        mut self,
        placement: Option<&'a crate::schema::virtual_prep::FamilyPlacement>,
    ) -> Self {
        if let Some(p) = placement {
            assert_eq!(self.main.height(), 1 << p.log_height());
            self.placement = Some(p);
        }
        self
    }

    pub fn at(self, row: usize, var: RowVar) -> F {
        match var {
            RowVar::Scope => F::from_canonical_usize(
                self.placement.and_then(|p| p.locate(row)).map_or(0, |(piece, _)| piece.scope),
            ),
            RowVar::Source(Source::Main(c)) => self.main.get(row, c),
            RowVar::Source(Source::Prep(c)) => match self.prep.expect("trusted Prep source") {
                PrepRows::Original(m) => m.get(row, c),
                PrepRows::Virtual(m) => m.get(row, c),
            },
            _ => {
                let (row, height) = match self.placement {
                    Some(p) => {
                        let Some((piece, local)) = p.locate(row) else { return F::zero() };
                        (local, 1 << piece.log_height)
                    }
                    None => (row, self.main.height()),
                };
                match var {
                    RowVar::First => F::from_bool(row == 0),
                    RowVar::Last => F::from_bool(row + 1 == height),
                    RowVar::Index => F::from_canonical_usize(row),
                    RowVar::IndexLimb { origin, high } => {
                        let offset = self.index_start(origin) + row as u32;
                        F::from_canonical_u16((offset >> (16 * u32::from(high))) as u16)
                    }
                    _ => unreachable!(),
                }
            }
        }
    }

    pub fn extent(self, var: RowVar) -> std::ops::Range<usize> {
        let total = self.main.height();
        match var {
            RowVar::Source(Source::Main(_)) => self.main.extent(),
            RowVar::Source(Source::Prep(_)) => match self.prep.expect("trusted Prep source") {
                PrepRows::Original(m) => row_extent(m.matrix),
                // Padding can occur between live rows. A single interval may
                // only give an envelope, never a prefix of packed live rows.
                PrepRows::Virtual(m) => m.extent(),
            },
            RowVar::First if self.placement.is_none_or(|p| p.identity().is_some()) => 0..1,
            RowVar::Last if self.placement.is_none_or(|p| p.identity().is_some()) => {
                total - 1..total
            }
            RowVar::Scope if self.placement.is_none_or(|p| p.identity().is_some()) => 0..0,
            _ => 0..total,
        }
    }

    pub fn main(self) -> MainRows<'a, F, R> {
        self.main
    }
    pub fn prep(self) -> Option<PrepRows<'a, F>> {
        self.prep
    }
    pub fn replace_main(self, main: MainRows<'a, F, R>) -> Self {
        assert_eq!(self.main.dimensions(), main.dimensions());
        Self { main, ..self }
    }

    pub fn padding(self, var: RowVar) -> F {
        match var {
            RowVar::Scope => F::from_canonical_usize(
                self.placement.and_then(|p| p.identity()).map_or(0, |piece| piece.scope),
            ),
            RowVar::Source(Source::Main(c)) => match self.main {
                MainRows::Compressed(m) => padding(m.matrix, c),
                MainRows::Packed(m) => m.get(m.stored, c),
                MainRows::Resident(m) => m.padding[c],
            },
            RowVar::Source(Source::Prep(c)) => match self.prep.expect("trusted Prep source") {
                PrepRows::Original(m) => padding(m.matrix, c),
                PrepRows::Virtual(m) => m.padding(c),
            },
            _ => F::zero(),
        }
    }
}

fn binding_track<F: Field, E: ExtensionField<F>, R: Sync>(
    binding: &Affine<E>,
    rows: RowSources<'_, F, R>,
) -> Delta<E> {
    let mut support = rows.main.height()..0;
    let mut pad = binding.constant;
    for &(var, coefficient) in &binding.terms {
        if coefficient.is_zero() {
            continue;
        }
        let span = rows.extent(var);
        pad += coefficient * rows.padding(var);
        if !span.is_empty() {
            support.start = support.start.min(span.start);
            support.end = support.end.max(span.end);
        }
    }
    let projection = LinearProjection::<F, E, _, 1>::new(
        [binding.constant - pad],
        &binding
            .terms
            .iter()
            .filter(|(_, c)| !c.is_zero())
            .map(|&(key, value)| (key, [value]))
            .collect::<Vec<_>>(),
    );
    let start = support.start.min(support.end);
    let mut values = vec![E::zero(); support.len()];
    values.par_chunks_mut(GATE_TILE).enumerate().for_each(|(tile, out)| {
        projection.add_tile(start + tile * GATE_TILE, out, |row, var| rows.at(row, var))
    });
    Delta { start, values, pad }
}

#[cfg(test)]
pub(crate) fn check_scalar_tracks<F: Field, E: ExtensionField<F>>(
    form: &Affine<E>,
    main: &CompressedMatrix<F>,
    prep: &CompressedMatrix<F>,
    challenges: &[E],
) {
    let mut binding = binding_track(
        form,
        RowSources::<_, std::convert::Infallible>::new(main, Some(PrepRows::Original(prep.into()))),
    );
    let mut dense = (0..main.total_height)
        .map(|row| {
            form.evaluate_base(|var| match var {
                RowVar::Source(Source::Main(c)) => main.get(row, c),
                RowVar::Source(Source::Prep(c)) => prep.get(row, c),
                RowVar::First => F::from_bool(row == 0),
                RowVar::Last => F::from_bool(row + 1 == main.total_height),
                RowVar::Index => F::from_canonical_usize(row),
                RowVar::IndexLimb { .. } => unreachable!("fixture uses an unshifted index"),
                RowVar::Scope => F::zero(),
            })
        })
        .collect::<Vec<_>>();
    let rows = row_extent(main);
    let pad = padding(main, 1);
    let count =
        Delta { start: rows.start, values: rows.map(|r| main.get(r, 1) - pad).collect(), pad };
    let mut dense_count =
        (0..main.total_height).map(|r| E::from_base(main.get(r, 1))).collect::<Vec<_>>();
    let endpoints =
        |values: &[E]| [0, 1].map(|s| values.iter().skip(s).step_by(2).copied().sum::<E>());
    assert_eq!(count.endpoints(dense_count.len() / 2).map(E::from_base), endpoints(&dense_count));
    let mut folded_count = None;
    for (round, &r) in challenges.iter().enumerate() {
        let eq = EqPolynomial::new(challenges[..challenges.len() - round].to_vec()).evals();
        assert_eq!(
            binding.pad
                + binding.values.iter().zip(&eq[binding.start..]).map(|(&a, &w)| a * w).sum::<E>(),
            dense.iter().zip(&eq).map(|(&a, &w)| a * w).sum::<E>(),
        );
        binding = binding.fold::<F, E>(r, |x| x);
        let fold = |values: &[E]| {
            values.chunks_exact(2).map(|v| v[0] + r * (v[1] - v[0])).collect::<Vec<_>>()
        };
        dense = fold(&dense);
        dense_count = fold(&dense_count);
        let next_count = folded_count.as_ref().map_or_else(
            || count.fold::<F, E>(r, E::from_base),
            |v: &Delta<E>| v.fold::<F, E>(r, |x| x),
        );
        if dense_count.len() > 1 {
            assert_eq!(next_count.endpoints(dense_count.len() / 2), endpoints(&dense_count));
        }
        folded_count = Some(next_count);
    }
    assert_eq!(binding.pad + binding.value(0), dense[0]);
    let count = folded_count.unwrap();
    assert_eq!(count.pad + count.value(0), dense_count[0]);
}

enum CountTrack<F, E> {
    Base(Delta<F>),
    Folded(Delta<E>),
}

pub struct RowChip<'a, F: Field, E: ExtensionField<F>> {
    pub program: &'a Program<E>,
    pub main: &'a CompressedMatrix<F>,
    rows: RowSources<'a, F>,
    pub height: usize,
    pub q: Vec<E>,
    pub gate_weights: &'a [E],
    gate_constants: Vec<E::ExtensionPacking>,
    root_weights: Vec<E::ExtensionPacking>,
    gate_columns: Option<GateFrontier<F, E>>,
    gate_folded: Option<PackedRows<F, E>>,
    gate_sum: E,
    count_values: Option<CountTrack<F, E>>,
    point_lsb: Vec<E>,
    binding_values: Option<Delta<E>>,
    binding_root: E,
    binding_suffix: E,
    count_sum: E,
}

/// Column packs hold the even and odd rows needed by the next LSB fold.
/// Whole padding blocks remain virtual; partial blocks retain exact row order.
struct PackedRows<F: Field, E: ExtensionField<F>> {
    pairs: Vec<[E::ExtensionPacking; 2]>,
    padding: Vec<E>,
    width: usize,
    stored: usize,
}
impl<F: Field, E: ExtensionField<F>> PackedRows<F, E> {
    fn from_frontier(columns: GateFrontier<F, E>, r: E) -> Self {
        let width = columns.slots.len();
        let lanes = F::Packing::WIDTH;
        let stored = columns.stored.div_ceil(2);
        let mut pairs = vec![[E::ExtensionPacking::zero(); 2]; stored.div_ceil(2 * lanes) * width];
        let r = E::ExtensionPacking::from_f(r);
        pairs.par_chunks_mut(width).enumerate().for_each(|(block, out)| {
            for (i, pair) in out.iter_mut().enumerate() {
                *pair = [0, 1].map(|side| {
                    let (base, ext) = columns.pair(i, 4 * block * lanes + 2 * side, 4, lanes);
                    if columns.slots[i].0 {
                        E::ExtensionPacking::from_base(base[0]) + r * (base[1] - base[0])
                    } else {
                        ext[0] + r * (ext[1] - ext[0])
                    }
                });
            }
        });
        let padding = (0..width).map(|i| columns.padding(i)).collect();
        Self { pairs, padding, width, stored }
    }

    fn from_quarter(columns: GateFrontier<F, E>, past: E, current: E) -> Self {
        let width = columns.slots.len();
        let lanes = F::Packing::WIDTH;
        let stored = columns.stored.div_ceil(4);
        let mut pairs = vec![[E::ExtensionPacking::zero(); 2]; stored.div_ceil(2 * lanes) * width];
        let a = E::one() - past;
        let b = E::one() - current;
        let weights =
            [a * b, past * b, a * current, past * current].map(E::ExtensionPacking::from_f);
        pairs.par_chunks_mut(width).enumerate().for_each(|(block, out)| {
            for (i, pair) in out.iter_mut().enumerate() {
                *pair = [0, 1].map(|side| {
                    let v = columns.base_quad(i, 8 * block * lanes + 4 * side, 8, lanes);
                    weights[0] * v[0] + weights[1] * v[1] + weights[2] * v[2] + weights[3] * v[3]
                });
            }
        });
        let padding = (0..width).map(|i| columns.padding(i)).collect();
        Self { pairs, padding, width, stored }
    }

    fn pair(&self, block: usize, column: usize) -> [E::ExtensionPacking; 2] {
        self.pairs
            .get(block * self.width + column)
            .copied()
            .unwrap_or_else(|| [E::ExtensionPacking::from_f(self.padding[column]); 2])
    }

    fn bind(&mut self, r: E) {
        let lanes = F::Packing::WIDTH;
        let stored = self.stored.div_ceil(2);
        let r = E::ExtensionPacking::from_f(r);
        let mut next =
            vec![[E::ExtensionPacking::zero(); 2]; stored.div_ceil(2 * lanes) * self.width];
        next.par_chunks_mut(self.width).enumerate().for_each(|(block, out)| {
            for (col, pair) in out.iter_mut().enumerate() {
                let folded = [0, 1].map(|i| {
                    let [a, b] = self.pair(2 * block + i, col);
                    a + r * (b - a)
                });
                *pair = [0, 1].map(|side| {
                    E::ExtensionPacking::from_base_fn(|c| {
                        let p = folded.each_ref().map(|v| v.as_base_slice()[c].as_slice());
                        F::Packing::from_fn(|lane| {
                            let i = 2 * lane + side;
                            p[i / lanes][i % lanes]
                        })
                    })
                });
            }
        });
        self.pairs = next;
        self.stored = stored;
    }
}

fn packed_eq<F: Field, E: ExtensionField<F>>(point: &[E]) -> Vec<E::ExtensionPacking> {
    let eq = EqPolynomial::new(point.to_vec()).evals();
    eq.par_chunks(F::Packing::WIDTH)
        .map(|values| {
            E::ExtensionPacking::from_base_fn(|c| {
                F::Packing::from_fn(|lane| {
                    values.get(lane).map_or_else(F::zero, |v| v.as_base_slice()[c])
                })
            })
        })
        .collect()
}

impl<'a, F: Field, E: ExtensionField<F>> RowChip<'a, F, E> {
    pub fn new(
        program: &'a Program<E>,
        main: &'a CompressedMatrix<F>,
        prep: Option<&'a CompressedMatrix<F>>,
        binding: Affine<E>,
        q: Vec<E>,
        gate_weights: &'a [E],
    ) -> Self {
        Self::with_rows(
            program,
            RowSources::new(main, prep.map(|matrix| PrepRows::Original(matrix.into()))),
            binding,
            q,
            gate_weights,
        )
    }

    pub(crate) fn with_rows(
        program: &'a Program<E>,
        rows: RowSources<'a, F>,
        binding: Affine<E>,
        q: Vec<E>,
        gate_weights: &'a [E],
    ) -> Self {
        Self::with_optional_binding(program, rows, Some(binding), q, gate_weights)
    }

    fn with_optional_binding(
        program: &'a Program<E>,
        rows: RowSources<'a, F>,
        binding: Option<Affine<E>>,
        q: Vec<E>,
        gate_weights: &'a [E],
    ) -> Self {
        let MainRows::Compressed(main) = rows.main else {
            unreachable!("CPU rows use host matrices")
        };
        let height = main.total_height.ilog2() as usize;
        assert!(binding.is_none() || program.lookups.is_empty() || q.len() == height);
        let count_values =
            program.step_count.as_ref().filter(|(_, c)| !c.is_empty()).map(|(_, cols)| {
                let span = row_extent(main.matrix);
                let pad = cols.iter().map(|&c| padding(main.matrix, c)).sum::<F>();
                let values = span
                    .clone()
                    .into_par_iter()
                    .map(|row| cols.iter().map(|&c| main.get(row, c)).sum::<F>() - pad)
                    .collect();
                Delta { start: span.start, values, pad }
            });
        let count_sum = count_values.as_ref().map_or_else(E::zero, |v| {
            E::from_base(
                v.values.par_iter().copied().sum::<F>()
                    + F::from_canonical_usize(main.total_height) * v.pad,
            )
        });
        let binding_values = binding
            .filter(|_| !program.lookups.is_empty())
            .map(|binding| binding_track(&binding, rows));
        Self {
            program,
            main: main.matrix,
            rows,
            height,
            q,
            gate_weights,
            gate_constants: Vec::new(),
            root_weights: Vec::new(),
            gate_columns: None,
            gate_folded: None,
            gate_sum: E::zero(),
            count_values: count_values.map(CountTrack::Base),
            point_lsb: Vec::new(),
            binding_values,
            binding_root: E::zero(),
            binding_suffix: E::one(),
            count_sum,
        }
    }

    fn frontier_extent(&self, plan: &GatePlan<E>) -> usize {
        plan.frontier
            .iter()
            .flat_map(|f| &f.terms)
            .map(|&(var, _)| {
                let span = self.rows.extent(var);
                if span.is_empty() {
                    0
                } else {
                    span.end
                }
            })
            .max()
            .unwrap_or(0)
    }

    fn row_workspace(&self, plan: &GatePlan<E>) -> RowWorkspace {
        let base_forms = plan
            .frontier
            .iter()
            .filter(|f| {
                let base = |v: E| v.as_base_slice()[1..].iter().all(Field::is_zero);
                base(f.constant) && f.terms.iter().all(|&(_, c)| base(c))
            })
            .count();
        let binding = self.binding_values.as_ref().map_or(0, |d| {
            track_workspace::<E>(
                d.start,
                d.values.len(),
                d.values.capacity(),
                std::mem::size_of::<E>(),
            )
        });
        let counts = match &self.count_values {
            Some(CountTrack::Base(d)) => track_workspace::<E>(
                d.start,
                d.values.len(),
                d.values.capacity(),
                std::mem::size_of::<F>(),
            ),
            _ => 0,
        };
        let (evaluator, shared) = gate_workspace_parts::<F, E>(self.program);
        RowWorkspace {
            buffers: frontier_workspace::<F, E>(
                self.frontier_extent(plan),
                base_forms,
                plan.frontier.len() - base_forms,
                delayed_lift(self.program.gate_degree(), self.height, plan.base_gates),
            ) + binding
                + counts
                + gate_plan_workspace(self.program)
                + shared as u128
                + 3 * self.main.total_height as u128 * std::mem::size_of::<E>() as u128,
            evaluator,
        }
    }

    fn prepare_gate(&mut self, plan: &GatePlan<E>) {
        // Shared storage is reserved per source by gate_workspace_parts.
        if !plan.roots.is_empty() {
            self.gate_constants = plan
                .nodes
                .iter()
                .map(|node| match *node {
                    GateNode::Constant(v)
                    | GateNode::Input(_, v)
                    | GateNode::ShiftProduct(_, v) => E::ExtensionPacking::from_f(v),
                    _ => E::ExtensionPacking::zero(),
                })
                .collect();
            self.root_weights =
                plan.roots.iter().map(|&(_, w)| E::ExtensionPacking::from_f(w)).collect();
        }
        if plan.frontier.is_empty() {
            return;
        }
        let total = self.main.total_height;
        let stored = self.frontier_extent(plan);
        let read = |row, var| self.rows.at(row, var);
        let base = |v: E| v.as_base_slice()[1..].iter().all(Field::is_zero);
        let mut stride = (0, 0);
        let mut slots = Vec::with_capacity(plan.frontier.len());
        let projections = plan
            .frontier
            .iter()
            .map(|form| {
                if base(form.constant) && form.terms.iter().all(|&(_, c)| base(c)) {
                    slots.push((true, stride.0));
                    stride.0 += 1;
                    Projection::Base(form.as_base::<F>())
                } else {
                    slots.push((false, stride.1));
                    stride.1 += 1;
                    Projection::Extension(form.clone())
                }
            })
            .collect::<Vec<_>>();
        let tile = |start, n| {
            let mut base = Vec::with_capacity(n * stride.0);
            let mut extension = Vec::with_capacity(n * stride.1);
            for row in start..start + n {
                for form in &projections {
                    match form {
                        Projection::Base(f) => base.push(
                            f.constant + f.terms.iter().map(|&(v, c)| c * read(row, v)).sum::<F>(),
                        ),
                        Projection::Extension(f) => {
                            extension.push(f.evaluate_base(|v| read(row, v)))
                        }
                    }
                }
            }
            GateTile { base, extension }
        };
        let tiles = (0..stored.div_ceil(GATE_TILE))
            .into_par_iter()
            .map(|i| {
                let start = i * GATE_TILE;
                tile(start, GATE_TILE.min(stored - start))
            })
            .collect();
        let padding = if stored < total {
            tile(stored, 1)
        } else {
            GateTile { base: vec![F::zero(); stride.0], extension: vec![E::zero(); stride.1] }
        };
        tracing::debug!(
            main_width = self.program.main_width,
            prep_width = self.program.prep_width,
            base_frontier = stride.0,
            extension_frontier = stride.1,
            stored_rows = stored,
            logical_rows = total,
            "terminal gate frontier"
        );
        self.gate_columns = Some(GateFrontier { tiles, padding, slots, stride, stored, total });
    }

    fn gate_round(
        &self,
        plan: &GatePlan<E>,
        idx: usize,
        eq: &[E::ExtensionPacking],
        selector: E,
        inv: E,
    ) -> Vec<E> {
        let degree = self.program.gate_degree();
        if plan.roots.is_empty() {
            return vec![E::zero(); degree + 1];
        }
        if self.point_lsb.len() == 1 && delayed_lift(degree, self.height, plan.base_gates) {
            let skip = usize::from(!selector.is_zero());
            let mut values = self.second_base_round(plan, idx, eq, degree, skip);
            if skip == 0 {
                values[0] = self.gate_sum;
            } else {
                values[1] = (self.gate_sum - (E::one() - selector) * values[0]) * inv;
            }
            return values;
        }
        let first = self.point_lsb.is_empty();
        let layout = if first { &plan.first_layout } else { &plan.later_layout };
        let lanes = F::Packing::WIDTH;
        let len = 1usize << idx;
        let end = if first {
            self.gate_columns.as_ref().map_or(0, |c| c.stored)
        } else {
            self.gate_folded.as_ref().map_or(0, |m| m.stored)
        };
        // All frontier inputs in the virtual tail are the same valid Boolean
        // row. Its gate polynomial is identically zero through every fold.
        let blocks = end.div_ceil(2 * lanes).min(len.div_ceil(lanes));
        let skip = if first { 0 } else { usize::from(!selector.is_zero()) };
        let mut values = (0..blocks)
            .into_par_iter()
            .fold(
                || {
                    (
                        Scratch {
                            base: vec![F::Packing::zero(); layout.base_len],
                            extension: vec![E::ExtensionPacking::zero(); layout.extension_len],
                        },
                        vec![[F::Packing::zero(); 2]; plan.frontier.len()],
                        vec![[E::ExtensionPacking::zero(); 2]; plan.frontier.len()],
                        vec![E::ExtensionPacking::zero(); degree + 1],
                    )
                },
                |(mut scratch, mut base_pairs, mut pairs, mut out), block| {
                    let start = block * lanes;
                    let count = lanes.min(len - start);
                    for i in 0..plan.frontier.len() {
                        if first {
                            let (b, e) =
                                self.gate_columns.as_ref().unwrap().pair(i, 2 * start, 2, count);
                            base_pairs[i] = [b[0], b[1] - b[0]];
                            pairs[i] = [e[0], e[1] - e[0]];
                        } else {
                            let [a, b] = self.gate_folded.as_ref().unwrap().pair(block, i);
                            pairs[i] = [a, b - a];
                        }
                    }
                    for (t, value) in out.iter_mut().enumerate() {
                        if (first && t <= 1) || (!first && t == skip) {
                            continue;
                        }
                        let x = F::Packing::from_canonical_usize(t);
                        let gate = plan.run::<F, F::Packing, E::ExtensionPacking>(
                            |i| base_pairs[i][0] + base_pairs[i][1] * x,
                            |i| {
                                if first && self.gate_columns.as_ref().unwrap().slots[i].0 {
                                    E::ExtensionPacking::from_base(
                                        base_pairs[i][0] + base_pairs[i][1] * x,
                                    )
                                } else {
                                    pairs[i][0] + pairs[i][1] * x
                                }
                            },
                            layout,
                            &self.gate_constants,
                            &self.root_weights,
                            &mut scratch,
                        );
                        *value += eq[block] * gate;
                    }
                    (scratch, base_pairs, pairs, out)
                },
            )
            .map(|(_, _, _, s)| s)
            .reduce(
                || vec![E::ExtensionPacking::zero(); degree + 1],
                |mut a, b| {
                    for (a, b) in a.iter_mut().zip(b) {
                        *a += b;
                    }
                    a
                },
            )
            .into_iter()
            .map(sum_lanes::<F, E>)
            .collect::<Vec<_>>();
        if !first {
            if skip == 0 {
                values[0] = self.gate_sum;
            } else {
                values[1] = (self.gate_sum - (E::one() - selector) * values[0]) * inv;
            }
        }
        values
    }

    fn second_base_round(
        &self,
        plan: &GatePlan<E>,
        idx: usize,
        eq: &[E::ExtensionPacking],
        degree: usize,
        skip: usize,
    ) -> Vec<E> {
        let columns = self.gate_columns.as_ref().unwrap();
        let layout = &plan.first_layout;
        let past = self.point_lsb[0];
        let grid = (0..=degree).map(F::from_canonical_usize).collect::<Vec<_>>();
        let weights = grid
            .iter()
            .enumerate()
            .map(|(s, &node)| {
                let lagrange = grid
                    .iter()
                    .enumerate()
                    .filter(|&(i, _)| i != s)
                    .map(|(_, &other)| (past - E::from_base(other)) * (node - other).inverse())
                    .product::<E>();
                plan.roots
                    .iter()
                    .map(|&(_, w)| E::ExtensionPacking::from_f(w * lagrange))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let lanes = F::Packing::WIDTH;
        let len = 1usize << idx;
        let blocks = columns.stored.div_ceil(4 * lanes).min(len.div_ceil(lanes));
        (0..blocks)
            .into_par_iter()
            .fold(
                || {
                    (
                        Scratch {
                            base: vec![F::Packing::zero(); layout.base_len],
                            extension: Vec::new(),
                        },
                        vec![[F::Packing::zero(); 4]; columns.slots.len()],
                        vec![[F::Packing::zero(); 2]; columns.slots.len()],
                        vec![E::ExtensionPacking::zero(); degree + 1],
                    )
                },
                |(mut scratch, mut quad, mut at_x, mut out), block| {
                    let start = block * lanes;
                    let count = lanes.min(len - start);
                    for (i, values) in quad.iter_mut().enumerate() {
                        let [a00, a10, a01, a11] = columns.base_quad(i, 4 * start, 4, count);
                        *values = [a00, a10, a01 - a00, a11 - a10];
                    }
                    for (t, value) in out.iter_mut().enumerate() {
                        if t == skip {
                            continue;
                        }
                        let x = F::Packing::from_f(grid[t]);
                        for (pair, &[a00, a10, d0, d1]) in at_x.iter_mut().zip(&quad) {
                            let a = a00 + x * d0;
                            *pair = [a, (a10 + x * d1) - a];
                        }
                        let mut gate = E::ExtensionPacking::zero();
                        for (s, weights) in weights.iter().enumerate() {
                            // At a Boolean corner the original nonlinear gates vanish.
                            if t <= 1 && s <= 1 {
                                continue;
                            }
                            let s = F::Packing::from_f(grid[s]);
                            gate += plan.run::<F, F::Packing, E::ExtensionPacking>(
                                |i| at_x[i][0] + s * at_x[i][1],
                                |_| unreachable!("base gate plan"),
                                layout,
                                &self.gate_constants,
                                weights,
                                &mut scratch,
                            );
                        }
                        *value += eq[block] * gate;
                    }
                    (scratch, quad, at_x, out)
                },
            )
            .map(|(_, _, _, s)| s)
            .reduce(
                || vec![E::ExtensionPacking::zero(); degree + 1],
                |mut a, b| {
                    for (a, b) in a.iter_mut().zip(b) {
                        *a += b;
                    }
                    a
                },
            )
            .into_iter()
            .map(sum_lanes::<F, E>)
            .collect()
    }

    fn binding_round(&self, idx: usize, eq: &[E::ExtensionPacking]) -> [E; 2] {
        let Some(track) = &self.binding_values else { return [E::zero(); 2] };
        let lanes = F::Packing::WIDTH;
        if track.values.is_empty() {
            return [track.pad, E::zero()];
        }
        let first = track.start / (2 * lanes);
        let last = (track.start + track.values.len()).div_ceil(2 * lanes);
        let mut sums = eq[first..last]
            .par_iter()
            .enumerate()
            .fold(
                || [E::ExtensionPacking::zero(); 2],
                |mut out, (block, &eq)| {
                    let row = (first + block) * lanes;
                    let len = lanes.min((1 << idx) - row);
                    let pair = |side| {
                        E::ExtensionPacking::from_base_fn(|c| {
                            F::Packing::from_fn(|lane| {
                                if lane < len {
                                    track.value(2 * (row + lane) + side).as_base_slice()[c]
                                } else {
                                    F::zero()
                                }
                            })
                        })
                    };
                    let (a, b) = (pair(0), pair(1));
                    out[0] += eq * a;
                    out[1] += eq * (b - a);
                    out
                },
            )
            .reduce(|| [E::ExtensionPacking::zero(); 2], |a, b| [a[0] + b[0], a[1] + b[1]])
            .map(sum_lanes::<F, E>);
        sums[0] += track.pad;
        sums
    }

    fn count_round(&self, idx: usize) -> [E; 2] {
        match self.count_values.as_ref().unwrap() {
            CountTrack::Base(v) => v.endpoints(1 << idx).map(E::from_base),
            CountTrack::Folded(v) => v.endpoints(1 << idx),
        }
    }

    fn bind(&mut self, idx: usize, r: E, delay_gate_lift: bool) {
        if idx == 0 {
            self.gate_columns = None;
            self.gate_folded = None;
            self.count_values = None;
            self.binding_values = None;
            self.point_lsb.push(r);
            return;
        }
        if let Some(m) = &mut self.gate_folded {
            m.bind(r);
        } else if self.point_lsb.len() == 1 {
            self.gate_folded =
                self.gate_columns.take().map(|c| PackedRows::from_quarter(c, self.point_lsb[0], r));
        } else if !delay_gate_lift {
            self.gate_folded = self.gate_columns.take().map(|c| PackedRows::from_frontier(c, r));
        }
        if let Some(track) = self.count_values.take() {
            self.count_values = Some(CountTrack::Folded(match track {
                CountTrack::Base(v) => v.fold::<F, E>(r, E::from_base),
                CountTrack::Folded(v) => v.fold::<F, E>(r, |x| x),
            }));
        }
        if let Some(track) = &mut self.binding_values {
            *track = track.fold::<F, E>(r, |x| x);
            let q = self.q[idx];
            self.binding_suffix *= q * r + (E::one() - q) * (E::one() - r);
        }
        self.point_lsb.push(r);
    }

    pub(crate) fn original_values(&self, point: &[E], eq: &[E]) -> (Vec<E>, Vec<E>) {
        (self.prep_values(point, eq), self.main_values(eq))
    }

    pub(crate) fn main_values(&self, eq: &[E]) -> Vec<E> {
        crate::engine::openings::evaluate_columns(
            self.main,
            eq,
            &(0..self.program.main_width).collect::<Vec<_>>(),
        )
    }

    pub(crate) fn prep_values(&self, point: &[E], eq: &[E]) -> Vec<E> {
        match self.rows.prep {
            None => Vec::new(),
            Some(PrepRows::Original(p)) => crate::engine::openings::evaluate_columns(
                p.matrix,
                eq,
                &(0..self.program.prep_width).collect::<Vec<_>>(),
            ),
            Some(PrepRows::Virtual(p)) => p.evaluate(point),
        }
    }

    pub fn terminal_sources(&self) -> (Vec<E>, Vec<E>) {
        let point = self.point_lsb.iter().rev().copied().collect::<Vec<_>>();
        self.original_values(&point, &EqPolynomial::new(point.clone()).evals())
    }
}

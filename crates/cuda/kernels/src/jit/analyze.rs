//! Gate dependency analysis and evaluation-group planning.

use super::{E, F};
use p3_field::{AbstractExtensionField, Field};
use prover_core::ir::program::{Known, Node, Program, Source};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn is_base_ext(x: E) -> bool {
    <E as AbstractExtensionField<F>>::as_base_slice(&x)[1..].iter().all(Field::is_zero)
}

pub(super) fn structurally_base_nodes(program: &Program<E>) -> Vec<bool> {
    let mut res = Vec::with_capacity(program.nodes.len());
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
            Node::Constant(x) => is_base_ext(x),
            Node::Add(a, b) | Node::Sub(a, b) | Node::Mul(a, b) => res[a] && res[b],
            Node::Neg(a) => res[a],
        };
        res.push(base);
    }
    res
}

pub(super) fn ext_round_base_nodes(program: &Program<E>, raw_base: &[bool]) -> Vec<bool> {
    // In folded-ext rounds, Source columns and folded positional vars (First/Last/Index/Extra)
    // become QuinticExt, while row_degree==0 base constants stay Field.
    let mut res = Vec::with_capacity(program.nodes.len());
    for (i, node) in program.nodes.iter().enumerate() {
        let base = if program.info[i].row_degree == 0 {
            raw_base[i]
        } else {
            match *node {
                Node::Constant(x) => is_base_ext(x),
                Node::Add(a, b) | Node::Sub(a, b) | Node::Mul(a, b) => res[a] && res[b],
                Node::Neg(a) => res[a],
                _ => false,
            }
        };
        res.push(base);
    }
    res
}

#[derive(Clone, Copy)]
pub(super) enum LeafKind {
    ConstBaseLit(u32),
    ConstBaseSlot(usize),
    ConstExtSlot(usize),
    ColumnSum { seed: usize, column: usize, weight: usize, count: usize, bias: u32 },
    Main(usize),
    Prep(usize),
    Extra(usize),
    First,
    Last,
    Index,
}

// A recursive lookup can contain hundreds of contiguous challenge-weighted
// columns in a single gate. Bound its live coefficients and decode each column
// in the same loop, even when the gate cannot be partitioned at its root.
pub(super) fn bind_column_sums(
    program: &Program<E>,
    reachable: &[bool],
    leaves: &mut [Option<LeafKind>],
) {
    let mut uses = vec![0usize; program.nodes.len()];
    for (i, node) in program.nodes.iter().enumerate() {
        if reachable[i] {
            for child in gate_operands(node, leaves[i]).into_iter().flatten() {
                uses[child] += 1;
            }
        }
    }
    for &root in &program.gates {
        uses[root] += 1;
    }
    let mut runs = vec![None; leaves.len()];
    for (i, node) in program.nodes.iter().enumerate() {
        if !reachable[i] {
            continue;
        }
        let Node::Add(left, right) = *node else { continue };
        if leaves[i].is_some() {
            continue;
        }
        let Node::Mul(a, b) = program.nodes[right] else { continue };
        let (weight, source) = match (leaves[a], leaves[b]) {
            (Some(LeafKind::ConstExtSlot(w)), _) => (w, b),
            (_, Some(LeafKind::ConstExtSlot(w))) => (w, a),
            _ => continue,
        };
        let (column, bias) = match (leaves[source], &program.nodes[source]) {
            (Some(LeafKind::Main(col)), _) => (col, 0),
            (None, Node::Sub(col, offset)) => match (leaves[*col], leaves[*offset]) {
                (Some(LeafKind::Main(c)), Some(LeafKind::ConstBaseLit(b))) => (c, b),
                _ => continue,
            },
            _ => continue,
        };
        let run = match runs[left] {
            Some(LeafKind::ColumnSum { seed, column: c, weight: w, count, bias: b })
                if uses[left] == 1 && c + count == column && w + count == weight && b == bias =>
            {
                LeafKind::ColumnSum { seed, column: c, weight: w, count: count + 1, bias }
            }
            _ => LeafKind::ColumnSum { seed: left, column, weight, count: 1, bias },
        };
        runs[i] = Some(run);
        if matches!(run, LeafKind::ColumnSum { count: 4.., .. }) {
            leaves[i] = Some(run);
        }
    }
}

pub(super) fn gate_operands(node: &Node<E>, leaf: Option<LeafKind>) -> [Option<usize>; 2] {
    if let Some(leaf) = leaf {
        return match leaf {
            LeafKind::ColumnSum { seed, .. } => [Some(seed), None],
            _ => [None, None],
        };
    }
    match *node {
        Node::Add(a, b) | Node::Sub(a, b) | Node::Mul(a, b) => [Some(a), Some(b)],
        Node::Neg(a) => [Some(a), None],
        _ => unreachable!("gate node without an operation or a leaf binding"),
    }
}

/// Factor weighted gate sums before allocating evaluator groups. The weights
/// keep their original transcript slots regardless of which factor owns a gate.
pub(super) fn factor_roots(
    program: &Program<E>,
    roots: &[usize],
) -> BTreeMap<Option<usize>, Vec<(usize, usize)>> {
    const MIN_GATES: usize = 4;
    let operands = |root| match program.nodes[root] {
        Node::Mul(a, b) => [Some((a, b)), (a != b).then_some((b, a))],
        _ => [None, None],
    };
    let mut counts = BTreeMap::<usize, usize>::new();
    for &root in roots {
        for (factor, _) in operands(root).into_iter().flatten() {
            if (1..=2).contains(&program.info[factor].row_degree) {
                *counts.entry(factor).or_default() += 1;
            }
        }
    }
    let mut groups = BTreeMap::<Option<usize>, Vec<(usize, usize)>>::new();
    for (slot, &root) in roots.iter().enumerate() {
        let selected = operands(root)
            .into_iter()
            .flatten()
            .filter(|(f, _)| counts.get(f).is_some_and(|&n| n >= MIN_GATES))
            .max_by_key(|(f, _)| (counts[f], std::cmp::Reverse(*f)));
        let (factor, inner) = selected.map_or((None, root), |(f, other)| (Some(f), other));
        groups.entry(factor).or_default().push((inner, slot));
    }
    let mut residual = groups.remove(&None).unwrap_or_default();
    groups.retain(|_, gates| {
        if gates.len() < MIN_GATES {
            residual.extend(gates.iter().map(|&(_, slot)| (roots[slot], slot)));
            false
        } else {
            true
        }
    });
    if !residual.is_empty() {
        residual.sort_unstable_by_key(|&(_, slot)| slot);
        groups.insert(None, residual);
    }
    groups
}

pub(super) struct GateDag {
    pub(super) order: Vec<usize>,
    pub(super) uses: BTreeMap<usize, usize>,
    pub(super) sinks: BTreeMap<usize, Vec<usize>>,
    pub(super) factor: Option<usize>,
}

impl GateDag {
    pub(super) fn new(
        program: &Program<E>,
        leaves: &[Option<LeafKind>],
        pressure: &[usize],
        roots: &[(usize, usize)],
        factor: Option<usize>,
    ) -> Self {
        fn visit(
            id: usize,
            program: &Program<E>,
            leaves: &[Option<LeafKind>],
            pressure: &[usize],
            dag: &mut GateDag,
            visited: &mut BTreeSet<usize>,
        ) {
            if !visited.insert(id) {
                return;
            }
            let mut inputs = gate_operands(&program.nodes[id], leaves[id]);
            if let [Some(a), Some(b)] = inputs {
                if pressure[b] > pressure[a] {
                    inputs.swap(0, 1);
                }
            }
            for child in inputs.into_iter().flatten() {
                *dag.uses.entry(child).or_default() += 1;
                visit(child, program, leaves, pressure, dag, visited);
            }
            dag.order.push(id);
        }
        let mut dag =
            Self { order: Vec::new(), uses: BTreeMap::new(), sinks: BTreeMap::new(), factor };
        let mut visited = BTreeSet::new();
        if let Some(factor) = factor {
            dag.uses.insert(factor, 1);
            visit(factor, program, leaves, pressure, &mut dag, &mut visited);
        }
        for &(root, slot) in roots {
            *dag.uses.entry(root).or_default() += 1;
            dag.sinks.entry(root).or_default().push(slot);
            visit(root, program, leaves, pressure, &mut dag, &mut visited);
        }
        dag
    }

    fn fits(
        &self,
        program: &Program<E>,
        leaves: &[Option<LeafKind>],
        ext_base: &[bool],
        live_words: usize,
        operations: usize,
        ext_words: usize,
    ) -> bool {
        // Budget scalar words in the emitted folded evaluator, independent of the
        // compiler's additional ABI and arithmetic temporaries.
        if self.order.iter().filter(|&&id| leaves[id].is_none()).count() > operations {
            return false;
        }
        let words = |id: usize| match leaves[id] {
            Some(LeafKind::ConstBaseLit(_)) => 0,
            _ if ext_base[id] => 1,
            _ => ext_words,
        };
        let mut uses = self.uses.clone();
        let mut live = 0;
        for &id in &self.order {
            live += words(id);
            if live > live_words {
                return false;
            }
            for child in gate_operands(&program.nodes[id], leaves[id]).into_iter().flatten() {
                let count = uses.get_mut(&child).unwrap();
                *count -= 1;
                if *count == 0 {
                    live -= words(child);
                }
            }
            if let Some(sinks) = self.sinks.get(&id) {
                let count = uses.get_mut(&id).unwrap();
                *count -= sinks.len();
                if *count == 0 {
                    live -= words(id);
                }
            }
        }
        true
    }
}

// Separate independent packed lanes using the actual column dependencies of each gate.
pub(super) fn independent_lane_roots(
    program: &Program<E>,
    roots: &[(usize, usize)],
) -> Option<[Vec<(usize, usize)>; 4]> {
    let header = program.kernel_hints.shared_lane_header;
    if program.prep_width != 0 || program.public_width != 0 || program.main_width <= header {
        return None;
    }
    let lane_columns = program.main_width - header;
    let stride = lane_columns / 4;
    if (program.main_width > 180 && (header == 0 || header + 1 + stride > 96))
        || lane_columns % 4 != 0
    {
        return None;
    }
    // Shift has a shared header and four private lanes. Lane zero's
    // activity also enables the other lanes. Each evaluator loads shared
    // inputs locally, keeping them out of the live state across lane groups.
    let mut ancestry = Vec::<u8>::with_capacity(program.nodes.len());
    for node in &program.nodes {
        let mask = match *node {
            Node::Source(Source::Main(c)) if header != 0 && c <= header => 0,
            Node::Source(Source::Main(c)) => 1 << ((c - header) / stride),
            Node::Add(a, b) | Node::Sub(a, b) | Node::Mul(a, b) => ancestry[a] | ancestry[b],
            Node::Neg(a) => ancestry[a],
            _ => 0,
        };
        ancestry.push(mask);
    }
    let mut lanes: [Vec<_>; 4] = Default::default();
    for &(root, slot) in roots {
        let mask = ancestry[root];
        if mask.count_ones() > 1 {
            return None;
        }
        let lane = if mask == 0 { 0 } else { mask.trailing_zeros() as usize };
        lanes[lane].push((root, slot));
    }
    lanes.iter().all(|lane| !lane.is_empty()).then_some(lanes)
}

pub(super) fn partition_roots(
    program: &Program<E>,
    roots: &[(usize, usize)],
    factor: Option<usize>,
    leaves: &[Option<LeafKind>],
    pressure: &[usize],
    ext_base: &[bool],
    live_words: usize,
    operations: usize,
    ext_words: usize,
) -> Vec<GateDag> {
    let mut groups = Vec::new();
    let mut start = 0;
    while start < roots.len() {
        let remaining = roots.len() - start;
        let build = |n| GateDag::new(program, leaves, pressure, &roots[start..start + n], factor);
        let mut len = 1;
        let mut best = build(len);
        let mut next = (len * 2).min(remaining);
        while next > len {
            let candidate = build(next);
            if !candidate.fits(program, leaves, ext_base, live_words, operations, ext_words) {
                break;
            }
            best = candidate;
            len = next;
            next = (len * 2).min(remaining);
        }
        // Extending the root prefix keeps the previous evaluation order and
        // can only extend live ranges within it.
        while next > len + 1 {
            let mid = len + (next - len) / 2;
            let candidate = build(mid);
            if candidate.fits(program, leaves, ext_base, live_words, operations, ext_words) {
                len = mid;
                best = candidate;
            } else {
                next = mid;
            }
        }
        groups.push(best);
        start += len;
    }
    groups
}

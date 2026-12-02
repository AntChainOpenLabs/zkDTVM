//! Trusted, shared DAG lowered from NativeAir's symbolic description.

use ::protocol::interaction::native_request::{
    relation_bit, Relation, BOUNDED, BOUNDED_COUNT, CPU_ROOTED_SEND_MASK, CPU_ROWS_SLOT,
    CPU_SENT_BOUNDED_MASK, HASH_ROUND_MASK, NATIVE_RELATION_BUDGETS, RAM_INIT_SEND_MASK,
    RAM_LEDGER_SLOT, RAM_RECV_MASK, UNIT_REQUEST_MASK,
};
use std::collections::{BTreeMap, BTreeSet, HashMap};

use crate::engine::arithmetic::VerifierArithmetic;
use p3_field::{AbstractExtensionField, AbstractField, ExtensionField, Field};
use serde::{Deserialize, Serialize};

use crate::ir::{
    air::QuinticExtendable,
    symbolic::{SymbolicAirBuilder, SymbolicExpression, SymbolicVar},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum Source {
    Prep(usize),
    Main(usize),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RowVar {
    Source(Source),
    First,
    Last,
    Index,
    IndexLimb { origin: usize, high: bool },
    Scope,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Affine<E> {
    pub constant: E,
    pub terms: Vec<(RowVar, E)>,
}

impl<E: Field> Affine<E> {
    pub fn evaluate_base<F: Field>(&self, value: impl Fn(RowVar) -> F) -> E
    where
        E: ExtensionField<F>,
    {
        self.constant + self.terms.iter().map(|&(v, c)| c * value(v)).sum::<E>()
    }
    pub fn as_base<F: Field>(&self) -> Affine<F>
    where
        E: ExtensionField<F>,
    {
        let base = |x: E| {
            let limbs = x.as_base_slice();
            assert!(limbs[1..].iter().all(Field::is_zero), "finite tuple must remain base affine");
            limbs[0]
        };
        Affine {
            constant: base(self.constant),
            terms: self.terms.iter().map(|&(v, c)| (v, base(c))).collect(),
        }
    }
}

impl<E: VerifierArithmetic> Affine<E> {
    pub fn evaluate(&self, value: impl Fn(RowVar) -> E) -> E {
        self.constant + self.terms.iter().map(|&(v, c)| c * value(v)).sum::<E>()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Known {
    Public(usize),
    Alpha,
    BetaPower(usize),
    First,
    Last,
    Index,
    // The recursive reader identity hashes these serde ordinals.
    #[doc(hidden)]
    Reserved6(::protocol::chip::RetiredVariant),
    IndexLimb {
        origin: usize,
        high: bool,
    },
    Scope,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Node<E> {
    Source(Source),
    Known(Known),
    Constant(E),
    Add(usize, usize),
    Sub(usize, usize),
    Neg(usize),
    Mul(usize, usize),
}

#[derive(Clone, Copy, Debug)]
pub struct NodeInfo<E> {
    pub row_degree: usize,
    pub witness_degree: usize,
    pub depth: usize,
    pub beta_degree: usize,
    pub outer_free: bool,
    alpha_derivative: Option<E>,
    constant: Option<E>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct Lookup {
    pub denominator: usize,
    pub multiplicity: usize,
    pub send: bool,
    pub request: bool,
    pub request_byte: bool,
    pub request_byte_mask: u8,
}

#[derive(Clone, Debug)]
pub struct FiniteLookup {
    pub namespace: crate::ir::air::FiniteLookupNamespace,
    pub values: Vec<usize>,
    pub address: fn(&[u32]) -> Option<usize>,
    pub mapping: Option<crate::ir::air::FiniteLookupMapping>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelHints {
    pub full_cubic: bool,
    pub shared_lane_header: usize,
}

#[derive(Clone, Debug)]
pub struct Program<E> {
    graph: std::sync::Arc<ProgramGraph<E>>,
    id: ProgramId,
    pub step_count: Option<(usize, Vec<usize>)>,
    pub kernel_hints: KernelHints,
}

/// In-process identity of an immutable AIR graph.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct ProgramId(u64);

impl ProgramId {
    fn allocate() -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};

        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(
            NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
                .expect("AIR graph identifier space exhausted"),
        )
    }
}

/// Immutable AIR graph shared by machines, proof plans and verifier inventories.
#[derive(Debug)]
pub struct ProgramGraph<E> {
    pub nodes: Vec<Node<E>>,
    pub info: Vec<NodeInfo<E>>,
    pub gates: Vec<usize>,
    pub lookups: Vec<Lookup>,
    pub request_sites: Vec<crate::engine::global_rows::RequestTemplate<E>>,
    native_request_poles: usize,
    pub native_relation_sites: [usize; NATIVE_RELATION_BUDGETS],
    pub finite: Vec<Option<FiniteLookup>>,
    pub provider: Option<crate::ir::air::FiniteLookupProvider>,
    pub prep_width: usize,
    pub main_width: usize,
    /// Minimum public input length actually read by the compiled program.
    pub public_width: usize,
    pub beta_power_count: usize,
}

impl<E> core::ops::Deref for Program<E> {
    type Target = ProgramGraph<E>;

    fn deref(&self) -> &Self::Target {
        &self.graph
    }
}

impl<E> Program<E> {
    pub const fn graph_id(&self) -> ProgramId {
        self.id
    }
}

impl<E: VerifierArithmetic> Program<E> {
    pub fn index_origin(&self) -> Option<usize> {
        self.nodes.iter().find_map(|node| match node {
            Node::Known(Known::IndexLimb { origin, .. }) => Some(*origin),
            _ => None,
        })
    }
    /// Lift constants into the arithmetic used by constrained replay.
    pub fn map<T: VerifierArithmetic>(&self, convert: impl Fn(E) -> T) -> Program<T> {
        let graph = ProgramGraph {
            nodes: self
                .nodes
                .iter()
                .map(|n| match *n {
                    Node::Source(s) => Node::Source(s),
                    Node::Known(k) => Node::Known(k),
                    Node::Constant(c) => Node::Constant(convert(c)),
                    Node::Add(a, b) => Node::Add(a, b),
                    Node::Sub(a, b) => Node::Sub(a, b),
                    Node::Neg(a) => Node::Neg(a),
                    Node::Mul(a, b) => Node::Mul(a, b),
                })
                .collect(),
            info: self
                .info
                .iter()
                .map(|i| NodeInfo {
                    row_degree: i.row_degree,
                    witness_degree: i.witness_degree,
                    depth: i.depth,
                    beta_degree: i.beta_degree,
                    outer_free: i.outer_free,
                    alpha_derivative: i.alpha_derivative.map(&convert),
                    constant: i.constant.map(&convert),
                })
                .collect(),
            gates: self.gates.clone(),
            lookups: self.lookups.clone(),
            request_sites: self.request_sites.iter().map(|site| site.map(&convert)).collect(),
            native_request_poles: self.native_request_poles,
            native_relation_sites: self.native_relation_sites,
            finite: self.finite.clone(),
            provider: self.provider.clone(),
            prep_width: self.prep_width,
            main_width: self.main_width,
            public_width: self.public_width,
            beta_power_count: self.beta_power_count,
        };
        Program {
            graph: std::sync::Arc::new(graph),
            id: ProgramId::allocate(),
            step_count: self.step_count.clone(),
            kernel_hints: self.kernel_hints,
        }
    }

    /// Transpose an affine row functional after fixing only outer challenges
    /// and public data. First/last selectors remain explicit row variables.
    pub fn affine(&self, roots: &[(usize, E)], known: impl Fn(Known) -> E) -> Affine<E> {
        let mut values = Vec::new();
        self.evaluate(|_| E::zero(), known, &mut values);
        self.affine_with_values(roots, &values)
    }

    pub fn affine_with_values(&self, roots: &[(usize, E)], values: &[E]) -> Affine<E> {
        // Reverse topological sparse accumulation processes shared aliases once.
        // A single lookup must not scan the unrelated gate/lookup DAG.
        let mut weights = BTreeMap::<usize, E>::new();
        for &(i, c) in roots {
            assert!(self.info[i].row_degree <= 1);
            *weights.entry(i).or_insert(E::zero()) += c;
        }
        let mut constant = E::zero();
        let mut terms = BTreeMap::<RowVar, E>::new();
        while let Some((i, w)) = weights.pop_last() {
            if w.known_zero() {
                continue;
            }
            let mut add = |i, c| *weights.entry(i).or_insert(E::zero()) += c;
            match self.nodes[i] {
                Node::Source(s) => *terms.entry(RowVar::Source(s)).or_insert(E::zero()) += w,
                Node::Known(Known::Index) => *terms.entry(RowVar::Index).or_insert(E::zero()) += w,
                Node::Known(Known::IndexLimb { origin, high }) => {
                    *terms.entry(RowVar::IndexLimb { origin, high }).or_insert(E::zero()) += w
                }
                Node::Known(Known::Scope) => *terms.entry(RowVar::Scope).or_insert(E::zero()) += w,
                Node::Known(Known::First) => *terms.entry(RowVar::First).or_insert(E::zero()) += w,
                Node::Known(Known::Last) => *terms.entry(RowVar::Last).or_insert(E::zero()) += w,
                Node::Known(_) | Node::Constant(_) => constant += w * values[i],
                Node::Add(a, b) => {
                    add(a, w);
                    add(b, w);
                }
                Node::Sub(a, b) => {
                    add(a, w);
                    add(b, -w);
                }
                Node::Neg(a) => add(a, -w),
                Node::Mul(a, b) => {
                    if self.info[a].row_degree == 0 {
                        add(b, w * values[a]);
                    } else if self.info[b].row_degree == 0 {
                        add(a, w * values[b]);
                    } else {
                        unreachable!("non-affine lookup functional");
                    }
                }
            }
        }
        Affine { constant, terms: terms.into_iter().filter(|(_, c)| !c.known_zero()).collect() }
    }
    pub fn gate_degree(&self) -> usize {
        self.gates.iter().map(|&i| self.info[i].row_degree).max().unwrap_or(0)
    }

    pub fn request_byte_sends(&self) -> usize {
        self.lookups.iter().filter(|lookup| lookup.request_byte && lookup.send).count()
    }

    /// Counts the inverse denominators of the native reduction, charging each Byte send
    /// individually so the request ceiling also bounds the scope allocator's slot inventory.
    pub fn native_request_poles(&self) -> usize {
        self.native_request_poles
    }

    pub fn private_lookup_slots(&self) -> usize {
        self.lookups.iter().filter(|lookup| !lookup.request && !lookup.request_byte).count()
    }

    pub fn request_byte_sends_by_class(
        &self,
    ) -> [usize; crate::schema::range::BYTE_DEMAND_CLASSES] {
        let mut counts = [0usize; crate::schema::range::BYTE_DEMAND_CLASSES];
        for lookup in &self.lookups {
            if lookup.request_byte && lookup.send {
                for (class, count) in counts.iter_mut().enumerate() {
                    if (lookup.request_byte_mask & (1u8 << class)) != 0 {
                        *count += 1;
                    }
                }
            }
        }
        counts
    }

    pub fn joint_degree(&self) -> usize {
        1 + self.gate_degree().max(
            self.lookups
                .iter()
                .map(|l| {
                    self.info[l.denominator].row_degree.max(self.info[l.multiplicity].row_degree)
                })
                .max()
                .unwrap_or(0),
        )
    }

    pub fn fingerprint_degree(&self) -> usize {
        let gate_degree = self.gates.iter().map(|&g| self.info[g].beta_degree).max().unwrap_or(0);
        self.lookup_key_degree().max(gate_degree)
    }

    pub fn lookup_key_degree(&self) -> usize {
        self.lookups
            .iter()
            .map(|lookup| self.info[lookup.denominator].beta_degree)
            .max()
            .unwrap_or(0)
    }

    pub fn multiplication_layers(&self) -> Vec<usize> {
        let mut layers = vec![0; self.info.iter().map(|i| i.depth).max().unwrap_or(0)];
        for (node, info) in self.nodes.iter().zip(&self.info) {
            if let Node::Mul(a, b) = node {
                if self.info[*a].witness_degree != 0 && self.info[*b].witness_degree != 0 {
                    layers[info.depth - 1] += 1;
                }
            }
        }
        layers
    }

    /// Evaluate the exact non-Boolean expression, including all alias expansions.
    pub fn evaluate(
        &self,
        source: impl Fn(Source) -> E,
        known: impl Fn(Known) -> E,
        values: &mut Vec<E>,
    ) {
        values.clear();
        values.reserve(self.nodes.len());
        for node in &self.nodes {
            let value = match *node {
                Node::Source(s) => source(s),
                Node::Known(k) => known(k),
                Node::Constant(c) => c,
                Node::Add(a, b) => values[a] + values[b],
                Node::Sub(a, b) => values[a] - values[b],
                Node::Neg(a) => -values[a],
                Node::Mul(a, b) => values[a] * values[b],
            };
            values.push(value);
        }
    }
}

fn native_request_poles(lookups: &[Lookup]) -> usize {
    let mut denominators = BTreeSet::new();
    let mut byte_sends = 0;
    for lookup in lookups {
        if lookup.request_byte && lookup.send {
            byte_sends += 1;
        } else {
            denominators.insert((lookup.denominator, lookup.request, lookup.request_byte));
        }
    }
    denominators.len() + byte_sends
}

pub fn compile<F: Field + QuinticExtendable>(
    symbolic: &SymbolicAirBuilder<F>,
) -> Result<Program<F::EF>, &'static str> {
    type Expr<F> = SymbolicExpression<SymbolicVar, F>;
    struct Compiler<'a, F: Field + QuinticExtendable> {
        symbolic: &'a SymbolicAirBuilder<F>,
        program: ProgramGraph<F::EF>,
        memo: HashMap<*const Expr<F>, usize>,
        variables: HashMap<SymbolicVar, usize>,
        intern: HashMap<Node<F::EF>, usize>,
    }
    impl<F: Field + QuinticExtendable> Compiler<'_, F> {
        fn lower(&mut self, expression: &Expr<F>) -> Result<usize, &'static str> {
            let ptr = expression as *const _;
            if let Some(&id) = self.memo.get(&ptr) {
                return Ok(id);
            }
            let zero = F::EF::zero();
            let mut info = NodeInfo {
                row_degree: 0,
                witness_degree: 0,
                depth: 0,
                beta_degree: 0,
                outer_free: true,
                alpha_derivative: Some(zero),
                constant: None,
            };
            let node = match expression {
                Expr::Constant(c) => {
                    let c = F::EF::from_base(*c);
                    info.constant = Some(c);
                    Node::Constant(c)
                }
                Expr::ConstantExt(c) => {
                    info.constant = Some(*c);
                    Node::Constant(*c)
                }
                Expr::Variable(var) => {
                    if let Some(&id) = self.variables.get(var) {
                        self.memo.insert(ptr, id);
                        return Ok(id);
                    }
                    match *var {
                        SymbolicVar::Precomputed(i) => {
                            let id = self.lower(&self.symbolic.precomputed_lc_output[i])?;
                            self.memo.insert(ptr, id);
                            self.variables.insert(*var, id);
                            return Ok(id);
                        }
                        SymbolicVar::Preprocessed(i) => {
                            info.row_degree = 1;
                            info.witness_degree = 1;
                            Node::Source(Source::Prep(i))
                        }
                        SymbolicVar::Main(i) => {
                            info.row_degree = 1;
                            info.witness_degree = 1;
                            Node::Source(Source::Main(i))
                        }
                        SymbolicVar::Public(i) => Node::Known(Known::Public(i)),
                        SymbolicVar::Alpha => {
                            info.outer_free = false;
                            info.alpha_derivative = Some(F::EF::one());
                            Node::Known(Known::Alpha)
                        }
                        SymbolicVar::BetaPowers(i) => {
                            info.outer_free = i == 0;
                            info.beta_degree = i;
                            if i == 0 {
                                info.constant = Some(F::EF::one());
                            }
                            Node::Known(Known::BetaPower(i))
                        }
                        SymbolicVar::RowIndexLimb { origin, high } => {
                            info.row_degree = 1;
                            Node::Known(Known::IndexLimb { origin, high })
                        }
                        SymbolicVar::FragmentScope => {
                            info.row_degree = 1;
                            Node::Known(Known::Scope)
                        }
                        SymbolicVar::IsFirstRow => {
                            info.row_degree = 1;
                            Node::Known(Known::First)
                        }
                        SymbolicVar::IsLastRow => {
                            info.row_degree = 1;
                            Node::Known(Known::Last)
                        }
                    }
                }
                Expr::Neg { x, .. } => {
                    let a = self.lower(x)?;
                    info = self.program.info[a];
                    info.constant = info.constant.map(|x| -x);
                    info.alpha_derivative = info.alpha_derivative.map(|x| -x);
                    Node::Neg(a)
                }
                Expr::Add { x, y, .. } | Expr::Sub { x, y, .. } | Expr::Mul { x, y, .. } => {
                    let a = self.lower(x)?;
                    let b = self.lower(y)?;
                    let ai = self.program.info[a];
                    let bi = self.program.info[b];
                    info.outer_free = ai.outer_free && bi.outer_free;
                    info.depth = ai.depth.max(bi.depth);
                    if matches!(expression, Expr::Mul { .. }) {
                        info.row_degree = ai.row_degree + bi.row_degree;
                        info.witness_degree = ai.witness_degree + bi.witness_degree;
                        info.beta_degree = ai.beta_degree + bi.beta_degree;
                        if ai.witness_degree != 0 && bi.witness_degree != 0 {
                            info.depth += 1;
                        }
                        info.constant = ai.constant.zip(bi.constant).map(|(a, b)| a * b);
                        info.alpha_derivative = match (ai.alpha_derivative, bi.alpha_derivative) {
                            (Some(a), Some(b)) if a.is_zero() && b.is_zero() => Some(zero),
                            (Some(a), Some(b)) if b.is_zero() => bi.constant.map(|c| a * c),
                            (Some(a), Some(b)) if a.is_zero() => ai.constant.map(|c| b * c),
                            _ => None,
                        };
                        Node::Mul(a.min(b), a.max(b))
                    } else {
                        info.row_degree = ai.row_degree.max(bi.row_degree);
                        info.witness_degree = ai.witness_degree.max(bi.witness_degree);
                        info.beta_degree = ai.beta_degree.max(bi.beta_degree);
                        let subtract = matches!(expression, Expr::Sub { .. });
                        info.constant =
                            ai.constant
                                .zip(bi.constant)
                                .map(|(a, b)| if subtract { a - b } else { a + b });
                        info.alpha_derivative = ai
                            .alpha_derivative
                            .zip(bi.alpha_derivative)
                            .map(|(a, b)| if subtract { a - b } else { a + b });
                        if subtract {
                            Node::Sub(a, b)
                        } else {
                            Node::Add(a.min(b), a.max(b))
                        }
                    }
                }
            };
            // IDs follow root traversal. Hash-map iteration never decides the executable order.
            // Gate roots and lookup occurrences are appended separately even when computation
            // shares.
            let id = if let Some(&id) = self.intern.get(&node) {
                id
            } else {
                let id = self.program.nodes.len();
                self.intern.insert(node.clone(), id);
                self.program.nodes.push(node);
                self.program.info.push(info);
                id
            };
            if let Expr::Variable(var) = expression {
                self.variables.insert(*var, id);
            }
            self.memo.insert(ptr, id);
            Ok(id)
        }
    }
    let mut compiler = Compiler {
        symbolic,
        program: ProgramGraph {
            nodes: Vec::new(),
            info: Vec::new(),
            gates: Vec::new(),
            lookups: Vec::new(),
            request_sites: symbolic
                .request_sites
                .iter()
                .map(|site| site.map(F::EF::from_base))
                .collect(),
            native_request_poles: 0,
            native_relation_sites: [0; NATIVE_RELATION_BUDGETS],
            prep_width: symbolic.preprocessed.len(),
            main_width: symbolic.main.len(),
            public_width: symbolic.public.len(),
            beta_power_count: symbolic.beta_powers.len(),
            finite: Vec::new(),
            provider: symbolic.finite_provider.clone(),
        },
        memo: HashMap::new(),
        variables: HashMap::new(),
        intern: HashMap::new(),
    };
    if symbolic.precomputed_lc_output.len() < symbolic.lookup_infos.len() {
        return Err("lookup denominator inventory exceeds retained expressions");
    }
    for gate in &symbolic.gate {
        let id = compiler.lower(gate)?;
        if compiler.program.info[id].alpha_derivative != Some(F::EF::zero()) {
            return Err("terminal gates depend on lookup alpha");
        }
        if symbolic.native_lookup_keys
            && compiler.program.info[id].beta_degree
                > ::protocol::interaction::NATIVE_LOOKUP_DEGREE_LIMIT
        {
            return Err("native gate beta degree exceeds protocol bound");
        }
        compiler.program.gates.push(id);
    }
    use crate::ir::symbolic::RetainedColumn;
    let mut unit_selectors = BTreeSet::new();
    let mut unit_gates = Vec::new();
    let mut bounded_recv = [0usize; BOUNDED_COUNT];
    let mut hash_send = [0usize; BOUNDED_COUNT];
    let mut cpu_send_sites = 0;
    let mut rom_send_sites = 0;
    let mut ram_recv_sites = 0;
    let mut image_send_sites = 0;
    let mut ram_first_send_sites = 0;
    for (i, lookup) in symbolic.lookup_infos.iter().enumerate() {
        let denominator = compiler.lower(&symbolic.precomputed_lc_output[i])?;
        let multiplicity = compiler.lower(&lookup.multiplicity)?;
        let d = compiler.program.info[denominator];
        let m = compiler.program.info[multiplicity];
        if d.alpha_derivative != Some(F::EF::one()) || !m.outer_free {
            return Err("lookup tuples or multiplicities depend on outer challenges");
        }
        if symbolic.native_lookup_keys
            && d.beta_degree > ::protocol::interaction::NATIVE_LOOKUP_DEGREE_LIMIT
        {
            return Err("native lookup key degree exceeds protocol bound");
        }
        if d.row_degree > 1 || m.row_degree > 1 {
            return Err("terminal lookup inputs must be affine in original rows");
        }
        let is_request_byte = symbolic.native_lookup_keys
            && SymbolicAirBuilder::is_request_byte(&symbolic.precomputed_lc_output[i]);
        let request_byte_mask = if is_request_byte {
            if let Some(RetainedColumn::ByteLookup(mask)) = symbolic.retained_columns.get(i) {
                if *mask == 0 || (*mask & !crate::schema::range::ALL_BYTE_DEMAND_MASK) != 0 {
                    return Err("invalid explicit request byte opcode mask");
                }
                *mask
            } else {
                SymbolicAirBuilder::request_byte_mask(&symbolic.precomputed_lc_output[i])
            }
        } else {
            if matches!(symbolic.retained_columns.get(i), Some(RetainedColumn::ByteLookup(_))) {
                return Err("explicit byte lookup opcodes attached to non-request-byte lookup");
            }
            0
        };
        let (mask, selectors) = match symbolic.retained_columns.get(i) {
            Some(RetainedColumn::RequestLookup(0, _)) => {
                return Err("request lookup relation must be constant or registered");
            }
            Some(RetainedColumn::RequestLookup(mask, selectors)) => (*mask, selectors.as_slice()),
            _ => (0, &[][..]),
        };
        let request = mask != 0;
        let rom = relation_bit(Relation::Rom);
        if request {
            if mask & !(rom | UNIT_REQUEST_MASK) != 0 {
                return Err("typed native relation cannot use an ordinary request lookup");
            }
            for (slot, label) in BOUNDED.into_iter().enumerate() {
                let bit = 1 << label;
                if mask & bit != 0 {
                    if lookup.is_send {
                        hash_send[slot] += usize::from(bit & HASH_ROUND_MASK != 0);
                    } else {
                        bounded_recv[slot] +=
                            usize::from(bit & (CPU_SENT_BOUNDED_MASK | HASH_ROUND_MASK) != 0);
                    }
                }
            }
            if lookup.is_send {
                cpu_send_sites += usize::from(mask & CPU_ROOTED_SEND_MASK != 0);
                if mask & rom != 0 {
                    if mask != rom || m.constant != Some(F::EF::one()) {
                        return Err("ROM sends must use a fixed unit site");
                    }
                    rom_send_sites += 1;
                }
                let ram_init = mask & RAM_INIT_SEND_MASK;
                image_send_sites += usize::from(ram_init & relation_bit(Relation::Image) != 0);
                ram_first_send_sites +=
                    usize::from(ram_init & relation_bit(Relation::RamFirst) != 0);
            } else {
                ram_recv_sites += usize::from(mask & RAM_RECV_MASK != 0);
            }
        }
        let unit = (request && mask != rom)
            || (symbolic.native_lookup_keys
                && lookup.is_send
                && (is_request_byte || (!request && !symbolic.allows_weighted_member_send)));
        for selector in selectors.iter().chain(unit.then_some(&lookup.multiplicity)) {
            let id = compiler.lower(selector)?;
            let info = compiler.program.info[id];
            if !info.outer_free || info.row_degree > 1 {
                return Err("request lookup selectors must be outer-free affine");
            }
            if !unit_selectors.insert(id) {
                continue;
            }
            unit_gates.push(Box::new(selector.clone() * (selector.clone() - F::one())));
            let gate = compiler.lower(unit_gates.last().unwrap())?;
            if compiler.program.info[gate].constant != Some(F::EF::zero())
                && !compiler.program.gates.contains(&gate)
            {
                compiler.program.gates.push(gate);
            }
        }
        compiler.program.lookups.push(Lookup {
            denominator,
            multiplicity,
            send: lookup.is_send,
            request,
            request_byte: is_request_byte,
            request_byte_mask,
        });
        let finite = if let Some(f) = symbolic.finite_lookups.iter().find(|f| f.retained == i) {
            let values =
                f.values.iter().map(|v| compiler.lower(v)).collect::<Result<Vec<_>, _>>()?;
            if values.iter().any(|&j| {
                !compiler.program.info[j].outer_free || compiler.program.info[j].row_degree > 1
            }) {
                return Err("finite tuple is not outer-free affine");
            }
            Some(FiniteLookup {
                namespace: f.namespace,
                values,
                address: f.address,
                mapping: f.mapping,
            })
        } else {
            None
        };
        compiler.program.finite.push(finite);
    }
    compiler.program.native_request_poles = native_request_poles(&compiler.program.lookups);
    let relation_sites = &mut compiler.program.native_relation_sites;
    for slot in 0..BOUNDED_COUNT {
        relation_sites[slot] = bounded_recv[slot].max(hash_send[slot]);
    }
    relation_sites[CPU_ROWS_SLOT] = cpu_send_sites.max(rom_send_sites);
    relation_sites[RAM_LEDGER_SLOT] =
        ram_recv_sites.max(image_send_sites).max(ram_first_send_sites);
    compiler.program.public_width = compiler
        .program
        .nodes
        .iter()
        .filter_map(|n| match n {
            Node::Known(Known::Public(i)) => Some(i + 1),
            Node::Known(Known::IndexLimb { origin, .. }) => Some(origin + 2),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    Ok(Program {
        graph: std::sync::Arc::new(compiler.program),
        id: ProgramId::allocate(),
        step_count: None,
        kernel_hints: KernelHints::default(),
    })
}

/// The point is in most-significant-bit order, as are original PCS requests.
pub fn row_index<E: AbstractField + Copy>(point: &[E]) -> E {
    point.iter().fold(E::zero(), |value, &bit| value.double() + bit)
}

/// Evaluate the two 16-bit limbs of an offset row index. Each row bit is
/// independent of the carry from less significant bits at the MLE point.
pub fn offset_index_limbs<E: AbstractField + Copy>(
    lsb: &[E],
    origin_low: &[E; 16],
    origin_high: E,
) -> [E; 2] {
    let mut low = E::zero();
    let mut carry = E::zero();
    for (i, &origin) in origin_low.iter().enumerate() {
        let row = lsb.get(i).copied().unwrap_or_else(E::zero);
        let both = origin * row;
        carry = both + (origin + row - both.double()) * carry;
        low += E::from_canonical_u32(1 << i) * (origin + row);
    }
    let row_high = lsb
        .get(16..)
        .unwrap_or_default()
        .iter()
        .rev()
        .fold(E::zero(), |acc, &bit| acc.double() + bit);
    [low - E::from_canonical_u32(1 << 16) * carry, origin_high + row_high + carry]
}

#[cfg(test)]
mod tests {
    use super::Known;
    use ::protocol::chip::StaticChip;

    #[test]
    fn persisted_enum_tags_round_trip() {
        for (chip, tag) in [
            (StaticChip::Blake3Compression, 1u32),
            (StaticChip::JumpdestFsm, 4),
            (StaticChip::K1Comb, 59),
        ] {
            let bytes = bincode::serialize(&chip).unwrap();
            assert_eq!(bytes, tag.to_le_bytes());
            assert_eq!(bincode::deserialize::<StaticChip>(&bytes).unwrap(), chip);
        }
        for (known, tag) in [
            (Known::Index, 5u32),
            (Known::IndexLimb { origin: 1, high: true }, 7),
            (Known::Scope, 8),
        ] {
            let bytes = bincode::serialize(&known).unwrap();
            assert_eq!(&bytes[..4], &tag.to_le_bytes());
            assert_eq!(bincode::deserialize::<Known>(&bytes).unwrap(), known);
        }
        assert!(bincode::deserialize::<StaticChip>(&0u32.to_le_bytes()).is_err());
        assert!(bincode::deserialize::<Known>(&6u32.to_le_bytes()).is_err());
    }
}

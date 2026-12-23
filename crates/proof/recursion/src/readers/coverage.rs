//! Constrained physical coverage, exact accounts and ordered endpoint joins.
use crate::{
    dsl::{
        bounded::{is_zero, select, Counter, IntegerRecorder},
        circuit::{Input, Variable as V},
        hash::HashRecorder,
    },
    readers::physical::{self, RecordedHeader},
    seal::config::{EF, F},
};
use ::protocol::interaction::native_request::NATIVE_RELATION_BUDGETS;
use p3_field::{AbstractExtensionField, AbstractField, Field};
use prover_core::{
    engine::twist,
    protocol::hash::BlakePurpose,
    schema::{
        manifest::{
            profile::Profile,
            tree::{Digest, Hasher, NativeHasher},
        },
        range::{self, Ends, Execution, Presence, Selected, Summary},
        summary::Encoder,
    },
};
pub type Variables = Summary<Counter, V, [V; prover_core::engine::auxiliary::NATIVE_FINGERPRINTS]>;

pub fn no_execution() -> Execution<Counter, V> {
    Execution {
        start_pc: Counter::constant(0),
        end_pc: Counter::constant(0),
        start_step: Counter::constant(0),
        end_step: Counter::constant(0),
        steps: Counter::constant(0),
        start_micro: V::zero(),
        end_micro: V::zero(),
        initial_rf: [V::zero(); 16],
        final_rf: [V::zero(); 16],
    }
}

pub fn initial_rf_digest() -> Digest<F> {
    let cut = twist::Cut {
        step: [F::one(), F::zero()],
        microstep: F::zero(),
        words: [[F::zero(); twist::WORD_LIMBS]; twist::REGISTERS],
    };
    cut.digest(&mut NativeHasher).expect("canonical zero RF cut digest")
}

/// Honest values used to record a join. Their authority in the proof comes
/// exclusively from the corresponding native reader's port publications.
#[derive(Clone)]
pub struct FragmentPort {
    pub summary: Summary,
}

impl FragmentPort {
    fn bind_port(
        summary: &Variables,
        producer: usize,
        send: bool,
        enabled: V,
    ) -> Result<(), &'static str> {
        use crate::chips::interaction_registry::{REGION_PORT_PUBLISH, REGION_PORT_READ};
        struct Emit<M>(M);
        impl<M: FnMut(V)> Encoder<Counter, V, V, V> for Emit<M> {
            fn integer(&mut self, v: &Counter) -> [V; 4] {
                v.limbs.into_iter().for_each(&mut self.0);
                [V::zero(); 4]
            }
            fn base(&mut self, v: &V) -> Result<[V; 2], &'static str> {
                self.0(*v);
                Ok([V::zero(); 2])
            }
            fn extension(&mut self, v: &V) -> Result<[[V; 2]; 5], &'static str> {
                v.limbs().into_iter().for_each(&mut self.0);
                Ok([[V::zero(); 2]; 5])
            }
        }
        let schema = if send { REGION_PORT_PUBLISH } else { REGION_PORT_READ };
        let mut i = 0;
        let mut emit = |word| {
            crate::dsl::circuit::bind_when(
                schema,
                send,
                enabled,
                [V::from_canonical_usize(producer), V::from_canonical_usize(i), word],
            );
            i += 1;
        };
        summary.words(&mut Emit(&mut emit))?;
        Ok(())
    }

    pub fn publish(summary: &Variables) -> Result<Self, &'static str> {
        Self::publish_at(summary, 0)
    }

    pub fn publish_at(summary: &Variables, local_slot: usize) -> Result<Self, &'static str> {
        Self::bind_port(summary, local_slot, true, V::one())?;
        Ok(Self { summary: native(summary) })
    }

    pub(crate) fn read(
        &self,
        slot: usize,
        enabled: V,
        integers: &mut IntegerRecorder,
    ) -> Result<Variables, &'static str> {
        let summary = input(&self.summary, integers)?;
        Self::bind_port(&summary, slot + 1, false, enabled)?;
        Ok(summary)
    }
}

fn base(value: F) -> V {
    V::input(EF::from_base(value), Input::Private)
}
fn ext(value: EF) -> V {
    V::input(value, Input::Private)
}
fn absent(count: &Counter) -> V {
    is_zero(count.limbs.into_iter().sum())
}
fn equal(enabled: V, left: &[V], right: &[V]) {
    for (&a, &b) in left.iter().zip(right) {
        (enabled * (a - b)).assert_zero();
    }
}
fn eq_count(enabled: V, left: &Counter, right: &Counter) {
    equal(enabled, &left.limbs, &right.limbs);
}
fn select_digest(enabled: V, yes: &Digest<V>, no: &Digest<V>) -> Digest<V> {
    core::array::from_fn(|i| select(enabled, yes[i], no[i]))
}

struct Encoding<'a>(&'a mut IntegerRecorder);
impl Encoder<Counter, V, V, V> for Encoding<'_> {
    fn integer(&mut self, v: &Counter) -> [V; 4] {
        v.limbs
    }
    fn base(&mut self, v: &V) -> Result<[V; 2], &'static str> {
        self.0.encode_field(*v)
    }
    fn extension(&mut self, v: &V) -> Result<[[V; 2]; 5], &'static str> {
        let mut result = [[V::zero(); 2]; 5];
        for (words, coefficient) in result.iter_mut().zip(v.limbs()) {
            *words = self.0.encode_field(coefficient)?;
        }
        Ok(result)
    }
    fn digest_limb(&mut self, v: &V) -> Result<V, &'static str> {
        Ok(*v)
    }
}
pub fn digest(
    node: &Variables,
    integers: &mut IntegerRecorder,
    hash: &mut HashRecorder,
) -> Result<Digest<V>, &'static str> {
    hash.hash(BlakePurpose::ManifestNode, &node.words(&mut Encoding(integers))?)
}
pub fn input(source: &Summary, integers: &mut IntegerRecorder) -> Result<Variables, &'static str> {
    let ends = |source: &Ends<F>| Ends {
        before: source.before.iter().copied().map(base).collect(),
        after: source.after.iter().copied().map(base).collect(),
    };
    let node = Summary {
        start: integers.input(source.start),
        count: integers.input(source.count),
        total: integers.input(source.total),
        root: source.root.map(base),
        presence: Presence {
            execution: base(source.presence.execution),
            memory: base(source.presence.memory),
            input: base(source.presence.input),
        },
        sigma: source.sigma.map(ext),
        byte_demand: source.byte_demand.map(|v| integers.input(v)),
        lookup_poles: integers.input(source.lookup_poles),
        input_global_sites: integers.input(source.input_global_sites),
        relation_sites: source.relation_sites.map(|v| integers.input(v)),
        execution: Execution {
            start_pc: integers.input(source.execution.start_pc),
            end_pc: integers.input(source.execution.end_pc),
            start_step: integers.input(source.execution.start_step),
            end_step: integers.input(source.execution.end_step),
            steps: integers.input(source.execution.steps),
            start_micro: base(source.execution.start_micro),
            end_micro: base(source.execution.end_micro),
            initial_rf: source.execution.initial_rf.map(base),
            final_rf: source.execution.final_rf.map(base),
        },
        memory: ends(&source.memory),
        input: ends(&source.input),
        input_required: integers.input(source.input_required),
        input_actual: integers.input(source.input_actual),
        selected: source.selected.each_ref().map(|s| Selected {
            blocks: integers.input(s.blocks),
            first: integers.input(s.first),
            last: integers.input(s.last),
        }),
    };
    canonical(&node, integers)?;
    Ok(node)
}
pub fn native(node: &Variables) -> Summary {
    let base = |v: V| {
        let value = v.value();
        let coefficients: &[F] = value.as_base_slice();
        assert!(coefficients[1..].iter().all(|v| v.is_zero()));
        coefficients[0]
    };
    let ends = |e: &Ends<V>| Ends {
        before: e.before.iter().copied().map(base).collect(),
        after: e.after.iter().copied().map(base).collect(),
    };
    Summary {
        start: node.start.value(),
        count: node.count.value(),
        total: node.total.value(),
        root: node.root.map(base),
        presence: Presence {
            execution: base(node.presence.execution),
            memory: base(node.presence.memory),
            input: base(node.presence.input),
        },
        sigma: node.sigma.map(V::value),
        byte_demand: node.byte_demand.each_ref().map(Counter::value),
        lookup_poles: node.lookup_poles.value(),
        input_global_sites: node.input_global_sites.value(),
        relation_sites: node.relation_sites.each_ref().map(Counter::value),
        execution: Execution {
            start_pc: node.execution.start_pc.value(),
            end_pc: node.execution.end_pc.value(),
            start_step: node.execution.start_step.value(),
            end_step: node.execution.end_step.value(),
            steps: node.execution.steps.value(),
            start_micro: base(node.execution.start_micro),
            end_micro: base(node.execution.end_micro),
            initial_rf: node.execution.initial_rf.map(base),
            final_rf: node.execution.final_rf.map(base),
        },
        memory: ends(&node.memory),
        input: ends(&node.input),
        input_required: node.input_required.value(),
        input_actual: node.input_actual.value(),
        selected: node.selected.each_ref().map(|s| Selected {
            blocks: s.blocks.value(),
            first: s.first.value(),
            last: s.last.value(),
        }),
    }
}
pub fn canonical<S>(
    node: &Summary<Counter, V, S>,
    integers: &mut IntegerRecorder,
) -> Result<(), &'static str> {
    if node.memory.before.len() != range::MEMORY_END_WIDTH
        || node.memory.after.len() != range::MEMORY_END_WIDTH
        || node.input.before.len() != range::INPUT_END_WIDTH
        || node.input.after.len() != range::INPUT_END_WIDTH
    {
        return Err("physical summary carry widths");
    }
    absent(&node.count).assert_zero();
    let end = integers.add(&node.start, &node.count)?;
    integers.bits(&node.total, 16)?;
    integers.less_than(&node.total, &end)?.assert_zero();
    for amount in node
        .byte_demand
        .iter()
        .chain([&node.lookup_poles, &node.input_global_sites])
        .chain(&node.relation_sites)
    {
        amount.limbs[3].assert_zero();
    }
    for present in [node.presence.execution, node.presence.memory, node.presence.input] {
        (present * (present - V::one())).assert_zero();
    }
    let no_exec = V::one() - node.presence.execution;
    for value in [
        &node.execution.start_pc,
        &node.execution.end_pc,
        &node.execution.start_step,
        &node.execution.end_step,
        &node.execution.steps,
    ] {
        integers.bits(value, 32)?;
        for word in value.limbs {
            (no_exec * word).assert_zero();
        }
    }
    for micro in [node.execution.start_micro, node.execution.end_micro] {
        (micro * (micro - V::one())).assert_zero();
        (no_exec * micro).assert_zero();
    }
    for &word in node.execution.initial_rf.iter().chain(&node.execution.final_rf) {
        (no_exec * word).assert_zero();
    }
    for (present, ends) in
        [(node.presence.memory, &node.memory), (node.presence.input, &node.input)]
    {
        let zero = V::one() - present;
        for &word in ends.before.iter().chain(&ends.after) {
            (zero * word).assert_zero();
        }
    }
    let no_input = V::one() - node.presence.input;
    for word in node.input_required.limbs {
        (no_input * word).assert_zero();
    }
    for selected in &node.selected {
        let zero = absent(&selected.blocks);
        for word in selected.first.limbs.into_iter().chain(selected.last.limbs) {
            (zero * word).assert_zero();
        }
    }
    Ok(())
}

/// A native verifier supplies every field of this leaf, including the actual
/// descriptor digest and original-root global/count/seam endpoints.
pub fn leaf<S>(
    profile: Profile,
    start: Counter,
    total: Counter,
    digest: Digest<V>,
    sigma: S,
    byte_demand: [Counter; range::BYTE_BUDGETS],
    lookup_poles: Counter,
    input_global_sites: Counter,
    relation_sites: [Counter; NATIVE_RELATION_BUDGETS],
    execution: Execution<Counter, V>,
    memory: Ends<V>,
    input_present: V,
    input: Ends<V>,
    input_required: Counter,
    input_actual: Counter,
    selected: [Selected<Counter>; 2],
    integers: &mut IntegerRecorder,
) -> Result<Summary<Counter, V, S>, &'static str> {
    let node = Summary {
        start,
        count: Counter::constant(1),
        total,
        root: digest,
        presence: Presence {
            execution: V::from_bool(profile == Profile::Cpu),
            memory: V::from_bool(matches!(profile, Profile::RamOrigin | Profile::SortedRam)),
            input: input_present,
        },
        sigma,
        byte_demand,
        lookup_poles,
        input_global_sites,
        relation_sites,
        execution,
        memory,
        input,
        input_required,
        input_actual,
        selected,
    };
    canonical(&node, integers)?;
    Ok(node)
}

fn join_ends(left: &Ends<V>, right: &Ends<V>, a: V, b: V) -> Ends<V> {
    equal(a * b, &left.after, &right.before);
    Ends {
        before: left.before.iter().zip(&right.before).map(|(&l, &r)| select(a, l, r)).collect(),
        after: left.after.iter().zip(&right.after).map(|(&l, &r)| select(b, r, l)).collect(),
    }
}

pub fn merge(
    left: &Variables,
    right: &Variables,
    integers: &mut IntegerRecorder,
    hash: &mut HashRecorder,
) -> Result<Variables, &'static str> {
    join(left, right, core::array::from_fn(|i| left.sigma[i] + right.sigma[i]), integers, hash)
}

// The caller constrains the selectors to a one-hot vector.
pub fn select_node(selectors: &[V], nodes: &[Variables]) -> Variables {
    let value = |field: fn(&Variables) -> V| {
        selectors.iter().zip(nodes).map(|(&on, node)| on * field(node)).sum()
    };
    let field_with = |field: &dyn Fn(&Variables) -> V| {
        selectors.iter().zip(nodes).map(|(&on, node)| on * field(node)).sum::<V>()
    };
    let counter = |field: &dyn Fn(&Variables) -> &Counter| {
        Counter::one_hot(selectors.iter().zip(nodes).map(|(&on, node)| (on, field(node))))
    };
    let digest = |field: fn(&Variables) -> &Digest<V>| {
        std::array::from_fn(|i| field_with(&|node| field(node)[i]))
    };
    let ends = |field: fn(&Variables) -> &Ends<V>| Ends {
        before: (0..field(&nodes[0]).before.len())
            .map(|i| field_with(&|node| field(node).before[i]))
            .collect(),
        after: (0..field(&nodes[0]).after.len())
            .map(|i| field_with(&|node| field(node).after[i]))
            .collect(),
    };
    Summary {
        start: counter(&|node| &node.start),
        count: counter(&|node| &node.count),
        total: counter(&|node| &node.total),
        root: digest(|node| &node.root),
        presence: Presence {
            execution: value(|node| node.presence.execution),
            memory: value(|node| node.presence.memory),
            input: value(|node| node.presence.input),
        },
        sigma: std::array::from_fn(|i| field_with(&|node| node.sigma[i])),
        byte_demand: std::array::from_fn(|i| counter(&|node| &node.byte_demand[i])),
        lookup_poles: counter(&|node| &node.lookup_poles),
        input_global_sites: counter(&|node| &node.input_global_sites),
        relation_sites: std::array::from_fn(|i| counter(&|node| &node.relation_sites[i])),
        execution: Execution {
            start_pc: counter(&|node| &node.execution.start_pc),
            end_pc: counter(&|node| &node.execution.end_pc),
            start_step: counter(&|node| &node.execution.start_step),
            end_step: counter(&|node| &node.execution.end_step),
            steps: counter(&|node| &node.execution.steps),
            start_micro: value(|node| node.execution.start_micro),
            end_micro: value(|node| node.execution.end_micro),
            initial_rf: digest(|node| &node.execution.initial_rf),
            final_rf: digest(|node| &node.execution.final_rf),
        },
        memory: ends(|node| &node.memory),
        input: ends(|node| &node.input),
        input_required: counter(&|node| &node.input_required),
        input_actual: counter(&|node| &node.input_actual),
        selected: std::array::from_fn(|i| Selected {
            blocks: counter(&|node| &node.selected[i].blocks),
            first: counter(&|node| &node.selected[i].first),
            last: counter(&|node| &node.selected[i].last),
        }),
    }
}

pub fn join_ordered(
    mut leaves: impl ExactSizeIterator<Item = Variables>,
    integers: &mut IntegerRecorder,
    hash: &mut HashRecorder,
) -> Result<Variables, &'static str> {
    fn subtree(
        leaves: &mut impl Iterator<Item = Variables>,
        count: usize,
        integers: &mut IntegerRecorder,
        hash: &mut HashRecorder,
    ) -> Result<Variables, &'static str> {
        if count == 1 {
            return Ok(leaves.next().unwrap());
        }
        let left_count = prover_core::schema::manifest::physical::left_count(count);
        let left = subtree(leaves, left_count, integers, hash)?;
        let right = subtree(leaves, count - left_count, integers, hash)?;
        merge(&left, &right, integers, hash)
    }
    let count = leaves.len();
    if count == 0 {
        return Err("empty physical summary tree");
    }
    subtree(&mut leaves, count, integers, hash)
}

/// A capacity tree uses the same left-complete heap as the exact tree.
/// Inactive merges consume a canonical pair and only the left child passes through.
pub(crate) fn join_capacity(
    leaves: &[(V, Variables)],
    integers: &mut IntegerRecorder,
    hash: &mut HashRecorder,
) -> Result<Variables, &'static str> {
    fn subtree(
        leaves: &[(V, Variables)],
        dummy: &[Variables; 2],
        integers: &mut IntegerRecorder,
        hash: &mut HashRecorder,
    ) -> Result<(V, Variables), &'static str> {
        if let [(active, node)] = leaves {
            return Ok((*active, node.clone()));
        }
        let width = prover_core::schema::manifest::physical::left_count(leaves.len());
        let (left_active, left) = subtree(&leaves[..width], dummy, integers, hash)?;
        let (right_active, right) = subtree(&leaves[width..], dummy, integers, hash)?;
        (right_active * (V::one() - left_active)).assert_zero();
        let joined_left = select_node(
            &[right_active, V::one() - right_active],
            &[left.clone(), dummy[0].clone()],
        );
        let joined_right =
            select_node(&[right_active, V::one() - right_active], &[right, dummy[1].clone()]);
        let joined = merge(&joined_left, &joined_right, integers, hash)?;
        let node = select_node(&[right_active, V::one() - right_active], &[joined, left]);
        Ok((left_active, node))
    }
    let mut dummy = (0..2).map(|i| {
        let mut node = crate::seal::ladder::template_summary(i, 2);
        node.presence.execution = F::zero();
        input(&node, integers)
    });
    let dummy = [dummy.next().unwrap()?, dummy.next().unwrap()?];
    for pair in leaves.windows(2) {
        (pair[1].0 * (V::one() - pair[0].0)).assert_zero();
    }
    let (active, node) = subtree(leaves, &dummy, integers, hash)?;
    (active - V::one()).assert_zero();
    Ok(node)
}

fn join<S>(
    left: &Summary<Counter, V, S>,
    right: &Summary<Counter, V, S>,
    sigma: S,
    integers: &mut IntegerRecorder,
    hash: &mut HashRecorder,
) -> Result<Summary<Counter, V, S>, &'static str> {
    let seam = integers.add(&left.start, &left.count)?;
    seam.assert_equal(&right.start);
    let count = integers.add(&left.count, &right.count)?;
    let end = integers.add(&left.start, &count)?;
    left.total.assert_equal(&right.total);
    physical::check_join(&left.start, &left.count, &right.count, &end, &left.total, integers)?;
    let root = prover_core::schema::manifest::physical::branch(
        hash,
        left.count.limbs[0],
        right.count.limbs[0],
        &left.root,
        &right.root,
    )?;
    let a = &left.presence;
    let b = &right.presence;
    let join_presence = |left: V, right: V| left + right - left * right;
    let (l, r) = (&left.execution, &right.execution);
    let both = a.execution * b.execution;
    eq_count(both, &l.end_pc, &r.start_pc);
    eq_count(both, &l.end_step, &r.start_step);
    (both * (l.end_micro - r.start_micro)).assert_zero();
    equal(both, &l.final_rf, &r.initial_rf);
    // Once HALT sets end_pc == 0, no further execution shard may follow.
    (both * absent(&l.end_pc)).assert_zero();
    let mut relation_sites = left.relation_sites.clone();
    for (sites, right) in relation_sites.iter_mut().zip(&right.relation_sites) {
        *sites = integers.add(sites, right)?;
    }
    let selected = (0..2)
        .map(|i| {
            let l = &left.selected[i];
            let r = &right.selected[i];
            let live_l = V::one() - absent(&l.blocks);
            let live_r = V::one() - absent(&r.blocks);
            let ordered = integers.less_than(&l.last, &r.first)?;
            (live_l * live_r * (ordered - V::one())).assert_zero();
            Ok(Selected {
                blocks: integers.add(&l.blocks, &r.blocks)?,
                first: Counter::select(live_l, &l.first, &r.first),
                last: Counter::select(live_r, &r.last, &l.last),
            })
        })
        .collect::<Result<Vec<_>, &'static str>>()?
        .try_into()
        .unwrap();
    let byte_demand = (0..range::BYTE_BUDGETS)
        .map(|i| integers.add(&left.byte_demand[i], &right.byte_demand[i]))
        .collect::<Result<Vec<_>, &'static str>>()?
        .try_into()
        .unwrap();
    let node = Summary {
        start: left.start.clone(),
        count,
        total: left.total.clone(),
        root,
        presence: Presence {
            execution: join_presence(a.execution, b.execution),
            memory: join_presence(a.memory, b.memory),
            input: join_presence(a.input, b.input),
        },
        sigma,
        byte_demand,
        lookup_poles: integers.add(&left.lookup_poles, &right.lookup_poles)?,
        input_global_sites: integers.add(&left.input_global_sites, &right.input_global_sites)?,
        relation_sites,
        execution: Execution {
            start_pc: Counter::select(a.execution, &l.start_pc, &r.start_pc),
            end_pc: Counter::select(b.execution, &r.end_pc, &l.end_pc),
            start_step: Counter::select(a.execution, &l.start_step, &r.start_step),
            end_step: Counter::select(b.execution, &r.end_step, &l.end_step),
            steps: integers.add(&l.steps, &r.steps)?,
            start_micro: select(a.execution, l.start_micro, r.start_micro),
            end_micro: select(b.execution, r.end_micro, l.end_micro),
            initial_rf: select_digest(a.execution, &l.initial_rf, &r.initial_rf),
            final_rf: select_digest(b.execution, &r.final_rf, &l.final_rf),
        },
        memory: join_ends(&left.memory, &right.memory, a.memory, b.memory),
        input: join_ends(&left.input, &right.input, a.input, b.input),
        input_required: integers.add(&left.input_required, &right.input_required)?,
        input_actual: integers.add(&left.input_actual, &right.input_actual)?,
        selected,
    };
    canonical(&node, integers)?;
    Ok(node)
}

/// Complete request closure is shared by native Core and Apex.
pub fn complete(
    node: &Variables,
    header: &RecordedHeader,
    final_cv: &Digest<V>,
    entry_pc: u32,
    integers: &mut IntegerRecorder,
) -> Result<(), &'static str> {
    node.start.assert_equal(&Counter::constant(0));
    node.count.assert_equal(&header.total);
    node.total.assert_equal(&header.total);
    equal(V::one(), &node.root, final_cv);
    for sigma in node.sigma {
        sigma.assert_zero();
    }
    for (index, demand) in node.byte_demand.iter().enumerate() {
        integers.difference(&Counter::constant(range::MAX_BYTE_DEMAND), demand)?;
        if index >= range::BYTE_DEMAND_CLASSES {
            let scope = Counter::constant((index + 1 - range::BYTE_DEMAND_CLASSES) as u64);
            let live = integers.less_than(&scope, &header.counts[Profile::Byte as usize])?;
            eq_count(V::one() - live, demand, &Counter::constant(0));
        }
    }
    // Reserve one global pole for the explicit CPU ROM sentinel correction.
    integers.difference(&Counter::constant(range::MAX_NATIVE_POLES - 1), &node.lookup_poles)?;
    header.counts[Profile::Program as usize].assert_equal(&Counter::constant(1));
    let budget = Counter::constant(range::MAX_BYTE_DEMAND);
    integers.difference(&budget, &node.execution.steps)?;
    integers.difference(&budget, &node.input_global_sites)?;
    for sites in &node.relation_sites {
        integers.difference(&budget, sites)?;
    }
    (node.presence.execution - V::one()).assert_zero();
    (node.presence.input - V::one()).assert_zero();
    let input = crate::readers::physical::logical_count(
        &header.counts,
        &header.tail_assignment,
        Profile::Input,
        integers,
    )?;
    crate::readers::physical::logical_count(
        &header.counts,
        &header.tail_assignment,
        Profile::InputCompression,
        integers,
    )?
    .assert_equal(&input);
    let e = &node.execution;
    e.start_pc.assert_equal(&Counter::constant(u64::from(entry_pc)));
    e.end_pc.assert_equal(&Counter::constant(0));
    e.start_step.assert_equal(&Counter::constant(1));
    e.start_micro.assert_zero();
    e.end_micro.assert_zero();
    integers.add(&e.start_step, &e.steps)?.assert_equal(&e.end_step);
    let expected_rf = initial_rf_digest().map(|x| V::constant(EF::from_base(x)));
    equal(V::one(), &e.initial_rf, &expected_rf);
    for &v in &node.memory.before {
        v.assert_zero();
    }
    for &v in &node.input.before[16..] {
        v.assert_zero();
    }
    let after = &node.input.after;
    (after[36] - V::one()).assert_zero();
    let byte_base = V::constant(EF::from_canonical_u32(256));
    for (&word, pair) in after[16..32].iter().zip(header.output.chunks_exact(2)) {
        (word - pair[0] - byte_base * pair[1]).assert_zero();
    }
    for (&word, pair) in after[34..36].iter().zip(header.exit.chunks_exact(2)) {
        (word - pair[0] - byte_base * pair[1]).assert_zero();
    }
    let halt_step = integers.check([after[32], after[33], V::zero(), V::zero()])?;
    integers.add(&halt_step, &Counter::constant(1))?.assert_equal(&e.end_step);
    node.input_required.assert_equal(&node.input_actual);
    Ok(())
}

pub fn digest_when(
    node: &Variables,
    enabled: V,
    integers: &mut IntegerRecorder,
    hash: &mut HashRecorder,
) -> Result<Digest<V>, &'static str> {
    let words = node.words(&mut Encoding(integers))?;
    let length = words.len();
    hash.hash_bounded(
        BlakePurpose::ManifestNode,
        enabled,
        &words,
        &crate::dsl::bounded::Prefix {
            enabled: vec![V::one(); length],
            length: V::from_canonical_usize(length),
        },
    )
}

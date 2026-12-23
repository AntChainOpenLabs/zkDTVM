//! Bounded replay of a request-wide lookup shard.

use crate::{
    dsl::{
        bounded::{Counter, IntegerRecorder, Prefix},
        circuit::{Input, Variable as V},
    },
    readers::{
        local::{self, BoundedTranscript},
        local_geometry as geometry,
        opening::BoundedSource,
        reader::unit::{Inventory, Preprocessing},
    },
    seal::config::{EF, F},
};
use ::protocol::interaction::native_request::NATIVE_RELATION_BUDGETS;
use p3_field::{AbstractField, Field};
use pcs::whir::paired::CompactGeometry;
use prover_core::{
    engine::{
        auxiliary::{self, NativeSource},
        counts,
        global_rows::{self, LinearClaim},
        hart_rows::{interpolate_strides, stride_bits, NativePacking, Proof, HART_UNIT_DOMAIN},
        working_set::RecordCredit,
    },
    ir::program::{Known, Node, RowVar, Source},
    schema::{
        manifest::{self, profile::Profile, GlobalChallenges, MemberDescription},
        range::BYTE_DEMAND_CLASSES,
        summary::ACCOUNT_COUNT,
    },
};
use std::{ops::Range, sync::Arc};

pub const BUNDLE_PROOF_ID: usize = 1;
pub const GROUP_ROW_PROOF_ID: usize = 2;

pub struct Member<'a> {
    pub profile: Profile,
    pub ordinal: &'a Counter,
    pub byte_scope: V,
    pub group: Option<V>,
    pub active: V,
    pub sources: Range<usize>,
    pub public: &'a [V],
    pub description: &'a MemberDescription,
}

pub struct Contribution {
    pub byte_demand: [Counter; prover_core::schema::range::BYTE_BUDGETS],
    pub lookup_poles: Counter,
    pub relation_sites: [Counter; NATIVE_RELATION_BUDGETS],
    pub input_global_sites: Counter,
    pub input_budget_sigma: V,
    pub input_actual: Counter,
}

fn input_budget_sigma(
    member: &Member<'_>,
    weight: &Counter,
    (alpha, beta): (V, V),
    integers: &mut IntegerRecorder,
) -> Result<V, &'static str> {
    use ::protocol::interaction::{native_request::Relation, NativeLookupKey};
    let group = member.group.ok_or("Input private budget group")?;
    let before = integers.field_counter(member.public[member.public.len() - 3])?;
    let after = integers.add(&before, weight)?;
    integers.difference(&Counter::constant(prover_core::schema::range::MAX_BYTE_DEMAND), &after)?;
    let scalar =
        |counter: &Counter| counter.limbs[0] + counter.limbs[1] * V::from_canonical_u32(65_536);
    let beta2 = beta * beta;
    let beta3 = beta2 * beta;
    let prefix = alpha
        + V::from_canonical_usize(Relation::InputBudgetEdge as usize)
        + beta2 * group
        + beta3 * beta * V::from_canonical_u32(NativeLookupKey::Request as u32);
    let endpoint = |on: V, position: V| {
        let denominator = prefix + beta3 * position;
        let value = V::input(
            denominator.value().try_inverse().map_or(EF::zero(), |inv| on.value() * inv),
            Input::Private,
        );
        (denominator * value - on).assert_zero();
        ((V::one() - on) * value).assert_zero();
        value
    };
    let edge = V::one() - crate::dsl::bounded::is_zero(scalar(weight));
    let mut sigma = endpoint(edge, scalar(&before)) - endpoint(edge, scalar(&after));
    let total = member.public[member.public.len() - 2];
    if member.profile == Profile::Input {
        let end = integers.field_counter(total)?;
        let enabled = member.active * (V::one() - crate::dsl::bounded::is_zero(total));
        sigma = sigma + endpoint(enabled, scalar(&end)) - endpoint(enabled, V::zero());
    } else {
        total.assert_zero();
    }
    Ok(sigma)
}

pub struct Recorded {
    pub point: Vec<V>,
    pub domain: Prefix,
    pub main: Vec<Vec<V>>,
    pub prep: Vec<Vec<V>>,
    pub sigma: [V; auxiliary::NATIVE_FINGERPRINTS],
    pub contributions: Vec<Contribution>,
    aux: Vec<geometry::AuxiliarySource>,
    aux_root: Option<[V; 16]>,
    main_strides: Vec<Vec<EF>>,
    auxiliary_strides: Vec<Vec<EF>>,
    tape: BoundedTranscript,
    auxiliary_packing: NativePacking,
}

fn stride_sources(
    registry: &[(String, usize)],
    sources: &[BoundedSource],
    claims: Option<&[Vec<EF>]>,
    point: &[V],
    packing: NativePacking,
) -> Result<(Vec<(String, usize)>, Vec<BoundedSource>), &'static str> {
    let mut keys = Vec::new();
    let mut rows = Vec::new();
    let mut claims = claims.map(<[_]>::iter);
    for ((name, id), source) in registry.iter().zip(sources) {
        let width = source.columns.len();
        let bits = stride_bits(width, packing);
        if bits == 0 || point.len() < bits {
            keys.push((name.clone(), *id));
            rows.push(source.clone());
            continue;
        }
        let split = source.height.enabled[bits - 1];
        let ordinary = source.active * (V::one() - split);
        let split_active = source.active * split;
        let original_height =
            source.height.enabled.iter().map(|&x| ordinary * x).collect::<Vec<_>>();
        keys.push((name.clone(), *id));
        rows.push(BoundedSource {
            active: ordinary,
            position: source.position,
            height: Prefix {
                length: original_height.iter().copied().sum(),
                enabled: original_height,
            },
            columns: source.columns.clone(),
        });
        let tail = (0..bits)
            .map(|coordinate| {
                (bits - 1..point.len())
                    .map(|last| {
                        let next =
                            source.height.enabled.get(last + 1).copied().unwrap_or_else(V::zero);
                        (source.height.enabled[last] - next) * point[last + 1 - bits + coordinate]
                    })
                    .sum::<V>()
            })
            .collect::<Vec<_>>();
        let strided_width = width << bits;
        let columns =
            if let Some(claims) = claims.as_mut().filter(|_| !split_active.value().is_zero()) {
                let claim = claims.next().ok_or("missing bounded native stride claims")?;
                if claim.len() != strided_width {
                    return Err("bounded native stride width");
                }
                claim.iter().map(|&x| V::input(x, Input::Private)).collect::<Vec<_>>()
            } else {
                (0..strided_width).map(|_| V::input(EF::zero(), Input::Private)).collect()
            };
        for (column, &expected) in source.columns.iter().enumerate() {
            let restored =
                interpolate_strides(&tail, columns[column..].iter().step_by(width).copied());
            (split_active * (restored - expected)).assert_zero();
        }
        let enabled = source.height.enabled[bits..]
            .iter()
            .map(|&x| split_active * x)
            .chain(std::iter::repeat_n(V::zero(), bits))
            .collect::<Vec<_>>();
        keys.push((name.clone(), id + 64));
        rows.push(BoundedSource {
            active: split_active,
            position: source.position,
            height: Prefix { length: enabled.iter().copied().sum(), enabled },
            columns: columns.into_iter().map(|value| split_active * value).collect(),
        });
    }
    if claims.is_some_and(|mut claims| claims.next().is_some()) {
        return Err("extra bounded native stride claims");
    }
    Ok((keys, rows))
}

impl Recorded {
    pub fn authenticate_group(
        members: Vec<(Inventory, Recorded, [V; 16])>,
        p_root: &[V; 16],
        auxiliary_strides: Option<&[Vec<EF>]>,
        opening: Option<std::sync::Arc<crate::seal::config::ChildOpeningProof>>,
        tape: BoundedTranscript,
        shared_main: bool,
    ) -> Result<Vec<crate::dsl::system::RecursionProofRecord>, String> {
        use pcs::whir::PairedBatchKind;
        let (_, first, _) = members.first().ok_or("empty native group")?;
        let capacity = first.point.len();
        // Manifest order determines ports. A higher member may occur later,
        // so select each coordinate from the first member that binds it.
        let (enabled, point): (Vec<_>, Vec<_>) = (0..capacity)
            .map(|i| {
                let mut missing = V::one();
                let mut coordinate = V::zero();
                for (_, member, _) in &members {
                    coordinate += missing * member.point[i];
                    missing *= V::one() - member.domain.enabled[i];
                }
                (V::one() - missing, coordinate)
            })
            .unzip();
        let domain = Prefix { length: enabled.iter().copied().sum(), enabled };
        let geometry = CompactGeometry::CORE;
        let mut main = Vec::with_capacity(members.len());
        let mut shared_registry = Vec::new();
        let mut shared_sources: Vec<BoundedSource> = Vec::new();
        let mut p_registry = Vec::new();
        let mut p_sources = Vec::<BoundedSource>::new();
        for (inventory, member, root) in &members {
            for ((&r, &other), (&enabled, &first_enabled)) in point
                .iter()
                .zip(&member.point)
                .zip(member.domain.enabled.iter().zip(&domain.enabled))
            {
                (enabled * (V::one() - first_enabled)).assert_zero();
                (enabled * (r - other)).assert_zero();
            }
            let registry = inventory
                .names
                .iter()
                .cloned()
                .enumerate()
                .map(|(i, name)| (name, i))
                .collect::<Vec<_>>();
            let sources = inventory
                .ranks
                .iter()
                .enumerate()
                .map(|(rank, &position)| {
                    Ok(BoundedSource {
                        active: inventory.active[rank],
                        position,
                        height: inventory.heights[rank].padded(capacity)?,
                        columns: member.main[rank].clone(),
                    })
                })
                .collect::<Result<Vec<_>, &'static str>>()?;
            let (registry, sources) = stride_sources(
                &registry,
                &sources,
                tape.materializes().then_some(&member.main_strides),
                &point,
                geometry.into(),
            )?;
            if shared_main {
                for (&first, &actual) in members[0].2.iter().zip(root) {
                    (first - actual).assert_zero();
                }
                let offset = shared_sources.iter().map(|s| s.active).sum::<V>();
                let ordinal = shared_registry.len();
                shared_registry.extend(registry.into_iter().map(|(name, id)| (name, id + ordinal)));
                shared_sources.extend(sources.into_iter().map(|mut source| {
                    source.position += offset;
                    source
                }));
            } else {
                main.push((registry, sources, root));
            }
            let offset = p_sources.len();
            let position = p_sources.iter().map(|source| source.active).sum::<V>();
            for aux in &member.aux {
                p_registry.push((aux.name.clone(), aux.static_id + offset));
                let mut source = aux.source.clone();
                source.position += position;
                p_sources.push(source);
            }
        }
        if shared_main {
            main.push((shared_registry, shared_sources, &members[0].2));
        }
        // The group leader selects the shared auxiliary layout, as in prove_group.
        let (p_registry, p_sources) = stride_sources(
            &p_registry,
            &p_sources,
            auxiliary_strides,
            &point,
            first.auxiliary_packing,
        )?;
        let mut batches = main
            .iter()
            .map(|(registry, sources, root)| {
                (PairedBatchKind::Main, registry.as_slice(), *root, sources.as_slice(), None)
            })
            .collect::<Vec<crate::readers::opening::BoundedBatch<'_>>>();
        batches.push((PairedBatchKind::P, &p_registry, p_root, &p_sources, None));
        let grouped = crate::readers::opening::record_bounded_originals(
            0,
            V::one(),
            prover_core::protocol::ConfigClass::Hart,
            &batches,
            &point,
            &domain,
            opening,
            tape,
            crate::chips::whir::compact::OriginalSlots::Native,
            geometry,
            None,
        )?;
        let mut records = vec![grouped.record];
        for (_, member, _) in members {
            records.push(crate::dsl::system::RecursionProofRecord {
                proof_idx: member.tape.proof,
                transcript: member.tape.challenger.into_record()?,
                ..Default::default()
            });
        }
        Ok(records)
    }

    pub fn authenticate(
        self,
        inventory: &Inventory,
        id: usize,
        root: &[V; 16],
        selected: &[SelectedPrep],
        opening: Option<std::sync::Arc<crate::seal::config::ChildOpeningProof>>,
    ) -> Result<crate::dsl::system::RecursionProofRecord, String> {
        use crate::readers::opening::{self, BoundedBatch};
        use pcs::whir::PairedBatchKind;
        let capacity = self.point.len();
        let main_registry = inventory
            .names
            .iter()
            .cloned()
            .enumerate()
            .map(|(rank, name)| (name, rank))
            .collect::<Vec<_>>();
        let main = inventory
            .ranks
            .iter()
            .enumerate()
            .map(|(rank, &position)| {
                Ok(BoundedSource {
                    active: inventory.active[rank],
                    position,
                    height: inventory.heights[rank].padded(capacity)?,
                    columns: self.main[rank].clone(),
                })
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        let (main_registry, main) = stride_sources(
            &main_registry,
            &main,
            self.tape.materializes().then_some(&self.main_strides),
            &self.point,
            self.auxiliary_packing.geometry.into(),
        )?;
        let prep = selected
            .iter()
            .map(|prep| {
                let rank = prep.rank;
                Ok((
                    [(inventory.names[rank].clone(), rank)],
                    [BoundedSource {
                        active: inventory.active[rank],
                        position: V::zero(),
                        height: inventory.heights[rank].padded(capacity)?,
                        columns: self.prep[prep.opening_index].clone(),
                    }],
                ))
            })
            .collect::<Result<Vec<_>, &'static str>>()?;
        let aux_registry =
            self.aux.iter().map(|s| (s.name.clone(), s.static_id)).collect::<Vec<_>>();
        let aux = self.aux.iter().map(|s| s.source.clone()).collect::<Vec<_>>();
        let (aux_registry, aux) = stride_sources(
            &aux_registry,
            &aux,
            self.tape.materializes().then_some(&self.auxiliary_strides),
            &self.point,
            self.auxiliary_packing,
        )?;
        let empty = [V::zero(); 16];
        let mut batches = Vec::<BoundedBatch<'_>>::new();
        for ((registry, sources), prep) in prep.iter().zip(selected) {
            batches.push((PairedBatchKind::Preprocessed, registry, &prep.root, sources, None));
        }
        batches.push((PairedBatchKind::Main, &main_registry, root, &main, None));
        if !aux.is_empty() {
            batches.push((
                PairedBatchKind::P,
                &aux_registry,
                self.aux_root.as_ref().unwrap_or(&empty),
                &aux,
                None,
            ));
        }
        Ok(opening::record_bounded_originals(
            id,
            V::one(),
            prover_core::protocol::ConfigClass::Hart,
            &batches,
            &self.point,
            &self.domain,
            opening,
            self.tape,
            crate::chips::whir::compact::OriginalSlots::Native,
            self.auxiliary_packing.geometry,
            None,
        )?
        .record)
    }
}

pub struct SelectedPrep {
    pub rank: usize,
    pub opening_index: usize,
    pub root: [V; 16],
}

pub struct RowWitness<'a> {
    pub registers: Option<&'a rv64_air::cpu::RegistersProof>,
    pub algebra: &'a Proof,
    pub main: &'a [Vec<EF>],
    pub prep: &'a [Vec<EF>],
}

pub struct PreparedRows<'a> {
    rounds: Option<&'a [Vec<EF>]>,
    domain: Prefix,
    degree: Prefix,
    initial: V,
    tape: BoundedTranscript,
    finish: Box<
        dyn FnOnce(
                Vec<V>,
                V,
                Prefix,
                BoundedTranscript,
                &mut IntegerRecorder,
            ) -> Result<Recorded, &'static str>
            + 'a,
    >,
}

pub fn finish_group(
    mut members: Vec<PreparedRows<'_>>,
    profile: Profile,
    context: &[V; 16],
    first: &Counter,
    descriptors: &[Vec<V>],
    p_root: &[V; 16],
    integers: &mut IntegerRecorder,
    credit: Option<Arc<RecordCredit>>,
) -> Result<(Vec<Recorded>, BoundedTranscript), String> {
    let mut tape = BoundedTranscript::for_reader(0, integers.materializes(), credit)?;
    manifest::tree::bind_member_tag(
        context,
        HART_UNIT_DOMAIN + profile as u16,
        &first.limbs,
        &mut tape.scope(V::one()),
    );
    tape.observe_base(V::one(), V::from_canonical_usize(descriptors[0].len()));
    for &word in &descriptors[0] {
        tape.observe_base(V::one(), word);
    }
    prover_core::engine::hart_rows::observe_group(&mut tape.scope(V::one()), descriptors, p_root);
    for member in &mut members {
        prover_core::engine::hart_rows::bind_group_member(
            &mut tape.scope(V::one()),
            &mut member.tape.scope(V::one()),
        );
    }
    let inputs =
        members.iter().map(|m| (m.rounds, &m.domain, &m.degree, m.initial)).collect::<Vec<_>>();
    let outcomes = geometry::joint_auxiliary_many(&mut tape, &inputs)?;
    let recorded = members
        .into_iter()
        .zip(outcomes)
        .map(|(m, (point, target))| (m.finish)(point, target, m.domain, m.tape, integers))
        .collect::<Result<Vec<_>, _>>()?;
    Ok((recorded, tape))
}

pub fn record(
    inventory: &Inventory,
    profile: Profile,
    ordinal: &Counter,
    context: &[V; 16],
    descriptor: &[V],
    challenges: &GlobalChallenges<V>,
    members: &[Member<'_>],
    linear: &[LinearClaim<V>],
    preprocessing: &[Preprocessing],
    witness: Option<RowWitness<'_>>,
    integers: &mut IntegerRecorder,
    hash: &mut crate::dsl::hash::HashRecorder,
    id: usize,
    capacity: usize,
    credit: Option<Arc<RecordCredit>>,
) -> Result<Recorded, String> {
    let mut prepared = prepare_record(
        inventory,
        profile,
        ordinal,
        context,
        descriptor,
        challenges,
        members,
        linear,
        preprocessing,
        witness,
        integers,
        hash,
        id,
        capacity,
        None,
        credit,
    )?;
    let (point, target) = geometry::joint_auxiliary_many(
        &mut prepared.tape,
        &[(prepared.rounds, &prepared.domain, &prepared.degree, prepared.initial)],
    )?
    .pop()
    .unwrap();
    (prepared.finish)(point, target, prepared.domain, prepared.tape, integers).map_err(Into::into)
}

pub fn prepare_record<'a>(
    inventory: &'a Inventory,
    profile: Profile,
    ordinal: &Counter,
    context: &[V; 16],
    descriptor: &[V],
    challenges: &GlobalChallenges<V>,
    members: &'a [Member<'a>],
    linear: &[LinearClaim<V>],
    preprocessing: &'a [Preprocessing],
    witness: Option<RowWitness<'a>>,
    integers: &mut IntegerRecorder,
    hash: &mut crate::dsl::hash::HashRecorder,
    id: usize,
    capacity: usize,
    group: Option<(&[Vec<V>], &[V; 16])>,
    credit: Option<Arc<RecordCredit>>,
) -> Result<PreparedRows<'a>, String> {
    let n = V::from_canonical_usize;
    let private = |v| V::input(v, Input::Private);
    let proof = witness.as_ref().map(|witness| witness.algebra);
    let registers = witness.as_ref().and_then(|witness| witness.registers);
    let main_claims = witness.as_ref().map(|witness| witness.main);
    let prep_claims = witness.as_ref().map(|witness| witness.prep);
    let Inventory { names, programs, positions, heights, active, order, ranks } = inventory;
    let programs = programs.iter().map(|p| p.map(V::constant)).collect::<Vec<_>>();
    let adjacency = rv64_air::row_adjacency(names);
    let fingerprints = challenges.fingerprints;
    let mut plans = Vec::with_capacity(programs.len());
    let mut owners = Vec::with_capacity(programs.len());
    let mut contributions = Vec::with_capacity(members.len());
    let mut typed = Vec::with_capacity(members.len());
    for (owner, member) in members.iter().enumerate() {
        let range = &member.sources;
        if range.start != plans.len() || range.end > names.len() {
            return Err("native member source inventory".into());
        }
        (member.active - V::one()
            + active[range.clone()].iter().map(|&on| V::one() - on).product::<V>())
        .assert_zero();
        let shifts = auxiliary::member_lookup_shifts(
            challenges,
            member.profile,
            member.ordinal.limbs[0],
            member.group,
        );
        let byte_shifts = fingerprints.map(|(_, beta)| beta * member.byte_scope);
        let description = member.description;
        let sites = global_rows::request_sites(
            description,
            |rank| programs[range.clone()].get(rank),
            challenges,
        );
        let dims = description.sources.iter().map(|s| (s.log_height, s.width)).collect::<Vec<_>>();
        let layout = auxiliary::late_layout(&sites, &dims)?;
        let mut padded_sites = Counter::constant(0);
        let mut site_heights = vec![Prefix::new(0, capacity)?; sites.len()];
        let mut site_active = vec![V::zero(); sites.len()];
        let mut source_sites = vec![0..0; range.len()];
        let mut lookup_poles = Counter::constant(0);
        let mut relation_sites = core::array::from_fn(|_| Counter::constant(0));
        let mut input_private_sites = Counter::constant(0);
        let mut byte_demand = core::array::from_fn(|_| Counter::constant(0));
        let mut byte_sends = Counter::constant(0);
        for source in &layout {
            let name = description.sources[source.rank].identity.name();
            let local = names[range.clone()]
                .iter()
                .position(|n| n == name.as_ref())
                .ok_or("native typed source registry")?;
            let rank = range.start + local;
            let indices = source.sites();
            source_sites[local] = indices.clone();
            site_heights[indices.clone()].fill(heights[rank].clone());
            site_active[indices.clone()].fill(active[rank]);
            let size = integers.power_of_two(&heights[rank])?;
            let enabled = Counter::select(active[rank], &size, &Counter::constant(0));
            let padded = integers.multiply_small(&enabled, indices.len())?;
            padded_sites = integers.add(&padded_sites, &padded)?;
            let poles = integers
                .multiply_small(&enabled, sites[indices].iter().map(|site| site.poles()).sum())?;
            lookup_poles = integers.add(&lookup_poles, &poles)?;
        }
        let input_global_sites = lookup_poles.clone();
        integers.difference(&Counter::constant(description.padded_site_limit()), &padded_sites)?;
        for (rank, indices) in range.clone().zip(source_sites) {
            (active[rank] * (V::one() - member.active)).assert_zero();
            let program = &programs[rank];
            if !program.lookups.is_empty() {
                let size = integers.power_of_two(&heights[rank])?;
                let rows = Counter::select(active[rank], &size, &Counter::constant(0));
                let keys = if member.profile.input().is_some() {
                    program.lookups.len()
                } else {
                    program.native_request_poles()
                };
                let poles = integers.multiply_small(&rows, keys)?;
                lookup_poles = integers.add(&lookup_poles, &poles)?;
                for (sites, count) in relation_sites.iter_mut().zip(program.native_relation_sites) {
                    if count != 0 {
                        let padded_sites = integers.multiply_small(&rows, count)?;
                        *sites = integers.add(sites, &padded_sites)?;
                    }
                }
                let private_slots =
                    if member.group.is_some() { program.private_lookup_slots() } else { 0 };
                if private_slots != 0 {
                    let sites = integers.multiply_small(&rows, private_slots)?;
                    input_private_sites = integers.add(&input_private_sites, &sites)?;
                }
                let sends = program.request_byte_sends_by_class();
                for (demand, count) in byte_demand[..BYTE_DEMAND_CLASSES].iter_mut().zip(sends) {
                    if count != 0 {
                        let bytes = integers.multiply_small(&rows, count)?;
                        *demand = integers.add(demand, &bytes)?;
                    }
                }
                let sends = program.request_byte_sends();
                if sends != 0 {
                    let padded_sends = integers.multiply_small(&rows, sends)?;
                    byte_sends = integers.add(&byte_sends, &padded_sends)?;
                }
            }
            owners.push(owner);
            plans.push(NativeSource::new(
                rank,
                0,
                program,
                |f, k| {
                    local::known(
                        member.public,
                        fingerprints[f].0,
                        fingerprints[f].1,
                        k,
                        V::zero(),
                        V::zero(),
                        V::zero(),
                    )
                },
                &shifts,
                &byte_shifts,
                indices.map(|j| (j, &sites[j])),
            ));
        }
        let absent = Counter::constant(0);
        let first_scope = crate::dsl::bounded::is_zero(member.byte_scope);
        for demand in &mut byte_demand[..BYTE_DEMAND_CLASSES] {
            *demand = Counter::select(first_scope, demand, &absent);
        }
        for (i, demand) in byte_demand[BYTE_DEMAND_CLASSES..].iter_mut().enumerate() {
            let selected =
                crate::dsl::bounded::is_zero(member.byte_scope - V::from_canonical_usize(i + 1));
            *demand = Counter::select(selected, &byte_sends, &absent);
        }
        let mut input_budget = V::zero();
        if member.group.is_some() {
            let endpoints = Counter::select(
                member.active,
                &Counter::constant(member.profile.input_budget_endpoints() as u64),
                &absent,
            );
            lookup_poles = integers.add(&lookup_poles, &endpoints)?;
            input_budget =
                input_budget_sigma(member, &input_private_sites, fingerprints[0], integers)?;
        }
        contributions.push(Contribution {
            byte_demand,
            lookup_poles,
            relation_sites,
            input_global_sites,
            input_budget_sigma: input_budget,
            input_actual: Counter::constant(0),
        });
        typed.push((sites, site_heights, site_active));
    }
    if plans.len() != programs.len() {
        return Err("native member source inventory".into());
    }
    let layouts =
        plans.iter().map(|plan| plan.as_ref().map(|p| p.layout.clone())).collect::<Vec<_>>();
    let compact = if profile == Profile::TailBundle {
        CompactGeometry::BUNDLE
    } else {
        CompactGeometry::CORE
    };
    let aux = geometry::auxiliary_sources(
        0,
        names,
        &layouts,
        heights,
        active,
        order,
        ranks,
        positions,
        proof.map(|proof| proof.auxiliary.as_ref().map_or(&[][..], |a| a.values.as_slice())),
        capacity,
    )?;
    let aux_root = if let Some(proof) = proof {
        proof.auxiliary.as_ref().map(|a| local::digest_variables(a.root))
    } else {
        let present = aux.iter().any(|source| !source.source.active.value().is_zero());
        (group.is_some() || present).then(|| local::digest_variables([0; 32].into()))
    };
    let mut tape = BoundedTranscript::for_reader(id, integers.materializes(), credit)?;
    manifest::tree::bind_member_tag(
        context,
        HART_UNIT_DOMAIN + profile as u16,
        &ordinal.limbs,
        &mut tape.scope(V::one()),
    );
    tape.observe_base(V::one(), n(descriptor.len()));
    for &word in descriptor {
        tape.observe_base(V::one(), word);
    }
    if let Some((descriptors, root)) = group {
        if let Some(actual) = &aux_root {
            for (&actual, &expected) in actual.iter().zip(root) {
                (actual - expected).assert_zero();
            }
        } else {
            return Err("missing group P root".into());
        }
        prover_core::engine::hart_rows::observe_group(&mut tape.scope(V::one()), descriptors, root);
    }
    let mut linear: Vec<LinearClaim<V>> = linear
        .iter()
        .map(|c| LinearClaim {
            source: c.source,
            point: c.point.clone(),
            factors: c.factors.clone(),
        })
        .collect();
    let cpu_height = if profile == Profile::Cpu {
        use prover_core::engine::twist;
        use rv64_air::cpu;
        let public = members[0].public;
        let geometry_registers;
        let regs = if let Some(registers) = registers {
            registers
        } else if witness.is_none() {
            let cut = twist::Cut {
                step: [F::zero(); 2],
                microstep: F::zero(),
                words: [[F::zero(); twist::WORD_LIMBS]; twist::REGISTERS],
            };
            geometry_registers = cpu::RegistersProof {
                initial: cut.clone(),
                final_: cut,
                polynomial: twist::Proof {
                    address: [[EF::zero(); 3]; twist::ADDRESS_BITS],
                    read_rounds: Vec::new(),
                    read_state: EF::zero(),
                    read_ports: [[EF::zero(); twist::ADDRESS_BITS + 1]; twist::READ_PORTS],
                    write_rounds: Vec::new(),
                    write_port: [EF::zero(); twist::WRITE_FACTORS],
                },
            };
            &geometry_registers
        } else {
            return Err("missing Cpu Twist proof".into());
        };
        if regs.polynomial.read_rounds.len() > capacity
            || regs.polynomial.write_rounds.len() > capacity
        {
            return Err("Cpu Twist round capacity".into());
        }
        let input_cut = |cut: &twist::Cut<F>| twist::Cut {
            step: cut.step.map(V::input_base),
            microstep: V::input_base(cut.microstep),
            words: cut.words.map(|w| w.map(V::input_base)),
        };
        let initial = input_cut(&regs.initial);
        let final_ = input_cut(&regs.final_);
        for (cut, step, micro, digest_off) in [
            (&initial, cpu::START_STEP, cpu::START_MICRO, cpu::INITIAL_RF),
            (&final_, cpu::END_STEP, cpu::END_MICRO, cpu::FINAL_RF),
        ] {
            (cut.step[0] - public[step]).assert_zero();
            (cut.step[1] - public[step + 1]).assert_zero();
            (cut.microstep - public[micro]).assert_zero();
            for limb in cut.words[0] {
                limb.assert_zero();
            }
            let digest = cut.digest(hash)?;
            for (d, &expected) in digest.into_iter().zip(&public[digest_off..digest_off + 16]) {
                (d - expected).assert_zero();
            }
        }
        fn pad_rounds<const N: usize>(rounds: &[[EF; N]], capacity: usize) -> Vec<[V; N]> {
            (0..capacity)
                .map(|i| {
                    let row = rounds.get(i).copied().unwrap_or([EF::zero(); N]);
                    row.map(|value| V::input(value, Input::Private))
                })
                .collect()
        }
        let poly = twist::Proof {
            address: regs.polynomial.address.map(|r| r.map(private)),
            read_rounds: pad_rounds(&regs.polynomial.read_rounds, capacity),
            read_state: private(regs.polynomial.read_state),
            read_ports: regs.polynomial.read_ports.map(|port| port.map(private)),
            write_rounds: pad_rounds(&regs.polynomial.write_rounds, capacity),
            write_port: regs.polynomial.write_port.map(private),
        };
        let height = inventory.cpu_height()?.padded(capacity)?;
        let claims = twist::replay_bounded(
            height.length,
            &height.enabled,
            &poly,
            &initial.words,
            &final_.words,
            &mut tape,
            |left, right| {
                (left - right).assert_zero();
                Ok(())
            },
        )?;
        linear.extend(claims.main_openings(0, cpu::REGISTERS));
        Some(height)
    } else {
        if registers.is_some() {
            return Err("unexpected Twist proof on non-Cpu shard".into());
        }
        None
    };
    geometry::bind_auxiliary(&mut tape, aux_root.as_ref(), &aux, V::one())?;
    let sigma =
        proof.map_or([EF::zero(); auxiliary::NATIVE_FINGERPRINTS], |p| p.sigma).map(private);
    for value in sigma {
        tape.observe_ext(V::one(), value);
    }
    global_rows::observe_linear_claims(&linear, &mut tape.scope(V::one()));
    let zero = counts::CountProof { counts: [[0; 2]; ACCOUNT_COUNT], input_actual: 0 };
    let mut claims = proof.map(|proof| proof.counts.iter());
    let count_weights = typed
        .iter()
        .zip(members)
        .zip(&mut contributions)
        .map(|(((sites, heights, site_active), member), contribution)| {
            if !counts::needed(sites) {
                return Ok(None);
            }
            let count = if let Some(claims) =
                claims.as_mut().filter(|_| !member.active.value().is_zero())
            {
                claims.next().ok_or("missing native member accounts")?
            } else {
                &zero
            };
            let ((_, input_actual), (counts, tally, scalars, tally_scalar)) =
                crate::readers::global::record_counts(
                    sites,
                    heights,
                    |i| site_active[i],
                    count,
                    integers,
                )?;
            contribution.input_actual = input_actual;
            Ok(Some(counts::begin_encoded(
                &counts,
                &tally,
                &scalars,
                tally_scalar,
                &mut tape.scope(member.active),
            )))
        })
        .collect::<Result<Vec<_>, &'static str>>()?;
    if claims.is_some_and(|mut claims| claims.next().is_some()) {
        return Err("extra native member accounts".into());
    }
    let (domain, degree) = geometry::auxiliary_row_shape(
        &programs,
        heights,
        active,
        &aux,
        proof.map(|proof| proof.joint.rounds.as_slice()),
        capacity,
        if linear.is_empty() && adjacency.is_empty() { 1 } else { 2 },
        integers,
    )?;
    let mix = geometry::ranked_auxiliary_mix(
        &mut tape,
        V::one(),
        &domain,
        &programs,
        order,
        &aux,
        auxiliary::NATIVE_FINGERPRINTS,
    );
    let (step_weight, population) =
        geometry::auxiliary_count(&mut tape, &programs, active, |rank, field| {
            members[owners[rank]].public[field]
        });
    let linear_weights = global_rows::sample_linear_weights(&linear, &mut tape.scope(V::one()));
    let adjacency = adjacency
        .into_iter()
        .map(|adjacent| -> Result<_, &'static str> {
            let height = heights[adjacent.rank].padded(capacity)?;
            let present = active[adjacent.rank];
            let weights =
                (0..adjacent.relations.len()).map(|_| tape.sample_ext(present)).collect::<Vec<_>>();
            let target =
                height.enabled.iter().map(|&on| tape.sample_ext(present * on)).collect::<Vec<_>>();
            Ok((adjacent, weights, target, height, present))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let initial = mix.initial(
        &sigma,
        step_weight * population
            + count_weights.iter().flatten().map(|w| w.rho * w.initial).sum::<V>(),
    ) + global_rows::linear_initial(&linear, &linear_weights);
    let finish = Box::new(
        move |point: Vec<V>, target, domain: Prefix, tape, integers: &mut IntegerRecorder| {
            if main_claims.is_some_and(|claims| claims.len() != positions.iter().flatten().count())
                || prep_claims.is_some_and(|claims| {
                    claims.len()
                        != preprocessing
                            .iter()
                            .filter(|source| source.position.is_some() && source.analytic.is_none())
                            .count()
                })
            {
                return Err("native row opening inventory");
            }
            let prep = preprocessing
                .iter()
                .map(|src| {
                    let owner = names
                        .iter()
                        .position(|name| name == &src.name)
                        .ok_or("native Prep owner")?;
                    if let Some(table) = src.analytic {
                        let height = src.fixed_height.ok_or("native analytic Prep height")?;
                        (active[owner] * (heights[owner].length - n(height))).assert_zero();
                        return table.evaluate(&point);
                    }
                    let present = private(EF::from_bool(src.position.is_some()));
                    (present - active[owner]).assert_zero();
                    if let Some(height) = src.fixed_height {
                        (active[owner] - V::one()).assert_zero();
                        heights[owner].bind_length(n(height));
                    }
                    let values = src.position.and_then(|p| prep_claims.map(|claims| &claims[p]));
                    if values.is_some_and(|v| v.len() != src.width) {
                        return Err("native Prep width");
                    }
                    Ok((0..src.width)
                        .map(|c| active[owner] * private(values.map_or(EF::zero(), |v| v[c])))
                        .collect())
                })
                .collect::<Result<Vec<_>, _>>()?;
            let main = positions
                .iter()
                .zip(&programs)
                .zip(active)
                .map(|((&rank, p), &a)| {
                    let row = rank.and_then(|r| main_claims.map(|claims| &claims[r]));
                    if row.is_some_and(|v| v.len() != p.main_width) {
                        return Err("native Main width");
                    }
                    Ok((0..p.main_width)
                        .map(|c| a * private(row.map_or(EF::zero(), |v| v[c])))
                        .collect())
                })
                .collect::<Result<Vec<Vec<V>>, _>>()?;
            let mut expected = V::zero();
            let mut step_total = V::zero();
            let mut accounts_total = vec![V::zero(); members.len()];
            for (i, program) in programs.iter().enumerate() {
                let owner = owners[i];
                let public = members[owner].public;
                let prep = if program.prep_width == 0 {
                    &[][..]
                } else {
                    let source = preprocessing
                        .iter()
                        .position(|s| s.name == names[i])
                        .ok_or("native Prep source inventory")?;
                    if prep[source].len() != program.prep_width {
                        return Err("native Prep schema");
                    }
                    &prep[source]
                };
                let height = heights[i].padded(capacity)?;
                let need_index =
                    program.nodes.iter().any(|node| matches!(node, Node::Known(Known::Index)));
                let [first, last, index] = geometry::row_positions(&height, &point, need_index);
                let needs_bits = program
                    .nodes
                    .iter()
                    .any(|node| matches!(node, Node::Known(Known::IndexLimb { .. })));
                let lsb = if needs_bits {
                    (0..capacity)
                        .map(|j| {
                            (j + 1..=capacity)
                                .map(|h| {
                                    let end =
                                        height.enabled.get(h).copied().unwrap_or_else(V::zero);
                                    (height.enabled[h - 1] - end) * point[h - j - 1]
                                })
                                .sum::<V>()
                        })
                        .collect::<Vec<_>>()
                } else {
                    Vec::new()
                };
                let position = program
                    .index_origin()
                    .map(|origin| -> Result<_, &'static str> {
                        let origin = integers.check([
                            active[i] * public[origin],
                            active[i] * public[origin + 1],
                            V::zero(),
                            V::zero(),
                        ])?;
                        let bits = integers.bits(&origin, rv64_air::cpu::FULL_CLOCK_BITS)?;
                        Ok(prover_core::ir::program::offset_index_limbs(
                            &lsb,
                            bits[..16].try_into().unwrap(),
                            origin.limbs[1],
                        ))
                    })
                    .transpose()?;
                let original = |source| match source {
                    Source::Main(j) => main[i][j],
                    Source::Prep(j) => prep[j],
                };
                let (gate, steps) = auxiliary::local_endpoint(
                    program,
                    &mix.gates[i],
                    step_weight,
                    None,
                    original,
                    |f, k| {
                        if let Known::IndexLimb { high, .. } = k {
                            return position.unwrap()[usize::from(high)];
                        }
                        local::known(
                            public,
                            fingerprints[f].0,
                            fingerprints[f].1,
                            k,
                            first,
                            last,
                            index,
                        )
                    },
                );
                let (eq, scale) =
                    geometry::auxiliary_endpoint_weights(&mix.point, &point, &domain, &height);
                expected += active[i] * (eq * gate + scale * steps);
                if let Some((_, columns)) = &program.step_count {
                    step_total += active[i] * columns.iter().map(|&c| main[i][c]).sum::<V>();
                }
                if let Some((slot, aux)) = aux.iter().enumerate().find(|(_, s)| s.static_id == i) {
                    let accounts = count_weights[owner].as_ref();
                    let sites = &typed[owner].0;
                    let (residual, sum, count) = plans[i].as_ref().unwrap().endpoint(
                        |var| match var {
                            RowVar::Source(s) => original(s),
                            RowVar::First => first,
                            RowVar::Last => last,
                            RowVar::Index => index,
                            RowVar::Scope => V::zero(),
                            RowVar::IndexLimb { high, .. } => position.unwrap()[usize::from(high)],
                        },
                        &mix.inverses[slot],
                        &mix.sums,
                        &aux.source.columns,
                        |j| accounts.map_or(V::zero(), |w| w.coefficient(&sites[j])),
                    );
                    let rho = accounts.map_or(V::zero(), |w| w.rho);
                    accounts_total[owner] += active[i] * count;
                    expected += active[i] * (eq * residual + scale * (sum + rho * count));
                }
            }
            let half = V::constant(EF::two().inverse());
            for (claim, weights) in linear.iter().zip(&linear_weights) {
                let source = match &cpu_height {
                    Some(height) => height.clone(),
                    None => heights[claim.source].padded(capacity)?,
                };
                let eq = claim
                    .point
                    .iter()
                    .zip(&point)
                    .zip(&source.enabled)
                    .map(|((&t, &r), &on)| {
                        let equal = (V::one() - t) * (V::one() - r) + t * r;
                        V::one() + on * (equal - V::one())
                    })
                    .product::<V>();
                let scale = domain
                    .enabled
                    .iter()
                    .zip(&source.enabled)
                    .map(|(&scope, &source)| V::one() - half * (scope - source))
                    .product::<V>();
                let value = claim
                    .weighted_columns(weights)
                    .into_iter()
                    .map(|(column, weight)| {
                        let value = if cpu_height.is_some() {
                            main[0][column] + main[1][column]
                        } else {
                            main[claim.source][column]
                        };
                        weight * value
                    })
                    .sum::<V>();
                expected += scale * eq * value;
            }
            for (adjacent, weights, target, height, present) in adjacency {
                let (all, prefix, shifted) = global_rows::adjacent_weights(
                    &target,
                    &point,
                    |i| height.enabled[i],
                    |i| {
                        height.enabled.get(i + adjacent.stride_log).copied().unwrap_or_else(V::zero)
                    },
                );
                let (_, scale) =
                    geometry::auxiliary_endpoint_weights(&mix.point, &point, &domain, &height);
                let value = |column| main[adjacent.rank][column];
                expected += present
                    * scale
                    * adjacent
                        .relations
                        .iter()
                        .zip(weights)
                        .map(|(relation, weight)| {
                            let sender = if relation.terminal_zero { all } else { prefix };
                            weight
                                * (sender * relation.outgoing_at(value)
                                    - shifted * relation.incoming_at(value))
                        })
                        .sum::<V>();
            }
            let empty = V::one() - domain.enabled.first().copied().unwrap_or_else(V::zero);
            (empty * (step_total - population)).assert_zero();
            for (total, weights) in accounts_total.into_iter().zip(count_weights) {
                if let Some(weights) = weights {
                    (empty * (total - weights.initial)).assert_zero();
                }
            }
            (expected - target).assert_zero();
            Ok(Recorded {
                point,
                domain,
                main,
                prep,
                sigma,
                contributions,
                aux,
                aux_root,
                main_strides: proof.map_or_else(Vec::new, |proof| proof.main_strides.clone()),
                auxiliary_strides: proof
                    .map_or_else(Vec::new, |proof| proof.auxiliary_strides.clone()),
                tape,
                auxiliary_packing: NativePacking::auxiliary(compact, profile),
            })
        },
    );
    Ok(PreparedRows {
        rounds: proof.map(|proof| proof.joint.rounds.as_slice()),
        domain,
        degree,
        initial,
        tape,
        finish,
    })
}

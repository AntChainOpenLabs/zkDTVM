//! Complete fixed-profile native readers and physical first-layer batches.

use super::{
    packet::{ComputationKeys, Registry},
    unit::{GroupRole, NativeCommitFacts, Unit},
};
use p3_field::{AbstractExtensionField, AbstractField, Field, PrimeField32};
use prover_core::{
    engine::{proof::VerifyingKey, working_set::RecordCredit},
    ir::air::AirSchema,
    protocol::{Challenge as E, HartSuite, Val as F},
    schema::{
        manifest::{physical as wire, profile::Profile},
        range::{Ends, Selected, Summary},
    },
    AirSet, ProofProtocol,
};
use recursion::{
    chips::machine::VerifierRecord,
    dsl::{
        bounded::{is_zero, Counter, IntegerRecorder},
        circuit::{self, Variable as V},
        hash::HashRecorder,
        system::RecursionProofRecord,
    },
    readers::{
        coverage,
        physical::{MemberContext, RegionalRequest},
        reader::unit as native,
    },
};
use std::sync::Arc;

struct MemberValues<'a> {
    profile: Profile,
    ordinal: u64,
    facts: &'a NativeCommitFacts,
    members: &'a [super::unit::TailMember],
    rows: Option<recursion::readers::hart_rows::RowWitness<'a>>,
    opening: Option<&'a Arc<prover_core::protocol::traits::OpeningProof<HartSuite>>>,
    membership: &'a [prover_core::schema::static_provider::CatalogWindow],
}

impl<'a> From<&'a Unit> for MemberValues<'a> {
    fn from(unit: &'a Unit) -> Self {
        Self {
            profile: unit.profile,
            ordinal: unit.ordinal,
            facts: &unit.facts,
            members: &unit.members,
            rows: Some(recursion::readers::hart_rows::RowWitness {
                registers: unit.registers.as_ref(),
                algebra: &unit.algebra,
                main: &unit.main,
                prep: &unit.prep,
            }),
            opening: Some(&unit.opening),
            membership: &unit.membership,
        }
    }
}

fn input(value: F) -> V {
    V::input_base(value)
}

fn ram_member_ends(
    profile: Profile,
    public: &[V],
    ordinal: &Counter,
    request: &MemberContext,
    integers: &mut IntegerRecorder,
) -> Result<Ends<V>, &'static str> {
    use rv64_air::ram::{access, CUT_WIDTH, ORIGIN_IN_GAP};
    let cut = if profile == Profile::RamOrigin { CUT_WIDTH } else { access::CUT };
    let mut memory = Ends { before: public[..cut].to_vec(), after: public[cut..2 * cut].to_vec() };
    if profile == Profile::RamOrigin {
        let next = integers.add(ordinal, &Counter::constant(1))?;
        let continues = integers.less_than(&next, &request.counts[profile as usize])?;
        ((V::one() - continues) * memory.after[ORIGIN_IN_GAP]).assert_zero();
        for value in &mut memory.after {
            *value = *value * continues;
        }
        let width = prover_core::schema::range::MEMORY_END_WIDTH;
        memory.before.resize(width, V::zero());
        memory.after.resize(width, V::zero());
    } else {
        let is_first = is_zero(ordinal.limbs.into_iter().sum());
        let sentinel = V::constant(E::from_canonical_u16(u16::MAX));
        // SortedRam starts with an all-ones clock. Coverage expects a zero initial clock.
        for field in &mut memory.before[access::CLOCK] {
            (is_first * (*field - sentinel)).assert_zero();
            *field = *field * (V::one() - is_first);
        }
    }
    Ok(memory)
}

impl<P, Facts> Registry<P, Facts> {
    pub fn key(&self, profile: Profile) -> &VerifyingKey<HartSuite> {
        match profile {
            Profile::Cpu => &self.cpu.verifying,
            p if p.is_alu() => self.alu.verifying(p),
            p @ (Profile::SortedRam | Profile::RamOrigin) => &self.ram(p).verifying,
            p if p.input().is_some() => &self.input[p.input().unwrap()].verifying,
            Profile::Program => &self.providers[0].verifying,
            Profile::Image => &self.providers[1].verifying,
            Profile::Byte => &self.byte.verifying,
            _ => self.computation[&profile].verifying(),
        }
    }
}

fn inventory<A: AirSchema<F>>(
    machine: &AirSet<HartSuite, A>,
    facts: &NativeCommitFacts,
    profile: impl Fn(&A) -> rv64_air::SourceProfile,
) -> Result<native::Inventory, &'static str> {
    facts.validate_shape(machine.num_pv_elts())?;
    let profiles = machine.chips.iter().map(|chip| profile(&chip.air)).collect::<Vec<_>>();
    native::Inventory::new(
        machine,
        &profiles,
        &facts.names,
        &facts.heights,
        machine.config().max_trace_log_height(),
    )
}

fn main_inventory<P, Facts>(
    registry: &Registry<P, Facts>,
    profile: Profile,
    facts: &NativeCommitFacts,
) -> Result<native::Inventory, &'static str> {
    let result = match profile {
        Profile::Cpu => inventory(&registry.cpu.machine, facts, |air| air.source_profile())?,
        Profile::WideHigh => inventory(&registry.alu.wide_high.machine, facts, |_| {
            registry.alu.wide_high.source_profile()
        })?,
        Profile::ByteMem => inventory(&registry.alu.byte_mem.machine, facts, |_| {
            registry.alu.byte_mem.source_profile()
        })?,
        Profile::Bitwise => inventory(&registry.alu.bitwise.machine, facts, |_| {
            registry.alu.bitwise.source_profile()
        })?,
        Profile::Shift => {
            inventory(&registry.alu.shift.machine, facts, |_| registry.alu.shift.source_profile())?
        }
        Profile::Mul => {
            inventory(&registry.alu.mul.machine, facts, |_| registry.alu.mul.source_profile())?
        }
        Profile::DivRem => inventory(&registry.alu.divrem.machine, facts, |_| {
            registry.alu.divrem.source_profile()
        })?,
        p @ (Profile::SortedRam | Profile::RamOrigin) => {
            let keys = registry.ram(p);
            inventory(&keys.machine, facts, |_| keys.source_profile())?
        }
        p if p.input().is_some() => {
            inventory(&registry.input[p.input().unwrap()].machine, facts, |air| {
                air.source_profile()
            })?
        }
        p @ (Profile::Program | Profile::Image) => {
            inventory(&registry.providers[p.dictionary().unwrap()].machine, facts, |air| {
                air.source_profile()
            })?
        }
        Profile::Byte => inventory(&registry.byte.machine, facts, |air| air.source_profile())?,
        profile => match &registry.computation[&profile] {
            ComputationKeys::Numeric(key) => {
                inventory(&key.machine, facts, |air| air.source_profile())?
            }
            ComputationKeys::Hash(key) => {
                inventory(&key.machine, facts, |air| air.source_profile())?
            }
        },
    };
    Ok(result)
}

fn cpu_execution(
    public: &[V],
    capacity: usize,
    inventory: &native::Inventory,
    integers: &mut IntegerRecorder,
) -> Result<prover_core::schema::range::Execution<Counter, V>, &'static str> {
    use rv64_air::cpu;
    let bind_u32 = |v: V, integers: &mut IntegerRecorder| -> Result<Counter, &'static str> {
        let literal = v.value();
        let actual: &[F] = literal.as_base_slice();
        let c = integers.input(u64::from(actual[0].as_canonical_u32()));
        integers.bind_field(&c, v)?;
        Ok(c)
    };
    let start_pc = bind_u32(public[cpu::START_PC], integers)?;
    let end_pc = bind_u32(public[cpu::END_PC], integers)?;
    let start_step = integers.check([
        public[cpu::START_STEP],
        public[cpu::START_STEP + 1],
        V::zero(),
        V::zero(),
    ])?;
    let end_step =
        integers.check([public[cpu::END_STEP], public[cpu::END_STEP + 1], V::zero(), V::zero()])?;
    let start_micro = public[cpu::START_MICRO];
    let end_micro = public[cpu::END_MICRO];
    (start_micro * (start_micro - V::one())).assert_zero();
    (end_micro * (end_micro - V::one())).assert_zero();
    let executed = bind_u32(public[cpu::POPULATION], integers)?;
    integers.difference(&Counter::constant(1 << capacity), &executed)?;
    let sm = integers.check([start_micro, V::zero(), V::zero(), V::zero()])?;
    let em = integers.check([end_micro, V::zero(), V::zero(), V::zero()])?;
    let base = integers.add(&start_step, &executed)?;
    let lhs = integers.add(&base, &sm)?;
    let rhs = integers.add(&end_step, &em)?;
    lhs.assert_equal(&rhs);
    let full = inventory
        .names
        .iter()
        .position(|name| name == cpu::FULL_NAME)
        .ok_or("Cpu full layout inventory")?;
    let full = inventory.active[full];
    let height = inventory.cpu_height()?;
    let rows = height.enabled.iter().map(|&bit| V::one() + bit).product::<V>();
    (full * (rows - public[cpu::POPULATION])).assert_zero();
    (full * start_micro).assert_zero();
    (full * end_micro).assert_zero();
    let clock_high_bits = cpu::FULL_CLOCK_BITS - 16;
    integers.range(full * start_step.limbs[1], clock_high_bits)?;
    integers.range(full * end_step.limbs[1], clock_high_bits)?;
    let initial_rf: [V; 16] = public[cpu::INITIAL_RF..cpu::FINAL_RF].try_into().unwrap();
    let final_rf: [V; 16] = public[cpu::FINAL_RF..cpu::PUBLIC_WIDTH].try_into().unwrap();
    Ok(prover_core::schema::range::Execution {
        start_pc,
        end_pc,
        start_step,
        end_step,
        steps: executed,
        start_micro,
        end_micro,
        initial_rf,
        final_rf,
    })
}

fn cpu_sigma(
    sigma: V,
    height: &recursion::dsl::bounded::Prefix,
    public: &[V],
    fingerprint: (V, V),
) -> V {
    // The row proof binds the positive ROM send at every physical row.
    // Only main fetches are charged to the Program dictionary.
    use rv64_air::cpu;
    let span = height.enabled.iter().map(|&bit| V::one() + bit).product::<V>();
    let sentinels = span - public[cpu::POPULATION];
    let (alpha, beta) = fingerprint;
    let denominator = cpu::rom_sentinel_denominator(alpha, beta);
    let correction = V::input(
        denominator.value().try_inverse().map_or(E::zero(), |inv| sentinels.value() * inv),
        circuit::Input::Private,
    );
    (denominator * correction - sentinels).assert_zero();
    (recursion::dsl::bounded::is_zero(sentinels) * correction).assert_zero();
    sigma - correction
}

struct Leaf {
    inventory: native::Inventory,
    ordinal: Counter,
    byte_scope: V,
    public: Vec<V>,
    root: [V; 16],
    descriptor: Vec<V>,
    position: Counter,
    digest: [V; 16],
}

fn record_leaf<P, Facts>(
    registry: &Registry<P, Facts>,
    profile: Profile,
    ordinal: u64,
    facts: &NativeCommitFacts,
    request: &MemberContext,
    integers: &mut IntegerRecorder,
    hash: &mut HashRecorder,
    grouped: bool,
) -> Result<Leaf, &'static str> {
    // Private inputs and constants must keep the original order on each compiled tape.
    let authority = || {
        super::application::native_profile(registry.key(profile))
            .map(|x| V::constant(E::from_base(x)))
    };
    let mut ordinal_inputs = || {
        let ordinal = integers.input(ordinal);
        let scope = request.byte_scope(profile, &ordinal, facts.byte_scope, V::one(), integers)?;
        Ok::<_, &'static str>((ordinal, scope))
    };
    let (key, inventory, (ordinal, byte_scope)) = if grouped {
        (Some(authority()), main_inventory(registry, profile, facts)?, ordinal_inputs()?)
    } else {
        let inputs = ordinal_inputs()?;
        (None, main_inventory(registry, profile, facts)?, inputs)
    };
    let public = facts.public.iter().copied().map(input).collect::<Vec<_>>();
    let root = || recursion::readers::local::digest_variables(facts.root);
    let mut encode =
        || public.iter().map(|&value| integers.encode_field(value)).collect::<Result<Vec<_>, _>>();
    let (root, encoded) = if grouped {
        let encoded = encode()?;
        (root(), encoded)
    } else {
        (root(), encode()?)
    };
    let key = key.unwrap_or_else(authority);
    let sources = inventory
        .active
        .iter()
        .enumerate()
        .map(|(i, &active)| [active, inventory.heights[i].length, inventory.ranks[i]])
        .collect::<Vec<_>>();
    let descriptor = wire::descriptor(&key, &[root], &encoded, &sources, byte_scope);
    let (position, digest) = request.record_leaf(profile, &ordinal, &descriptor, integers, hash)?;
    Ok(Leaf { inventory, ordinal, byte_scope, public, root, descriptor, position, digest })
}

fn record_one<P, Facts>(
    registry: &Registry<P, Facts>,
    shard: MemberValues<'_>,
    request: &MemberContext,
    integers: &mut IntegerRecorder,
    hash: &mut HashRecorder,
    credit: Option<Arc<RecordCredit>>,
) -> Result<(coverage::Variables, Vec<RecursionProofRecord>), String> {
    use recursion::readers::hart_rows::{self, SelectedPrep};
    let profile = shard.profile;
    if profile == Profile::TailBundle {
        return record_bundle(registry, shard, request, integers, hash, credit);
    }
    if !shard.members.is_empty() {
        return Err("unexpected native tail members".into());
    }
    let Leaf { inventory, ordinal, byte_scope, public, root, descriptor, position, digest } =
        record_leaf(registry, profile, shard.ordinal, shard.facts, request, integers, hash, false)?;
    let capacity = registry.cpu.machine.config().max_trace_log_height();
    let group = if profile.input().is_some() {
        let value = *public.last().unwrap();
        let group = integers.check([value, V::zero(), V::zero(), V::zero()])?;
        let count = &request.input_count;
        (integers.less_than(&group, count)? - V::one()).assert_zero();
        if matches!(profile, Profile::Input | Profile::InputCompression) {
            group.assert_equal(&ordinal);
        }
        Some(value)
    } else {
        None
    };
    let mut records = Vec::new();
    let execution = if profile == Profile::Cpu {
        cpu_execution(&public, registry.cpu.log_capacity, &inventory, integers)?
    } else {
        coverage::no_execution()
    };
    let mut preprocessing = Vec::new();
    let mut selected_prep = Vec::new();
    let mut selected = core::array::from_fn(|_| Selected {
        blocks: Counter::constant(0),
        first: Counter::constant(0),
        last: Counter::constant(0),
    });
    if let Some(slot) = profile.dictionary() {
        let window = match shard.membership {
            [window] => Some(window),
            [] if !integers.materializes() => None,
            _ => return Err("dictionary membership inventory".into()),
        };
        let provider = &registry.providers[slot];
        let (root, index) = recursion::readers::static_provider::record_catalogue(
            &provider.authority,
            &inventory.heights[0],
            &public,
            window,
            integers,
            hash,
        )?;
        preprocessing.push(native::Preprocessing {
            name: inventory.names[0].clone(),
            width: provider.authority.kind.width(),
            fixed_height: None,
            position: Some(0),
            analytic: None,
        });
        selected_prep.push(SelectedPrep { rank: 0, opening_index: 0, root });
        selected[slot] =
            Selected { blocks: Counter::constant(1), first: index.clone(), last: index };
    } else if !shard.membership.is_empty() {
        return Err("unexpected Static catalogue".into());
    }
    preprocessing.extend(native::trusted_preprocessing(registry.key(profile))?);
    let description = registry.global_description_for(profile, shard.facts)?;
    let member = [hart_rows::Member {
        profile,
        ordinal: &ordinal,
        byte_scope,
        group,
        active: V::one(),
        sources: 0..inventory.names.len(),
        description: &description,
        public: &public,
    }];
    let proven = hart_rows::record(
        &inventory,
        profile,
        &ordinal,
        &request.context,
        &descriptor,
        &request.challenges,
        &member,
        &[],
        &preprocessing,
        shard.rows,
        integers,
        hash,
        0,
        capacity,
        credit,
    )?;
    let contribution = &proven.contributions[0];
    let input_actual = contribution.input_actual.clone();
    let input_global_sites = if profile.input().is_some() {
        contribution.input_global_sites.clone()
    } else {
        Counter::constant(0)
    };
    let relation_sites = contribution.relation_sites.clone();
    let mut sigma = proven.sigma;
    sigma[0] += contribution.input_budget_sigma;
    if profile == Profile::Cpu {
        sigma[0] = cpu_sigma(
            sigma[0],
            &inventory.cpu_height()?,
            &public,
            request.challenges.fingerprints[0],
        );
    }
    let lookup_poles = contribution.lookup_poles.clone();
    let byte_demand = contribution.byte_demand.clone();
    records.push(proven.authenticate(
        &inventory,
        0,
        &root,
        &selected_prep,
        shard.opening.cloned(),
    )?);
    let memory = if matches!(profile, Profile::RamOrigin | Profile::SortedRam) {
        ram_member_ends(profile, &public, &ordinal, request, integers)?
    } else {
        let width = prover_core::schema::range::MEMORY_END_WIDTH;
        Ends { before: vec![V::zero(); width], after: vec![V::zero(); width] }
    };
    let input_width = rv64_air::input::STATE_WIDTH;
    let mut input_ends =
        Ends { before: vec![V::zero(); input_width], after: vec![V::zero(); input_width] };
    let mut input_required = Counter::constant(0);
    if profile == Profile::Input {
        use rv64_air::input as air;
        input_ends.before = public[air::BEFORE..air::BEFORE + air::STATE_WIDTH].to_vec();
        input_ends.after = public[air::AFTER..air::AFTER + air::STATE_WIDTH].to_vec();
        input_required = integers
            .check(public[air::REQUIRED_QUEUE_EDGES..air::PUBLIC_WIDTH].try_into().unwrap())?;
    }
    let node = coverage::leaf(
        profile,
        position,
        request.total.clone(),
        digest,
        (),
        byte_demand,
        lookup_poles,
        input_global_sites,
        relation_sites,
        execution,
        memory,
        V::from_bool(profile == Profile::Input),
        input_ends,
        input_required,
        input_actual,
        selected,
        integers,
    )?
    .with_sigma(sigma);
    Ok((node, records))
}

struct TailSource {
    name: String,
    program: prover_core::ir::program::Program<E>,
    profile: rv64_air::SourceProfile,
}

fn tail_source<P, Facts>(
    registry: &Registry<P, Facts>,
    profile: Profile,
) -> Result<TailSource, &'static str> {
    fn source<A: AirSchema<F>>(
        machine: &AirSet<HartSuite, A>,
        profile: impl FnOnce(&A) -> rv64_air::SourceProfile,
    ) -> Result<TailSource, &'static str> {
        let [chip] = machine.chips.as_slice() else {
            return Err("native tail authority source");
        };
        Ok(TailSource {
            name: chip.name(),
            program: chip.terminal_program().clone(),
            profile: profile(&chip.air),
        })
    }
    if let Some(input) = profile.input() {
        return source(&registry.input[input].machine, |air| air.source_profile());
    }
    if profile == Profile::DivRem {
        return source(&registry.alu.divrem.machine, |_| registry.alu.divrem.source_profile());
    }
    match registry.computation.get(&profile).ok_or("native tail profile")? {
        ComputationKeys::Numeric(keys) => source(&keys.machine, |air| air.source_profile()),
        ComputationKeys::Hash(keys) => source(&keys.machine, |air| air.source_profile()),
    }
}

fn record_bundle<P, Facts>(
    registry: &Registry<P, Facts>,
    shard: MemberValues<'_>,
    request: &MemberContext,
    integers: &mut IntegerRecorder,
    hash: &mut HashRecorder,
    credit: Option<Arc<RecordCredit>>,
) -> Result<(coverage::Variables, Vec<RecursionProofRecord>), String> {
    use prover_core::schema::range::{INPUT_END_WIDTH, MEMORY_END_WIDTH};
    use recursion::{
        dsl::bounded::{is_zero, Prefix},
        readers::hart_rows,
    };
    let capacity = pcs::whir::paired::CompactGeometry::BUNDLE.source_log_height();
    if integers.materializes() {
        registry.descriptor_for(Profile::TailBundle, shard.facts, shard.members)?;
    }
    if !shard.membership.is_empty() || shard.rows.as_ref().is_some_and(|rows| !rows.prep.is_empty())
    {
        return Err("unexpected tail Prep openings".into());
    }
    let ordinal = integers.input(shard.ordinal);
    let root = recursion::readers::local::digest_variables(shard.facts.root);
    let input_count = &request.input_count;
    let n = V::from_canonical_usize;
    let empty = || Counter::constant(0);
    let mut metadata = Vec::new();
    let mut names = Vec::new();
    let mut heights = Vec::new();
    let mut active = Vec::new();
    let mut programs = Vec::new();
    let mut positions = Vec::new();
    let mut preprocessing = Vec::new();
    let mut members = Vec::new();
    let mut supplied = shard.members.iter().enumerate().peekable();
    for (slot, profile) in Profile::TAIL.into_iter().enumerate() {
        let TailSource { name, program, profile: geometry } = tail_source(registry, profile)?;
        let member = supplied.next_if(|(_, member)| member.profile == profile);
        let present = V::input_base(F::from_bool(member.is_some()));
        (present - is_zero(request.tail_assignment[slot] - ordinal.limbs[0] - V::one()))
            .assert_zero();
        let logical = integers.input(member.map_or(0, |(_, member)| member.ordinal));
        let byte_scope = request.byte_scope(
            profile,
            &logical,
            member.map_or(0, |(_, member)| member.byte_scope),
            present,
            integers,
        )?;
        logical.assert_equal(&Counter::select(
            present,
            &request.counts[profile as usize],
            &empty(),
        ));
        let height = member.map_or(0, |(index, _)| shard.facts.heights[index]);
        if member.is_some_and(|(index, _)| shard.facts.names[index] != name) {
            return Err("native tail AIR name".into());
        }
        let bounded = Prefix::new(height, capacity.min(geometry.maximum_height))?;
        ((V::one() - present) * bounded.length).assert_zero();
        if let Some(exact) = geometry.exact_height {
            (present * (bounded.length - n(exact))).assert_zero();
        }
        let public = (0..registry.tail_public_width(profile))
            .map(|i| {
                let value = member.map_or(F::zero(), |(_, member)| member.public[i]);
                present * input(value)
            })
            .collect::<Vec<_>>();
        let group = if profile.input().is_some() {
            let group = *public.last().unwrap();
            let counter = integers.check([group, V::zero(), V::zero(), V::zero()])?;
            (present * (integers.less_than(&counter, input_count)? - V::one())).assert_zero();
            if matches!(profile, Profile::Input | Profile::InputCompression) {
                counter.assert_equal(&logical);
            }
            Some(group)
        } else {
            None
        };
        metadata.extend([present, logical.limbs[0], bounded.length, byte_scope]);
        for &value in &public {
            metadata.extend(integers.encode_field(value)?);
        }
        let description = registry.global_description_geometry(
            profile,
            std::slice::from_ref(&name),
            &[height],
        )?;
        members.push((profile, logical, group, public, description, byte_scope));
        preprocessing.extend(native::trusted_preprocessing(registry.key(profile))?);
        names.push(name);
        heights.push(bounded);
        active.push(present);
        programs.push(program);
        positions.push(member.map(|(index, _)| index));
    }
    let application = registry.application.map(|item| V::constant(E::from_base(item)));
    let descriptor = wire::tail_descriptor(&application, &root, metadata);
    let (position, digest) =
        request.record_leaf(Profile::TailBundle, &ordinal, &descriptor, integers, hash)?;
    let inventory = native::Inventory::fixed(names, programs, positions, heights, active);
    let row_members = members
        .iter()
        .enumerate()
        .map(|(rank, (profile, ordinal, group, public, description, byte_scope))| {
            hart_rows::Member {
                profile: *profile,
                ordinal,
                byte_scope: *byte_scope,
                group: *group,
                active: inventory.active[rank],
                sources: rank..rank + 1,
                public,
                description,
            }
        })
        .collect::<Vec<_>>();
    let proof_id = hart_rows::BUNDLE_PROOF_ID;
    let proven = hart_rows::record(
        &inventory,
        Profile::TailBundle,
        &ordinal,
        &request.context,
        &descriptor,
        &request.challenges,
        &row_members,
        &[],
        &preprocessing,
        shard.rows,
        integers,
        hash,
        proof_id,
        capacity,
        credit,
    )?;
    let mut byte_demand = core::array::from_fn(|_| empty());
    let mut lookup_poles = empty();
    let mut input_global_sites = empty();
    let mut relation_sites = core::array::from_fn(|_| empty());
    let mut input_actual = empty();
    let mut input_required = empty();
    let mut input_present = V::zero();
    let zero_ends = |width| Ends { before: vec![V::zero(); width], after: vec![V::zero(); width] };
    let mut ends = zero_ends(INPUT_END_WIDTH);
    let mut sigma = proven.sigma;
    for (rank, ((profile, _, _, public, _, _), contribution)) in
        members.iter().zip(&proven.contributions).enumerate()
    {
        for (total, added) in byte_demand.iter_mut().zip(&contribution.byte_demand) {
            *total = integers.add(total, added)?;
        }
        lookup_poles = integers.add(&lookup_poles, &contribution.lookup_poles)?;
        for (total, sites) in relation_sites.iter_mut().zip(&contribution.relation_sites) {
            *total = integers.add(total, sites)?;
        }
        input_actual = integers.add(&input_actual, &contribution.input_actual)?;
        if profile.input().is_some() {
            input_global_sites =
                integers.add(&input_global_sites, &contribution.input_global_sites)?;
            sigma[0] += contribution.input_budget_sigma;
        }
        if *profile == Profile::Input {
            use rv64_air::input as air;
            input_present = inventory.active[rank];
            ends.before = public[air::BEFORE..air::BEFORE + air::STATE_WIDTH].to_vec();
            ends.after = public[air::AFTER..air::AFTER + air::STATE_WIDTH].to_vec();
            input_required = integers
                .check(public[air::REQUIRED_QUEUE_EDGES..air::PUBLIC_WIDTH].try_into().unwrap())?;
        }
    }
    let opening = proven.authenticate(&inventory, proof_id, &root, &[], shard.opening.cloned())?;
    let node = coverage::leaf(
        Profile::TailBundle,
        position,
        request.total.clone(),
        digest,
        sigma,
        byte_demand,
        lookup_poles,
        input_global_sites,
        relation_sites,
        coverage::no_execution(),
        zero_ends(MEMORY_END_WIDTH),
        input_present,
        ends,
        input_required,
        input_actual,
        core::array::from_fn(|_| Selected { blocks: empty(), first: empty(), last: empty() }),
        integers,
    )?;
    Ok((node, vec![opening]))
}

pub struct Compiled {
    pub program: Arc<circuit::Program>,
    pub tape: circuit::ReplayTape,
    witness: circuit::Witness,
    sources: VerifierRecord,
    pub port: Option<coverage::FragmentPort>,
    pub node: Summary,
}

impl Compiled {
    pub fn into_record(mut self) -> VerifierRecord {
        self.sources.merge_dependencies(&mut self.program.record(&self.witness));
        recursion::chips::transcript::merkle_path::trace::register_merkle_padding(
            &mut self.sources,
        );
        self.sources
    }
}

pub(super) struct GroupCompiled {
    pub program: Arc<circuit::Program>,
    pub tape: circuit::ReplayTape,
    pub ports: Vec<coverage::FragmentPort>,
    pub record: VerifierRecord,
}

pub(super) fn group<P, Facts>(
    registry: &Registry<P, Facts>,
    request: &RegionalRequest<'_>,
    proof: &super::unit::Cohort,
    plan: Option<&Arc<circuit::ExecutionPlan>>,
    credit: Option<Arc<RecordCredit>>,
) -> Result<GroupCompiled, String> {
    record_group(registry, request, GroupSource::Proof(proof), plan, credit)
}

enum GroupSource<'a> {
    Geometry { role: GroupRole, facts: &'a [NativeCommitFacts] },
    Proof(&'a super::unit::Cohort),
}

fn record_group<P, Facts>(
    registry: &Registry<P, Facts>,
    request: &RegionalRequest<'_>,
    source: GroupSource<'_>,
    plan: Option<&Arc<circuit::ExecutionPlan>>,
    credit: Option<Arc<RecordCredit>>,
) -> Result<GroupCompiled, String> {
    use recursion::readers::hart_rows::{self, Recorded, GROUP_ROW_PROOF_ID};
    let (role, member_count, proof) = match source {
        GroupSource::Geometry { role, facts } => (role, facts.len(), None),
        GroupSource::Proof(proof) => (proof.role, proof.members.len(), Some(proof)),
    };
    let compile = proof.is_none();
    let profiles = role.profiles(member_count).ok_or("unsupported native group role")?;
    let first_profile = profiles[0];
    let (program, witness, result, tape) =
        circuit::execute_recording(plan, compile, || -> Result<_, String> {
            let mut integers = IntegerRecorder::new(!compile);
            let mut hash = HashRecorder::for_reader(31, !compile);
            let request = match role {
                GroupRole::Uniform(profile) => request.read_members(profile, member_count as u32),
                GroupRole::HighByte => request.read_high_byte_pair(),
            };
            let capacity = registry.cpu.machine.config().max_trace_log_height();
            let metadata = profiles
                .iter()
                .enumerate()
                .map(|(member_index, &profile)| {
                    let (ordinal, facts) = match &source {
                        GroupSource::Geometry { facts, .. } => {
                            let ordinal =
                                if role == GroupRole::HighByte { 0 } else { member_index as u64 };
                            (ordinal, &facts[member_index])
                        }
                        GroupSource::Proof(proof) => {
                            let member = &proof.members[member_index];
                            (member.ordinal, &member.facts)
                        }
                    };
                    let leaf = record_leaf(
                        registry,
                        profile,
                        ordinal,
                        facts,
                        &request,
                        &mut integers,
                        &mut hash,
                        true,
                    )?;
                    let description = registry.global_description_for(profile, facts)?;
                    Ok::<_, String>((leaf, description))
                })
                .collect::<Result<Vec<_>, _>>()?;
            for adjacent in metadata.windows(2) {
                integers
                    .add(&adjacent[0].0.position, &Counter::constant(1))?
                    .assert_equal(&adjacent[1].0.position);
            }
            let descriptors = metadata.iter().map(|m| m.0.descriptor.clone()).collect::<Vec<_>>();
            let p_root = recursion::readers::local::digest_variables(match proof {
                Some(proof) => {
                    proof.members[0].algebra.auxiliary.as_ref().ok_or("shared native P root")?.root
                }
                None => [0; 32].into(),
            });
            let members = metadata
                .iter()
                .zip(&profiles)
                .map(
                    |(
                        (Leaf { inventory, ordinal, public, byte_scope, .. }, description),
                        &profile,
                    )| {
                        [hart_rows::Member {
                            profile,
                            active: V::one(),
                            ordinal,
                            byte_scope: *byte_scope,
                            group: None,
                            public,
                            description,
                            sources: 0..inventory.names.len(),
                        }]
                    },
                )
                .collect::<Vec<_>>();
            let prepared = metadata
                .iter()
                .zip(&members)
                .enumerate()
                .map(|(i, ((Leaf { inventory, ordinal, descriptor, .. }, _), member))| {
                    let rows = proof.map(|proof| {
                        let member = &proof.members[i];
                        hart_rows::RowWitness {
                            registers: member.registers.as_ref(),
                            algebra: &member.algebra,
                            main: &member.main,
                            prep: &[],
                        }
                    });
                    hart_rows::prepare_record(
                        inventory,
                        member[0].profile,
                        ordinal,
                        &request.context,
                        descriptor,
                        &request.challenges,
                        member,
                        &[],
                        &[],
                        rows,
                        &mut integers,
                        &mut hash,
                        GROUP_ROW_PROOF_ID + i,
                        capacity,
                        Some((&descriptors, &p_root)),
                        credit.clone(),
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            let (algebras, tape) = hart_rows::finish_group(
                prepared,
                first_profile,
                &request.context,
                &metadata[0].0.ordinal,
                &descriptors,
                &p_root,
                &mut integers,
                credit,
            )?;
            let mut authenticated = Vec::with_capacity(algebras.len());
            let mut ports = Vec::with_capacity(algebras.len());
            let zero_ends =
                |width| Ends { before: vec![V::zero(); width], after: vec![V::zero(); width] };
            for (
                ((Leaf { inventory, ordinal, public, root, position, digest, .. }, _), algebra),
                profile,
            ) in metadata.into_iter().zip(algebras).zip(profiles)
            {
                let contribution = &algebra.contributions[0];
                let mut sigma = algebra.sigma;
                let (execution, memory) = match profile {
                    Profile::Cpu => {
                        let execution = cpu_execution(
                            &public,
                            registry.cpu.log_capacity,
                            &inventory,
                            &mut integers,
                        )?;
                        sigma[0] = cpu_sigma(
                            sigma[0],
                            &inventory.cpu_height()?,
                            &public,
                            request.challenges.fingerprints[0],
                        );
                        (execution, zero_ends(prover_core::schema::range::MEMORY_END_WIDTH))
                    }
                    Profile::SortedRam | Profile::RamOrigin => (
                        coverage::no_execution(),
                        ram_member_ends(profile, &public, &ordinal, &request, &mut integers)?,
                    ),
                    Profile::KeccakRounds
                    | Profile::Shift
                    | Profile::WideHigh
                    | Profile::ByteMem
                    | Profile::Bitwise
                    | Profile::Mul
                    | Profile::ReverseCopy32
                    | Profile::Uint256MulLo => (
                        coverage::no_execution(),
                        zero_ends(prover_core::schema::range::MEMORY_END_WIDTH),
                    ),
                    _ => return Err("unsupported native group role".into()),
                };
                let node = coverage::leaf(
                    profile,
                    position,
                    request.total.clone(),
                    digest,
                    sigma,
                    contribution.byte_demand.clone(),
                    contribution.lookup_poles.clone(),
                    Counter::constant(0),
                    contribution.relation_sites.clone(),
                    execution,
                    memory,
                    V::zero(),
                    zero_ends(prover_core::schema::range::INPUT_END_WIDTH),
                    Counter::constant(0),
                    Counter::constant(0),
                    core::array::from_fn(|_| Selected {
                        blocks: Counter::constant(0),
                        first: Counter::constant(0),
                        last: Counter::constant(0),
                    }),
                    &mut integers,
                )?;
                ports.push(coverage::FragmentPort::publish_at(&node, ports.len())?);
                authenticated.push((inventory, algebra, root));
            }
            let proof_records = Recorded::authenticate_group(
                authenticated,
                &p_root,
                proof.map(|proof| proof.auxiliary_strides.as_slice()),
                proof.map(|proof| proof.opening.clone()),
                tape,
                first_profile == Profile::SortedRam,
            )?;
            let record = VerifierRecord::from_source_records(proof_records);
            Ok((integers.attach(hash.attach(record)), ports))
        });
    let (mut record, ports) = result?;
    if let Some(gate) = witness.first_failed_assertion.filter(|_| !compile) {
        return Err(format!("native group reader equation {gate}"));
    }
    if !compile {
        record.merge_dependencies(&mut program.record(&witness));
        recursion::chips::transcript::merkle_path::trace::register_merkle_padding(&mut record);
    }
    Ok(GroupCompiled { program, tape, record, ports })
}

pub fn member<P, Facts>(
    registry: &Registry<P, Facts>,
    request: &RegionalRequest<'_>,
    closed: &Unit,
    plan: Option<&Arc<circuit::ExecutionPlan>>,
    regional: bool,
    credit: Option<Arc<RecordCredit>>,
) -> Result<Compiled, String> {
    record_member(registry, request, closed.into(), plan, regional, credit)
}

fn record_member<P, Facts>(
    registry: &Registry<P, Facts>,
    request: &RegionalRequest<'_>,
    closed: MemberValues<'_>,
    plan: Option<&Arc<circuit::ExecutionPlan>>,
    regional: bool,
    credit: Option<Arc<RecordCredit>>,
) -> Result<Compiled, String> {
    let compile = closed.rows.is_none();
    let profile = closed.profile;
    let replay_started = std::time::Instant::now();
    let (program, witness, result, tape) =
        circuit::execute_recording(plan, compile, || -> Result<_, String> {
            let mut integers = IntegerRecorder::new(!compile);
            let mut hash = HashRecorder::for_reader(31, !compile);
            let (member, challenge_record) = if regional {
                (request.read_members(profile, 1), None)
            } else {
                let (_, _, member, record) = request.record(
                    registry.application,
                    &mut integers,
                    &mut hash,
                    credit.clone(),
                )?;
                (member, Some(record))
            };
            let (node, mut records) =
                record_one(registry, closed, &member, &mut integers, &mut hash, credit)?;
            records.extend(challenge_record);
            let port = regional.then(|| coverage::FragmentPort::publish(&node)).transpose()?;
            let record = VerifierRecord::from_source_records(records);
            Ok((integers.attach(hash.attach(record)), port, coverage::native(&node)))
        });
    if !compile && prover_core::diag_enabled() {
        tracing::debug!(target: "zkdtvm::diagnostics",
            "ZKDTVM_BRIDGE_READER_REPLAY profile={:?} prepared={} seconds={:.6}",
            profile,
            plan.is_some(),
            replay_started.elapsed().as_secs_f64()
        );
    }
    let (sources, port, node) = result?;
    if !compile {
        if let Some(gate) = witness.first_failed_assertion {
            return Err(format!("physical native reader {profile:?} equation {gate}"));
        }
    }
    Ok(Compiled { program, tape, witness, sources, port, node })
}

pub(super) fn geometry_header(
    registry: &Registry,
    profile: Profile,
    count: u16,
) -> prover_core::schema::manifest::physical::Header {
    use prover_core::schema::manifest::profile::{COUNT, TAIL_MEMBERS};
    let mut counts = vec![0; COUNT];
    counts[Profile::Byte as usize] = 1;
    counts[profile as usize] = count;
    if profile.input().is_some() {
        counts[Profile::Input as usize] = 1;
    }
    let mut tail_assignment = vec![0; TAIL_MEMBERS];
    if profile == Profile::TailBundle {
        tail_assignment[Profile::Uint256.tail_slot().unwrap()] = 1;
    }
    wire::Header {
        application: registry.application,
        counts,
        tail_assignment,
        output: [0; 32],
        exit: 0,
        lookup_nonce: 0,
    }
}

fn source_geometry<A: AirSchema<F>>(
    machine: &AirSet<HartSuite, A>,
    height: impl Fn(&A) -> usize,
) -> NativeCommitFacts {
    let mut sources =
        machine.chips.iter().map(|chip| (chip.name(), height(&chip.air))).collect::<Vec<_>>();
    sources.sort_by(|(a, ah), (b, bh)| bh.cmp(ah).then_with(|| a.cmp(b)));
    let (names, heights) = sources.into_iter().unzip();
    NativeCommitFacts {
        names,
        heights,
        root: [0; 32].into(),
        public: vec![F::zero(); machine.num_pv_elts()],
        byte_scope: 0,
    }
}

fn member_geometry(registry: &Registry, profile: Profile) -> NativeCommitFacts {
    match profile {
        Profile::Cpu => {
            let mut facts = source_geometry(&registry.cpu.machine, |_| 0);
            facts.names.retain(|name| name == rv64_air::cpu::NAME);
            facts.heights.truncate(1);
            facts
        }
        Profile::WideHigh => source_geometry(&registry.alu.wide_high.machine, |_| 0),
        Profile::ByteMem => source_geometry(&registry.alu.byte_mem.machine, |_| 0),
        Profile::Bitwise => source_geometry(&registry.alu.bitwise.machine, |_| 0),
        Profile::Shift => source_geometry(&registry.alu.shift.machine, |_| 0),
        Profile::Mul => source_geometry(&registry.alu.mul.machine, |_| 0),
        Profile::DivRem => source_geometry(&registry.alu.divrem.machine, |_| 0),
        Profile::Byte => source_geometry(&registry.byte.machine, |_| rv64_air::bytes::LOG_HEIGHT),
        Profile::SortedRam | Profile::RamOrigin => {
            source_geometry(&registry.ram(profile).machine, |_| 0)
        }
        profile if profile.input().is_some() => {
            source_geometry(&registry.input[profile.input().unwrap()].machine, |_| 0)
        }
        profile if profile.dictionary().is_some() => {
            use p3_matrix::Matrix;
            let slot = profile.dictionary().unwrap();
            let height = registry.facts.catalogs[slot].blocks[0].sources()[0].main.height();
            source_geometry(&registry.providers[slot].machine, |_| height.ilog2() as usize)
        }
        profile => match &registry.computation[&profile] {
            ComputationKeys::Numeric(keys) => {
                source_geometry(&keys.machine, |air| air.source_profile().exact_height.unwrap_or(0))
            }
            ComputationKeys::Hash(keys) => source_geometry(&keys.machine, |_| 0),
        },
    }
}

pub(super) fn compile_member(registry: &Registry, profile: Profile) -> Result<Compiled, String> {
    let header = geometry_header(registry, profile, 1);
    let request = RegionalRequest::from_geometry(&header)?;
    let (facts, members) = if profile == Profile::TailBundle {
        let member = Profile::Uint256;
        let facts = member_geometry(registry, member);
        let member = super::unit::TailMember {
            profile: member,
            ordinal: 0,
            byte_scope: 0,
            public: Vec::new(),
        };
        (facts, vec![member])
    } else {
        (member_geometry(registry, profile), Vec::new())
    };
    record_member(
        registry,
        &request,
        MemberValues {
            profile,
            ordinal: 0,
            facts: &facts,
            members: &members,
            rows: None,
            opening: None,
            membership: &[],
        },
        None,
        true,
        None,
    )
}

pub(super) fn compile_group(
    registry: &Registry,
    role: GroupRole,
    member_count: usize,
) -> Result<GroupCompiled, String> {
    let profiles = role.profiles(member_count).ok_or("unsupported native group geometry")?;
    let mut header = geometry_header(registry, profiles[0], member_count as u16);
    if role == GroupRole::HighByte {
        header.counts[Profile::WideHigh as usize] = 1;
        header.counts[Profile::ByteMem as usize] = 1;
    }
    let request = RegionalRequest::from_geometry(&header)?;
    let facts =
        profiles.into_iter().map(|profile| member_geometry(registry, profile)).collect::<Vec<_>>();
    record_group(registry, &request, GroupSource::Geometry { role, facts: &facts }, None, None)
}

//! Variable row geometry of a fixed trusted AIR inventory. No source, gate or
//! endpoint DAG is selected by witness values. The inventory is ordered by
//! decreasing height, as in the native terminal protocol.
use crate::{
    dsl::{
        bounded::Prefix,
        circuit::{Input, Variable as V},
    },
    seal::config::{EF, F},
};
use p3_field::{AbstractField, Field, PrimeField32};
use prover_core::{engine::multilinear::eq, ir::program::Program};

pub fn selector(height: &Prefix, h: usize) -> V {
    if h == 0 {
        V::one() - height.enabled.first().copied().unwrap_or_else(V::zero)
    } else if h == height.enabled.len() {
        height.enabled[h - 1]
    } else {
        height.enabled[h - 1] - height.enabled[h]
    }
}
pub fn span(height: &Prefix) -> V {
    height.enabled.iter().map(|&e| V::one() + e).product()
}

/// Fixed slots for a scan in the authenticated source order. Selectors
/// choose each live source once, in descending height and then name order.
pub(crate) struct SourceOrder {
    count: usize,
    slots: Vec<(usize, V, V)>,
}

impl SourceOrder {
    pub fn new(names: &[String], heights: &[Prefix], active: &[V]) -> Result<Self, &'static str> {
        let mut ids = (0..names.len()).collect::<Vec<_>>();
        ids.sort_unstable_by_key(|&i| &names[i]);
        if ids.is_empty()
            || ids.len() > 128
            || ids.len() != heights.len()
            || ids.len() != active.len()
            || ids.windows(2).any(|pair| names[pair[0]] == names[pair[1]])
        {
            return Err("bounded local registry order");
        }
        for (h, &a) in heights.iter().zip(active) {
            (a * (a - V::one())).assert_zero();
            ((V::one() - a) * h.length).assert_zero();
        }
        Ok(Self::by_height(heights, active, &ids))
    }

    pub fn fixed(active: &[V]) -> Self {
        Self {
            count: active.len(),
            slots: active.iter().enumerate().map(|(id, &chosen)| (id, V::one(), chosen)).collect(),
        }
    }

    fn by_height(heights: &[Prefix], active: &[V], ids: &[usize]) -> Self {
        if ids.len() <= 1 {
            return Self::fixed(active);
        }
        let cap = heights.iter().map(|h| h.enabled.len()).max().unwrap();
        let mut slots = Vec::with_capacity(ids.len() * (cap + 1));
        for h in (0..=cap).rev() {
            for &i in ids {
                if h <= heights[i].enabled.len() {
                    let chosen = active[i] * selector(&heights[i], h);
                    slots.push((i, chosen, chosen));
                }
            }
        }
        Self { count: ids.len(), slots }
    }

    pub fn offsets(&self, weight: impl Fn(usize) -> V) -> Vec<V> {
        let weights = (0..self.count).map(weight).collect::<Vec<_>>();
        let mut offsets = vec![V::zero(); self.count];
        let mut cursor = V::zero();
        for &(id, read, advance) in &self.slots {
            offsets[id] += read * cursor;
            cursor += advance * weights[id];
        }
        offsets
    }

    fn prefix_products(&self, weight: impl Fn(usize) -> V) -> (Vec<V>, V) {
        let one = V::one();
        let deltas = (0..self.count).map(|i| weight(i) - one).collect::<Vec<_>>();
        let mut products = vec![one; self.count];
        let mut cursor = one;
        for &(id, read, advance) in &self.slots {
            products[id] += read * (cursor - one);
            cursor *= one + advance * deltas[id];
        }
        (products, cursor)
    }
}

pub fn observe_registry_shape(
    tape: &mut crate::readers::local::BoundedTranscript,
    names: &[String],
    programs: &[Program<V>],
    heights: &[Prefix],
    active: &[V],
    ranks: &[V],
) -> Result<(), &'static str> {
    use crate::readers::local::ScatteredObservation;
    let count = active.iter().copied().sum::<V>();
    for value in
        [prover_core::ir::air::ACTIVE_SHAPE_TAG, prover_core::ir::air::ACTIVE_SHAPE_VERSION]
    {
        tape.observe_base(V::one(), V::from_canonical_u32(value));
    }
    tape.observe_base(V::one(), count);
    let mut fields = Vec::new();
    for (i, (name, p)) in names.iter().zip(programs).enumerate() {
        let id = prover_core::ir::air::stable_air_id(name);
        for (j, value) in [
            V::from_canonical_u16(id as u16),
            V::from_canonical_u16((id >> 16) as u16),
            heights[i].length,
            V::from_canonical_usize(p.main_width),
            ranks[i],
        ]
        .into_iter()
        .enumerate()
        {
            fields.push(ScatteredObservation {
                enabled: active[i],
                offset: ranks[i] * V::from_canonical_usize(5) + V::from_canonical_usize(j),
                value,
            });
        }
    }
    tape.observe_scattered(&fields, count * V::from_canonical_usize(5))
}

/// The registry is sorted by name. Bucket prefixes derive ranks and gate
/// products directly in decreasing height/name order.
pub fn height_ranks(heights: &[Prefix], active: &[V]) -> Vec<V> {
    let ids = (0..heights.len()).collect::<Vec<_>>();
    SourceOrder::by_height(heights, active, &ids).offsets(|_| V::one())
}

/// EQ applies over the scope, and each source's unweighted contribution is
/// normalized by the number of scope points sharing its opening prefix.
pub fn auxiliary_endpoint_weights(
    target: &[V],
    point: &[V],
    scope: &Prefix,
    source: &Prefix,
) -> (V, V) {
    let half = V::constant(EF::two().inverse());
    let eq = scope
        .enabled
        .iter()
        .zip(target.iter().zip(point))
        .map(|(&active, (&t, &r))| V::one() + active * (eq(&[t], &[r]) - V::one()))
        .product();
    let normalization = scope
        .enabled
        .iter()
        .zip(&source.enabled)
        .map(|(&scope, &source)| V::one() - half * (scope - source))
        .product();
    (eq, normalization)
}

#[derive(Clone)]
pub(crate) struct AuxiliarySource {
    pub name: String,
    pub static_id: usize,
    pub member: usize,
    pub rank: V,
    pub layout: prover_core::engine::auxiliary::SourceLayout,
    pub source: crate::readers::opening::BoundedSource,
}

pub(crate) fn local_auxiliary_sources(
    member: usize,
    names: &[String],
    programs: &[Program<V>],
    heights: &[Prefix],
    active: &[V],
    order: &SourceOrder,
    ranks: &[V],
    positions: &[Option<usize>],
    inverse_values: &[Vec<EF>],
    capacity: usize,
) -> Result<Vec<AuxiliarySource>, &'static str> {
    use prover_core::engine::auxiliary::SourceLayout;
    let layouts = programs
        .iter()
        .enumerate()
        .map(|(i, program)| SourceLayout::local(member, i, 0, program))
        .collect::<Vec<_>>();
    auxiliary_sources(
        member,
        names,
        &layouts,
        heights,
        active,
        order,
        ranks,
        positions,
        Some(inverse_values),
        capacity,
    )
}

pub(crate) fn auxiliary_sources(
    member: usize,
    names: &[String],
    layouts: &[Option<prover_core::engine::auxiliary::SourceLayout>],
    heights: &[Prefix],
    active: &[V],
    order: &SourceOrder,
    ranks: &[V],
    positions: &[Option<usize>],
    inverse_values: Option<&[Vec<EF>]>,
    capacity: usize,
) -> Result<Vec<AuxiliarySource>, &'static str> {
    let mut actual = positions
        .iter()
        .enumerate()
        .filter_map(|(i, &pos)| layouts[i].as_ref().and_then(|_| pos.map(|p| (p, i))))
        .collect::<Vec<_>>();
    actual.sort_unstable();
    let mut rows = vec![None; layouts.len()];
    if let Some(inverse_values) = inverse_values {
        if inverse_values.len() != actual.len() {
            return Err("bounded auxiliary source inventory");
        }
        for ((_, i), values) in actual.into_iter().zip(inverse_values) {
            rows[i] = Some(values);
        }
    }
    let offsets = order.offsets(|i| V::from_bool(layouts[i].is_some()));
    let mut result = Vec::new();
    for (i, layout) in layouts.iter().enumerate() {
        let Some(layout) = layout else {
            continue;
        };
        let values = rows[i];
        if values.is_some_and(|v| v.len() != layout.width()) {
            return Err("bounded auxiliary width");
        }
        let columns = (0..layout.width())
            .map(|c| V::input(values.map_or(EF::zero(), |v| v[c]), Input::Private) * active[i])
            .collect();
        result.push(AuxiliarySource {
            name: names[i].clone(),
            static_id: i,
            member,
            rank: ranks[i],
            layout: layout.clone(),
            source: crate::readers::opening::BoundedSource {
                active: active[i],
                height: heights[i].padded(capacity)?,
                position: offsets[i],
                columns,
            },
        });
    }
    Ok(result)
}

pub(crate) fn bind_auxiliary(
    tape: &mut crate::readers::local::BoundedTranscript,
    root: Option<&[V; 16]>,
    sources: &[AuxiliarySource],
    enabled: V,
) -> Result<(), &'static str> {
    let padded_root =
        root.copied().unwrap_or_else(|| crate::readers::local::digest_variables([0; 32].into()));
    bind_auxiliary_root(tape, &padded_root, root.is_some(), sources, enabled)
}

fn bind_auxiliary_root(
    tape: &mut crate::readers::local::BoundedTranscript,
    root: &[V; 16],
    supplied: bool,
    sources: &[AuxiliarySource],
    enabled: V,
) -> Result<(), &'static str> {
    use crate::readers::local::ScatteredObservation;
    use prover_core::engine::auxiliary::AUXILIARY_DOMAIN;
    let n = V::from_canonical_usize;
    let count = sources.iter().map(|s| s.source.active).sum::<V>();
    let present = V::one() - sources.iter().map(|s| V::one() - s.source.active).product::<V>();
    let committed = V::input(EF::from_bool(supplied), Input::Private);
    (enabled * (present - committed)).assert_zero();
    tape.observe_base(enabled, n(AUXILIARY_DOMAIN as usize));
    tape.observe_base(enabled, count);
    tape.digest_when(enabled * present, root);
    let fields = sources
        .iter()
        .flat_map(|s| {
            [n(s.member), s.rank, s.source.height.length, n(s.layout.width())]
                .into_iter()
                .enumerate()
                .map(move |(i, value)| ScatteredObservation {
                    enabled: enabled * s.source.active,
                    offset: n(4) * s.source.position + n(i),
                    value,
                })
        })
        .collect::<Vec<_>>();
    tape.observe_scattered(&fields, enabled * n(4) * count)
}

pub(crate) fn ranked_auxiliary_mix(
    tape: &mut crate::readers::local::BoundedTranscript,
    enabled: V,
    domain: &Prefix,
    programs: &[Program<V>],
    order: &SourceOrder,
    sources: &[AuxiliarySource],
    fingerprints: usize,
) -> prover_core::engine::auxiliary::RowMix<V> {
    let alpha = tape.sample_ext(enabled);
    let widths = programs.iter().map(|p| p.gates.len()).collect::<Vec<_>>();
    let mut powers = vec![V::one()];
    for _ in
        0..widths.iter().copied().chain(sources.iter().map(|s| s.layout.width())).max().unwrap_or(0)
    {
        powers.push(*powers.last().unwrap() * alpha);
    }
    let (gate_start, gate_end) = order.prefix_products(|i| powers[widths[i]]);
    let gates = widths
        .iter()
        .enumerate()
        .map(|(i, &width)| {
            let start = gate_start[i];
            powers[..width].iter().map(|&p| p * start).collect()
        })
        .collect();
    let mut inverses_by_rank = vec![0; programs.len()];
    for s in sources {
        inverses_by_rank[s.static_id] = s.layout.width();
    }
    let (inverse_start, _) = order.prefix_products(|i| powers[inverses_by_rank[i]]);
    let inverses = sources
        .iter()
        .map(|s| {
            let start = gate_end * inverse_start[s.static_id];
            powers[..s.layout.width()].iter().map(|&p| p * start).collect()
        })
        .collect();
    let sums = (0..fingerprints).map(|_| tape.sample_ext(enabled)).collect();
    let point = domain.enabled.iter().map(|&active| tape.sample_ext(enabled * active)).collect();
    prover_core::engine::auxiliary::RowMix { point, gates, inverses, sums }
}

pub(crate) fn auxiliary_row_shape(
    programs: &[Program<V>],
    heights: &[Prefix],
    active: &[V],
    sources: &[AuxiliarySource],
    rounds: Option<&[Vec<EF>]>,
    capacity: usize,
    minimum_degree: usize,
    integers: &mut crate::dsl::bounded::IntegerRecorder,
) -> Result<(Prefix, Prefix), &'static str> {
    lookup_inventory(programs, heights, active, integers)?;
    let height = rounds.map_or_else(
        || {
            heights
                .iter()
                .zip(active)
                .filter(|(_, present)| !present.value().is_zero())
                .map(|(height, _)| height.enabled.iter().filter(|v| !v.value().is_zero()).count())
                .max()
                .unwrap_or(0)
        },
        <[_]>::len,
    );
    let domain = Prefix::new(height, capacity)?;
    for (bit, &present) in domain.enabled.iter().enumerate() {
        let absent = heights
            .iter()
            .zip(active)
            .map(|(h, &a)| V::one() - a * h.enabled.get(bit).copied().unwrap_or_else(V::zero))
            .product::<V>();
        (present + absent - V::one()).assert_zero();
    }
    let degrees = programs
        .iter()
        .enumerate()
        .map(|(i, p)| {
            (p.gate_degree() + 1).max(sources.iter().find(|s| s.static_id == i).map_or(1, |s| {
                s.layout
                    .batches
                    .iter()
                    .map(prover_core::engine::auxiliary::Batch::row_degree)
                    .max()
                    .unwrap()
            }))
        })
        .collect::<Vec<_>>();
    let limit = degrees
        .iter()
        .copied()
        .max()
        .ok_or("empty auxiliary program registry")?
        .max(minimum_degree)
        + 1;
    let degree = Prefix::new(
        active
            .iter()
            .zip(&degrees)
            .filter_map(|(&a, &d)| (!a.value().is_zero()).then_some(d))
            .max()
            .unwrap_or(1)
            .max(minimum_degree)
            + 1,
        limit,
    )?;
    for (i, &bit) in degree.enabled.iter().enumerate() {
        if i <= minimum_degree {
            (bit - V::one()).assert_zero();
            continue;
        }
        let absent = active
            .iter()
            .zip(&degrees)
            .filter_map(|(&a, &d)| (d >= i).then_some(V::one() - a))
            .product::<V>();
        (bit + absent - V::one()).assert_zero();
    }
    Ok((domain, degree))
}

pub(crate) fn auxiliary_count(
    tape: &mut crate::readers::local::BoundedTranscript,
    programs: &[Program<V>],
    active: &[V],
    public: impl Fn(usize, usize) -> V,
) -> (V, V) {
    let mut absent = V::one();
    let mut target = V::zero();
    for (rank, (program, &present)) in programs.iter().zip(active).enumerate() {
        if let Some((field, _)) = &program.step_count {
            target += absent * present * public(rank, *field);
            absent *= V::one() - present;
        }
    }
    (tape.sample_ext(V::one() - absent), target)
}

pub(crate) struct ScopedAuxiliary {
    pub root: [V; 16],
    pub sources: Vec<AuxiliarySource>,
    pub domain: Prefix,
    pub point: Vec<V>,
    pub target: V,
    fingerprints: [(V, V); prover_core::engine::auxiliary::LOCAL_FINGERPRINTS],
    mix: prover_core::engine::auxiliary::RowMix<V>,
    count_weight: V,
}

pub(crate) fn lookup_inventory(
    programs: &[Program<V>],
    heights: &[Prefix],
    active: &[V],
    integers: &mut crate::dsl::bounded::IntegerRecorder,
) -> Result<(), &'static str> {
    use crate::dsl::bounded::Counter;
    let mut poles = Counter::constant(0);
    for ((program, height), &on) in programs.iter().zip(heights).zip(active) {
        if program.fingerprint_degree() > ::protocol::interaction::NATIVE_LOOKUP_DEGREE_LIMIT {
            return Err("ordinary lookup beta degree exceeds protocol bound");
        }
        if !program.lookups.is_empty() {
            let size = integers.power_of_two(height)?;
            let enabled = Counter::select(on, &size, &Counter::constant(0));
            let contribution = integers.multiply_small(&enabled, program.lookups.len())?;
            poles = integers.add(&poles, &contribution)?;
        }
    }
    integers.difference(&Counter::constant(F::ORDER_U32 as u64 - 1), &poles)?;
    Ok(())
}

impl ScopedAuxiliary {
    pub fn record(
        tape: &mut crate::readers::local::BoundedTranscript,
        integers: &mut crate::dsl::bounded::IntegerRecorder,
        enabled: V,
        names: &[String],
        programs: &[Program<V>],
        heights: &[Prefix],
        active: &[V],
        order: &SourceOrder,
        ranks: &[V],
        positions: &[Option<usize>],
        public: &[V],
        claims: Option<&prover_core::engine::auxiliary::Claims>,
        rounds: &[Vec<EF>],
        nonce: F,
        capacity: usize,
    ) -> Result<Self, &'static str> {
        use prover_core::engine::auxiliary::{LOCAL_DOMAIN, LOCAL_FINGERPRINTS};
        tape.observe_base(V::one(), V::from_canonical_u32(LOCAL_DOMAIN));
        tape.check_lookup_work(
            V::input_base(nonce),
            prover_core::schema::range::LOCAL_LOOKUP_POW_BITS,
        );
        let fingerprints = [(tape.sample_ext(V::one()), tape.sample_ext(V::one()))];
        let sources = local_auxiliary_sources(
            0,
            names,
            programs,
            heights,
            active,
            order,
            ranks,
            positions,
            claims.map_or(&[], |claims| claims.values.as_slice()),
            capacity,
        )?;
        let root = crate::readers::local::digest_variables(
            claims.map_or([0; 32].into(), |claims| claims.root),
        );
        bind_auxiliary_root(tape, &root, claims.is_some(), &sources, enabled)?;
        let (domain, degree) = auxiliary_row_shape(
            programs,
            heights,
            active,
            &sources,
            Some(rounds),
            capacity,
            1,
            integers,
        )?;
        let mix = ranked_auxiliary_mix(
            tape,
            enabled,
            &domain,
            programs,
            order,
            &sources,
            LOCAL_FINGERPRINTS,
        );
        let (count_weight, population) =
            auxiliary_count(tape, programs, active, |_, field| public[field]);
        let initial = count_weight * population;
        let (point, target) =
            joint_auxiliary_many(tape, &[(Some(rounds), &domain, &degree, initial)])?
                .pop()
                .unwrap();
        Ok(Self { root, sources, domain, point, target, fingerprints, mix, count_weight })
    }

    pub fn contribution(
        &self,
        i: usize,
        program: &Program<V>,
        height: &Prefix,
        active: V,
        prep: &[V],
        main: &[V],
        public: &[V],
        scope: V,
        [first, last, index]: [V; 3],
    ) -> V {
        use prover_core::{
            engine::auxiliary::local_endpoint,
            ir::program::{Known, Source},
        };
        let source =
            self.sources.iter().enumerate().find(|(_, s)| s.static_id == i).map(|(slot, s)| {
                (
                    &s.layout,
                    s.source.columns.as_slice(),
                    self.mix.inverses[slot].as_slice(),
                    self.mix.sums.as_slice(),
                )
            });
        let (r, total) = local_endpoint(
            program,
            &self.mix.gates[i],
            self.count_weight,
            source,
            |c| match c {
                Source::Main(j) => main[j],
                Source::Prep(j) => prep[j],
            },
            |f, k| {
                if k == Known::Scope {
                    scope
                } else {
                    let (alpha, beta) = self.fingerprints[f];
                    crate::readers::local::known(public, alpha, beta, k, first, last, index)
                }
            },
        );
        let (eq, normalization) =
            auxiliary_endpoint_weights(&self.mix.point, &self.point, &self.domain, height);
        active * (eq * r + normalization * total)
    }
}

pub(crate) fn row_positions(height: &Prefix, point: &[V], needs_index: bool) -> [V; 3] {
    let first = height.enabled.iter().zip(point).map(|(&a, &r)| V::one() - a * r).product();
    let last =
        height.enabled.iter().zip(point).map(|(&a, &r)| V::one() + a * (r - V::one())).product();
    let index = if needs_index {
        (1..=height.enabled.len())
            .map(|h| selector(height, h) * prover_core::ir::program::row_index(&point[..h]))
            .sum()
    } else {
        V::zero()
    };
    [first, last, index]
}

pub(crate) fn joint_auxiliary_many(
    tape: &mut crate::readers::local::BoundedTranscript,
    inputs: &[(Option<&[Vec<EF>]>, &Prefix, &Prefix, V)],
) -> Result<Vec<(Vec<V>, V)>, &'static str> {
    use crate::dsl::bounded::select;
    let capacity = inputs.iter().map(|(_, domain, _, _)| domain.enabled.len()).max().unwrap_or(0);
    let mut claims = inputs.iter().map(|x| x.3).collect::<Vec<_>>();
    let mut heights = Vec::new();
    for &(rounds, domain, degree, _) in inputs {
        let height = domain.enabled.iter().filter(|v| !v.value().is_zero()).count();
        let coefficients = degree.enabled.iter().filter(|v| !v.value().is_zero()).count();
        if coefficients < 2
            || rounds.is_some_and(|rounds| {
                rounds.len() != height || rounds.iter().any(|r| r.len() + 1 != coefficients)
            })
        {
            return Err("bounded grouped joint coefficient inventory");
        }
        heights.push(height);
    }
    let mut samples = vec![V::zero(); capacity];
    for bit in (0..capacity).rev() {
        let mut messages = Vec::new();
        let mut absent = V::one();
        for (member, &(rounds, domain, degree, _)) in inputs.iter().enumerate() {
            let enabled = domain.enabled.get(bit).copied().unwrap_or_else(V::zero);
            absent *= V::one() - enabled;
            let round = rounds.and_then(|rounds| {
                heights[member].checked_sub(bit + 1).and_then(|i| rounds.get(i))
            });
            let mut values = Vec::with_capacity(degree.enabled.len());
            for (j, &active) in degree.enabled.iter().enumerate() {
                if j == 1 {
                    values.push(claims[member] - values[0]);
                } else {
                    let offset = j - usize::from(j > 1);
                    let value = V::input(
                        round.and_then(|r| r.get(offset)).copied().unwrap_or_else(EF::zero),
                        Input::Private,
                    );
                    tape.observe_ext(enabled * active, value);
                    values.push(value);
                }
            }
            messages.push((enabled, values));
        }
        let r = tape.sample_ext(V::one() - absent);
        samples[bit] = r;
        for ((claim, (enabled, values)), &(_, _, degree, _)) in
            claims.iter_mut().zip(messages).zip(inputs)
        {
            let evaluated = (1..=degree.enabled.len())
                .map(|length| {
                    selector(degree, length)
                        * prover_core::engine::sumcheck::evaluate(&values[..length], r)
                })
                .sum();
            *claim = select(enabled, evaluated, *claim);
        }
    }
    Ok(inputs
        .iter()
        .zip(claims)
        .map(|((_, domain, _, _), claim)| {
            let point =
                domain.enabled.iter().zip(&samples).map(|(&enabled, &r)| enabled * r).collect();
            (point, claim)
        })
        .collect())
}

//! Terminal LogUp-GKR over a single fractional fingerprint.

use p3_field::{AbstractExtensionField, AbstractField, ExtensionField, Field, PackedValue};
use p3_maybe_rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::engine::{
    multilinear::{eq, numeric_eq_table},
    sumcheck::SumcheckTranscript,
};

/// The linear and quadratic coefficients of the Seal layer polynomial.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Round<E>(pub [E; 2]);

impl<E: AbstractField + Copy> Round<E> {
    /// The Seal wire stores the linear coefficient in
    /// the first slot and observes the reconstructed equality-weighted cubic.
    #[doc(hidden)]
    pub fn bind_seal(&self, z: E, claim: &mut E, transcript: &mut impl SumcheckTranscript<E>) -> E {
        let [c1, c2] = self.0;
        let c0 = *claim - z * (c1 + c2);
        let evaluate =
            |x: E| (E::one() - z + (z.double() - E::one()) * x) * (c0 + x * (c1 + x * c2));
        let g0 = (E::one() - z) * c0;
        for value in [g0, *claim - g0, evaluate(E::two()), evaluate(E::from_canonical_u32(3))] {
            transcript.observe(value);
        }
        let challenge = transcript.sample();
        *claim = evaluate(challenge);
        challenge
    }
}

pub fn seal_round<E: Field>([endpoint, quadratic]: [E; 2], z: E, scale: E, claim: E) -> Round<E> {
    let endpoint = scale * endpoint;
    let quadratic = scale * quadratic;
    let difference = if z.is_zero() { endpoint - claim } else { (claim - endpoint) / z };
    Round([difference - quadratic, quadratic])
}

pub fn seal_scale<E: Field>(scale: E, z: E, r: E) -> E {
    scale * ((E::one() - z) + (z.double() - E::one()) * r)
}

/// Division-free fraction addition in the Seal relation tree.
pub fn merge_fraction<E: AbstractField + Copy>(a: [E; 2], b: [E; 2]) -> [E; 2] {
    [a[0] * b[1] + b[0] * a[1], a[1] * b[1]]
}

pub fn relation<E: AbstractField + Copy>(values: &[E; 4], weights: &[E; 2]) -> E {
    let pair = merge_fraction([values[0], values[1]], [values[2], values[3]]);
    batch(&pair, weights)
}

fn batch<E: AbstractField + Copy>(values: &[E; 2], weights: &[E; 2]) -> E {
    values[0] * weights[0] + values[1] * weights[1]
}

fn fresh<E: Field>(transcript: &mut impl SumcheckTranscript<E>) -> [E; 2] {
    [transcript.sample(), transcript.sample()]
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Layer<E> {
    pub rounds: Vec<Round<E>>,
    pub children: [E; 4],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GkrProof<E> {
    pub root_denominator: E,
    pub layers: Vec<Layer<E>>,
}
impl<E> GkrProof<E> {
    pub fn owned_bytes(&self) -> usize {
        use pcs::whir::whir_types::vector_owned_bytes as vec_bytes;
        vec_bytes(&self.layers, |layer| vec_bytes(&layer.rounds, |_| 0))
    }
}

pub struct InputClaim<E> {
    /// Common virtual point in MSB order.
    pub point: Vec<E>,
    pub weights: [E; 2],
    pub claim: E,
}

/// The transcript at layer boundaries is shared by the packed and tiled
/// numerical implementations. Point order here is the virtual tree's order.
pub struct ProverLayers<E> {
    proof: GkrProof<E>,
    claims: [E; 2],
    pub point: Vec<E>,
    pub weights: [E; 2],
}

impl<E: Field> ProverLayers<E> {
    pub fn new(
        root: [E; 2],
        depth: usize,
        transcript: &mut impl SumcheckTranscript<E>,
    ) -> Result<Self, &'static str> {
        if !root[0].is_zero() {
            return Err("terminal lookup balance is nonzero");
        }
        if root[1].is_zero() {
            return Err("lookup root denominator pole");
        }
        let root_denominator = root[1];
        transcript.observe(root_denominator);
        Ok(Self {
            proof: GkrProof { root_denominator, layers: Vec::with_capacity(depth) },
            claims: root,
            point: Vec::new(),
            weights: fresh(transcript),
        })
    }

    pub fn claim(&self) -> E {
        batch(&self.claims, &self.weights)
    }

    pub fn advance(
        &mut self,
        layer: Layer<E>,
        mut point: Vec<E>,
        transcript: &mut impl SumcheckTranscript<E>,
    ) {
        for v in layer.children {
            transcript.observe(v);
        }
        let branch = transcript.sample();
        self.claims = std::array::from_fn(|j| {
            layer.children[j] + branch * (layer.children[2 + j] - layer.children[j])
        });
        point.push(branch);
        self.point = point;
        self.weights = fresh(transcript);
        self.proof.layers.push(layer);
    }

    pub fn finish(self) -> (GkrProof<E>, InputClaim<E>) {
        let claim = self.claim();
        (self.proof, InputClaim { point: self.point, weights: self.weights, claim })
    }
}

const TILE: usize = 4096;

/// A real repeated leaf keeps its actual denominators; neutral virtual rows are separate runs.
#[derive(Clone, Debug)]
pub struct LeafRun<E> {
    pub start: usize,
    pub len: usize,
    pub constant: Option<[E; 2]>,
}

pub enum Multiplicity<E> {
    Constant(u32),
    Base(Vec<u32>),
    Extension(Vec<E>),
}
impl<E: Field> Multiplicity<E> {
    fn get(&self, i: usize) -> E {
        match self {
            Self::Constant(v) => E::from_canonical_u32(*v),
            Self::Base(v) => E::from_canonical_u32(v[i]),
            Self::Extension(v) => v[i],
        }
    }
    fn bytes(&self) -> usize {
        match self {
            Self::Constant(_) => 0,
            Self::Base(v) => v.capacity() * 4,
            Self::Extension(v) => v.capacity() * std::mem::size_of::<E>(),
        }
    }
}

pub enum Denominators<E> {
    Literal(Vec<E>),
    Indexed { addresses: Vec<u32>, dictionary: std::sync::Arc<Vec<E>>, exceptions: Vec<E> },
}

/// Block-level storage. The upper tree holds only worker tiles; the bottom
/// phase may retain its projections after the upper tree has retired.
pub struct LeafBlock<E> {
    pub multiplicity: Multiplicity<E>,
    pub denominators: Denominators<E>,
}
impl<E: Field> LeafBlock<E> {
    fn denominator(&self, i: usize) -> E {
        match &self.denominators {
            Denominators::Literal(v) => v[i],
            Denominators::Indexed { addresses, dictionary, exceptions } => {
                let address = addresses[i] as usize;
                if address < dictionary.len() {
                    dictionary[address]
                } else {
                    exceptions[address - dictionary.len()]
                }
            }
        }
    }
    pub fn get(&self, i: usize) -> [E; 2] {
        [self.multiplicity.get(i), self.denominator(i)]
    }
    pub fn owned_bytes(&self) -> usize {
        self.multiplicity.bytes()
            + match &self.denominators {
                Denominators::Literal(v) => v.capacity() * std::mem::size_of::<E>(),
                Denominators::Indexed { addresses, exceptions, .. } => {
                    addresses.capacity() * 4 + exceptions.capacity() * std::mem::size_of::<E>()
                }
            }
    }
}

/// The source owns site/matrix knowledge and exact range certification. GKR only
/// asks for bounded ranges and consumes their leaf pairs.
pub trait LeafSource<E: Field>: Sync {
    fn runs(&self) -> &[LeafRun<E>];
    fn read(&self, run: usize, offset: usize, len: usize) -> LeafBlock<E>;
    fn retire(&mut self) {}
}

#[derive(Clone, Copy)]
struct Job {
    start: usize,
    len: usize,
    span: Option<usize>,
}

/// Split only at span/group boundaries. Binary searches are confined to the few
/// crossing groups, never the ordinary dense cells.
fn jobs(ranges: &[(usize, usize, bool)], group: usize) -> Vec<Job> {
    let mut out = Vec::new();
    let total = ranges.last().map_or(0, |&(s, n, _)| s + n);
    let mut at = 0;
    let mut span = 0;
    while at < total {
        while ranges[span].0 + ranges[span].1 <= at {
            span += 1;
        }
        let end = (ranges[span].0 + ranges[span].1) / group * group;
        if end <= at {
            out.push(Job { start: at, len: group, span: None });
            at += group;
        } else {
            while at < end {
                let len = if ranges[span].2 { end - at } else { (end - at).min(TILE.max(group)) };
                out.push(Job { start: at, len, span: Some(span) });
                at += len;
            }
        }
    }
    out
}

#[derive(Clone)]
enum Payload<E, const C: usize> {
    Constant([E; C]),
    Alternating([E; C], [E; C]),
    Dense(Vec<[E; C]>),
}
#[derive(Clone)]
struct Span<E, const C: usize> {
    start: usize,
    len: usize,
    data: Payload<E, C>,
}
#[derive(Clone)]
pub(crate) struct Plane<E, const C: usize> {
    pub(crate) len: usize,
    dense: usize,
    spans: Vec<Span<E, C>>,
}
impl<E: Field, const C: usize> Plane<E, C> {
    fn new(parts: Vec<(usize, Payload<E, C>)>) -> Self {
        let mut spans: Vec<Span<E, C>> = Vec::new();
        let mut len = 0;
        let dense = parts
            .iter()
            .filter_map(|(n, data)| matches!(data, Payload::Dense(_)).then_some(*n))
            .sum::<usize>();
        let target = dense.div_ceil(current_num_threads()).max(1).next_power_of_two().min(TILE);
        for (n, mut data) in parts {
            if n == 0 {
                continue;
            }
            if let (Some(last), Payload::Constant(v)) = (spans.last_mut(), &data) {
                if let Payload::Constant(old) = &last.data {
                    if old == v {
                        last.len += n;
                        len += n;
                        continue;
                    }
                }
            }
            if let (Some(last), Payload::Alternating(a, b)) = (spans.last_mut(), &data) {
                if let Payload::Alternating(x, y) = &last.data {
                    if x == a && y == b {
                        last.len += n;
                        len += n;
                        continue;
                    }
                }
            }
            // Rebatch only contracted fragments. Keep at least one tile per
            // worker and avoid copying large planes just to combine full tiles.
            if n <= 64 {
                if let (Some(last), Payload::Dense(next)) = (spans.last_mut(), &mut data) {
                    if let Payload::Dense(values) = &mut last.data {
                        if last.len + n <= target {
                            values.reserve_exact(n);
                            values.append(next);
                            last.len += n;
                            len += n;
                            continue;
                        }
                    }
                }
            }
            spans.push(Span { start: len, len: n, data });
            len += n;
        }
        Self { len, dense, spans }
    }
    fn dense_len(&self) -> usize {
        #[cfg(test)]
        assert_eq!(
            self.dense,
            self.spans
                .iter()
                .filter_map(|s| matches!(s.data, Payload::Dense(_)).then_some(s.len))
                .sum::<usize>()
        );
        self.dense
    }
    pub(crate) fn at(&self, i: usize) -> [E; C] {
        self.row(&self.view(i, 1), 0)
    }

    fn row(&self, job: &Job, i: usize) -> [E; C] {
        if let Some(j) = job.span {
            let s = &self.spans[j];
            match &s.data {
                Payload::Constant(v) => *v,
                Payload::Alternating(a, b) => {
                    if (job.start + i).is_multiple_of(2) {
                        *a
                    } else {
                        *b
                    }
                }
                Payload::Dense(v) => v[job.start + i - s.start],
            }
        } else {
            self.at(job.start + i)
        }
    }
    fn constant(&self, job: &Job) -> Option<[E; C]> {
        job.span.and_then(|i| match self.spans[i].data {
            Payload::Constant(v) => Some(v),
            _ => None,
        })
    }
    fn alternating(&self, job: &Job) -> Option<([E; C], [E; C])> {
        job.span.and_then(|i| match self.spans[i].data {
            Payload::Alternating(a, b) => Some((a, b)),
            _ => None,
        })
    }
    fn jobs(&self, group: usize) -> Vec<Job> {
        jobs(
            &self
                .spans
                .iter()
                .map(|s| {
                    (
                        s.start,
                        s.len,
                        matches!(s.data, Payload::Constant(_) | Payload::Alternating(..)),
                    )
                })
                .collect::<Vec<_>>(),
            group,
        )
    }
    fn view(&self, start: usize, len: usize) -> Job {
        let j = self.spans.partition_point(|s| s.start <= start) - 1;
        let s = &self.spans[j];
        Job { start, len, span: (start + len <= s.start + s.len).then_some(j) }
    }
    pub(crate) fn pairs<F: Field, const OUT: usize>(
        &self,
        scalar: impl Fn([E; C], [E; C]) -> [E; OUT] + Sync,
        packed: impl Fn([E::ExtensionPacking; C], [E::ExtensionPacking; C]) -> [E::ExtensionPacking; OUT]
            + Sync,
    ) -> Plane<E, OUT>
    where
        E: ExtensionField<F>,
    {
        Plane::new(
            self.jobs(2)
                .par_iter()
                .map(|job| {
                    let n = job.len / 2;
                    let data = if let Some(v) = self.constant(job) {
                        Payload::Constant(scalar(v, v))
                    } else {
                        let mut rows = vec![[E::zero(); OUT]; n];
                        for start in (0..n).step_by(F::Packing::WIDTH) {
                            let len = F::Packing::WIDTH.min(n - start);
                            let a = pack_plane::<F, E, C>(self, job, 2 * start, 2, len);
                            let b = pack_plane::<F, E, C>(self, job, 2 * start + 1, 2, len);
                            write_packed::<F, E, OUT>(&packed(a, b), &mut rows, start, 1, len);
                        }
                        Payload::Dense(rows)
                    };
                    (n, data)
                })
                .collect(),
        )
    }
}

pub(crate) struct EqWeights<E> {
    point: Vec<E>,
    prefix_len: usize,
    prefix_evals: Option<Vec<E>>,
    low: Vec<E>,
}
impl<E: Field> EqWeights<E> {
    pub(crate) fn reduce_packed<F: Field, const N: usize>(
        &self,
        start: usize,
        len: usize,
        mut eval: impl FnMut(usize, usize) -> [E::ExtensionPacking; N],
    ) -> [E; N]
    where
        E: ExtensionField<F>,
    {
        let mut total = [E::zero(); N];
        let mut at = start;
        while at < start + len {
            let end = ((at / self.low.len() + 1) * self.low.len()).min(start + len);
            let tile = at / self.low.len();
            let factor = self.prefix_evals.as_ref().map_or_else(
                || {
                    self.point[..self.prefix_len]
                        .iter()
                        .enumerate()
                        .map(|(j, &q)| {
                            if tile >> (self.prefix_len - 1 - j) & 1 == 1 {
                                q
                            } else {
                                E::one() - q
                            }
                        })
                        .product::<E>()
                },
                |values| values[tile],
            );
            let mut sums = [E::ExtensionPacking::zero(); N];
            while at < end {
                let count = F::Packing::WIDTH.min(end - at);
                let eq = E::ExtensionPacking::from_base_fn(|c| {
                    F::Packing::from_fn(|lane| {
                        if lane < count {
                            self.low[at % self.low.len() + lane].as_base_slice()[c]
                        } else {
                            F::zero()
                        }
                    })
                });
                let values = eval(at - start, count);
                for i in 0..N {
                    sums[i] += eq * values[i];
                }
                at += count;
            }
            for i in 0..N {
                total[i] += factor * crate::engine::rows::sum_lanes::<F, E>(sums[i]);
            }
        }
        total
    }
    pub(crate) fn new(point: &[E], dense: usize, total: usize) -> Self {
        let bits = point.len().min(8);
        let prefix = point[..point.len() - bits].to_vec();
        // Repeated prefix products cost O(prefix bits) per dense tile. Build
        // their small table only when dense work amortizes the O(table) pass;
        // constant spans still use exact EQ mass without materialization.
        let prefix_evals = (dense * prefix.len() > 2 * total)
            .then(|| pcs::utils::eqpoly::EqPolynomial::new(prefix.clone()).evals());
        Self {
            point: point.to_vec(),
            prefix_len: prefix.len(),
            prefix_evals,
            low: numeric_eq_table(&point[point.len() - bits..]),
        }
    }
    pub(crate) fn mass(&self, start: usize, len: usize) -> E {
        let prefix_mass = |end: usize| {
            if end == 1usize << self.point.len() {
                return E::one();
            }
            let mut mass = E::zero();
            let mut weight = E::one();
            for (i, &q) in self.point.iter().enumerate() {
                let zero = weight * (E::one() - q);
                if end >> (self.point.len() - 1 - i) & 1 == 0 {
                    weight = zero;
                } else {
                    mass += zero;
                    weight *= q;
                }
            }
            mass
        };
        prefix_mass(start + len) - prefix_mass(start)
    }
}
fn add<E: Field>(a: [E; 2], b: [E; 2]) -> [E; 2] {
    [a[0] + b[0], a[1] + b[1]]
}
fn pack_plane<F: Field, E: ExtensionField<F>, const C: usize>(
    plane: &Plane<E, C>,
    job: &Job,
    start: usize,
    step: usize,
    len: usize,
) -> [E::ExtensionPacking; C] {
    pack_rows::<F, E, C>(len, |lane| plane.row(job, start + lane * step))
}

/// Decode each source row once before transposing its extension coefficients.
/// Leaf dictionaries and plane spans must not be resolved again per coefficient.
pub(crate) fn pack_rows<F: Field, E: ExtensionField<F>, const C: usize>(
    len: usize,
    read: impl Fn(usize) -> [E; C],
) -> [E::ExtensionPacking; C] {
    if F::Packing::WIDTH == 1 {
        let row = read(0);
        return core::array::from_fn(|i| {
            E::ExtensionPacking::from_base_fn(|c| {
                F::Packing::from_fn(|_| row[i].as_base_slice()[c])
            })
        });
    }
    // Supported native packings have at most sixteen lanes. Inactive lanes are
    // zero, including the final partial tile; no source read crosses its run.
    const {
        assert!(F::Packing::WIDTH <= 16);
    }
    let rows: [[E; C]; 16] =
        core::array::from_fn(|lane| if lane < len { read(lane) } else { [E::zero(); C] });
    core::array::from_fn(|i| {
        E::ExtensionPacking::from_base_fn(|c| {
            F::Packing::from_fn(|lane| rows[lane][i].as_base_slice()[c])
        })
    })
}
fn write_packed<F: Field, E: ExtensionField<F>, const C: usize>(
    values: &[E::ExtensionPacking; C],
    out: &mut [[E; C]],
    start: usize,
    step: usize,
    len: usize,
) {
    for lane in 0..len {
        out[start + lane * step] = core::array::from_fn(|i| {
            E::from_base_fn(|c| {
                <E::ExtensionPacking as AbstractExtensionField<F::Packing>>::as_base_slice(
                    &values[i],
                )[c]
                    .as_slice()[lane]
            })
        });
    }
}
/// The original parent is only valid at the first Boolean endpoint. The
/// quadratic coefficient must still use differences of the original children.
pub(crate) fn prove_dense_layer<
    F: Field,
    E: ExtensionField<F>,
    const C: usize,
    const OUT: usize,
>(
    raw: &Plane<E, C>,
    parent: Plane<E, C>,
    r: &[E],
    weights: &[E; C],
    mut running: E,
    t: &mut impl SumcheckTranscript<E>,
) -> Result<(Vec<Round<E>>, [E; OUT], Vec<E>), &'static str> {
    let dot = |values: &[E; C]| values.iter().zip(weights).map(|(&a, &b)| a * b).sum::<E>();
    let fp = C / 2;
    let contract = |left: [E; C], right: [E; C]| {
        (0..fp)
            .map(|i| {
                let j = 2 * i;
                let [n, d] = merge_fraction([left[j], left[j + 1]], [right[j], right[j + 1]]);
                n * weights[j] + d * weights[j + 1]
            })
            .sum::<E>()
    };
    if r.is_empty() {
        let left = raw.at(0);
        let right = raw.at(1);
        debug_assert_eq!(running, contract(left, right), "GKR layer endpoint mismatch");
        return Ok((
            Vec::new(),
            core::array::from_fn(|i| if i < C { left[i] } else { right[i - C] }),
            Vec::new(),
        ));
    }

    let last = r.len() - 1;
    let eq = EqWeights::new(&r[..last], raw.dense_len() / 4, raw.len / 4);
    let right = r[last].is_zero() as usize;
    let first = raw
        .jobs(4)
        .par_iter()
        .map(|job| {
            let p = parent.view(job.start / 2, job.len / 2);
            if raw.constant(job).is_some() {
                return [
                    dot(&parent.row(&p, right)) * eq.mass(job.start / 4, job.len / 4),
                    E::zero(),
                ];
            }
            let sums = eq.reduce_packed::<F, OUT>(job.start / 4, job.len / 4, |i, len| {
                let p = pack_plane::<F, E, C>(&parent, &p, 2 * i + right, 2, len);
                let l0 = pack_plane::<F, E, C>(raw, job, 4 * i, 4, len);
                let r0 = pack_plane::<F, E, C>(raw, job, 4 * i + 1, 4, len);
                let l1 = pack_plane::<F, E, C>(raw, job, 4 * i + 2, 4, len);
                let r1 = pack_plane::<F, E, C>(raw, job, 4 * i + 3, 4, len);
                core::array::from_fn(|j| {
                    if j < C {
                        return p[j];
                    }
                    let k = (j - C) & !1;
                    let dl = l1[k + 1] - l0[k + 1];
                    let dr = r1[k + 1] - r0[k + 1];
                    if (j - C).is_multiple_of(2) {
                        (l1[k] - l0[k]) * dr + (r1[k] - r0[k]) * dl
                    } else {
                        dl * dr
                    }
                })
            });
            [dot(&core::array::from_fn(|j| sums[j])), dot(&core::array::from_fn(|j| sums[C + j]))]
        })
        .reduce(|| [E::zero(); 2], add);
    drop(parent);

    // For large planes, fold L = n_left + (wD/wN)*d_left. Zero wN
    // needs no inverse and still retains the original numerator for the wire.
    let use_shear = r.len() >= 6;
    let shift: [E; C] = core::array::from_fn(|j| {
        if use_shear && j % 2 == 0 && !weights[j].is_zero() {
            weights[j + 1] / weights[j]
        } else {
            E::zero()
        }
    });
    let scale: [E; C] = core::array::from_fn(|i| {
        let j = 2 * (i % fp);
        if !use_shear {
            E::one()
        } else if weights[j].is_zero() {
            weights[j + 1]
        } else {
            weights[j]
        }
    });
    let mut sums = first;
    let mut round_scale = E::one();
    let mut rounds = Vec::with_capacity(r.len());
    let mut point = Vec::with_capacity(r.len());
    let mut folded = None;
    for index in (0..r.len()).rev() {
        let table = folded.as_ref().unwrap_or(raw);
        let z = r[index];
        let round = seal_round(sums, z, round_scale, running);
        let challenge = round.bind_seal(z, &mut running, t);
        let next = index.checked_sub(1);
        let eq = next.map(|j| EqWeights::new(&r[..j], table.dense_len() / 8, table.len / 8));
        let initial = index == last;
        let packed = std::sync::OnceLock::new();
        let parts = table
            .jobs(if next.is_some() { 8 } else { 4 })
            .par_iter()
            .map(|job| {
                let len = job.len / 2;
                if let Some(v) = table.constant(job) {
                    let mut left = v;
                    // A constant span can have different left/right representations
                    // after the shear. Keep them as paired rows, not as alternating
                    // dense physical child rows.
                    if initial && use_shear {
                        for j in (0..C).step_by(2) {
                            left[j] += shift[j] * left[j + 1];
                        }
                    }
                    let endpoint = eq.as_ref().map_or(E::zero(), |eq| {
                        contract(v, v) * eq.mass(job.start / 8, job.len / 8)
                    });
                    // Keep the left tag even if its value happens to equal the
                    // right one: restoring its original numerator is still required.
                    let payload = if use_shear {
                        Payload::Alternating(left, v)
                    } else {
                        Payload::Constant(v)
                    };
                    return (len, payload, [endpoint, E::zero()]);
                }
                if let Some((left, right)) = table.alternating(job) {
                    let original_left = core::array::from_fn(|j| {
                        if j % 2 == 0 {
                            left[j] - shift[j] * left[j + 1]
                        } else {
                            left[j]
                        }
                    });
                    let endpoint = eq.as_ref().map_or(E::zero(), |eq| {
                        contract(original_left, right) * eq.mass(job.start / 8, job.len / 8)
                    });
                    return (len, Payload::Alternating(left, right), [endpoint, E::zero()]);
                }
                let mut rows = vec![[E::zero(); C]; len];
                let &(challenge, packed_shift, packed_weights) = packed.get_or_init(|| {
                    (
                        E::ExtensionPacking::from_f(challenge),
                        shift.map(E::ExtensionPacking::from_f),
                        weights.map(E::ExtensionPacking::from_f),
                    )
                });
                let fold = |i, step, width| {
                    let a = pack_plane::<F, E, C>(table, job, i, step, width);
                    let b = pack_plane::<F, E, C>(table, job, i + 2, step, width);
                    let mut row: [_; C] =
                        core::array::from_fn(|j| a[j] + challenge * (b[j] - a[j]));
                    if initial && use_shear && i % 2 == 0 {
                        for j in (0..C).step_by(2) {
                            if !shift[j].is_zero() {
                                row[j] += packed_shift[j] * row[j + 1];
                            }
                        }
                    }
                    row
                };
                let sums = if let (Some(eq), Some(next)) = (&eq, next) {
                    let right_endpoint = r[next].is_zero();
                    let totals =
                        eq.reduce_packed::<F, C>(job.start / 8, job.len / 8, |i, width| {
                            let a = fold(8 * i, 8, width);
                            let b = fold(8 * i + 1, 8, width);
                            let c = fold(8 * i + 4, 8, width);
                            let d = fold(8 * i + 5, 8, width);
                            for (offset, v) in [&a, &b, &c, &d].into_iter().enumerate() {
                                write_packed::<F, E, C>(v, &mut rows, 4 * i + offset, 4, width);
                            }
                            core::array::from_fn(|i| {
                                let j = 2 * (i % fp);
                                let (ln, ld, rn, rd) = if i >= fp {
                                    (
                                        c[j] - a[j],
                                        c[j + 1] - a[j + 1],
                                        d[j] - b[j],
                                        d[j + 1] - b[j + 1],
                                    )
                                } else if right_endpoint {
                                    (c[j], c[j + 1], d[j], d[j + 1])
                                } else {
                                    (a[j], a[j + 1], b[j], b[j + 1])
                                };
                                if use_shear {
                                    if weights[j].is_zero() {
                                        ld * rd
                                    } else {
                                        ln * rd + ld * rn
                                    }
                                } else {
                                    packed_weights[j] * (ln * rd + ld * rn)
                                        + packed_weights[j + 1] * (ld * rd)
                                }
                            })
                        });
                    core::array::from_fn(|i| {
                        (i * fp..(i + 1) * fp).map(|j| totals[j] * scale[j]).sum()
                    })
                } else {
                    for i in (0..len / 2).step_by(F::Packing::WIDTH) {
                        let width = F::Packing::WIDTH.min(len / 2 - i);
                        write_packed::<F, E, C>(&fold(4 * i, 4, width), &mut rows, 2 * i, 2, width);
                        write_packed::<F, E, C>(
                            &fold(4 * i + 1, 4, width),
                            &mut rows,
                            2 * i + 1,
                            2,
                            width,
                        );
                    }
                    [E::zero(); 2]
                };
                (len, Payload::Dense(rows), sums)
            })
            .collect::<Vec<_>>();
        sums = parts.iter().fold([E::zero(); 2], |a, p| add(a, p.2));
        let next_table = Plane::new(parts.into_iter().map(|(n, p, _)| (n, p)).collect());
        folded = Some(next_table);
        rounds.push(round);
        point.push(challenge);
        round_scale = seal_scale(round_scale, z, challenge);
    }
    point.reverse();
    let table = folded.unwrap();
    let mut left = table.at(0);
    let right = table.at(1);
    for j in (0..C).step_by(2) {
        if !shift[j].is_zero() {
            left[j] -= shift[j] * left[j + 1];
        }
    }
    debug_assert_eq!(
        running,
        crate::engine::multilinear::eq(r, &point) * contract(left, right),
        "GKR layer endpoint mismatch"
    );
    Ok((rounds, core::array::from_fn(|i| if i < C { left[i] } else { right[i - C] }), point))
}

pub(crate) fn typed_workspace<E: Field>(
    leaves: u128,
    dense: u128,
    runs: u128,
    projections: u128,
) -> u128 {
    let e = std::mem::size_of::<E>() as u128;
    let depth = leaves.max(1).next_power_of_two().ilog2() as u128;
    let n = 1u128 << depth;
    // Dense pairs shrink geometrically. Constant boundaries can contribute
    // one additional mixed group per level and per run.
    let fraction_rows = dense + 2 * runs * depth;
    let tree = 2 * (dense + fraction_rows) * e;
    let folds = 4 * (dense.div_ceil(4) + 2 * runs) * e;
    projections
        + tree.max(2 * folds)
        + n.div_ceil(256) * e
        + (dense.div_ceil(TILE as u128) + runs) * 384
        + current_num_threads() as u128 * TILE as u128 * 24 * e
}

pub fn prove_seal<F: Field, E: ExtensionField<F>>(
    depth: usize,
    source: &mut impl LeafSource<E>,
    transcript: &mut impl SumcheckTranscript<E>,
) -> Result<(GkrProof<E>, InputClaim<E>), &'static str> {
    let started = std::time::Instant::now();
    let n = 1usize << depth;
    let ranges =
        source.runs().iter().map(|r| (r.start, r.len, r.constant.is_some())).collect::<Vec<_>>();
    assert_eq!(ranges.iter().map(|r| r.1).sum::<usize>(), n);
    let leaves = jobs(&ranges, 1)
        .par_iter()
        .map(|job| {
            let run = job.span.expect("single-row-aligned GKR run");
            let source_run = &source.runs()[run];
            let payload = if let Some(value) = source_run.constant {
                Payload::Constant(value)
            } else {
                let block = source.read(run, job.start - source_run.start, job.len);
                Payload::Dense((0..job.len).map(|i| block.get(i)).collect())
            };
            (job.len, payload)
        })
        .collect::<Vec<_>>();
    source.retire();

    let mut pyramid = vec![Plane::new(leaves)];
    while pyramid.last().unwrap().len > 1 {
        let parent = pyramid.last().unwrap().pairs::<F, 2>(merge_fraction, merge_fraction);
        pyramid.push(parent);
    }
    pcs::whir::profile::add_ms("open.gkr_tree_ms", started.elapsed().as_millis());

    let mut parent = pyramid.pop().unwrap();
    let mut layers = ProverLayers::new(parent.at(0), depth, transcript)?;
    let started = std::time::Instant::now();
    while let Some(children) = pyramid.pop() {
        let (rounds, values, point) = prove_dense_layer::<F, E, 2, 4>(
            &children,
            parent,
            &layers.point,
            &layers.weights,
            layers.claim(),
            transcript,
        )?;
        layers.advance(Layer { rounds, children: values }, point, transcript);
        parent = children;
    }
    pcs::whir::profile::add_ms("open.gkr_layers_ms", started.elapsed().as_millis());
    Ok(layers.finish())
}

/// Literal source adapter used by small algebra consumers. The production
/// protocol supplies resolved sites and compact finite blocks through LeafSource.
#[cfg(test)]
pub(crate) fn prove_literal_seal<E: Field>(
    depth: usize,
    leaf: impl Fn(usize) -> [E; 2] + Sync,
    t: &mut impl SumcheckTranscript<E>,
) -> Result<(GkrProof<E>, InputClaim<E>), &'static str> {
    struct Literal<L, E> {
        leaf: L,
        runs: Vec<LeafRun<E>>,
    }
    impl<E: Field, L: Fn(usize) -> [E; 2] + Sync> LeafSource<E> for Literal<L, E> {
        fn runs(&self) -> &[LeafRun<E>] {
            &self.runs
        }
        fn read(&self, run: usize, offset: usize, len: usize) -> LeafBlock<E> {
            let mut m = Vec::with_capacity(len);
            let mut d = Vec::with_capacity(len);
            for i in self.runs[run].start + offset..self.runs[run].start + offset + len {
                let v = (self.leaf)(i);
                m.push(v[0]);
                d.push(v[1]);
            }
            LeafBlock {
                multiplicity: Multiplicity::Extension(m),
                denominators: Denominators::Literal(d),
            }
        }
    }
    prove_seal::<E, E>(
        depth,
        &mut Literal {
            leaf,
            runs: vec![LeafRun { start: 0, len: 1usize << depth, constant: None }],
        },
        t,
    )
}
pub fn verify_seal<E: Field>(
    depth: usize,
    proof: &GkrProof<E>,
    transcript: &mut impl SumcheckTranscript<E>,
) -> Result<InputClaim<E>, &'static str> {
    if proof.layers.len() != depth
        || proof.layers.iter().enumerate().any(|(l, p)| p.rounds.len() != l)
    {
        return Err("GKR layer/round inventory");
    }
    if proof.root_denominator.is_zero() {
        return Err("GKR root pole");
    }
    transcript.observe(proof.root_denominator);
    let mut claims = [E::zero(), proof.root_denominator];
    let mut weights = fresh(transcript);
    let mut r = Vec::new();
    for layer in &proof.layers {
        let mut running = batch(&claims, &weights);
        let mut point = Vec::with_capacity(r.len());
        for (round, &z) in layer.rounds.iter().zip(r.iter().rev()) {
            point.push(round.bind_seal(z, &mut running, transcript));
        }
        point.reverse();
        if running != eq(&r, &point) * relation(&layer.children, &weights) {
            return Err("GKR layer claim");
        }
        for value in layer.children {
            transcript.observe(value);
        }
        let branch = transcript.sample();
        claims = std::array::from_fn(|j| {
            layer.children[j] + branch * (layer.children[2 + j] - layer.children[j])
        });
        point.push(branch);
        r = point;
        weights = fresh(transcript);
    }
    Ok(InputClaim { point: r, weights, claim: batch(&claims, &weights) })
}

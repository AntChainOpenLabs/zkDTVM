//! Authentication of the request-global contribution at the owner's Aux row point.
use crate::{
    engine::{auxiliary, multilinear, sumcheck::SumcheckTranscript},
    protocol::{Challenge as EF, Val as BF},
};
use p3_field::{AbstractField, Field};
use p3_maybe_rayon::prelude::*;
use pcs::utils::eqpoly::EqPolynomial;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Column {
    pub source: usize,
    pub column: usize,
}

/// An affine evaluation of original Main columns at the claim's point.
#[derive(Clone)]
pub struct LinearFactor<E> {
    pub value: E,
    pub constant: E,
    pub terms: Vec<(usize, E)>,
}

pub struct LinearClaim<E> {
    pub source: usize,
    pub point: Vec<E>,
    pub factors: Vec<LinearFactor<E>>,
}

impl<E: AbstractField + Copy> LinearClaim<E> {
    pub fn homogeneous_claim(&self, weights: &[E]) -> E {
        self.factors
            .iter()
            .zip(weights)
            .map(|(factor, &weight)| (factor.value - factor.constant) * weight)
            .sum()
    }

    pub fn weighted_columns(&self, weights: &[E]) -> Vec<(usize, E)> {
        let mut columns = std::collections::BTreeMap::new();
        for (factor, &weight) in self.factors.iter().zip(weights) {
            for &(column, coefficient) in &factor.terms {
                *columns.entry(column).or_insert_with(E::zero) += weight * coefficient;
            }
        }
        columns.into_iter().collect()
    }
}

pub fn observe_linear_claims<E: AbstractField + Copy>(
    claims: &[LinearClaim<E>],
    tape: &mut impl SumcheckTranscript<E>,
) {
    if claims.is_empty() {
        return;
    }
    tape.observe(E::from_canonical_usize(claims.len()));
    for claim in claims {
        for factor in &claim.factors {
            tape.observe(factor.value);
        }
    }
}

pub fn sample_linear_weights<E: AbstractField + Copy>(
    claims: &[LinearClaim<E>],
    tape: &mut impl SumcheckTranscript<E>,
) -> Vec<Vec<E>> {
    if claims.is_empty() {
        return Vec::new();
    }
    let mut powers = tape.sample().powers();
    claims.iter().map(|c| powers.by_ref().take(c.factors.len()).collect()).collect()
}

pub fn linear_initial<E: AbstractField + Copy>(claims: &[LinearClaim<E>], weights: &[Vec<E>]) -> E {
    claims.iter().zip(weights).map(|(claim, weights)| claim.homogeneous_claim(weights)).sum()
}

pub fn linear_endpoint<E: AbstractField + Copy>(
    claims: &[LinearClaim<E>],
    weights: &[Vec<E>],
    point: &[E],
    normalization: impl Fn(usize) -> E,
    original: impl Fn(Column) -> E,
) -> E {
    claims
        .iter()
        .zip(weights)
        .map(|(claim, weights)| {
            let height = claim.point.len();
            let opened = claim
                .weighted_columns(weights)
                .into_iter()
                .map(|(column, weight)| weight * original(Column { source: claim.source, column }))
                .sum::<E>();
            normalization(height) * multilinear::eq(&claim.point, &point[..height]) * opened
        })
        .sum()
}

/// A relation over adjacent original rows. The last physical row can either
/// end the relation at the boundary or discharge its outgoing value to zero.
#[derive(Clone, Copy)]
pub struct AdjacentRelation {
    pub outgoing: &'static [(usize, i32)],
    pub incoming: &'static [(usize, i32)],
    pub incoming_constant: i32,
    pub terminal_zero: bool,
}

#[derive(Clone, Copy)]
pub struct Adjacency {
    pub rank: usize,
    pub stride_log: usize,
    pub relations: &'static [AdjacentRelation],
}

impl AdjacentRelation {
    fn evaluate<E: AbstractField + Copy>(
        terms: &[(usize, i32)],
        constant: i32,
        original: impl Fn(usize) -> E,
    ) -> E {
        fn coefficient<E: AbstractField>(value: i32) -> E {
            let element = E::from_canonical_u32(value.unsigned_abs());
            if value < 0 {
                -element
            } else {
                element
            }
        }
        coefficient::<E>(constant)
            + terms
                .iter()
                .map(|&(column, value)| coefficient::<E>(value) * original(column))
                .sum::<E>()
    }

    pub fn outgoing_at<E: AbstractField + Copy>(&self, original: impl Fn(usize) -> E) -> E {
        Self::evaluate(self.outgoing, 0, original)
    }

    pub fn incoming_at<E: AbstractField + Copy>(&self, original: impl Fn(usize) -> E) -> E {
        Self::evaluate(self.incoming, self.incoming_constant, original)
    }
}

/// Multilinear weights for EQ(t, i), EQ(t, i) on nonterminal senders, and
/// EQ(t, i - 1) on receivers. Carry starts at the final, least significant coordinate.
pub fn adjacent_weights<E: AbstractField + Copy>(
    target: &[E],
    point: &[E],
    enabled: impl Fn(usize) -> E,
    shifted_bit: impl Fn(usize) -> E,
) -> (E, E, E) {
    let mut eq = E::one();
    let mut last = E::one();
    let mut unchanged = E::one();
    let mut carry = E::one();
    let mut shifted = E::zero();
    for (i, (&t, &r)) in target.iter().zip(point).enumerate().rev() {
        let active = shifted_bit(i);
        let select = |old, new| old + active * (new - old);
        let equal = (E::one() - t) * (E::one() - r) + t * r;
        shifted = select(shifted, shifted * equal + carry * (E::one() - t) * r);
        carry = select(carry, carry * t * (E::one() - r));
        eq *= E::one() + enabled(i) * (equal - E::one());
        unchanged *= E::one() + (enabled(i) - active) * (equal - E::one());
        last = select(last, last * t * r);
    }
    (eq, eq - last * unchanged, shifted * unchanged)
}

#[derive(Clone)]
pub struct LinearRows<E> {
    tracks: Vec<LinearTrack<E>>,
    height: usize,
}

#[derive(Clone)]
struct LinearTrack<E> {
    height: usize,
    total: E,
    scale: E,
    eq: Vec<E>,
    column: Vec<E>,
}

impl LinearRows<EF> {
    pub fn from_claims(
        scope_height: usize,
        claims: &[LinearClaim<EF>],
        weights: &[Vec<EF>],
        original: impl Fn(usize, Column) -> BF,
    ) -> Self {
        let tracks = claims
            .iter()
            .zip(weights)
            .map(|(claim, weights)| {
                let height = claim.point.len();
                let eq = multilinear::numeric_eq_table(&claim.point);
                let terms = claim.weighted_columns(weights);
                let column = (0..1 << height)
                    .map(|row| {
                        terms
                            .iter()
                            .map(|&(c, w)| {
                                w * original(row, Column { source: claim.source, column: c })
                            })
                            .sum()
                    })
                    .collect::<Vec<EF>>();
                let total = eq.iter().zip(&column).map(|(&eq, &value)| eq * value).sum();
                LinearTrack {
                    height,
                    total,
                    scale: auxiliary::row_normalization(scope_height, height),
                    eq,
                    column,
                }
            })
            .collect();
        Self { tracks, height: scope_height }
    }

    pub fn push_adjacent(
        &mut self,
        target: &[EF],
        stride_log: usize,
        relations: &[AdjacentRelation],
        weights: &[EF],
        original: impl Fn(usize, usize) -> BF + Sync,
    ) {
        let height = target.len();
        if height == stride_log && relations.iter().all(|relation| !relation.terminal_zero) {
            return;
        }
        let eq = EqPolynomial::new(target.to_vec()).evals();
        let rows = eq.len();
        let stride = 1 << stride_log;
        let project = |forms: Vec<(&[(usize, i32)], i32, EF)>| {
            let scale = |value: i32| {
                let magnitude = BF::from_canonical_u32(value.unsigned_abs());
                if value < 0 {
                    -magnitude
                } else {
                    magnitude
                }
            };
            let mut terms = std::collections::BTreeMap::new();
            let mut offset = EF::zero();
            for (columns, constant, weight) in forms {
                offset += weight * scale(constant);
                for &(column, coefficient) in columns {
                    *terms.entry(column).or_insert(EF::zero()) += weight * scale(coefficient);
                }
            }
            let terms = terms.into_iter().collect::<Vec<_>>();
            (0..rows)
                .into_par_iter()
                .map(|row| {
                    offset
                        + terms
                            .iter()
                            .map(|&(column, weight)| weight * original(row, column))
                            .sum::<EF>()
                })
                .collect::<Vec<_>>()
        };
        let push = |tracks: &mut Vec<_>, eq: Vec<EF>, column: Vec<EF>| {
            let total = eq.par_iter().zip(&column).map(|(&e, &x)| e * x).sum();
            tracks.push(LinearTrack {
                height,
                total,
                scale: auxiliary::row_normalization(self.height, height),
                eq,
                column,
            });
        };
        for terminal_zero in [false, true] {
            let terms = relations
                .iter()
                .zip(weights)
                .filter(|(relation, _)| relation.terminal_zero == terminal_zero)
                .map(|(relation, &weight)| (relation.outgoing, 0, weight))
                .collect::<Vec<_>>();
            if terms.is_empty() {
                continue;
            }
            let mut coefficients = eq.clone();
            if !terminal_zero {
                coefficients[rows - stride..].fill(EF::zero());
            }
            push(&mut self.tracks, coefficients, project(terms));
        }
        let mut shifted = eq;
        shifted.rotate_right(stride);
        shifted[..stride].fill(EF::zero());
        let column = project(
            relations
                .iter()
                .zip(weights)
                .map(|(relation, &weight)| (relation.incoming, relation.incoming_constant, -weight))
                .collect(),
        );
        push(&mut self.tracks, shifted, column);
    }
}

impl<E: Field> LinearRows<E> {
    pub fn add_round(&self, bit: usize, values: &mut [E]) {
        for track in &self.tracks {
            if bit >= track.height {
                let value = auxiliary::row_normalization::<E>(self.height, bit) * track.total;
                values.iter_mut().for_each(|v| *v += value);
                continue;
            }
            let dot = |e: &[E], c: &[E]| {
                let de = e[1] - e[0];
                let dc = c[1] - c[0];
                [e[0] * c[0], e[0] * dc + c[0] * de, de * dc]
            };
            let add = |a: [E; 3], b: [E; 3]| core::array::from_fn(|i| a[i] + b[i]);
            let [constant, linear, quadratic] = if track.eq.len() >= 1 << 14 {
                track
                    .eq
                    .par_chunks_exact(2)
                    .zip(track.column.par_chunks_exact(2))
                    .map(|(e, c)| dot(e, c))
                    .reduce(|| [E::zero(); 3], add)
            } else {
                track
                    .eq
                    .chunks_exact(2)
                    .zip(track.column.chunks_exact(2))
                    .map(|(e, c)| dot(e, c))
                    .fold([E::zero(); 3], add)
            };
            for (i, value) in values.iter_mut().enumerate() {
                let x = E::from_canonical_usize(i);
                *value += track.scale * (constant + x * (linear + x * quadratic));
            }
        }
    }

    pub fn fold(&mut self, bit: usize, challenge: E) {
        for track in &mut self.tracks {
            if bit >= track.height {
                continue;
            }
            for values in [&mut track.eq, &mut track.column] {
                if values.len() >= 1 << 14 {
                    *values = values
                        .par_chunks_exact(2)
                        .map(|v| v[0] + challenge * (v[1] - v[0]))
                        .collect();
                } else {
                    multilinear::fold(values, challenge);
                }
            }
        }
    }
}
#[derive(Clone, Debug)]
pub struct Affine<E> {
    pub constant: E,
    pub terms: Vec<(Column, E)>,
}
impl<E: AbstractField + Copy> Affine<E> {
    pub fn evaluate(&self, mut column: impl FnMut(Column) -> E) -> E {
        self.constant + self.terms.iter().map(|&(c, w)| w * column(c)).sum::<E>()
    }
}
/// A row-local, unchallenged request emitted by the owning AIR.
#[derive(Clone, Debug)]
pub struct RequestTemplate<E> {
    pub relation: ::protocol::interaction::native_request::Relation,
    pub active: Affine<E>,
    pub positive: Vec<Affine<E>>,
    pub opposite: Option<Vec<Affine<E>>>,
    pub negative: bool,
    pub tally: bool,
}

impl<E: AbstractField + Copy> RequestTemplate<E> {
    pub fn map<T: AbstractField + Copy>(&self, convert: impl Fn(E) -> T) -> RequestTemplate<T> {
        let map = |form: &Affine<E>| Affine {
            constant: convert(form.constant),
            terms: form.terms.iter().map(|&(column, weight)| (column, convert(weight))).collect(),
        };
        RequestTemplate {
            relation: self.relation,
            active: map(&self.active),
            positive: self.positive.iter().map(&map).collect(),
            opposite: self.opposite.as_ref().map(|tuple| tuple.iter().map(&map).collect()),
            negative: self.negative,
            tally: self.tally,
        }
    }

    fn bind(
        &self,
        source: usize,
        height: usize,
        gamma: &crate::schema::manifest::GlobalChallenges<E>,
    ) -> Site<E> {
        use ::protocol::interaction::NativeLookupKey;
        let field = E::from_canonical_u16(self.relation as u16);
        let denominator = |tuple: &[Affine<E>], (alpha, beta): (E, E)| {
            let mut form = Affine { constant: alpha + field, terms: Vec::new() };
            let mut power = beta.square();
            for value in tuple {
                form.constant += power * value.constant;
                form.terms.extend(value.terms.iter().map(|&(column, weight)| {
                    (Column { source, column: column.column }, power * weight)
                }));
                power *= beta;
            }
            form.constant += power * E::from_canonical_u32(NativeLookupKey::Request as u32);
            form
        };
        let activation = vec![Affine {
            constant: self.active.constant,
            terms: self
                .active
                .terms
                .iter()
                .map(|&(column, weight)| (Column { source, column: column.column }, weight))
                .collect(),
        }];
        let numerator = match &self.opposite {
            Some(tuple) => Numerator::Pair {
                negative: gamma.fingerprints.map(|challenge| denominator(tuple, challenge)),
                tally: self.tally,
            },
            None => Numerator::Active { negative: self.negative },
        };
        Site {
            relation: self.relation as usize,
            height,
            activation,
            numerator,
            denominators: gamma
                .fingerprints
                .map(|challenge| denominator(&self.positive, challenge)),
        }
    }
}

pub fn request_sites<'a, E: crate::engine::arithmetic::VerifierArithmetic + 'a>(
    member: &crate::schema::manifest::MemberDescription,
    program: impl Fn(usize) -> Option<&'a crate::ir::program::Program<E>>,
    gamma: &crate::schema::manifest::GlobalChallenges<E>,
) -> Vec<Site<E>> {
    member
        .sources
        .iter()
        .zip(&member.source_indices)
        .enumerate()
        .filter_map(|(source, (desc, rank))| Some((source, desc, program((*rank)?)?)))
        .flat_map(|(source, desc, program)| {
            program
                .request_sites
                .iter()
                .map(move |template| template.bind(source, desc.log_height, gamma))
        })
        .collect()
}

#[derive(Clone, Debug)]
pub enum Numerator<E> {
    Active { negative: bool },
    Pair { negative: [Affine<E>; 3], tally: bool },
}
impl<E: AbstractField + Copy> Numerator<E> {
    pub fn negative(&self) -> bool {
        match self {
            Self::Active { negative } => *negative,
            Self::Pair { .. } => false,
        }
    }
}
#[derive(Clone, Debug)]
pub struct Site<E> {
    pub relation: usize,
    pub height: usize,
    pub activation: Vec<Affine<E>>,
    pub numerator: Numerator<E>,
    pub denominators: [Affine<E>; 3],
}
impl<E: AbstractField + Copy> Site<E> {
    pub fn poles(&self) -> usize {
        if matches!(self.numerator, Numerator::Pair { .. }) {
            2
        } else {
            1
        }
    }

    pub fn forms(&self) -> Vec<&Affine<E>> {
        self.activation
            .iter()
            .chain(self.denominators.iter())
            .chain(match &self.numerator {
                Numerator::Pair { negative, .. } => negative.as_slice(),
                _ => &[],
            })
            .collect()
    }
    pub fn fraction_at<V: AbstractField + Copy>(&self, fingerprint: usize, values: &[V]) -> [V; 2] {
        let active = values[..self.activation.len()].iter().copied().product::<V>();
        self.fraction_with_activation(fingerprint, active, values)
    }
    fn fraction_with_activation<V: AbstractField + Copy>(
        &self,
        fingerprint: usize,
        active: V,
        values: &[V],
    ) -> [V; 2] {
        if matches!(self.numerator, Numerator::Pair { .. }) {
            let start = self.activation.len();
            let positive = values[start + fingerprint];
            let negative = values[start + 3 + fingerprint];
            return [
                active * (negative - positive),
                V::one() - active + active * positive * negative,
            ];
        }
        let m = if self.numerator.negative() { -active } else { active };
        let start = self.activation.len();
        [m, V::one() + active * (values[start + fingerprint] - V::one())]
    }
    pub fn unsigned_at<V: AbstractField + Copy>(&self, values: &[V]) -> V {
        values[..self.activation.len()].iter().copied().product()
    }
    pub fn unsigned(&self, values: &[E]) -> E {
        self.unsigned_at(values)
    }
    pub fn account(&self) -> Option<(usize, usize)> {
        if matches!(self.numerator, Numerator::Pair { .. }) {
            return None;
        }
        let account = match self.relation {
            3 => 0,
            10 => 4,
            _ => return None,
        };
        Some((account, usize::from(self.numerator.negative())))
    }
    pub fn tally(&self) -> bool {
        matches!(self.numerator, Numerator::Pair { tally: true, .. })
    }
}

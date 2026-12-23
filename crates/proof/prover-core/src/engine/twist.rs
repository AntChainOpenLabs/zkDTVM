//! Sparse register-file sumchecks for an instruction-ordered Main trace.
use crate::engine::{
    global_rows::{LinearClaim, LinearFactor},
    multilinear::{eq, eq_table, numeric_eq_table},
    sumcheck::{evaluate, SumcheckTranscript},
};
use derive::AlignedBorrow;
use p3_field::{AbstractField, ExtensionField, Field};
use p3_maybe_rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const ADDRESS_BITS: usize = 5;
pub const REGISTERS: usize = 1 << ADDRESS_BITS;
pub const READ_PORTS: usize = 3;
/// An RV64 register holds four 16-bit limbs, least significant first.
pub const WORD_LIMBS: usize = 4;
const GRAIN: usize = 1 << 14;
const TWIST_DOMAIN: u32 = 0x54574c;

// The CPU read table starts with the time weight and register state.
// Each port contributes five address factors and the mixed register value.
const READ_FACTORS: usize = ADDRESS_BITS + 1;
const READ_TABLE_COLUMNS: usize = 2 + READ_PORTS * READ_FACTORS;
pub const READ_ROUND_VALUES: usize = 8;

// Five address factors and the mixed difference at the write endpoint.
// The less-than polynomial adds one more affine factor in each time round.
pub const WRITE_FACTORS: usize = ADDRESS_BITS + 1;
pub const WRITE_TABLE_COLUMNS: usize = WRITE_FACTORS + 1;
pub const WRITE_ROUND_VALUES: usize = WRITE_TABLE_COLUMNS + 1;

pub const PORT_COLUMNS: usize = size_of::<ReadColumns<u8>>();
pub const MAIN_WIDTH: usize = size_of::<RegisterColumns<u8>>();

/// Logical columns for one register read. The first two `high` entries select
/// registers 0–15 or 16–31. Both are zero for a disabled read. `middle` stores
/// address bits 3, 2, 1 in order and `low` stores bit 0.
#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct ReadColumns<T, const LIMBS: usize = WORD_LIMBS> {
    pub high: [T; 4],
    pub middle: [T; 3],
    pub low: T,
    pub word: [T; LIMBS],
}

impl<T: AbstractField, const LIMBS: usize> ReadColumns<T, LIMBS> {
    /// Read enable after expanding any columns reused by `CpuFull`.
    pub fn enabled(&self) -> T {
        self.high.iter().cloned().sum()
    }
}

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct RegisterColumns<T, const LIMBS: usize = WORD_LIMBS> {
    /// Left operand, right operand and old destination, in that order.
    pub reads: [ReadColumns<T, LIMBS>; READ_PORTS],
    pub write: T,
    pub after: [T; LIMBS],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cut<T> {
    pub step: [T; 2],
    pub microstep: T,
    pub words: [[T; WORD_LIMBS]; REGISTERS],
}

impl<T: AbstractField + Copy> Cut<T> {
    pub fn digest(
        &self,
        hash: &mut impl crate::schema::manifest::tree::Hasher<T>,
    ) -> Result<crate::schema::manifest::tree::Digest<T>, &'static str> {
        use crate::protocol::hash::BlakePurpose;
        let mut input = Vec::with_capacity(5 + WORD_LIMBS * REGISTERS);
        input.extend([
            T::from_canonical_u16(0x5246),
            T::from_canonical_u16(2),
            self.step[0],
            self.step[1],
            self.microstep,
        ]);
        input.extend(self.words.into_iter().flatten());
        hash.hash(BlakePurpose::ManifestNode, &input)
    }
}

/// Conditional extension samples are used by readers with an authenticated,
/// variable trace height inside a fixed circuit capacity.
pub trait BoundedTape<E> {
    fn observe(&mut self, enabled: E, value: E);
    fn sample(&mut self, enabled: E) -> E;
}

struct FixedTape<'a, T>(&'a mut T);
impl<E: AbstractField + Copy, T: SumcheckTranscript<E>> BoundedTape<E> for FixedTape<'_, T> {
    fn observe(&mut self, _: E, value: E) {
        self.0.observe(value);
    }
    fn sample(&mut self, _: E) -> E {
        self.0.sample()
    }
}

#[derive(Clone, Copy)]
pub struct Operand<F> {
    pub register: u8,
    pub value: [F; WORD_LIMBS],
    pub enabled: bool,
}

#[derive(Clone, Copy)]
pub struct Row<F> {
    pub reads: [Operand<F>; READ_PORTS],
    /// The destination read is the old value. Writes follow all reads.
    pub write: Option<[F; WORD_LIMBS]>,
}

impl<F: Field> RegisterColumns<F> {
    pub fn write_row(&mut self, row: Row<F>) {
        for (dst, read) in self.reads.iter_mut().zip(row.reads) {
            let register = read.register;
            dst.high = [
                F::from_bool(read.enabled && register < 16),
                F::from_bool(read.enabled && register >= 16),
                F::zero(),
                F::zero(),
            ];
            dst.middle = core::array::from_fn(|i| F::from_bool(register & (8 >> i) != 0));
            dst.low = F::from_bool(register & 1 != 0);
            dst.word = read.value;
        }
        self.write = F::from_bool(row.write.is_some());
        self.after = row.write.unwrap_or(row.reads[2].value);
    }

    pub fn read_row(&self) -> Row<F> {
        let reads = core::array::from_fn(|port| {
            let read = &self.reads[port];
            // CpuFull reuses high[2..] on all ports and high[0] on both sources.
            // Sources always read a register, using x0 for an immediate.
            let register = [read.high[1], read.middle[0], read.middle[1], read.middle[2], read.low]
                .into_iter()
                .fold(0u8, |address, bit| 2 * address + u8::from(!bit.is_zero()));
            Operand {
                register,
                value: read.word,
                enabled: port < 2 || !read.high[0].is_zero() || !read.high[1].is_zero(),
            }
        });
        Row { reads, write: (!self.write.is_zero()).then_some(self.after) }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Proof<E> {
    pub address: [[E; 3]; ADDRESS_BITS],
    pub read_rounds: Vec<[E; READ_ROUND_VALUES]>,
    pub read_state: E,
    pub read_ports: [[E; READ_FACTORS]; READ_PORTS],
    pub write_rounds: Vec<[E; WRITE_ROUND_VALUES]>,
    pub write_port: [E; WRITE_FACTORS],
}

impl<E> Proof<E> {
    pub fn owned_bytes(&self) -> usize {
        self.read_rounds.capacity() * size_of::<[E; READ_ROUND_VALUES]>()
            + self.write_rounds.capacity() * size_of::<[E; WRITE_ROUND_VALUES]>()
    }
}

/// Authenticate both sets of affine openings against the original Main trace.
/// The old destination read includes its enable in the highest address factor.
/// When `write = 0`, the CPU AIR enforces `after = old` limb by limb, including
/// on microsteps and padding rows. The write opening can therefore use
/// `after - old` directly.
pub struct Claims<E> {
    pub eta: E,
    pub address: [E; ADDRESS_BITS],
    pub read_point: Vec<E>,
    pub write_point: Vec<E>,
    pub read_ports: [[E; READ_FACTORS]; READ_PORTS],
    pub write_port: [E; WRITE_FACTORS],
}

impl<E: AbstractField + Copy> Claims<E> {
    pub fn from_parts(
        eta: E,
        address: [E; ADDRESS_BITS],
        read_point: Vec<E>,
        write_point: Vec<E>,
        read_ports: [[E; READ_FACTORS]; READ_PORTS],
        write_port: [E; WRITE_FACTORS],
    ) -> Self {
        Self { eta, address, read_point, write_point, read_ports, write_port }
    }

    pub fn main_openings(&self, source: usize, first_column: usize) -> [LinearClaim<E>; 2] {
        let bits = selectors(&self.address);
        let factor = |value, constant, terms| LinearFactor { value, constant, terms };
        let selector = |base: usize, weights: &[E], value| {
            factor(
                value,
                weights[0],
                weights[1..]
                    .iter()
                    .enumerate()
                    .map(|(i, &weight)| (base + i, weight - weights[0]))
                    .collect(),
            )
        };
        let zero = E::zero();
        let powers = word_weights(self.eta);
        let word_terms =
            |first: usize| powers.into_iter().enumerate().map(move |(i, w)| (first + i, w));
        let read = self
            .read_ports
            .iter()
            .enumerate()
            .flat_map(|(port, &[bit4, bit3, bit2, bit1, bit0, word])| {
                let base = first_column + port * PORT_COLUMNS;
                [
                    if port == 2 {
                        factor(bit4, zero, vec![(base, bits[0][0]), (base + 1, bits[0][1])])
                    } else {
                        selector(base + 1, &bits[0], bit4)
                    },
                    selector(base + 4, &bits[1], bit3),
                    selector(base + 5, &bits[2], bit2),
                    selector(base + 6, &bits[3], bit1),
                    selector(base + 7, &bits[4], bit0),
                    factor(word, zero, word_terms(base + 8).collect()),
                ]
            })
            .collect();
        let [bit4, bit3, bit2, bit1, bit0, delta] = self.write_port;
        let base = first_column + 2 * PORT_COLUMNS;
        let write_column = base + PORT_COLUMNS;
        [
            LinearClaim { source, point: self.read_point.clone(), factors: read },
            LinearClaim {
                source,
                point: self.write_point.clone(),
                factors: vec![
                    selector(base + 1, &bits[0], bit4),
                    selector(base + 4, &bits[1], bit3),
                    selector(base + 5, &bits[2], bit2),
                    selector(base + 6, &bits[3], bit1),
                    selector(base + 7, &bits[4], bit0),
                    factor(
                        delta,
                        zero,
                        word_terms(write_column + 1)
                            .chain(word_terms(base + 8).map(|(i, w)| (i, -w)))
                            .collect(),
                    ),
                ],
            },
        ]
    }
}

// Each address bit is opened separately. Only the time sumcheck
// multiplies the five affine factors.
pub fn selectors<E: AbstractField + Copy>(address: &[E]) -> [[E; 2]; ADDRESS_BITS] {
    core::array::from_fn(|i| [E::one() - address[i], address[i]])
}

// The word is fixed before eta is sampled. Keep each port affine in Main.
pub fn word_weights<E: AbstractField + Copy>(eta: E) -> [E; WORD_LIMBS] {
    let square = eta.square();
    [E::one(), eta, square, square * eta]
}

fn mix<E: AbstractField + Copy>(word: [E; WORD_LIMBS], eta: E) -> E {
    word[0] + eta * (word[1] + eta * (word[2] + eta * word[3]))
}

pub fn bind_round<E: AbstractField + Copy, const N: usize>(
    values: &[E; N],
    claim: &mut E,
    transcript: &mut impl SumcheckTranscript<E>,
    assert_eq: &mut impl FnMut(E, E) -> Result<(), &'static str>,
) -> Result<E, &'static str> {
    assert_eq(values[0] + values[1], *claim)?;
    for &value in values {
        transcript.observe(value);
    }
    let challenge = transcript.sample();
    *claim = evaluate(values, challenge);
    Ok(challenge)
}

#[inline]
fn read_port_factors<E: Copy>(fields: &[E; READ_TABLE_COLUMNS]) -> [[E; READ_FACTORS]; READ_PORTS] {
    core::array::from_fn(|port| {
        let start = 2 + READ_FACTORS * port;
        fields[start..start + READ_FACTORS].try_into().unwrap()
    })
}

fn read_at<E: AbstractField + Copy>(
    values: &[[E; READ_FACTORS]; READ_PORTS],
    state: E,
    weights: [E; READ_PORTS],
) -> E {
    values
        .iter()
        .zip(weights)
        .map(|(&[bit4, bit3, bit2, bit1, bit0, word], weight)| {
            weight * bit4 * bit3 * bit2 * bit1 * bit0 * (word - state)
        })
        .sum()
}

fn less_than<E: AbstractField + Copy>(left: &[E], right: &[E]) -> E {
    let mut prefix = E::one();
    let mut result = E::zero();
    for (&lo, &hi) in left.iter().zip(right) {
        result += prefix * (E::one() - lo) * hi;
        prefix *= lo * hi + (E::one() - lo) * (E::one() - hi);
    }
    result
}

pub fn start<E: AbstractField + Copy>(
    height: usize,
    tape: &mut impl SumcheckTranscript<E>,
) -> (E, [E; READ_PORTS], Vec<E>) {
    tape.observe(E::from_canonical_u32(TWIST_DOMAIN));
    tape.observe(E::from_canonical_usize(height));
    let eta = tape.sample();
    let weights = core::array::from_fn(|_| tape.sample());
    let time = (0..height).map(|_| tape.sample()).collect();
    (eta, weights, time)
}

pub fn initial_write<E: AbstractField + Copy>(
    address: &[E],
    eta: E,
    exit_weight: E,
    initial: &[[E; WORD_LIMBS]; REGISTERS],
    final_: &[[E; WORD_LIMBS]; REGISTERS],
    read_state: E,
) -> E {
    initial_write_with_weights(&eq_table(address), eta, exit_weight, initial, final_, read_state)
}

fn initial_write_with_weights<E: AbstractField + Copy>(
    eq: &[E],
    eta: E,
    exit_weight: E,
    initial: &[[E; WORD_LIMBS]; REGISTERS],
    final_: &[[E; WORD_LIMBS]; REGISTERS],
    read_state: E,
) -> E {
    let initial = initial.iter().zip(eq).map(|(&v, &w)| w * mix(v, eta)).sum::<E>();
    let final_ = final_.iter().zip(eq).map(|(&v, &w)| w * mix(v, eta)).sum::<E>();
    read_state - initial + exit_weight * (final_ - initial)
}

pub fn replay<E: AbstractField + Copy>(
    height: usize,
    proof: &Proof<E>,
    initial: &[[E; WORD_LIMBS]; REGISTERS],
    final_: &[[E; WORD_LIMBS]; REGISTERS],
    tape: &mut impl SumcheckTranscript<E>,
    assert_eq: impl FnMut(E, E) -> Result<(), &'static str>,
) -> Result<Claims<E>, &'static str> {
    if proof.read_rounds.len() != height || proof.write_rounds.len() != height {
        return Err("Twist round inventory");
    }
    replay_bounded(
        E::from_canonical_usize(height),
        &vec![E::one(); height],
        proof,
        initial,
        final_,
        &mut FixedTape(tape),
        assert_eq,
    )
}

pub fn replay_bounded<E: AbstractField + Copy>(
    height: E,
    enabled: &[E],
    proof: &Proof<E>,
    initial: &[[E; WORD_LIMBS]; REGISTERS],
    final_: &[[E; WORD_LIMBS]; REGISTERS],
    tape: &mut impl BoundedTape<E>,
    mut assert_eq: impl FnMut(E, E) -> Result<(), &'static str>,
) -> Result<Claims<E>, &'static str> {
    if proof.read_rounds.len() != enabled.len() || proof.write_rounds.len() != enabled.len() {
        return Err("Twist bounded round inventory");
    }
    let one = E::one();
    tape.observe(one, E::from_canonical_u32(TWIST_DOMAIN));
    tape.observe(one, height);
    let eta = tape.sample(one);
    let weights = core::array::from_fn(|_| tape.sample(one));
    let time = enabled.iter().map(|&on| tape.sample(on)).collect::<Vec<_>>();
    let mut bind = |values: &[E], claim: &mut E, tape: &mut _, on: E| -> Result<E, &'static str> {
        assert_eq(on * (values[0] + values[1] - *claim), E::zero())?;
        for &value in values {
            BoundedTape::observe(tape, on, value);
        }
        let r = BoundedTape::sample(tape, on);
        *claim += on * (evaluate(values, r) - *claim);
        Ok(r)
    };
    let mut claim = E::zero();
    let mut address = [E::zero(); ADDRESS_BITS];
    for (r, round) in address.iter_mut().zip(&proof.address) {
        *r = bind(round, &mut claim, tape, one)?;
    }
    let read_point = proof
        .read_rounds
        .iter()
        .zip(enabled)
        .map(|(round, &on)| bind(round, &mut claim, tape, on))
        .collect::<Result<Vec<_>, _>>()?;
    let read_ports = proof.read_ports;
    let read_claim = claim;
    tape.observe(one, proof.read_state);
    for value in read_ports.into_iter().flatten() {
        tape.observe(one, value);
    }
    let exit_weight = tape.sample(one);
    claim = initial_write(&address, eta, exit_weight, initial, final_, proof.read_state);
    let write_point = proof
        .write_rounds
        .iter()
        .zip(enabled)
        .map(|(round, &on)| bind(round, &mut claim, tape, on))
        .collect::<Result<Vec<_>, _>>()?;
    let write_port = proof.write_port;
    assert_eq(
        read_claim,
        eq(&time, &read_point) * read_at(&read_ports, proof.read_state, weights),
    )?;
    assert_eq(
        claim,
        (less_than(&write_point, &read_point) + exit_weight)
            * write_port.into_iter().product::<E>(),
    )?;
    for value in write_port {
        tape.observe(one, value);
    }
    Ok(Claims::from_parts(eta, address, read_point, write_point, read_ports, write_port))
}

fn fold_row<E: AbstractField + Copy, const C: usize>(a: &[E; C], b: &[E; C], x: E) -> [E; C] {
    core::array::from_fn(|i| a[i] + (b[i] - a[i]) * x)
}

fn add<E: AbstractField + Copy, const N: usize>(mut a: [E; N], b: [E; N]) -> [E; N] {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
    a
}

fn time_rounds<
    E: AbstractField + Copy + PartialEq + Send + Sync,
    const C: usize,
    const N: usize,
>(
    mut table: Vec<[E; C]>,
    mut claim: E,
    tape: &mut impl SumcheckTranscript<E>,
    evaluate: impl Fn([E; C]) -> E + Sync,
) -> Result<(Vec<[E; N]>, Vec<E>, [E; C]), &'static str> {
    let mut rounds = Vec::new();
    let mut point = Vec::new();
    while table.len() > 1 {
        let (low, high) = table.split_at(table.len() / 2);
        let values = low
            .par_iter()
            .zip(high)
            .with_min_len(512)
            .map(|(a, b)| {
                core::array::from_fn(|i| evaluate(fold_row(a, b, E::from_canonical_usize(i))))
            })
            .reduce(|| [E::zero(); N], add);
        let r = bind_round(&values, &mut claim, tape, &mut checked)?;
        let half = table.len() / 2;
        let (low, high) = table.split_at_mut(half);
        low.par_iter_mut().zip(high).with_min_len(512).for_each(|(a, b)| {
            *a = fold_row(a, b, r);
        });
        table.truncate(half);
        rounds.push(values);
        point.push(r);
    }
    Ok((rounds, point, table[0]))
}

pub fn read_time_rounds<E: AbstractField + Copy + PartialEq + Send + Sync>(
    table: Vec<[E; READ_TABLE_COLUMNS]>,
    claim: E,
    weights: [E; READ_PORTS],
    tape: &mut impl SumcheckTranscript<E>,
) -> Result<(Vec<[E; READ_ROUND_VALUES]>, Vec<E>, [E; READ_TABLE_COLUMNS]), &'static str> {
    time_rounds(table, claim, tape, |fields| {
        let ports = read_port_factors(&fields);
        fields[0] * read_at(&ports, fields[1], weights)
    })
}

pub fn write_time_rounds<E: AbstractField + Copy + PartialEq + Send + Sync>(
    table: Vec<[E; WRITE_TABLE_COLUMNS]>,
    claim: E,
    tape: &mut impl SumcheckTranscript<E>,
) -> Result<(Vec<[E; WRITE_ROUND_VALUES]>, Vec<E>, [E; WRITE_TABLE_COLUMNS]), &'static str> {
    time_rounds(table, claim, tape, |f| f.into_iter().product())
}

pub fn checked<E: AbstractField + Copy + PartialEq>(a: E, b: E) -> Result<(), &'static str> {
    if a == b {
        Ok(())
    } else {
        Err("Twist register equation")
    }
}

pub fn prove<F: Field, E: ExtensionField<F>>(
    rows: &[Row<F>],
    initial: &[[F; WORD_LIMBS]; REGISTERS],
    final_: &[[F; WORD_LIMBS]; REGISTERS],
    tape: &mut impl SumcheckTranscript<E>,
) -> Result<(Proof<E>, Claims<E>), &'static str> {
    prove_indexed(rows.len(), |i| rows[i], initial, final_, tape)
}

/// Prove from the committed register columns and return affine openings at
/// the points selected by the read and write sumchecks.
pub fn prove_original<F: Field, E: ExtensionField<F>>(
    rows: usize,
    original: impl Fn(usize, usize) -> F + Sync,
    initial: &[[F; WORD_LIMBS]; REGISTERS],
    final_: &[[F; WORD_LIMBS]; REGISTERS],
    tape: &mut impl SumcheckTranscript<E>,
) -> Result<(Proof<E>, Claims<E>), &'static str> {
    use core::borrow::Borrow;
    let row = |i| {
        let columns: [F; MAIN_WIDTH] = core::array::from_fn(|c| original(i, c));
        let registers: &RegisterColumns<F> = columns.as_slice().borrow();
        registers.read_row()
    };
    prove_indexed(rows, row, initial, final_, tape)
}

fn prove_indexed<F: Field, E: ExtensionField<F>>(
    rows: usize,
    row: impl Fn(usize) -> Row<F> + Sync,
    initial: &[[F; WORD_LIMBS]; REGISTERS],
    final_: &[[F; WORD_LIMBS]; REGISTERS],
    tape: &mut impl SumcheckTranscript<E>,
) -> Result<(Proof<E>, Claims<E>), &'static str> {
    if !rows.is_power_of_two() {
        return Err("Twist Main height");
    }
    let height = rows.ilog2() as usize;
    let (eta, weights, time) = start(height, tape);
    let [_, w1, w2, w3] = word_weights(eta);
    let pack =
        |word: [F; WORD_LIMBS]| E::from_base(word[0]) + w1 * word[1] + w2 * word[2] + w3 * word[3];
    let time_eq = numeric_eq_table(&time);
    let last_writes = (0..rows.div_ceil(GRAIN))
        .into_par_iter()
        .map(|block| {
            let mut last = [None; REGISTERS];
            for i in block * GRAIN..((block + 1) * GRAIN).min(rows) {
                let row = row(i);
                if let Some(value) = row.write {
                    last[row.reads[2].register as usize] = Some(value);
                }
            }
            last
        })
        .collect::<Vec<_>>();
    let mut state = *initial;
    let before = last_writes
        .into_iter()
        .map(|last| {
            let before = state.map(pack);
            for (current, written) in state.iter_mut().zip(last) {
                if let Some(value) = written {
                    *current = value;
                }
            }
            before
        })
        .collect::<Vec<_>>();
    let delta = |row: &Row<F>| {
        row.write.map(|after| {
            let delta = core::array::from_fn(|i| after[i] - row.reads[2].value[i]);
            (usize::from(row.reads[2].register), pack(delta))
        })
    };
    let mut claim = E::zero();
    let mut address = Vec::with_capacity(ADDRESS_BITS);
    let mut address_rounds = [[E::zero(); 3]; ADDRESS_BITS];
    for (round, values) in address_rounds.iter_mut().enumerate() {
        let prefix = numeric_eq_table(&address);
        let half = REGISTERS >> (round + 1);
        let mask = 2 * half - 1;
        *values = time_eq
            .par_chunks(GRAIN)
            .enumerate()
            .zip(&before)
            .map(|((block, time), before)| {
                let mut projected = [E::zero(); REGISTERS];
                for (k, &value) in before.iter().enumerate() {
                    projected[k & mask] += prefix[k >> (ADDRESS_BITS - round)] * value;
                }
                let mut result = [E::zero(); 3];
                for (offset, &time) in time.iter().enumerate() {
                    let row = row(block * GRAIN + offset);
                    for (read, weight) in row.reads.iter().zip(weights) {
                        if !read.enabled {
                            continue;
                        }
                        let k = usize::from(read.register);
                        let suffix = k & (half - 1);
                        let prefix_weight = prefix[k >> (ADDRESS_BITS - round)];
                        let v0 = projected[suffix];
                        let v1 = projected[suffix + half];
                        let expected = pack(read.value);
                        let weighted = weight * time * prefix_weight;
                        let far: E = weighted * (expected + v0 - v1.double());
                        if k & half == 0 {
                            result[0] += weighted * (expected - v0);
                            result[2] -= far;
                        } else {
                            result[1] += weighted * (expected - v1);
                            result[2] += far.double();
                        }
                    }
                    if let Some((k, d)) = delta(&row) {
                        projected[k & mask] += prefix[k >> (ADDRESS_BITS - round)] * d;
                    }
                }
                result
            })
            .reduce(|| [E::zero(); 3], add);
        address.push(bind_round(values, &mut claim, tape, &mut checked)?);
    }
    let selectors = selectors(&address);
    let select = |register: u8| {
        core::array::from_fn::<_, ADDRESS_BITS, _>(|i| {
            selectors[i][usize::from((register >> (4 - i)) & 1)]
        })
    };
    let weights_address = numeric_eq_table(&address);
    let mut read_table = vec![[E::zero(); READ_TABLE_COLUMNS]; rows];
    read_table
        .par_chunks_mut(GRAIN)
        .enumerate()
        .zip(time_eq.par_chunks(GRAIN))
        .zip(&before)
        .for_each(|(((block, output), time), initial)| {
            let mut value = initial.iter().zip(&weights_address).map(|(&v, &w)| v * w).sum::<E>();
            for (offset, (fields, &time)) in output.iter_mut().zip(time).enumerate() {
                let row = row(block * GRAIN + offset);
                fields[..2].copy_from_slice(&[time, value]);
                for (port, read) in fields[2..].chunks_exact_mut(READ_FACTORS).zip(row.reads) {
                    let [bit4, bit3, bit2, bit1, bit0] = select(read.register);
                    port.copy_from_slice(&[
                        bit4 * E::from_bool(read.enabled),
                        bit3,
                        bit2,
                        bit1,
                        bit0,
                        pack(read.value),
                    ]);
                }
                if let Some((k, d)) = delta(&row) {
                    value += weights_address[k] * d;
                }
            }
        });
    let (read_rounds, read_point, read) = read_time_rounds(read_table, claim, weights, tape)?;
    let read_state = read[1];
    let read_ports = read_port_factors(&read);
    tape.observe(read_state);
    for value in read_ports.into_iter().flatten() {
        tape.observe(value);
    }
    let exit_weight = tape.sample();
    let initial_ext = initial.map(|word| word.map(E::from_base));
    let final_ext = final_.map(|word| word.map(E::from_base));
    claim = initial_write_with_weights(
        &weights_address,
        eta,
        exit_weight,
        &initial_ext,
        &final_ext,
        read_state,
    );
    let mut lt = numeric_eq_table(&read_point);
    let mut suffix = exit_weight;
    for value in lt.iter_mut().rev() {
        let weight = *value;
        *value = suffix;
        suffix += weight;
    }
    let write_table = (0..rows)
        .into_par_iter()
        .zip(lt)
        .map(|(i, lt)| {
            let row = row(i);
            let destination = row.reads[2].register;
            let [bit4, bit3, bit2, bit1, bit0] = select(destination);
            [bit4, bit3, bit2, bit1, bit0, delta(&row).map_or_else(E::zero, |(_, d)| d), lt]
        })
        .collect::<Vec<_>>();
    let (write_rounds, write_point, write) = write_time_rounds(write_table, claim, tape)?;
    let write_port: [E; WRITE_FACTORS] = write[..WRITE_FACTORS].try_into().unwrap();
    for value in write_port {
        tape.observe(value);
    }
    let proof = Proof {
        address: address_rounds,
        read_rounds,
        read_state,
        read_ports,
        write_rounds,
        write_port,
    };
    let claims = Claims::from_parts(
        eta,
        address.try_into().unwrap(),
        read_point,
        write_point,
        read_ports,
        write_port,
    );
    Ok((proof, claims))
}

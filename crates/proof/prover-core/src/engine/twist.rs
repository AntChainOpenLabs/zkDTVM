//! Sparse register-file sumchecks for an instruction-ordered Main trace.
use crate::engine::{
    global_rows::{LinearClaim, LinearFactor},
    multilinear::{eq, eq_table},
    sumcheck::{evaluate, SumcheckTranscript},
};
use derive::AlignedBorrow;
use p3_field::{AbstractField, ExtensionField, Field};
use p3_maybe_rayon::prelude::*;
use serde::{Deserialize, Serialize};

pub const ADDRESS_BITS: usize = 5;
pub const REGISTERS: usize = 1 << ADDRESS_BITS;
pub const READ_PORTS: usize = 3;
const GRAIN: usize = 1 << 14;
pub const READ_ROUND_VALUES: usize = 6;
pub const WRITE_ROUND_VALUES: usize = 7;
pub const PORT_COLUMNS: usize = size_of::<ReadColumns<u8>>();
pub const MAIN_WIDTH: usize = size_of::<RegisterColumns<u8>>();

/// Original Main columns for one read. The high group is one-hot when the
/// read is enabled and all zero otherwise. Middle and low keep implicit zeros.
#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct ReadColumns<T> {
    pub high: [T; 4],
    pub middle: [T; 3],
    pub low: T,
    pub word: [T; 2],
}

impl<T: AbstractField> ReadColumns<T> {
    pub fn enabled(&self) -> T {
        self.high.iter().cloned().sum()
    }
}

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct RegisterColumns<T> {
    /// Left operand, right operand and old destination, in that order.
    pub reads: [ReadColumns<T>; READ_PORTS],
    pub write: T,
    pub after: [T; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Cut<T> {
    pub step: [T; 2],
    pub microstep: T,
    pub words: [[T; 2]; REGISTERS],
}

impl<T: AbstractField + Copy> Cut<T> {
    pub fn digest(
        &self,
        hash: &mut impl crate::schema::manifest::tree::Hasher<T>,
    ) -> Result<crate::schema::manifest::tree::Digest<T>, &'static str> {
        use crate::protocol::hash::BlakePurpose;
        let mut input = Vec::with_capacity(5 + 2 * REGISTERS);
        input.extend([
            T::from_canonical_u16(0x5246),
            T::one(),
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
    pub value: [F; 2],
    pub enabled: bool,
}

#[derive(Clone, Copy)]
pub struct Row<F> {
    pub reads: [Operand<F>; READ_PORTS],
    /// The destination read is the old value. Writes follow all reads.
    pub write: Option<[F; 2]>,
}

impl<F: Field> RegisterColumns<F> {
    pub fn write_row(&mut self, row: Row<F>) {
        for (dst, read) in self.reads.iter_mut().zip(row.reads) {
            let [high, middle, low] = indices(read.register);
            dst.high = core::array::from_fn(|i| F::from_bool(read.enabled && high == i));
            dst.middle = core::array::from_fn(|i| F::from_bool(middle == i + 1));
            dst.low = F::from_bool(low != 0);
            dst.word = read.value;
        }
        self.write = F::from_bool(row.write.is_some());
        self.after = row.write.unwrap_or(row.reads[2].value);
    }

    pub fn read_row(&self) -> Row<F> {
        let reads = self.reads.each_ref().map(|read| {
            let selected =
                |flags: &[F; 3]| flags.iter().position(|flag| !flag.is_zero()).map_or(0, |i| i + 1);
            let high = read.high.iter().position(|flag| !flag.is_zero());
            let middle = selected(&read.middle);
            let low = usize::from(!read.low.is_zero());
            Operand {
                register: (high.unwrap_or(0) * 8 + middle * 2 + low) as u8,
                value: read.word,
                enabled: high.is_some(),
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
    pub read_ports: [[E; 4]; READ_PORTS],
    pub write_rounds: Vec<[E; WRITE_ROUND_VALUES]>,
    pub write_port: [E; 5],
}

impl<E> Proof<E> {
    pub fn owned_bytes(&self) -> usize {
        self.read_rounds.capacity() * size_of::<[E; READ_ROUND_VALUES]>()
            + self.write_rounds.capacity() * size_of::<[E; WRITE_ROUND_VALUES]>()
    }
}

/// These points and affine values must be authenticated against the original
/// Main. The high selector includes read enable. Writes keep a separate enable.
pub struct Claims<E> {
    pub eta: E,
    pub address: [E; ADDRESS_BITS],
    pub read_point: Vec<E>,
    pub write_point: Vec<E>,
    pub read_ports: [[E; 4]; READ_PORTS],
    pub write_port: [E; 5],
}

impl<E: AbstractField + Copy> Claims<E> {
    pub fn from_parts(
        eta: E,
        address: [E; ADDRESS_BITS],
        read_point: Vec<E>,
        write_point: Vec<E>,
        read_ports: [[E; 4]; READ_PORTS],
        write_port: [E; 5],
    ) -> Self {
        Self { eta, address, read_point, write_point, read_ports, write_port }
    }

    pub fn main_openings(&self, source: usize, first_column: usize) -> [LinearClaim<E>; 2] {
        let [high, middle, low] = selectors(&self.address);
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
        let one = E::one();
        let read = self
            .read_ports
            .iter()
            .enumerate()
            .flat_map(|(i, &[h, m, l, word])| {
                let base = first_column + i * PORT_COLUMNS;
                [
                    factor(
                        h,
                        zero,
                        high.iter().enumerate().map(|(i, &weight)| (base + i, weight)).collect(),
                    ),
                    selector(base + 4, &middle, m),
                    selector(base + 7, &low, l),
                    factor(word, zero, vec![(base + 8, one), (base + 9, self.eta)]),
                ]
            })
            .collect();
        let [write, h, m, l, delta] = self.write_port;
        let base = first_column + 2 * PORT_COLUMNS;
        let write_column = base + PORT_COLUMNS;
        [
            LinearClaim { source, point: self.read_point.clone(), factors: read },
            LinearClaim {
                source,
                point: self.write_point.clone(),
                factors: vec![
                    factor(write, zero, vec![(write_column, one)]),
                    selector(base + 1, &high, h),
                    selector(base + 4, &middle, m),
                    selector(base + 7, &low, l),
                    factor(
                        delta,
                        zero,
                        vec![
                            (write_column + 1, one),
                            (write_column + 2, self.eta),
                            (base + 8, -one),
                            (base + 9, -self.eta),
                        ],
                    ),
                ],
            },
        ]
    }
}

pub fn indices(register: u8) -> [usize; 3] {
    [usize::from(register >> 3), usize::from(register >> 1 & 3), usize::from(register & 1)]
}

pub fn selectors<E: AbstractField + Copy>(address: &[E]) -> [Vec<E>; 3] {
    [eq_table(&address[..2]), eq_table(&address[2..4]), eq_table(&address[4..])]
}

fn pack<F: Field, E: ExtensionField<F>>(word: [F; 2], eta: E) -> E {
    E::from_base(word[0]) + eta * E::from_base(word[1])
}

fn mix<E: AbstractField + Copy>(word: [E; 2], eta: E) -> E {
    word[0] + eta * word[1]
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

fn port<E: AbstractField + Copy>(columns: [E; 5]) -> E {
    columns[..4].iter().copied().product()
}

fn read_at<E: AbstractField + Copy>(
    values: &[[E; 4]; READ_PORTS],
    state: E,
    weights: [E; READ_PORTS],
) -> E {
    values
        .iter()
        .zip(weights)
        .map(|(&[high, middle, low, word], weight)| weight * high * middle * low * (word - state))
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
    tape.observe(E::from_canonical_u32(0x545749));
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
    initial: &[[E; 2]; REGISTERS],
    final_: &[[E; 2]; REGISTERS],
    read_state: E,
) -> E {
    let eq = eq_table(address);
    let initial = initial.iter().zip(&eq).map(|(&v, &w)| w * mix(v, eta)).sum::<E>();
    let final_ = final_.iter().zip(eq).map(|(&v, w)| w * mix(v, eta)).sum::<E>();
    read_state - initial + exit_weight * (final_ - initial)
}

pub fn replay<E: AbstractField + Copy>(
    height: usize,
    proof: &Proof<E>,
    initial: &[[E; 2]; REGISTERS],
    final_: &[[E; 2]; REGISTERS],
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
    initial: &[[E; 2]; REGISTERS],
    final_: &[[E; 2]; REGISTERS],
    tape: &mut impl BoundedTape<E>,
    mut assert_eq: impl FnMut(E, E) -> Result<(), &'static str>,
) -> Result<Claims<E>, &'static str> {
    if proof.read_rounds.len() != enabled.len() || proof.write_rounds.len() != enabled.len() {
        return Err("Twist bounded round inventory");
    }
    let one = E::one();
    tape.observe(one, E::from_canonical_u32(0x545749));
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
        (less_than(&write_point, &read_point) + exit_weight) * port(write_port) * write_port[4],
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
    table: Vec<[E; 14]>,
    claim: E,
    weights: [E; READ_PORTS],
    tape: &mut impl SumcheckTranscript<E>,
) -> Result<(Vec<[E; READ_ROUND_VALUES]>, Vec<E>, [E; 14]), &'static str> {
    time_rounds(table, claim, tape, |f| {
        let ports = core::array::from_fn(|i| f[2 + 4 * i..6 + 4 * i].try_into().unwrap());
        f[0] * read_at(&ports, f[1], weights)
    })
}

pub fn write_time_rounds<E: AbstractField + Copy + PartialEq + Send + Sync>(
    table: Vec<[E; 6]>,
    claim: E,
    tape: &mut impl SumcheckTranscript<E>,
) -> Result<(Vec<[E; WRITE_ROUND_VALUES]>, Vec<E>, [E; 6]), &'static str> {
    time_rounds(table, claim, tape, |f| port(f[..5].try_into().unwrap()) * f[4] * f[5])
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
    initial: &[[F; 2]; REGISTERS],
    final_: &[[F; 2]; REGISTERS],
    tape: &mut impl SumcheckTranscript<E>,
) -> Result<(Proof<E>, Claims<E>), &'static str> {
    prove_indexed(rows.len(), |i| rows[i], initial, final_, tape)
}

/// Prove from the committed register columns and return affine openings at
/// the points selected by the read and write sumchecks.
pub fn prove_original<F: Field, E: ExtensionField<F>>(
    rows: usize,
    original: impl Fn(usize, usize) -> F + Sync,
    initial: &[[F; 2]; REGISTERS],
    final_: &[[F; 2]; REGISTERS],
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
    initial: &[[F; 2]; REGISTERS],
    final_: &[[F; 2]; REGISTERS],
    tape: &mut impl SumcheckTranscript<E>,
) -> Result<(Proof<E>, Claims<E>), &'static str> {
    if !rows.is_power_of_two() {
        return Err("Twist Main height");
    }
    let height = rows.ilog2() as usize;
    let (eta, weights, time) = start(height, tape);
    let time_eq = eq_table(&time);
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
            let before = state.map(|word| pack(word, eta));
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
            (usize::from(row.reads[2].register), pack(after, eta) - pack(row.reads[2].value, eta))
        })
    };
    let mut claim = E::zero();
    let mut address = Vec::with_capacity(ADDRESS_BITS);
    let mut address_rounds = [[E::zero(); 3]; ADDRESS_BITS];
    for (round, values) in address_rounds.iter_mut().enumerate() {
        let prefix = eq_table(&address);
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
                        let expected = pack(read.value, eta);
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
    let select = |k| {
        let index = indices(k);
        core::array::from_fn::<_, 3, _>(|i| selectors[i][index[i]])
    };
    let weights_address = eq_table(&address);
    let mut read_table = vec![[E::zero(); 14]; rows];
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
                for (fields, read) in fields[2..].chunks_exact_mut(4).zip(row.reads) {
                    let [high, middle, low] = select(read.register);
                    fields.copy_from_slice(&[
                        high * E::from_bool(read.enabled),
                        middle,
                        low,
                        pack(read.value, eta),
                    ]);
                }
                if let Some((k, d)) = delta(&row) {
                    value += weights_address[k] * d;
                }
            }
        });
    let read_ports = |fields: &[E; 14]| {
        core::array::from_fn(|i| fields[2 + 4 * i..6 + 4 * i].try_into().unwrap())
    };
    let (read_rounds, read_point, read) = read_time_rounds(read_table, claim, weights, tape)?;
    let read_state = read[1];
    let read_ports = read_ports(&read);
    tape.observe(read_state);
    for value in read_ports.into_iter().flatten() {
        tape.observe(value);
    }
    let exit_weight = tape.sample();
    let initial_ext = initial.map(|word| word.map(E::from_base));
    let final_ext = final_.map(|word| word.map(E::from_base));
    claim = initial_write(&address, eta, exit_weight, &initial_ext, &final_ext, read_state);
    let mut lt = eq_table(&read_point);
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
            let k = row.reads[2].register;
            let [a, b, c] = select(if row.reads[2].enabled { k } else { k & 7 });
            [
                E::from_bool(row.write.is_some()),
                a,
                b,
                c,
                delta(&row).map_or_else(E::zero, |(_, d)| d),
                lt,
            ]
        })
        .collect::<Vec<_>>();
    let (write_rounds, write_point, write) = write_time_rounds(write_table, claim, tape)?;
    let write_port: [E; 5] = write[..5].try_into().unwrap();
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

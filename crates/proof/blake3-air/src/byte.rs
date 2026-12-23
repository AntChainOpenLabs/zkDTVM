//! Byte compression with fused XOR/range/rotation projections.
//! The enclosing machine supplies three distinct interaction domains and the
//! authenticated XOR table. Padding executes a legal compression and consumes
//! its internal lookups; only the enclosing compression I/O may be inactive.
use crate::G_INDICES;
use core::array;
use p3_air::BaseAir;
use p3_field::{AbstractField, Field, PrimeField32};
use p3_matrix::{dense::RowMajorMatrix, Matrix};
use prover_core::{
    ir::air::{ByteOpcode, NativeAir, NativeAirBuilder, RowColumn},
    InteractionKind,
};

/// The enclosing registry owns the interaction kind and the three schema IDs.
/// Schema ID is the first payload value, never substituted for the kind.
#[derive(Debug, Clone, Copy)]
pub struct XorByteBuses {
    pub kind: u32,
    pub indices: [u32; 3],
}
fn xor_address<const PROJECTION: usize>(values: &[u32]) -> Option<usize> {
    if values.len() != if PROJECTION == 0 { 3 } else { 4 } {
        return None;
    }
    let (a, b, z) = (values[0], values[1], values[2]);
    if a > 255 || b > 255 || z != a ^ b {
        return None;
    }
    if PROJECTION != 0 && values[3] != z & if PROJECTION == 1 { 15 } else { 127 } {
        return None;
    }
    Some(((a as usize) * 256 + b as usize) * 3 + PROJECTION)
}

impl XorByteBuses {
    pub fn provider(&self) -> prover_core::ir::air::FiniteLookupProvider {
        prover_core::ir::air::FiniteLookupProvider {
            namespaces: self
                .indices
                .map(|schema| prover_core::ir::air::FiniteLookupNamespace {
                    kind: self.kind,
                    schema,
                })
                .to_vec(),
            entries: XOR_ENTRIES * 3,
        }
    }

    pub fn retain<AB: NativeAirBuilder>(
        &self,
        builder: &mut AB,
        projection: usize,
        values: &[AB::VarMaybeExt],
    ) {
        if builder.uses_request_byte() {
            let [a, b, z] = [&values[0], &values[1], &values[2]];
            let (op, high, low) = match projection {
                0 => (ByteOpcode::XOR, z.clone(), AB::zero_maybe()),
                n => {
                    let (op, bits) = if n == 1 {
                        (ByteOpcode::XorSplit4, 4)
                    } else {
                        (ByteOpcode::XorSplit7, 7)
                    };
                    let low = values[3].clone();
                    let high =
                        (z.clone() - low.clone()) * AB::F::from_canonical_u32(1 << bits).inverse();
                    (op, high, low)
                }
            };
            builder.retain_precomputed(builder.lookup_denominator(
                AB::F::from_canonical_u8(InteractionKind::Byte as u8).into(),
                [op.as_field::<AB::F>().into(), high, low, a.clone(), b.clone()],
            ));
            return;
        }
        let address = [xor_address::<0>, xor_address::<1>, xor_address::<2>][projection];
        builder.retain_mapped_finite_lookup(
            prover_core::ir::air::FiniteLookupNamespace {
                kind: self.kind,
                schema: self.indices[projection],
            },
            values,
            address,
            prover_core::ir::air::FiniteLookupMapping { projection: projection as u8 },
        );
    }
}

pub(crate) type Bytes<T> = [T; 4];
#[repr(C)]
#[derive(Debug, Clone)]
pub struct SplitWord<T> {
    pub xor: Bytes<T>,
    pub low: Bytes<T>,
}
#[repr(C)]
#[derive(Debug, Clone)]
pub struct ByteGCols<T> {
    pub a_mid: Bytes<T>,
    pub d_mid: Bytes<T>,
    pub c_mid: Bytes<T>,
    pub b_mid: SplitWord<T>,
    pub a_out: Bytes<T>,
    pub d_out: Bytes<T>,
    pub c_out: Bytes<T>,
    pub b_out: SplitWord<T>,
}
pub(crate) struct Evaluator<'a, AB: NativeAirBuilder> {
    pub(crate) builder: &'a mut AB,
    pub(crate) buses: XorByteBuses,
    pub(crate) carries: Vec<AB::VarMaybeExt>,
    pub(crate) limb_inverse: AB::F,
}
impl<AB: NativeAirBuilder> Evaluator<'_, AB> {
    pub(crate) fn xor(
        &mut self,
        lhs: &Bytes<AB::VarMaybeExt>,
        rhs: &Bytes<AB::VarMaybeExt>,
        output: &Bytes<AB::VarMaybeExt>,
        split: Option<(&Bytes<AB::VarMaybeExt>, usize)>,
    ) {
        let domain = split.map_or(0, |(_, bits)| if bits == 4 { 1 } else { 2 });
        for j in 0..4 {
            let values = [
                lhs[j].clone(),
                rhs[j].clone(),
                output[j].clone(),
                split.map_or_else(AB::zero_maybe, |(low, _)| low[j].clone()),
            ];
            self.buses.retain(self.builder, domain, &values[..if split.is_some() { 4 } else { 3 }]);
        }
    }
    fn add<const N: usize>(
        &mut self,
        output: &Bytes<AB::VarMaybeExt>,
        inputs: [&Bytes<AB::VarMaybeExt>; N],
    ) {
        self.add_limbs(output, inputs.map(|word| [pack(word, 0), pack(word, 1)]));
    }
    fn add_message(
        &mut self,
        output: &Bytes<AB::VarMaybeExt>,
        a: &Bytes<AB::VarMaybeExt>,
        b: &Bytes<AB::VarMaybeExt>,
        message: &[AB::VarMaybeExt; 2],
    ) {
        self.add_limbs(
            output,
            [[pack(a, 0), pack(a, 1)], [pack(b, 0), pack(b, 1)], message.clone()],
        );
    }
    fn add_limbs<const N: usize>(
        &mut self,
        output: &Bytes<AB::VarMaybeExt>,
        inputs: [[AB::VarMaybeExt; 2]; N],
    ) {
        let mut carry = AB::zero_maybe();
        for limb in 0..2 {
            let sum = inputs.iter().fold(carry, |sum, word| sum + word[limb].clone());
            carry = (sum - pack(output, limb)) * self.limb_inverse;
            self.carries.push(carry.clone());
        }
    }
}
pub(crate) fn pack<T: AbstractField>(word: &Bytes<T>, limb: usize) -> T {
    word[2 * limb].clone() + word[2 * limb + 1].clone() * T::from_canonical_u32(256)
}
fn rotate_bytes<T: Clone>(word: &Bytes<T>, bytes: usize) -> Bytes<T> {
    array::from_fn(|j| word[(j + bytes) % 4].clone())
}
fn split_rotate<T: AbstractField>(
    word: &SplitWord<T>,
    bytes: usize,
    bits: usize,
    inv: T,
) -> Bytes<T> {
    array::from_fn(|j| {
        let index = (j + bytes) % 4;
        (word.xor[index].clone() - word.low[index].clone()) * inv.clone()
            + word.low[(index + 1) % 4].clone() * T::from_canonical_usize(1 << (8 - bits))
    })
}
pub(crate) fn project_rounds<AB: NativeAirBuilder>(
    e: &mut Evaluator<'_, AB>,
    state: &mut [Bytes<AB::VarMaybeExt>; 16],
    rounds: &[[ByteGCols<AB::VarMaybeExt>; 8]],
    initial_a: Option<&[[AB::VarMaybeExt; 2]; 4]>,
    message: impl Fn(usize, usize) -> [AB::VarMaybeExt; 2],
) {
    let inv4 = AB::VarMaybeExt::from(AB::F::from_canonical_u32(16).inverse());
    let inv7 = AB::VarMaybeExt::from(AB::F::from_canonical_u32(128).inverse());
    for (r, round) in rounds.iter().enumerate() {
        for (g, [a, b, c, d]) in G_INDICES.into_iter().enumerate() {
            let q = &round[g];
            if let Some(initial) = initial_a.filter(|_| r == 0 && g < 4) {
                // These initial words are only read as addition limbs before
                // being overwritten. BLAKE3 needs no byte decomposition here.
                e.add_limbs(
                    &q.a_mid,
                    [
                        initial[g].clone(),
                        [pack(&state[b], 0), pack(&state[b], 1)],
                        message(r, 2 * g),
                    ],
                );
            } else {
                e.add_message(&q.a_mid, &state[a], &state[b], &message(r, 2 * g));
            }
            e.xor(&state[d], &q.a_mid, &q.d_mid, None);
            let d_mid = rotate_bytes(&q.d_mid, 2);
            e.add(&q.c_mid, [&state[c], &d_mid]);
            e.xor(&state[b], &q.c_mid, &q.b_mid.xor, Some((&q.b_mid.low, 4)));
            let b_mid = split_rotate(&q.b_mid, 1, 4, inv4.clone());
            e.add_message(&q.a_out, &q.a_mid, &b_mid, &message(r, 2 * g + 1));
            e.xor(&d_mid, &q.a_out, &q.d_out, None);
            let d_out = rotate_bytes(&q.d_out, 1);
            e.add(&q.c_out, [&q.c_mid, &d_out]);
            e.xor(&b_mid, &q.c_out, &q.b_out.xor, Some((&q.b_out.low, 7)));
            state[a] = q.a_out.clone();
            state[b] = split_rotate(&q.b_out, 0, 7, inv7.clone());
            state[c] = q.c_out.clone();
            state[d] = d_out;
        }
    }
}
pub(crate) fn bytes<F: Field>(word: u32) -> Bytes<F> {
    word.to_le_bytes().map(F::from_canonical_u8)
}
fn split<F: Field>(word: u32, bits: u32) -> SplitWord<F> {
    SplitWord {
        xor: bytes(word),
        low: word.to_le_bytes().map(|b| F::from_canonical_u8(b & ((1 << bits) - 1))),
    }
}
pub(crate) fn populate_rounds<F: Field>(
    rounds: &mut [[ByteGCols<F>; 8]],
    v: &mut [u32; 16],
    message: &[u32; 16],
    schedule: &[[usize; 16]],
    record: &mut impl FnMut(u32, u32, usize),
) {
    for (round, sigma) in rounds.iter_mut().zip(schedule) {
        for (g, [a, b, c, d]) in G_INDICES.into_iter().enumerate() {
            let q = &mut round[g];
            v[a] = v[a].wrapping_add(v[b]).wrapping_add(message[sigma[2 * g]]);
            q.a_mid = bytes(v[a]);
            record(v[d], v[a], 0);
            let z = v[d] ^ v[a];
            q.d_mid = bytes(z);
            v[d] = z.rotate_right(16);
            v[c] = v[c].wrapping_add(v[d]);
            q.c_mid = bytes(v[c]);
            record(v[b], v[c], 1);
            let z = v[b] ^ v[c];
            q.b_mid = split(z, 4);
            v[b] = z.rotate_right(12);
            v[a] = v[a].wrapping_add(v[b]).wrapping_add(message[sigma[2 * g + 1]]);
            q.a_out = bytes(v[a]);
            record(v[d], v[a], 0);
            let z = v[d] ^ v[a];
            q.d_out = bytes(z);
            v[d] = z.rotate_right(8);
            v[c] = v[c].wrapping_add(v[d]);
            q.c_out = bytes(v[c]);
            record(v[b], v[c], 2);
            let z = v[b] ^ v[c];
            q.b_out = split(z, 7);
            v[b] = z.rotate_right(7);
        }
    }
}

/// Authenticated dense XOR table. The five fixed columns are (a,b,a^b,lo4,lo7);
/// main columns are independent multiplicities for the three projections.
const XOR_ENTRIES: usize = 1 << 16;
pub const XOR_TABLE_LANES: usize = 8;
pub const XOR_TABLE_WIDTH: usize = 3 * XOR_TABLE_LANES;
pub const XOR_TABLE_PREP_WIDTH: usize = 5 * XOR_TABLE_LANES;
pub const XOR_TABLE_HEIGHT: usize = XOR_ENTRIES / XOR_TABLE_LANES;

#[derive(Debug, Clone, Copy)]
pub struct XorByteTableAir {
    pub xor_buses: XorByteBuses,
}
impl<F: Field> BaseAir<F> for XorByteTableAir {
    fn width(&self) -> usize {
        XOR_TABLE_WIDTH
    }
}
impl<AB: NativeAirBuilder> NativeAir<AB> for XorByteTableAir {
    fn finite_lookup_provider(&self) -> Option<prover_core::ir::air::FiniteLookupProvider> {
        Some(self.xor_buses.provider())
    }
    fn width(&self) -> usize {
        XOR_TABLE_WIDTH
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        5
    }
    fn build(&self, builder: &mut AB) {
        {
            let fixed = builder.preprocessed().to_vec();
            for entry in fixed.chunks_exact(5) {
                for projection in 0..3 {
                    let mut values = entry[..3].to_vec();
                    if projection != 0 {
                        values.push(entry[projection + 2].clone());
                    }
                    self.xor_buses.retain(builder, projection, &values);
                }
            }
        }
        {
            let reserved = builder.project_columns((0..XOR_TABLE_WIDTH).map(RowColumn::Main));
            let row = reserved.row_slice(0);
            for multiplicity in row.iter() {
                builder.send(multiplicity.clone());
            }
        }
    }
}

pub fn xor_fixed_trace<F: Field>() -> RowMajorMatrix<F> {
    let mut values = Vec::with_capacity(XOR_TABLE_HEIGHT * XOR_TABLE_PREP_WIDTH);
    for a in 0..=255u8 {
        for b in 0..=255u8 {
            let z = a ^ b;
            values.extend([a, b, z, z & 15, z & 127].map(F::from_canonical_u8));
        }
    }
    RowMajorMatrix::new(values, XOR_TABLE_PREP_WIDTH)
}

/// Counts include all logical rows, including compression padding. The surrounding
/// recursive proof charges the XOR sites of every active source to its local
/// lookup budget. A bin must also remain canonical until it becomes a field value.
pub struct XorByteCounts {
    counts: Vec<[u32; 3]>,
}
impl Default for XorByteCounts {
    fn default() -> Self {
        Self { counts: vec![[0; 3]; XOR_ENTRIES] }
    }
}
impl XorByteCounts {
    pub fn merge(&mut self, other: Self) {
        for (into, from) in self.counts.iter_mut().zip(other.counts) {
            for (into, from) in into.iter_mut().zip(from) {
                Self::add(into, from);
            }
        }
    }
    pub fn record(&mut self, a: u8, b: u8, projection: usize) {
        self.record_count(a, b, projection, 1);
    }
    pub fn record_count(&mut self, a: u8, b: u8, projection: usize, amount: u32) {
        let count = &mut self.counts[usize::from(a) * 256 + usize::from(b)][projection];
        Self::add(count, amount);
    }
    fn add(count: &mut u32, amount: u32) {
        use prover_core::protocol::Val;
        *count = count
            .checked_add(amount)
            .filter(|&n| n < Val::ORDER_U32)
            .expect("XOR multiplicity exceeds the field capacity");
    }
    pub fn visit(&self, mut visit: impl FnMut(u8, u8, usize, usize)) {
        for (row, counts) in self.counts.iter().enumerate() {
            for (projection, &count) in counts.iter().enumerate() {
                if count != 0 {
                    visit((row >> 8) as u8, row as u8, projection, count as usize);
                }
            }
        }
    }
    pub fn native_counts(&self) -> &[u32] {
        self.counts.as_flattened()
    }
    pub fn trace<F: PrimeField32>(&self) -> RowMajorMatrix<F> {
        RowMajorMatrix::new(
            self.native_counts().iter().copied().map(F::from_canonical_u32).collect(),
            XOR_TABLE_WIDTH,
        )
    }
}

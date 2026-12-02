use super::*;
use crate::chips::RecursionAirRows;
use ::protocol::chip::{ChipIdentity, StaticChip};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArithmeticAir {
    Affine,
    Multiply,
    ScaleBase,
    BaseMul,
    BaseExtMul,
    BaseAffine,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ArithmeticRows {
    pub affine: Vec<[EF; 2]>,
    pub multiply: Vec<[EF; 3]>,
    pub scale_base: Vec<[EF; 2]>,
    pub base_mul: Vec<[F; 3]>,
    pub base_ext_mul: Vec<[F; 11]>,
    pub base_affine: Vec<[F; 2]>,
}
impl ArithmeticRows {
    pub fn is_empty(&self) -> bool {
        ArithmeticAir::ALL.iter().all(|a| a.count_rows(self) == 0)
    }
    pub fn owned_bytes(&self) -> usize {
        self.affine.capacity() * std::mem::size_of::<[EF; 2]>()
            + self.multiply.capacity() * std::mem::size_of::<[EF; 3]>()
            + self.scale_base.capacity() * std::mem::size_of::<[EF; 2]>()
            + self.base_mul.capacity() * std::mem::size_of::<[F; 3]>()
            + self.base_ext_mul.capacity() * std::mem::size_of::<[F; 11]>()
            + self.base_affine.capacity() * std::mem::size_of::<[F; 2]>()
    }
}

impl ArithmeticAir {
    pub const ALL: [Self; 6] = [
        Self::Affine,
        Self::Multiply,
        Self::ScaleBase,
        Self::BaseMul,
        Self::BaseExtMul,
        Self::BaseAffine,
    ];

    pub const fn family(gate: &Gate) -> Self {
        match gate.operation {
            Operation::Multiply(..) => Self::Multiply,
            Operation::ScaleBase(..) => Self::ScaleBase,
            Operation::BaseMul(..) | Operation::AssertBaseProductZero(..) => Self::BaseMul,
            Operation::BaseExtMul(..) => Self::BaseExtMul,
            _ if gate.base => Self::BaseAffine,
            _ => Self::Affine,
        }
    }
    pub const fn lanes(self) -> usize {
        match self {
            Self::Affine | Self::BaseMul | Self::ScaleBase | Self::BaseAffine => 8,
            Self::Multiply | Self::BaseExtMul => 4,
        }
    }
    const fn main_lane(self) -> usize {
        match self {
            Self::Affine | Self::ScaleBase => 10,
            Self::Multiply => 15,
            Self::BaseMul => 3,
            Self::BaseExtMul => 11,
            Self::BaseAffine => 2,
        }
    }
    const fn prep_lane(self) -> usize {
        match self {
            Self::Affine => 13,
            Self::ScaleBase => 5,
            Self::BaseAffine => 9,
            Self::BaseMul => 7,
            _ => 6,
        }
    }
    const fn ports(self) -> usize {
        if matches!(self, Self::ScaleBase) {
            2
        } else {
            3
        }
    }
    pub fn height(self, count: usize) -> usize {
        count.div_ceil(self.lanes()).max(2).next_power_of_two()
    }
    pub fn count(self, p: &Program) -> usize {
        p.constrained_gates().filter(|(_, g)| Self::family(g) == self).count()
    }
    fn count_rows(self, rows: &ArithmeticRows) -> usize {
        match self {
            Self::Affine => rows.affine.len(),
            Self::Multiply => rows.multiply.len(),
            Self::ScaleBase => rows.scale_base.len(),
            Self::BaseMul => rows.base_mul.len(),
            Self::BaseExtMul => rows.base_ext_mul.len(),
            Self::BaseAffine => rows.base_affine.len(),
        }
    }
}

impl BaseAir<F> for ArithmeticAir {
    fn width(&self) -> usize {
        self.main_lane() * self.lanes()
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for ArithmeticAir {
    fn width(&self) -> usize {
        BaseAir::<F>::width(self)
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        VERIFIER_WIRE_SCHEMA.required_max_beta_power_floor()
    }
    fn build(&self, b: &mut AB) {
        {
            let p = b.preprocessed().to_vec();
            let m = b.main().to_vec();
            let wire = RecursionNativeAirBus::new(VERIFIER_WIRE_SCHEMA);
            for (p, m) in p.chunks_exact(self.prep_lane()).zip(m.chunks_exact(self.main_lane())) {
                for j in 0..self.ports() {
                    let limbs = (0..5).map(|i| match self {
                        Self::Affine if j == 2 => {
                            m[i].clone() + m[5 + i].clone() + p[6 + i].clone()
                        }
                        Self::BaseAffine => match (i, j) {
                            (0, 2) => m[0].clone() + m[1].clone() + p[6].clone(),
                            (0, _) => m[j].clone(),
                            _ => AB::zero_maybe(),
                        },
                        Self::BaseMul => {
                            if i == 0 {
                                m[j].clone()
                            } else {
                                AB::zero_maybe()
                            }
                        }
                        Self::BaseExtMul if j == 0 => {
                            if i == 0 {
                                m[0].clone()
                            } else {
                                AB::zero_maybe()
                            }
                        }
                        Self::BaseExtMul => m[1 + 5 * (j - 1) + i].clone(),
                        _ => m[5 * j + i].clone(),
                    });
                    let d = wire.denominator(b, core::iter::once(p[j].clone()).chain(limbs));
                    b.retain_precomputed(d);
                }
            }
        }
        {
            let matrix = b.project_columns({
                (0..self.prep_lane() * self.lanes())
                    .map(RowColumn::Prep)
                    .chain((0..BaseAir::<F>::width(self)).map(RowColumn::Main))
            });
            let row = matrix.row_slice(0);
            for p in row[..self.prep_lane() * self.lanes()].chunks_exact(self.prep_lane()) {
                let ports = self.ports();
                for m in &p[ports..2 * ports] {
                    b.send(m.clone());
                }
            }
        }
        {
            let matrix = b.project_columns({
                (0..self.prep_lane() * self.lanes())
                    .map(RowColumn::Prep)
                    .chain((0..BaseAir::<F>::width(self)).map(RowColumn::Main))
            });
            let row = matrix.row_slice(0);
            let (p, m) = row.split_at(self.prep_lane() * self.lanes());
            for (p, m) in p.chunks_exact(self.prep_lane()).zip(m.chunks_exact(self.main_lane())) {
                match self {
                    Self::Affine => {
                        for i in 0..5 {
                            b.assert_zero(
                                p[11].clone() * m[i].clone() + p[12].clone() * m[i + 5].clone(),
                            );
                        }
                    }
                    Self::BaseAffine => {
                        b.assert_zero(p[7].clone() * m[0].clone() + p[8].clone() * m[1].clone())
                    }
                    Self::Multiply => {
                        let a = core::array::from_fn(|i| m[i].clone());
                        let rhs = core::array::from_fn(|i| m[5 + i].clone());
                        let mut product = core::array::from_fn(|_| AB::zero_maybe());
                        p3_field::extension::trinomial_quintic_mul(&a, &rhs, &mut product);
                        for (o, v) in m[10..15].iter().zip(product) {
                            b.assert_zero(o.clone() - v);
                        }
                    }
                    Self::ScaleBase => {
                        for i in 0..5 {
                            b.assert_zero(m[5 + i].clone() - p[4].clone() * m[i].clone());
                        }
                    }
                    Self::BaseMul => {
                        b.assert_zero(m[2].clone() - m[0].clone() * m[1].clone());
                        b.assert_zero(p[6].clone() * m[2].clone());
                    }
                    Self::BaseExtMul => {
                        for i in 0..5 {
                            b.assert_zero(m[6 + i].clone() - m[0].clone() * m[1 + i].clone());
                        }
                    }
                }
            }
        }
    }
}

impl AirSchema<F> for ArithmeticAir {
    fn identity(&self) -> ChipIdentity {
        match self {
            Self::Affine => ChipIdentity::Static(StaticChip::CircuitAffine),
            Self::Multiply => ChipIdentity::Static(StaticChip::CircuitMultiply),
            Self::ScaleBase => ChipIdentity::Static(StaticChip::CircuitScaleBase),
            Self::BaseMul => ChipIdentity::Static(StaticChip::CircuitBaseMul),
            Self::BaseExtMul => ChipIdentity::Static(StaticChip::CircuitBaseExtMul),
            Self::BaseAffine => ChipIdentity::Static(StaticChip::CircuitBaseAffine),
        }
    }
    fn preprocessed_width(&self) -> usize {
        self.prep_lane() * self.lanes()
    }
}

impl RecursionAirRows for ArithmeticAir {
    fn included(&self, r: &VerifierRecord) -> bool {
        self.count_rows(&r.arithmetic) != 0
    }

    fn num_rows(&self, r: &VerifierRecord) -> Option<usize> {
        Some(self.height(self.count_rows(&r.arithmetic)))
    }

    fn preprocessed_num_rows(&self, p: &VerifierProgram, _: usize) -> Option<usize> {
        Some(self.height(self.count(p.arithmetic())))
    }

    fn generate_preprocessed_trace(&self, p: &VerifierProgram) -> Option<CompressedMatrix<F>> {
        let program = p.arithmetic();
        let count = self.count(program);
        let width = self.preprocessed_width();
        let mut values = vec![F::zero(); count.div_ceil(self.lanes()) * width];
        for (row, (i, g)) in values
            .chunks_exact_mut(self.prep_lane())
            .zip(program.constrained_gates().filter(|(_, g)| Self::family(g) == *self))
        {
            let out = (i, f(g.uses as usize));
            let recv = |i| (i, -F::one());
            let unused = (0, F::zero());
            let ports = match g.operation {
                Operation::Add(a, b)
                | Operation::Multiply(a, b)
                | Operation::BaseMul(a, b)
                | Operation::BaseExtMul(a, b) => [recv(a), recv(b), out],
                Operation::ScaleBase(a, k) => {
                    let Operation::Constant(c) = program.gates[k].operation else { unreachable!() };
                    let limbs: &[F] = c.as_base_slice();
                    row[4] = limbs[0];
                    [recv(a), out, unused]
                }
                Operation::Sub(a, b) => [recv(b), out, recv(a)],
                Operation::Input => [out, unused, unused],
                Operation::BaseInput => [out, unused, unused],
                Operation::Constant(c) => {
                    let limbs: &[F] = c.as_base_slice();
                    if *self == Self::BaseAffine {
                        row[6] = limbs[0];
                    } else {
                        row[6..11].copy_from_slice(limbs);
                    }
                    row[self.prep_lane() - 2..].fill(F::one());
                    [unused, unused, out]
                }
                Operation::AssertZero(a) => {
                    row[self.prep_lane() - 2..].fill(F::one());
                    [unused, unused, recv(a)]
                }
                Operation::AssertSumZero(a, b) => {
                    row[self.prep_lane() - 2..].fill(F::one());
                    [recv(a), recv(b), unused]
                }
                Operation::AssertEqual(a, b) => {
                    row[self.prep_lane() - 1] = F::one();
                    [recv(a), unused, recv(b)]
                }
                Operation::AssertBaseProductZero(a, b) => {
                    row[6] = F::one();
                    [recv(a), recv(b), unused]
                }
            };
            for (j, (id, m)) in ports.into_iter().take(self.ports()).enumerate() {
                row[j] = f(id);
                row[self.ports() + j] = m;
            }
        }
        Some(CompressedMatrix::new(
            RowMajorMatrix::new(values, width),
            PaddingRow::Zero { width },
            self.height(count),
        ))
    }

    fn generate_trace(&self, r: &VerifierRecord) -> CompressedMatrix<F> {
        let count = self.count_rows(&r.arithmetic);
        let width = BaseAir::<F>::width(self);
        let mut values = Vec::with_capacity(count.div_ceil(self.lanes()) * width);
        let mut push = |v: &EF| values.extend_from_slice(v.as_base_slice());
        match self {
            Self::Affine => r.arithmetic.affine.iter().flatten().for_each(&mut push),
            Self::Multiply => r.arithmetic.multiply.iter().flatten().for_each(&mut push),
            Self::ScaleBase => r.arithmetic.scale_base.iter().flatten().for_each(&mut push),
            Self::BaseMul => values.extend(r.arithmetic.base_mul.iter().flatten().copied()),
            Self::BaseExtMul => values.extend(r.arithmetic.base_ext_mul.iter().flatten().copied()),
            Self::BaseAffine => values.extend(r.arithmetic.base_affine.iter().flatten().copied()),
        }
        values.resize(count.div_ceil(self.lanes()) * width, F::zero());
        CompressedMatrix::new(
            RowMajorMatrix::new(values, width),
            PaddingRow::Zero { width },
            self.height(count),
        )
    }
}
pub(crate) struct RecordPrefix {
    data: VerifierRecord,
    wires: usize,
    bindings: usize,
}

impl Program {
    pub fn record(&self, witness: &Witness) -> VerifierRecord {
        assert_eq!(self.gates.len(), witness.values.len(), "witness/program length");
        self.record_prefix().finish(self, witness)
    }

    pub(crate) fn record_prefix(&self) -> RecordPrefix {
        let [affine, multiply, scale_base, base_mul, base_ext_mul, base_affine] =
            self.arithmetic_counts();
        let arithmetic = ArithmeticRows {
            affine: Vec::with_capacity(affine),
            multiply: Vec::with_capacity(multiply),
            scale_base: Vec::with_capacity(scale_base),
            base_mul: Vec::with_capacity(base_mul),
            base_ext_mul: Vec::with_capacity(base_ext_mul),
            base_affine: Vec::with_capacity(base_affine),
        };
        RecordPrefix {
            data: VerifierRecord { arithmetic, ..Default::default() },
            wires: 0,
            bindings: 0,
        }
    }
}

impl RecordPrefix {
    pub(crate) fn finish(mut self, program: &Program, witness: &Witness) -> VerifierRecord {
        self.advance(program, &witness.values, program.bindings.len());
        self.data
    }

    pub(crate) fn advance(&mut self, program: &Program, v: &[EF], bindings: usize) {
        let base = |value: EF| {
            let limbs: &[F] = value.as_base_slice();
            assert!(limbs[1..].iter().all(|limb| limb.is_zero()), "binding value is not base");
            limbs[0]
        };
        let arithmetic = &mut self.data.arithmetic;
        let output = &mut self.data.bindings;
        let first = self.wires;
        let new_bindings = &program.bindings[self.bindings..bindings];
        let gates = &program.gates[first..v.len()];
        p3_maybe_rayon::prelude::join(
            || {
                for (offset, g) in gates.iter().enumerate().filter(|(_, g)| g.constrained()) {
                    let i = first + offset;
                    let pair = match g.operation {
                        Operation::Multiply(a, b) => {
                            arithmetic.multiply.push([v[a], v[b], v[i]]);
                            continue;
                        }
                        Operation::ScaleBase(a, _) => {
                            arithmetic.scale_base.push([v[a], v[i]]);
                            continue;
                        }
                        Operation::BaseMul(a, b) => {
                            arithmetic.base_mul.push([base(v[a]), base(v[b]), base(v[i])]);
                            continue;
                        }
                        Operation::AssertBaseProductZero(a, b) => {
                            arithmetic.base_mul.push([base(v[a]), base(v[b]), F::zero()]);
                            continue;
                        }
                        Operation::BaseExtMul(a, b) => {
                            let mut row = [F::zero(); 11];
                            row[0] = base(v[a]);
                            row[1..6].copy_from_slice(v[b].as_base_slice());
                            row[6..11].copy_from_slice(v[i].as_base_slice());
                            arithmetic.base_ext_mul.push(row);
                            continue;
                        }
                        Operation::Add(a, b) => [v[a], v[b]],
                        Operation::Sub(_, b) => [v[b], v[i]],
                        Operation::Input | Operation::BaseInput => [v[i], EF::zero()],
                        Operation::Constant(k) => [v[i] - k, EF::zero()],
                        Operation::AssertZero(a) => [v[a], EF::zero()],
                        Operation::AssertSumZero(a, b) => [v[a], v[b]],
                        Operation::AssertEqual(a, _) => [v[a], EF::zero()],
                    };
                    if g.base {
                        arithmetic.base_affine.push(pair.map(base));
                    } else {
                        arithmetic.affine.push(pair);
                    }
                }
            },
            || {
                for binding in new_bindings {
                    let whole = binding.kind != BindingKind::Base;
                    let mut row =
                        Vec::with_capacity(binding.wires.len() + 2 + 4 * usize::from(whole));
                    for (i, &wire) in binding.wires.iter().enumerate() {
                        if whole && i + 1 == binding.wires.len() {
                            row.extend_from_slice(v[wire].as_base_slice());
                        } else {
                            row.push(base(v[wire]));
                        }
                    }
                    let multiplicity = base(v[binding.multiplicity]);
                    row.push(multiplicity);
                    row.push(if binding.send { multiplicity } else { -multiplicity });
                    output.entry(binding.kind.record_key(binding.schema)).or_default().push(row);
                }
            },
        );
        self.wires = v.len();
        self.bindings = bindings;
    }
}

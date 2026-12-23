use super::*;
use crate::chips::RecursionAirRows;

/// One arity and scope rule per AIR. Prep fixes each row's schema and wire IDs.
#[derive(Clone, Debug)]
pub struct BindingAir(
    pub(super) Vec<crate::chips::interaction_registry::RecursionInteractionSchema>,
    pub(super) BindingKind,
);
impl BindingAir {
    pub fn single(schema: crate::chips::interaction_registry::RecursionInteractionSchema) -> Self {
        use crate::chips::interaction_registry::*;
        let kind = if [
            BATCH_OPENING_POINT_SCHEMA,
            WHIR_OPENED_EVAL_SCHEMA,
            COMPOSITE_PROJECTION_SOURCE_SCHEMA,
            COMPOSITE_PROJECTION_COLUMN_SCHEMA,
        ]
        .contains(&schema)
        {
            BindingKind::Whole
        } else {
            BindingKind::Base
        };
        Self(vec![schema], kind)
    }
    pub(super) fn transcript() -> Self {
        Self(
            vec![crate::chips::interaction_registry::BLAKE_TRANSCRIPT_EVENT_SCHEMA],
            BindingKind::Transcript,
        )
    }
    pub(super) fn scope_class(&self) -> u8 {
        use crate::chips::interaction_registry::{REGION_PORT_PUBLISH, REGION_PORT_READ};
        let schema = self.0[0];
        if schema == REGION_PORT_PUBLISH {
            0
        } else if schema == REGION_PORT_READ {
            1
        } else if crate::chips::interaction_full_air::shared_provider_schema(schema) {
            2
        } else {
            3
        }
    }
    pub(super) fn slots(&self) -> usize {
        let schema = self.0[0];
        if self.1 == BindingKind::Transcript {
            8
        } else {
            schema.payload_arity + schema.proof_idx_arity()
        }
    }
    fn operands(&self) -> usize {
        self.slots() - if self.1 == BindingKind::Base { 0 } else { 4 }
    }
    fn mw(&self) -> usize {
        self.slots() + 2
    }
    fn pw(&self) -> usize {
        4 + 2 * self.operands()
    }
    pub(super) fn bindings<'a>(
        &'a self,
        p: &'a Program,
    ) -> impl Iterator<Item = &'a crate::dsl::circuit::Binding> {
        self.0.iter().flat_map(move |schema| {
            p.bindings
                .iter()
                .filter(move |b| b.schema == schema.interaction_idx.0 && b.kind == self.1)
        })
    }
    fn rows(&self, r: &VerifierRecord) -> usize {
        self.0
            .iter()
            .filter_map(|schema| r.bindings.get(&self.1.record_key(schema.interaction_idx.0)))
            .map(Vec::len)
            .sum()
    }
}
impl BaseAir<F> for BindingAir {
    fn width(&self) -> usize {
        self.mw()
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for BindingAir {
    fn width(&self) -> usize {
        self.mw()
    }
    fn num_public_values(&self) -> usize {
        0
    }
    fn required_max_beta_power(&self) -> usize {
        self.0.iter().map(|schema| schema.required_max_beta_power_floor()).max().unwrap()
    }
    fn build(&self, b: &mut AB) {
        {
            use crate::chips::interaction_registry::{REGION_PORT_PUBLISH, REGION_PORT_READ};
            let p = b.preprocessed().to_vec();
            let m = b.main().to_vec();
            let kind = AB::VarMaybeExt::from(F::from_canonical_usize(
                prover_core::InteractionKind::Recursion as usize,
            ));
            let publish = self.0[0] == REGION_PORT_PUBLISH;
            let read = self.0[0] == REGION_PORT_READ;
            let schema = if publish || read {
                AB::VarMaybeExt::from(f(REGION_PORT_PUBLISH.interaction_idx.0))
            } else if self.scope_class() == 3 {
                b.private_lookup_schema(p[2].clone())
            } else {
                p[2].clone()
            };
            if self.1 == BindingKind::Transcript {
                for i in 0..5 {
                    let values = [
                        schema.clone(),
                        m[0].clone(),
                        m[1].clone() + AB::VarMaybeExt::from(f(i)),
                        m[2].clone(),
                        AB::zero_maybe(),
                        m[3 + i].clone(),
                    ];
                    b.retain_precomputed(b.lookup_denominator(kind.clone(), values));
                }
            } else {
                let values = core::iter::once(schema).chain(
                    m[..self.slots()].iter().enumerate().map(|(i, v)| {
                        if publish && i == 0 {
                            v.clone() + b.fragment_scope()
                        } else {
                            v.clone()
                        }
                    }),
                );
                b.retain_precomputed(b.lookup_denominator(kind, values));
            }
            for i in 0..self.operands() + 1 {
                let multiplicity = i == self.operands();
                let whole = self.1 != BindingKind::Base && i + 1 == self.operands();
                let coefficients = (0..5).map(|j| {
                    if whole {
                        m[i + j].clone()
                    } else if j == 0 {
                        m[if multiplicity { self.slots() } else { i }].clone()
                    } else {
                        AB::zero_maybe()
                    }
                });
                b.retain_precomputed(
                    RecursionNativeAirBus::new(VERIFIER_WIRE_SCHEMA).denominator(
                        b,
                        core::iter::once(if multiplicity {
                            p[3].clone()
                        } else {
                            p[4 + i].clone()
                        })
                        .chain(coefficients),
                    ),
                );
            }
        }
        {
            let matrix = b.project_columns(
                (0..self.pw()).map(RowColumn::Prep).chain((0..self.mw()).map(RowColumn::Main)),
            );
            let row = matrix.row_slice(0);
            let (p, m) = row.split_at(self.pw());
            for _ in 0..if self.1 == BindingKind::Transcript { 5 } else { 1 } {
                b.send(m[self.slots() + 1].clone());
            }
            // Each binding reads a payload once even when it publishes multiple
            // identical lookup occurrences; uses count follows reads, not demand.
            for i in 0..self.operands() {
                b.recv(p[4 + self.operands() + i].clone());
            }
            b.recv(p[0].clone());
        }
        {
            let matrix = b.project_columns(
                (0..self.pw()).map(RowColumn::Prep).chain((0..self.mw()).map(RowColumn::Main)),
            );
            let row = matrix.row_slice(0);
            let (p, m) = row.split_at(self.pw());
            for (i, payload) in m[..self.slots()].iter().enumerate() {
                b.assert_zero(
                    (AB::one_maybe() - p[4 + self.operands() + i.min(self.operands() - 1)].clone())
                        * payload.clone(),
                );
            }
            // Native lookup multiplicities are affine source columns. Keep the
            // signed multiplicity as a witness column and constrain its product
            // here, rather than hiding a quadratic multiplicity in the lookup IR.
            b.assert_zero(m[self.slots() + 1].clone() - p[1].clone() * m[self.slots()].clone());
        }
    }
}
impl AirSchema<F> for BindingAir {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Binding {
            kind: match self.1 {
                BindingKind::Base => BindingChip::Base,
                BindingKind::Whole => BindingChip::Whole,
                BindingKind::Transcript => BindingChip::Transcript,
            },
            schemas: self.0.iter().map(|schema| schema.interaction_idx.0 as u32).collect(),
            slots: self.slots().try_into().expect("binding slot count"),
            scope: self.scope_class(),
        }
    }
    fn preprocessed_width(&self) -> usize {
        self.pw()
    }
}

impl RecursionAirRows for BindingAir {
    fn included(&self, r: &VerifierRecord) -> bool {
        self.rows(r) != 0
    }

    fn num_rows(&self, r: &VerifierRecord) -> Option<usize> {
        Some(self.rows(r).max(2).next_power_of_two())
    }

    fn preprocessed_num_rows(&self, p: &VerifierProgram, _: usize) -> Option<usize> {
        Some(self.bindings(p.arithmetic()).count().max(2).next_power_of_two())
    }

    fn generate_preprocessed_trace(&self, p: &VerifierProgram) -> Option<CompressedMatrix<F>> {
        let bindings = self.bindings(p.arithmetic()).collect::<Vec<_>>();
        let pw = self.pw();
        let mut values = vec![F::zero(); bindings.len() * pw];
        for (row, binding) in values.chunks_exact_mut(pw).zip(&bindings) {
            row[0] = F::one();
            row[1] = if binding.send { F::one() } else { -F::one() };
            row[2] = f(binding.schema);
            row[3] = f(binding.multiplicity);
            for (i, &wire) in binding.wires.iter().enumerate() {
                row[4 + i] = f(wire);
                row[4 + self.operands() + i] = F::one();
            }
        }
        Some(CompressedMatrix::new(
            RowMajorMatrix::new(values, pw),
            PaddingRow::Zero { width: pw },
            bindings.len().max(2).next_power_of_two(),
        ))
    }

    fn generate_trace(&self, r: &VerifierRecord) -> CompressedMatrix<F> {
        let mw = self.mw();
        let mut values = Vec::with_capacity(self.rows(r) * mw);
        for row in self.0.iter().flat_map(|schema| {
            r.bindings.get(&self.1.record_key(schema.interaction_idx.0)).into_iter().flatten()
        }) {
            assert_eq!(row.len(), mw);
            values.extend_from_slice(row);
        }
        CompressedMatrix::new(
            RowMajorMatrix::new(values, mw),
            PaddingRow::Zero { width: mw },
            self.rows(r).max(2).next_power_of_two(),
        )
    }
}

/// A small fixed table publishes selected outer public values. It lets the
/// arithmetic program bind its results without widening every arithmetic row
/// by the complete public input selector vector.
#[derive(Clone, Copy, Debug)]
pub struct PublicAir(pub usize);
impl PublicAir {
    fn indices(&self, p: &VerifierProgram) -> Vec<usize> {
        p.arithmetic()
            .bindings
            .iter()
            .filter(|b| {
                b.schema
                    == crate::chips::interaction_registry::PUBLIC_VALUE_SCHEMA.interaction_idx.0
            })
            .map(|b| {
                let Operation::Constant(value) = p.arithmetic().gates[b.wires[0]].operation else {
                    panic!("public binding index must be setup-owned")
                };
                let limbs: &[F] = value.as_base_slice();
                assert!(limbs[1..].iter().all(|v| *v == F::zero()));
                let index = limbs[0].as_u32() as usize;
                assert!(index < self.0);
                index
            })
            .collect()
    }
}
impl BaseAir<F> for PublicAir {
    fn width(&self) -> usize {
        1
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for PublicAir {
    fn width(&self) -> usize {
        1
    }
    fn num_public_values(&self) -> usize {
        self.0
    }
    fn required_max_beta_power(&self) -> usize {
        13
    }
    fn build(&self, b: &mut AB) {
        {
            let p = b.preprocessed();
            let value = p[2..]
                .iter()
                .zip(b.public())
                .map(|(s, v)| {
                    let value: AB::VarMaybeExt = v.clone().into();
                    s.clone() * value
                })
                .sum::<AB::VarMaybeExt>();
            let d =
                RecursionNativeAirBus::new(crate::chips::interaction_registry::PUBLIC_VALUE_SCHEMA)
                    .denominator(b, [p[1].clone(), value]);
            b.retain_precomputed(d);
        }
        {
            let m = b.project_columns(vec![RowColumn::Prep(0)]);
            let row = m.row_slice(0);
            b.send(row[0].clone());
        }
    }
}
impl AirSchema<F> for PublicAir {
    fn identity(&self) -> ChipIdentity {
        ChipIdentity::Static(StaticChip::PublicStatement)
    }
    fn preprocessed_width(&self) -> usize {
        2 + self.0
    }
}

impl RecursionAirRows for PublicAir {
    fn included(&self, r: &VerifierRecord) -> bool {
        r.bindings.contains_key(
            &crate::chips::interaction_registry::PUBLIC_VALUE_SCHEMA.interaction_idx.0,
        )
    }

    fn num_rows(&self, r: &VerifierRecord) -> Option<usize> {
        Some(
            r.bindings
                .get(&crate::chips::interaction_registry::PUBLIC_VALUE_SCHEMA.interaction_idx.0)
                .map_or(0, Vec::len)
                .max(2)
                .next_power_of_two(),
        )
    }

    fn preprocessed_num_rows(&self, p: &VerifierProgram, _: usize) -> Option<usize> {
        Some(self.indices(p).len().max(2).next_power_of_two())
    }

    fn generate_preprocessed_trace(&self, p: &VerifierProgram) -> Option<CompressedMatrix<F>> {
        let indices = self.indices(p);
        let width = 2 + self.0;
        let mut values = vec![F::zero(); indices.len() * width];
        for (row, index) in values.chunks_exact_mut(width).zip(&indices) {
            row[0] = F::one();
            row[1] = f(*index);
            row[2 + *index] = F::one();
        }
        Some(CompressedMatrix::new(
            RowMajorMatrix::new(values, 2 + self.0),
            PaddingRow::Zero { width: 2 + self.0 },
            indices.len().max(2).next_power_of_two(),
        ))
    }

    fn generate_trace(&self, r: &VerifierRecord) -> CompressedMatrix<F> {
        let height = r.bindings
            [&crate::chips::interaction_registry::PUBLIC_VALUE_SCHEMA.interaction_idx.0]
            .len()
            .max(2)
            .next_power_of_two();
        CompressedMatrix::new(
            RowMajorMatrix::new(vec![F::zero(); height], 1),
            PaddingRow::None,
            height,
        )
    }
}

use p3_field::AbstractField;
use prover_core::{ir::air::NativeAirBuilder, InteractionKind};

use crate::chips::{
    interaction::RecursionInteractionIndexSpace, interaction_registry::RecursionInteractionSchema,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecursionNativeAirBus {
    schema: RecursionInteractionSchema,
}

impl RecursionNativeAirBus {
    pub const fn new(schema: RecursionInteractionSchema) -> Self {
        Self { schema }
    }

    pub const fn denominator_value_count(&self) -> usize {
        self.schema.denominator_value_count()
    }

    pub const fn required_max_beta_power_floor(&self) -> usize {
        self.schema.required_max_beta_power_floor()
    }

    pub fn denominator<AB, E>(
        &self,
        builder: &AB,
        payload: impl IntoIterator<Item = E>,
    ) -> AB::VarExt
    where
        AB: NativeAirBuilder,
        E: Into<AB::VarMaybeExt>,
    {
        assert_eq!(
            self.schema.index_space,
            RecursionInteractionIndexSpace::Global,
            "global recursion interaction bus cannot include proof_idx"
        );
        let values = self.lower_values::<AB, E, AB::VarMaybeExt>(builder, None, payload);
        builder.lookup_denominator(recursion_interaction_kind::<AB>(), values)
    }

    pub fn denominator_for_proof<AB, P, E>(
        &self,
        builder: &AB,
        proof_idx: P,
        payload: impl IntoIterator<Item = E>,
    ) -> AB::VarExt
    where
        AB: NativeAirBuilder,
        P: Into<AB::VarMaybeExt>,
        E: Into<AB::VarMaybeExt>,
    {
        assert_eq!(
            self.schema.index_space,
            RecursionInteractionIndexSpace::PerProof,
            "per-proof recursion interaction bus must include proof_idx"
        );
        let values = self.lower_values::<AB, E, P>(builder, Some(proof_idx), payload);
        builder.lookup_denominator(recursion_interaction_kind::<AB>(), values)
    }

    fn lower_values<AB, E, P>(
        &self,
        builder: &AB,
        proof_idx: Option<P>,
        payload: impl IntoIterator<Item = E>,
    ) -> Vec<AB::VarMaybeExt>
    where
        AB: NativeAirBuilder,
        E: Into<AB::VarMaybeExt>,
        P: Into<AB::VarMaybeExt>,
    {
        let payload = payload.into_iter().map(Into::into).collect::<Vec<_>>();
        assert_eq!(
            payload.len(),
            self.schema.payload_arity,
            "recursion interaction payload arity mismatch for {}",
            self.schema.name
        );

        let mut values = Vec::with_capacity(self.denominator_value_count());
        values.push(self.schema_value(builder));
        match self.schema.index_space {
            RecursionInteractionIndexSpace::Global => {
                debug_assert!(proof_idx.is_none());
            }
            RecursionInteractionIndexSpace::PerProof => {
                values.push(proof_idx.expect("proof_idx required for per-proof bus").into());
            }
        }
        values.extend(payload);
        values
    }

    fn schema_value<AB: NativeAirBuilder>(&self, builder: &AB) -> AB::VarMaybeExt {
        let id = self.schema.interaction_idx.0;
        debug_assert!(id < prover_core::ir::air::PRIVATE_LOOKUP_SCHEMA_STRIDE as usize);
        let value = AB::VarMaybeExt::from(AB::F::from_canonical_usize(id));
        if shared_provider_schema(self.schema) {
            value
        } else {
            builder.private_lookup_schema(value)
        }
    }
}

pub(crate) fn shared_provider_schema(schema: RecursionInteractionSchema) -> bool {
    use crate::chips::interaction_registry::*;
    matches!(
        schema,
        RANGE_CHECKER_SCHEMA
            | WHIR_TWIDDLE_POW_SCHEMA
            | REGION_REQUEST_SCHEMA
            | CORE_TERMINAL_GEOMETRY_SCHEMA
            | CORE_TERMINAL_SIZE_SCHEMA
            | BLAKE_COMPRESSION_SCHEMA
            | BLAKE_CONTEXT_SCHEMA
            | BLAKE_POWER_SCHEMA
            | BLAKE_XOR8_SCHEMA
            | BLAKE_XOR4_SCHEMA
            | BLAKE_XOR7_SCHEMA
            | BLAKE_MASK_SCHEMA
    )
}

fn recursion_interaction_kind<AB: NativeAirBuilder>() -> AB::VarMaybeExt {
    AB::VarMaybeExt::from(AB::F::from_canonical_usize(InteractionKind::Recursion as usize))
}

/// Numerical evaluation used only by requested record residual diagnostics.
pub mod record_check {
    use crate::seal::config::{EF, F};
    use p3_field::{AbstractExtensionField, AbstractField, Field, PrimeField32};
    use p3_matrix::dense::RowMajorMatrix;
    use prover_core::ir::air::{NativeAir, NativeAirBuilder};
    use std::cell::RefCell;
    pub type Key = (u32, Vec<u32>);
    pub struct Check<'a> {
        row: &'a [F],
        fixed: &'a [F],
        gates: usize,
        public: &'a [F],
        precomputed: Vec<EF>,
        tuples: RefCell<Vec<Key>>,
        terms: Vec<(Key, F)>,
        lookup_at: usize,
        beta: Vec<EF>,
    }
    impl<'a> NativeAirBuilder for Check<'a> {
        type F = F;
        type EF = EF;
        type VarBase = F;
        type VarMaybeExt = F;
        type VarExt = EF;
        type MatExt = RowMajorMatrix<EF>;
        fn main(&self) -> &[F] {
            self.row
        }
        fn preprocessed(&self) -> &[F] {
            self.fixed
        }
        fn public(&self) -> &[F] {
            self.public
        }
        fn precomputed(&self) -> Self::MatExt {
            RowMajorMatrix::new_row(self.precomputed.clone())
        }
        fn retain_precomputed(&mut self, value: EF) {
            self.precomputed.push(value);
        }
        fn alpha(&self) -> EF {
            unreachable!()
        }
        fn beta_powers(&self) -> &[EF] {
            &self.beta
        }
        fn lookup_denominator<V: IntoIterator<Item = F>>(&self, kind: F, values: V) -> EF {
            // The LogUp denominator has no length term: zero coefficients at
            // the end have no effect, including fixed-width grouped bindings.
            let mut values = values.into_iter().map(|v| v.as_canonical_u32()).collect::<Vec<_>>();
            while values.last() == Some(&0) {
                values.pop();
            }
            self.tuples.borrow_mut().push((kind.as_canonical_u32(), values));
            EF::zero()
        }
        fn retain_request_lookup<V: IntoIterator<Item = F>>(&mut self, kind: F, values: V) {
            let d = self.lookup_denominator(kind, values);
            self.retain_precomputed(d);
        }
        fn local_lookup(&mut self, m: F, send: bool) {
            let key = self.tuples.borrow()[self.lookup_at].clone();
            self.lookup_at += 1;
            self.terms.push((key, if send { m } else { -m }));
        }
        fn local_lookup_ext(&mut self, numerator: EF, send: bool) {
            let key = &self.tuples.borrow()[self.lookup_at];
            self.lookup_at += 1;
            for (limb, &value) in numerator.as_base_slice().iter().enumerate() {
                let mut key = key.clone();
                // With a common rational key, equality is coordinate-wise.
                key.1.push(u32::try_from(limb).unwrap());
                self.terms.push((key, if send { value } else { -value }));
            }
        }
        fn is_first_row(&self) -> F {
            panic!("row position required for selector checks")
        }
        fn is_last_row(&self) -> F {
            panic!("row position required for selector checks")
        }
        fn is_transition(&self) -> F {
            unreachable!()
        }
        fn from_ef(v: EF) -> EF {
            v
        }
        fn assert_zero<V: Into<F>>(&mut self, v: V) {
            self.gates += usize::from(!v.into().is_zero());
        }
        fn assert_zero_ext<V: Into<EF>>(&mut self, v: V) {
            self.gates += usize::from(!v.into().is_zero());
        }
    }
    pub fn check_row<A>(air: &A, row: &[F], fixed: &[F]) -> (usize, Vec<(Key, F)>)
    where
        for<'a> A: NativeAir<Check<'a>>,
    {
        check_row_public(air, row, fixed, &[])
    }
    pub fn check_row_public<A>(
        air: &A,
        row: &[F],
        fixed: &[F],
        public: &[F],
    ) -> (usize, Vec<(Key, F)>)
    where
        for<'a> A: NativeAir<Check<'a>>,
    {
        let mut b = Check {
            row,
            fixed,
            gates: 0,
            public,
            precomputed: Vec::new(),
            tuples: RefCell::new(Vec::new()),
            terms: Vec::new(),
            lookup_at: 0,
            beta: {
                let generator = EF::from_base_fn(|i| F::from_canonical_usize(3 + 2 * i));
                let mut power = EF::one();
                (0..=<A as NativeAir<Check<'_>>>::required_max_beta_power(air).max(1))
                    .map(|_| {
                        let v = power;
                        power *= generator;
                        v
                    })
                    .collect()
            },
        };
        air.build(&mut b);
        assert_eq!(b.tuples.borrow().len(), b.lookup_at);
        (b.gates, b.terms)
    }
}

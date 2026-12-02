use p3_field::{extension::QuinticTrinomialExtensionField, AbstractField, PrimeField32};
use p3_matrix::dense::RowMajorMatrix;
use prover_core::ir::air::{NativeAir, NativeAirBuilder};
use prover_core::KoalaBear;
use std::cell::{Cell, RefCell};

pub type F = KoalaBear;
pub type EF = QuinticTrinomialExtensionField<F>;

/// Checks every gate separately; unlike a folded constraint sum, violations
/// cannot cancel.
pub struct Check<'a> {
    row: &'a [F],
    precomputed: Vec<EF>,
    public: &'a [F],
    violations: usize,
    xor_domains: blake3_air::byte::XorByteBuses,
    mask_bus: Option<u32>,
    lookup_violations: Cell<usize>,
    requests: RefCell<Vec<(usize, u32, u32)>>,
}

#[allow(dead_code)] // Used by the canonical integration test.
pub fn lookup_check<'a, A: NativeAir<Check<'a>>>(
    air: &A,
    row: &'a [F],
    public: &'a [F],
    domains: blake3_air::byte::XorByteBuses,
) -> (usize, Vec<(usize, u32, u32)>) {
    let mut b = Check {
        row,
        precomputed: Vec::new(),
        public,
        violations: 0,
        xor_domains: domains,
        mask_bus: None,
        lookup_violations: Cell::new(0),
        requests: RefCell::new(Vec::new()),
    };
    air.build(&mut b);
    (b.violations + b.lookup_violations.get(), b.requests.into_inner())
}

#[allow(dead_code)] // Used by the sampler integration test.
pub fn sample_check(row: &[F], buses: blake3_air::sampler::SamplerBuses) -> usize {
    let air = blake3_air::sampler::BlakeSampleAir { buses };
    let mut b = Check {
        row,
        precomputed: Vec::new(),
        public: &[],
        violations: 0,
        xor_domains: buses.xor,
        mask_bus: Some(buses.mask),
        lookup_violations: Cell::new(0),
        requests: RefCell::new(Vec::new()),
    };
    air.build(&mut b);
    b.violations + b.lookup_violations.get()
}

impl<'a> NativeAirBuilder for Check<'a> {
    type F = F;
    type EF = EF;
    type VarBase = F;
    type VarMaybeExt = F;
    type VarExt = EF;
    type MatExt = RowMajorMatrix<EF>;

    fn preprocessed(&self) -> &[F] {
        &[]
    }
    fn main(&self) -> &[F] {
        self.row
    }
    fn public(&self) -> &[F] {
        self.public
    }
    fn alpha(&self) -> EF {
        panic!("this fixture expects a gate-only AIR")
    }
    fn beta_powers(&self) -> &[EF] {
        &[]
    }
    fn retain_precomputed(&mut self, value: EF) {
        self.precomputed.push(value);
    }
    fn precomputed(&self) -> Self::MatExt {
        RowMajorMatrix::new_row(self.precomputed.clone())
    }
    fn local_lookup(&mut self, _: F, _: bool) {}
    fn is_first_row(&self) -> F {
        panic!("this fixture expects row-local gates")
    }
    fn is_last_row(&self) -> F {
        panic!("this fixture expects row-local gates")
    }
    fn is_transition(&self) -> F {
        panic!("transitions are unsupported")
    }
    fn lookup_denominator<I>(&self, domain: F, values: I) -> EF
    where
        I: IntoIterator<Item = F>,
    {
        let domains = self.xor_domains;
        assert_eq!(domain.as_canonical_u32(), domains.kind);
        let values: Vec<_> = values.into_iter().map(|x| x.as_canonical_u32()).collect();
        if self.mask_bus == Some(values[0]) {
            let v = &values[1..];
            let valid = v.len() == 4
                && matches!(v[0], 6 | 8)
                && v[1] <= v[0]
                && v[2] < 256
                && v[3] == v[2] & ((1 << v[1]) - 1);
            self.lookup_violations.set(self.lookup_violations.get() + usize::from(!valid));
            return EF::zero();
        }
        let op = domains.indices.iter().position(|x| *x == values[0]).expect("known test schema");
        let values = &values[1..];
        let valid = values.len() == (if op == 0 { 3 } else { 4 })
            && values[0] < 256
            && values[1] < 256
            && values[2] == (values[0] ^ values[1])
            && (op == 0 || values[3] == (values[2] & if op == 1 { 15 } else { 127 }));
        self.lookup_violations.set(self.lookup_violations.get() + usize::from(!valid));
        self.requests.borrow_mut().push((op, values[0], values[1]));
        EF::zero()
    }
    fn from_ef(value: EF) -> EF {
        value
    }
    fn assert_zero<I: Into<F>>(&mut self, value: I) {
        self.violations += usize::from(value.into() != F::zero());
    }
    fn assert_zero_ext<I: Into<EF>>(&mut self, value: I) {
        self.violations += usize::from(value.into() != EF::zero());
    }
}

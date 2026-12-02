//! Native AIR expressions, gates and lookup channels.

use ::protocol::interaction::native_request::Relation;
use p3_field::{AbstractExtensionField, AbstractField, ExtensionField, Field};
use p3_matrix::{dense::RowMajorMatrix, Matrix};

pub const PRIVATE_LOOKUP_SCHEMA_STRIDE: u32 = 2048;

/// A builder trait for sumcheck-based AIR constraint evaluation.
///
/// This trait provides the interface used during different phases of the
/// sumcheck proving protocol. It defines associated types for different
/// variable representations and methods for accessing trace data and
/// recording constraints.
///
/// # Associated Types
///
/// - `F`: The base field
/// - `EF`: The extension field
/// - `VarBase`: Variables that live in the base field
/// - `VarMaybeExt`: Variables that may be in base or extension field
/// - `VarExt`: Variables in the extension field
/// - `MatExt`: Matrix of extension variables
pub trait NativeAirBuilder: Sized {
    /// The base field.
    type F: Field;

    /// The extension field.
    type EF: Field + ExtensionField<Self::F>;

    /// Variable type that lives in the base field.
    type VarBase: Clone + Send + Sync + Into<Self::VarMaybeExt>;

    /// Variable type that may be in base or extension field.
    /// Must support field arithmetic operations.
    type VarMaybeExt: AbstractField
        + From<Self::F>
        + core::ops::Mul<Self::F, Output = Self::VarMaybeExt>
        + Send
        + Sync;

    /// Variable type in the extension field.
    /// Must support arithmetic operations with `VarMaybeExt`.
    type VarExt: core::ops::Add<Self::VarMaybeExt, Output = Self::VarExt>
        + core::ops::Add<Output = Self::VarExt>
        + core::ops::Sub<Output = Self::VarExt>
        + core::ops::Mul<Self::VarMaybeExt, Output = Self::VarExt>
        + core::ops::Mul<Output = Self::VarExt>
        + Clone
        + Send
        + Sync;

    /// Matrix type for extension variables.
    type MatExt: Matrix<Self::VarExt>;

    /// Returns the preprocessed trace columns for the current row.
    fn preprocessed(&self) -> &[Self::VarMaybeExt];

    /// Returns the main trace columns for the current row.
    fn main(&self) -> &[Self::VarMaybeExt];

    /// Returns the public values.
    fn public(&self) -> &[Self::VarBase];

    /// Returns the alpha challenge.
    fn alpha(&self) -> Self::VarExt;

    /// Returns the powers of beta challenge.
    fn beta_powers(&self) -> &[Self::VarExt];

    /// Retain a precomputed linear combination value for later use.
    fn retain_precomputed(&mut self, x: Self::VarExt);

    /// Retain a `InteractionKind::Byte` denominator whose dynamic opcode is
    /// constrained by the AIR to lie in `opcodes` whenever the lookup is active.
    fn retain_byte_lookup_opcodes(
        &mut self,
        x: Self::VarExt,
        _opcodes: &[::protocol::interaction::ByteOpcode],
    ) {
        self.retain_precomputed(x);
    }

    /// The native request shares the VM Byte dictionary across its members.
    fn uses_request_byte(&self) -> bool {
        false
    }

    /// Retain the original ordered lookup expression. Native preparation may
    /// recognize its complete tuple using the primitive's exact address map.
    fn retain_finite_lookup(
        &mut self,
        namespace: crate::ir::air::FiniteLookupNamespace,
        values: &[Self::VarMaybeExt],
        _address: fn(&[u32]) -> Option<usize>,
    ) {
        let denominator = self.lookup_denominator(
            Self::F::from_canonical_u32(namespace.kind).into(),
            core::iter::once(Self::F::from_canonical_u32(namespace.schema).into())
                .chain(values.iter().cloned()),
        );
        self.retain_precomputed(denominator);
    }

    /// Retain a primitive-certified tuple mapping alongside the same expression.
    fn retain_mapped_finite_lookup(
        &mut self,
        namespace: crate::ir::air::FiniteLookupNamespace,
        values: &[Self::VarMaybeExt],
        address: fn(&[u32]) -> Option<usize>,
        _mapping: crate::ir::air::FiniteLookupMapping,
    ) {
        self.retain_finite_lookup(namespace, values, address);
    }

    /// Certify an original-row base-affine retained value. Other lowering keeps
    /// the exact extension expression; only native initial storage uses F.
    fn retain_base_affine(&mut self, value: Self::VarMaybeExt) {
        self.retain_precomputed(Self::from_ef(Self::EF::zero()) + value);
    }

    /// Retain a globally balanced request over the original row. Its affine
    /// tuple is challenged by the global opening, outside local LogUp.
    fn retain_global_request(
        &mut self,
        _relation: ::protocol::interaction::native_request::Relation,
        _tuple: Vec<Self::VarMaybeExt>,
        _active: Self::VarMaybeExt,
        _negative: bool,
    ) {
    }

    /// Retain two signed requests with one shared activation and optional tally.
    fn retain_request_pair(
        &mut self,
        _relation: ::protocol::interaction::native_request::Relation,
        _positive: Vec<Self::VarMaybeExt>,
        _negative: Vec<Self::VarMaybeExt>,
        _active: Self::VarMaybeExt,
        _tally: bool,
    ) {
    }

    fn request_lookup(
        &mut self,
        kind: Self::VarMaybeExt,
        values: impl IntoIterator<Item = Self::VarMaybeExt>,
        multiplicity: Self::VarMaybeExt,
        send: bool,
    ) {
        self.retain_request_lookup(kind, values);
        self.local_lookup(multiplicity, send);
    }

    fn request_lookup_mux(
        &mut self,
        branches: &[(Relation, Self::VarMaybeExt)],
        values: impl IntoIterator<Item = Self::VarMaybeExt>,
        send: bool,
    ) {
        self.retain_request_lookup_mux(branches, values);
        let multiplicity = branches.iter().map(|(_, selector)| selector.clone()).sum();
        self.local_lookup(multiplicity, send);
    }

    fn byte_lookup_opcodes(
        &mut self,
        denominator: Self::VarExt,
        opcodes: &[::protocol::interaction::ByteOpcode],
        multiplicity: Self::VarMaybeExt,
        send: bool,
    ) {
        self.retain_byte_lookup_opcodes(denominator, opcodes);
        self.local_lookup(multiplicity, send);
    }

    /// Assert the original ordered range polynomial of a retained value.
    fn assert_retained_range(&mut self, index: usize, inputs: usize) {
        let row = self.precomputed();
        let carry = row.row_slice(0)[index].clone();
        let mut range = carry.clone();
        for value in 1..inputs {
            range = range * (carry.clone() - Self::from_ef(Self::EF::from_canonical_usize(value)));
        }
        self.assert_zero_ext(range);
    }

    /// Returns the matrix of precomputed linear combinations.
    fn precomputed(&self) -> Self::MatExt;

    /// Project original-row columns in the order a structured row view needs.
    fn project_columns(
        &self,
        columns: impl IntoIterator<Item = crate::ir::air::RowColumn>,
    ) -> RowMajorMatrix<Self::VarMaybeExt> {
        use crate::ir::air::RowColumn;
        let row = columns
            .into_iter()
            .map(|column| match column {
                RowColumn::Prep(i) => self.preprocessed()[i].clone(),
                RowColumn::Main(i) => self.main()[i].clone(),
            })
            .collect();
        RowMajorMatrix::new_row(row)
    }

    /// Record a local lookup operation.
    ///
    /// # Arguments
    ///
    /// * `multiplicity` - The multiplicity of the lookup
    /// * `is_send` - Whether this is a send operation (true) or receive (false)
    fn local_lookup(&mut self, multiplicity: Self::VarMaybeExt, is_send: bool);

    /// Record a committed affine extension-field numerator in the terminal protocol.
    fn local_lookup_ext(&mut self, _numerator: Self::VarExt, _is_send: bool) {
        panic!("extension lookup numerators require the terminal protocol")
    }

    /// A limb of the row index plus the u32 origin in two consecutive public u16 limbs.
    fn row_index_limb(&self, _origin: usize, _high: bool) -> Self::VarMaybeExt {
        panic!("analytic row position limbs require the native row protocol")
    }

    /// Canonical fragment address at this row. Only composite terminal
    /// lowering assigns addresses; standalone AIRs have scope zero.
    fn fragment_scope(&self) -> Self::VarMaybeExt {
        Self::zero_maybe()
    }

    /// Reserve disjoint schema intervals for the bounded fragment roster.
    /// A shared provider uses its original schema instead.
    fn private_lookup_schema(&self, schema: Self::VarMaybeExt) -> Self::VarMaybeExt {
        schema
    }

    /// Returns the indicator for the first row.
    fn is_first_row(&self) -> Self::VarMaybeExt;

    /// Returns the indicator for the last row.
    fn is_last_row(&self) -> Self::VarMaybeExt;

    /// Unsupported by the NativeAir symbolic and concrete evaluation paths; callers must not use it.
    fn is_transition(&self) -> Self::VarMaybeExt;

    /// Assert that a base field expression equals zero.
    fn assert_zero<I: Into<Self::VarMaybeExt>>(&mut self, x: I);

    /// Assert that an extension field expression equals zero.
    fn assert_zero_ext<I: Into<Self::VarExt>>(&mut self, x: I);

    // Helper methods with default implementations

    /// Returns the zero value for `VarMaybeExt`.
    fn zero_maybe() -> Self::VarMaybeExt {
        Self::VarMaybeExt::from(Self::F::zero())
    }

    /// Returns the one value for `VarMaybeExt`.
    fn one_maybe() -> Self::VarMaybeExt {
        Self::VarMaybeExt::from(Self::F::one())
    }

    /// Convert an extension field constant into a `VarExt`.
    fn from_ef(ef: Self::EF) -> Self::VarExt;

    /// Pack a non-empty low-limb prefix in the protocol extension basis.
    ///
    /// Missing high limbs are zero. Concrete first-round/precompute builders
    /// override this default to construct the extension directly; the default
    /// Horner form is correct for extension-valued verifier/circuit variables.
    fn pack_ext_limbs(limbs: &[Self::VarMaybeExt]) -> Self::VarExt {
        let degree = <Self::EF as AbstractExtensionField<Self::F>>::D;
        assert!(
            !limbs.is_empty() && limbs.len() <= degree,
            "extension limb count must be in 1..={degree}, got {}",
            limbs.len()
        );
        let theta = Self::from_ef(<Self::EF as AbstractExtensionField<Self::F>>::monomial(1));
        let mut limbs = limbs.iter().rev();
        let mut packed =
            Self::from_ef(Self::EF::zero()) + limbs.next().expect("checked non-empty").clone();
        for limb in limbs {
            packed = theta.clone() * packed + limb.clone();
        }
        packed
    }

    /// Send a lookup with the given multiplicity.
    fn send(&mut self, multiplicity: Self::VarMaybeExt) {
        self.local_lookup(multiplicity, true)
    }

    /// Receive a lookup with the given multiplicity.
    fn recv(&mut self, multiplicity: Self::VarMaybeExt) {
        self.local_lookup(multiplicity, false)
    }

    /// Returns a sub-builder whose constraints are enforced only when `condition` is nonzero.
    fn when<I: Into<Self::VarMaybeExt>>(&mut self, condition: I) -> FilteredAirBuilder<'_, Self> {
        FilteredAirBuilder { inner: self, condition: condition.into() }
    }

    /// Assert that two base field expressions are equal.
    fn assert_eq<I1, I2>(&mut self, x: I1, y: I2)
    where
        I1: Into<Self::VarMaybeExt>,
        I2: Into<Self::VarMaybeExt>,
        Self::VarMaybeExt: core::ops::Sub<Output = Self::VarMaybeExt>,
    {
        let diff = x.into() - y.into();
        self.assert_zero(diff);
    }

    /// Compute the RLC denominator for a lookup interaction.
    ///
    /// The denominator is defined as:
    ///   `alpha + interaction_kind + beta^1 * values[0] + beta^2 * values[1] + ...`
    ///
    /// This is the standard LogUp denominator used in all NativeAir chip implementations.
    /// Chip authors should call this instead of reimplementing the formula.
    fn lookup_denominator<I>(&self, interaction_kind: Self::VarMaybeExt, values: I) -> Self::VarExt
    where
        I: IntoIterator<Item = Self::VarMaybeExt>,
    {
        let mut denominator = self.alpha() + interaction_kind;
        let beta_powers = self.beta_powers();
        for (i, value) in values.into_iter().enumerate() {
            denominator = denominator + beta_powers[i + 1].clone() * value;
        }
        denominator
    }

    /// Retain an occurrence whose semantic identity spans native shards.
    fn retain_request_lookup<I>(&mut self, _kind: Self::VarMaybeExt, _values: I)
    where
        I: IntoIterator<Item = Self::VarMaybeExt>,
    {
        panic!("request lookup retention requires a native symbolic builder");
    }

    fn retain_request_lookup_mux(
        &mut self,
        branches: &[(Relation, Self::VarMaybeExt)],
        values: impl IntoIterator<Item = Self::VarMaybeExt>,
    ) {
        let kind = branches
            .iter()
            .map(|(relation, selector)| {
                selector.clone() * Self::F::from_canonical_u16(*relation as u16)
            })
            .sum();
        self.retain_request_lookup(kind, values);
    }

    /// The CPU ROM and microstep constraints fix the active effect relation.
    fn retain_cpu_effect_lookup(
        &mut self,
        kind: Self::VarMaybeExt,
        values: impl IntoIterator<Item = Self::VarMaybeExt>,
    ) {
        self.retain_request_lookup(kind, values);
    }
}

/// A filtered builder that multiplies all constraints by a condition.
///
/// This is returned by `NativeAirBuilder::when()` and similar methods to
/// enable conditional constraint enforcement.
#[derive(Debug)]
pub struct FilteredAirBuilder<'a, AB: NativeAirBuilder> {
    /// Reference to the underlying builder where constraints are ultimately recorded.
    pub inner: &'a mut AB,

    /// Condition expression that controls when constraints are enforced.
    pub condition: AB::VarMaybeExt,
}

impl<'a, AB: NativeAirBuilder> NativeAirBuilder for FilteredAirBuilder<'a, AB> {
    type F = AB::F;
    type EF = AB::EF;
    type VarBase = AB::VarBase;
    type VarMaybeExt = AB::VarMaybeExt;
    type VarExt = AB::VarExt;
    type MatExt = AB::MatExt;

    fn preprocessed(&self) -> &[Self::VarMaybeExt] {
        self.inner.preprocessed()
    }

    fn main(&self) -> &[Self::VarMaybeExt] {
        self.inner.main()
    }

    fn public(&self) -> &[Self::VarBase] {
        self.inner.public()
    }

    fn alpha(&self) -> Self::VarExt {
        self.inner.alpha()
    }

    fn beta_powers(&self) -> &[Self::VarExt] {
        self.inner.beta_powers()
    }

    fn retain_global_request(
        &mut self,
        relation: ::protocol::interaction::native_request::Relation,
        tuple: Vec<Self::VarMaybeExt>,
        active: Self::VarMaybeExt,
        negative: bool,
    ) {
        self.inner.retain_global_request(relation, tuple, active, negative);
    }

    fn retain_request_pair(
        &mut self,
        relation: ::protocol::interaction::native_request::Relation,
        positive: Vec<Self::VarMaybeExt>,
        negative: Vec<Self::VarMaybeExt>,
        active: Self::VarMaybeExt,
        tally: bool,
    ) {
        self.inner.retain_request_pair(relation, positive, negative, active, tally);
    }

    fn retain_precomputed(&mut self, x: Self::VarExt) {
        self.inner.retain_precomputed(x)
    }

    fn retain_request_lookup<I>(&mut self, kind: Self::VarMaybeExt, values: I)
    where
        I: IntoIterator<Item = Self::VarMaybeExt>,
    {
        self.inner.retain_request_lookup(kind, values);
    }

    fn request_lookup_mux(
        &mut self,
        branches: &[(Relation, Self::VarMaybeExt)],
        values: impl IntoIterator<Item = Self::VarMaybeExt>,
        send: bool,
    ) {
        self.inner.request_lookup_mux(branches, values, send);
    }

    fn retain_request_lookup_mux(
        &mut self,
        branches: &[(Relation, Self::VarMaybeExt)],
        values: impl IntoIterator<Item = Self::VarMaybeExt>,
    ) {
        self.inner.retain_request_lookup_mux(branches, values);
    }

    fn retain_cpu_effect_lookup(
        &mut self,
        kind: Self::VarMaybeExt,
        values: impl IntoIterator<Item = Self::VarMaybeExt>,
    ) {
        self.inner.retain_cpu_effect_lookup(kind, values);
    }

    fn retain_byte_lookup_opcodes(
        &mut self,
        x: Self::VarExt,
        opcodes: &[::protocol::interaction::ByteOpcode],
    ) {
        self.inner.retain_byte_lookup_opcodes(x, opcodes)
    }

    fn uses_request_byte(&self) -> bool {
        self.inner.uses_request_byte()
    }

    fn retain_finite_lookup(
        &mut self,
        namespace: crate::ir::air::FiniteLookupNamespace,
        values: &[Self::VarMaybeExt],
        address: fn(&[u32]) -> Option<usize>,
    ) {
        self.inner.retain_finite_lookup(namespace, values, address)
    }

    fn retain_mapped_finite_lookup(
        &mut self,
        namespace: crate::ir::air::FiniteLookupNamespace,
        values: &[Self::VarMaybeExt],
        address: fn(&[u32]) -> Option<usize>,
        mapping: crate::ir::air::FiniteLookupMapping,
    ) {
        self.inner.retain_mapped_finite_lookup(namespace, values, address, mapping);
    }

    fn retain_base_affine(&mut self, value: Self::VarMaybeExt) {
        self.inner.retain_base_affine(value);
    }

    fn precomputed(&self) -> Self::MatExt {
        self.inner.precomputed()
    }

    fn local_lookup(&mut self, multiplicity: Self::VarMaybeExt, is_send: bool) {
        self.inner.local_lookup(multiplicity, is_send)
    }

    fn local_lookup_ext(&mut self, numerator: Self::VarExt, is_send: bool) {
        self.inner.local_lookup_ext(numerator, is_send)
    }

    fn row_index_limb(&self, origin: usize, high: bool) -> Self::VarMaybeExt {
        self.inner.row_index_limb(origin, high)
    }

    fn is_first_row(&self) -> Self::VarMaybeExt {
        self.inner.is_first_row()
    }

    fn is_last_row(&self) -> Self::VarMaybeExt {
        self.inner.is_last_row()
    }

    fn is_transition(&self) -> Self::VarMaybeExt {
        self.inner.is_transition()
    }

    fn from_ef(ef: Self::EF) -> Self::VarExt {
        AB::from_ef(ef)
    }

    fn pack_ext_limbs(limbs: &[Self::VarMaybeExt]) -> Self::VarExt {
        AB::pack_ext_limbs(limbs)
    }

    fn assert_zero<I: Into<Self::VarMaybeExt>>(&mut self, x: I) {
        let x = x.into();
        self.inner.assert_zero(self.condition.clone() * x);
    }

    fn assert_zero_ext<I: Into<Self::VarExt>>(&mut self, x: I) {
        let x = x.into();
        self.inner.assert_zero_ext(x * self.condition.clone());
    }
}

//! Symbolic execution for AIR constraint degree analysis.
//!
//! This module provides [`SymbolicAirBuilder`] which implements [`NativeAirBuilder`]
//! using symbolic expressions. This allows analyzing constraint degrees and
//! counting constraints before actual proving.

use core::fmt::{self, Debug};

use ::protocol::interaction::native_request::{relation_bit, Relation, CPU_EFFECT_MASK};
use std::sync::Arc;

use core::{
    iter::{Product, Sum},
    ops::{Add, AddAssign, Mul, MulAssign, Neg, Sub, SubAssign},
};
use p3_air::BaseAir;
use p3_field::{AbstractExtensionField, AbstractField, Field};
use p3_matrix::dense::RowMajorMatrix;
use prover_core::ir::air::QuinticExtendable;

use prover_core::ir::air::{AirSchema, NativeAir, NativeAirBuilder};

/// Trait for types that can report their degree multiple.
///
/// Used during symbolic execution to track the degree of constraint expressions.
pub trait DegreeMultiple: Clone + Debug {
    /// Returns the degree multiple of this expression.
    fn degree_multiple(&self) -> usize;
}

/// A symbolic expression tree for tracking constraint degrees.
///
/// This enum represents expressions symbolically, allowing degree analysis
/// without concrete evaluation.
#[derive(Clone)]
pub enum SymbolicExpression<VAR, F: Field + QuinticExtendable> {
    /// A variable reference.
    Variable(VAR),
    /// A base field constant.
    Constant(F),
    /// An extension field constant.
    ConstantExt(F::EF),
    /// Addition of two expressions.
    Add { x: Arc<Self>, y: Arc<Self>, degree_multiple: usize },
    /// Subtraction of two expressions.
    Sub { x: Arc<Self>, y: Arc<Self>, degree_multiple: usize },
    /// Negation of an expression.
    Neg { x: Arc<Self>, degree_multiple: usize },
    /// Multiplication of two expressions.
    Mul { x: Arc<Self>, y: Arc<Self>, degree_multiple: usize },
}

impl<VAR, F: Field + QuinticExtendable> SymbolicExpression<VAR, F> {
    /// Count owned DAG nodes once, without materializing instructions or
    /// unfolding shared expressions into an exponential input tree.
    pub fn reachable_nodes<'a>(roots: impl IntoIterator<Item = &'a Self>) -> usize
    where
        Self: 'a,
    {
        let mut pending = roots.into_iter().collect::<Vec<_>>();
        let mut seen = std::collections::HashSet::new();
        while let Some(node) = pending.pop() {
            if !seen.insert(node as *const Self) {
                continue;
            }
            match node {
                Self::Add { x, y, .. } | Self::Sub { x, y, .. } | Self::Mul { x, y, .. } => {
                    pending.push(x);
                    pending.push(y);
                }
                Self::Neg { x, .. } => pending.push(x),
                _ => (),
            }
        }
        seen.len()
    }

    fn fmt_with_depth(&self, f: &mut fmt::Formatter<'_>, depth: usize) -> fmt::Result
    where
        VAR: fmt::Debug,
        F: fmt::Debug,
    {
        for _ in 0..depth {
            write!(f, "\t")?;
        }

        match self {
            SymbolicExpression::Variable(v) => write!(f, "Variable({v:?})"),
            SymbolicExpression::Constant(c) => write!(f, "Constant({c:?})"),
            SymbolicExpression::ConstantExt(c) => write!(f, "ConstantExt({c:?})"),
            SymbolicExpression::Add { x, y, degree_multiple } => {
                writeln!(f, "Add(degree_multiple={degree_multiple})")?;
                x.fmt_with_depth(f, depth + 1)?;
                writeln!(f)?;
                y.fmt_with_depth(f, depth + 1)
            }
            SymbolicExpression::Sub { x, y, degree_multiple } => {
                writeln!(f, "Sub(degree_multiple={degree_multiple})")?;
                x.fmt_with_depth(f, depth + 1)?;
                writeln!(f)?;
                y.fmt_with_depth(f, depth + 1)
            }
            SymbolicExpression::Neg { x, degree_multiple } => {
                writeln!(f, "Neg(degree_multiple={degree_multiple})")?;
                x.fmt_with_depth(f, depth + 1)
            }
            SymbolicExpression::Mul { x, y, degree_multiple } => {
                writeln!(f, "Mul(degree_multiple={degree_multiple})")?;
                x.fmt_with_depth(f, depth + 1)?;
                writeln!(f)?;
                y.fmt_with_depth(f, depth + 1)
            }
        }
    }
}

impl<VAR, F: Field + QuinticExtendable> fmt::Debug for SymbolicExpression<VAR, F>
where
    VAR: fmt::Debug,
    F: fmt::Debug,
{
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.fmt_with_depth(f, 0)
    }
}

impl<VAR: DegreeMultiple, F: Field + QuinticExtendable> DegreeMultiple
    for SymbolicExpression<VAR, F>
{
    fn degree_multiple(&self) -> usize {
        match self {
            Self::Variable(v) => v.degree_multiple(),
            Self::Constant(_) => 0,
            Self::ConstantExt(_) => 0,
            Self::Add { degree_multiple, .. }
            | Self::Sub { degree_multiple, .. }
            | Self::Neg { degree_multiple, .. }
            | Self::Mul { degree_multiple, .. } => *degree_multiple,
        }
    }
}

impl<VAR, F: Field + QuinticExtendable> Default for SymbolicExpression<VAR, F> {
    fn default() -> Self {
        Self::Constant(F::zero())
    }
}

impl<VAR, F: Field + QuinticExtendable> From<F> for SymbolicExpression<VAR, F> {
    fn from(value: F) -> Self {
        Self::Constant(value)
    }
}

impl<VAR: DegreeMultiple, F: Field + QuinticExtendable> AbstractField
    for SymbolicExpression<VAR, F>
{
    type F = F;

    fn zero() -> Self {
        Self::Constant(F::zero())
    }
    fn one() -> Self {
        Self::Constant(F::one())
    }
    fn two() -> Self {
        Self::Constant(F::two())
    }
    fn neg_one() -> Self {
        Self::Constant(F::neg_one())
    }

    #[inline]
    fn from_f(f: Self::F) -> Self {
        Self::Constant(f)
    }

    fn from_bool(b: bool) -> Self {
        Self::Constant(F::from_bool(b))
    }

    fn from_canonical_u8(n: u8) -> Self {
        Self::Constant(F::from_canonical_u8(n))
    }

    fn from_canonical_u16(n: u16) -> Self {
        Self::Constant(F::from_canonical_u16(n))
    }

    fn from_canonical_u32(n: u32) -> Self {
        Self::Constant(F::from_canonical_u32(n))
    }

    fn from_canonical_u64(n: u64) -> Self {
        Self::Constant(F::from_canonical_u64(n))
    }

    fn from_canonical_usize(n: usize) -> Self {
        Self::Constant(F::from_canonical_usize(n))
    }

    fn from_wrapped_u32(n: u32) -> Self {
        Self::Constant(F::from_wrapped_u32(n))
    }

    fn from_wrapped_u64(n: u64) -> Self {
        Self::Constant(F::from_wrapped_u64(n))
    }

    fn generator() -> Self {
        Self::Constant(F::generator())
    }
}

impl<VAR, F: Field + QuinticExtendable> SymbolicExpression<VAR, F> {
    pub fn from_ext(value: F::EF) -> Self {
        Self::ConstantExt(value)
    }

    fn is_zero_const(&self) -> bool {
        match self {
            Self::Constant(c) => c.is_zero(),
            Self::ConstantExt(c) => c.is_zero(),
            _ => false,
        }
    }

    fn is_one_const(&self) -> bool {
        match self {
            Self::Constant(c) => c.is_one(),
            Self::ConstantExt(c) => c.is_one(),
            _ => false,
        }
    }
}

impl<VAR: DegreeMultiple, F: Field + QuinticExtendable, T> Add<T> for SymbolicExpression<VAR, F>
where
    T: Into<Self>,
{
    type Output = Self;

    fn add(self, rhs: T) -> Self {
        match (self, rhs.into()) {
            (Self::Constant(lhs), Self::Constant(rhs)) => Self::Constant(lhs + rhs),
            (Self::Constant(lhs), Self::ConstantExt(rhs)) => {
                Self::ConstantExt(F::ef_from_base(lhs) + rhs)
            }
            (Self::ConstantExt(lhs), Self::Constant(rhs)) => Self::ConstantExt(lhs + rhs),
            (Self::ConstantExt(lhs), Self::ConstantExt(rhs)) => Self::ConstantExt(lhs + rhs),
            (lhs, rhs) if lhs.is_zero_const() => rhs,
            (lhs, rhs) if rhs.is_zero_const() => lhs,
            (lhs, rhs) => Self::Add {
                degree_multiple: lhs.degree_multiple().max(rhs.degree_multiple()),
                x: Arc::new(lhs),
                y: Arc::new(rhs),
            },
        }
    }
}

impl<VAR: DegreeMultiple, F: Field + QuinticExtendable, T> AddAssign<T>
    for SymbolicExpression<VAR, F>
where
    T: Into<Self>,
{
    fn add_assign(&mut self, rhs: T) {
        *self = self.clone() + rhs.into();
    }
}

impl<VAR: DegreeMultiple, F: Field + QuinticExtendable, T> Sum<T> for SymbolicExpression<VAR, F>
where
    T: Into<Self>,
{
    fn sum<I: Iterator<Item = T>>(iter: I) -> Self {
        iter.map(Into::into).reduce(|x, y| x + y).unwrap_or_default()
    }
}

impl<VAR: DegreeMultiple, F: Field + QuinticExtendable, T: Into<Self>> Sub<T>
    for SymbolicExpression<VAR, F>
{
    type Output = Self;

    fn sub(self, rhs: T) -> Self {
        match (self, rhs.into()) {
            (Self::Constant(lhs), Self::Constant(rhs)) => Self::Constant(lhs - rhs),
            (Self::Constant(lhs), Self::ConstantExt(rhs)) => {
                Self::ConstantExt(F::ef_from_base(lhs) - rhs)
            }
            (Self::ConstantExt(lhs), Self::Constant(rhs)) => Self::ConstantExt(lhs - rhs),
            (Self::ConstantExt(lhs), Self::ConstantExt(rhs)) => Self::ConstantExt(lhs - rhs),
            (lhs, rhs) if rhs.is_zero_const() => lhs,
            (lhs, rhs) if lhs.is_zero_const() => -rhs,
            (lhs, rhs) => Self::Sub {
                degree_multiple: lhs.degree_multiple().max(rhs.degree_multiple()),
                x: Arc::new(lhs),
                y: Arc::new(rhs),
            },
        }
    }
}

impl<VAR: DegreeMultiple, F: Field + QuinticExtendable, T> SubAssign<T>
    for SymbolicExpression<VAR, F>
where
    T: Into<Self>,
{
    fn sub_assign(&mut self, rhs: T) {
        *self = self.clone() - rhs.into();
    }
}

impl<VAR: DegreeMultiple, F: Field + QuinticExtendable> Neg for SymbolicExpression<VAR, F> {
    type Output = Self;

    fn neg(self) -> Self {
        match self {
            Self::Constant(c) => Self::Constant(-c),
            Self::ConstantExt(c) => Self::ConstantExt(-c),
            expr => Self::Neg { degree_multiple: expr.degree_multiple(), x: Arc::new(expr) },
        }
    }
}

impl<VAR: DegreeMultiple, F: Field + QuinticExtendable, T: Into<Self>> Mul<T>
    for SymbolicExpression<VAR, F>
{
    type Output = Self;

    fn mul(self, rhs: T) -> Self {
        match (self, rhs.into()) {
            (Self::Constant(lhs), Self::Constant(rhs)) => Self::Constant(lhs * rhs),
            (Self::Constant(lhs), Self::ConstantExt(rhs)) => {
                Self::ConstantExt(F::ef_from_base(lhs) * rhs)
            }
            (Self::ConstantExt(lhs), Self::Constant(rhs)) => Self::ConstantExt(lhs * rhs),
            (Self::ConstantExt(lhs), Self::ConstantExt(rhs)) => Self::ConstantExt(lhs * rhs),
            (lhs, _) if lhs.is_zero_const() => lhs,
            (_, rhs) if rhs.is_zero_const() => rhs,
            (lhs, rhs) if lhs.is_one_const() => rhs,
            (lhs, rhs) if rhs.is_one_const() => lhs,
            (lhs, rhs) => Self::Mul {
                degree_multiple: lhs.degree_multiple() + rhs.degree_multiple(),
                x: Arc::new(lhs),
                y: Arc::new(rhs),
            },
        }
    }
}

impl<VAR: DegreeMultiple, F: Field + QuinticExtendable, T> MulAssign<T>
    for SymbolicExpression<VAR, F>
where
    T: Into<Self>,
{
    fn mul_assign(&mut self, rhs: T) {
        *self = self.clone() * rhs.into();
    }
}

impl<VAR: DegreeMultiple, F: Field + QuinticExtendable, T: Into<Self>> Product<T>
    for SymbolicExpression<VAR, F>
{
    fn product<I: Iterator<Item = T>>(iter: I) -> Self {
        iter.map(Into::into).reduce(|x, y| x * y).unwrap_or(F::one().into())
    }
}

/// Symbolic variable types for AIR constraints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SymbolicVar {
    /// Preprocessed column at index.
    Preprocessed(usize),
    /// Main trace column at index.
    Main(usize),
    /// Public value at index.
    Public(usize),
    /// Alpha challenge.
    Alpha,
    /// Beta power at index.
    BetaPowers(usize),
    /// Precomputed linear combination at index.
    Precomputed(usize),
    /// One 16-bit limb of the row index plus a public origin.
    RowIndexLimb { origin: usize, high: bool },
    /// First row selector.
    IsFirstRow,
    /// Last row selector.
    IsLastRow,
    /// Analytic address of the row's owning fragment.
    FragmentScope,
}

impl DegreeMultiple for SymbolicVar {
    fn degree_multiple(&self) -> usize {
        match self {
            SymbolicVar::Preprocessed(_)
            | SymbolicVar::Main(_)
            | SymbolicVar::Precomputed(_)
            | SymbolicVar::RowIndexLimb { .. }
            | SymbolicVar::FragmentScope
            | SymbolicVar::IsFirstRow
            | SymbolicVar::IsLastRow => 1,
            _ => 0,
        }
    }
}

/// Information about a lookup argument during symbolic execution.
#[derive(Debug, Clone)]
pub struct LookupInfo<F: Field + QuinticExtendable> {
    /// The multiplicity expression.
    pub multiplicity: SymbolicExpression<SymbolicVar, F>,
    /// Whether this is a send (true) or receive (false).
    pub is_send: bool,
}

/// Execution storage provenance; the ordered native expressions remain unchanged.
#[derive(Debug, Clone)]
pub enum RetainedColumn<F: Field + QuinticExtendable> {
    Extension,
    RequestLookup(u32, Vec<SymbolicExpression<SymbolicVar, F>>),
    ByteLookup(u8),
}

#[derive(Debug, Clone)]
pub struct FiniteSymbolicLookup<F: Field + QuinticExtendable> {
    pub retained: usize,
    pub namespace: crate::ir::air::FiniteLookupNamespace,
    pub values: Vec<SymbolicExpression<SymbolicVar, F>>,
    pub address: fn(&[u32]) -> Option<usize>,
    pub mapping: Option<crate::ir::air::FiniteLookupMapping>,
}

/// Records AIR operations for constraint degree analysis and program lowering.
#[derive(Debug, Clone)]
pub struct SymbolicAirBuilder<F: Field + QuinticExtendable> {
    scoped: bool,
    pub(crate) native_lookup_keys: bool,
    pub(crate) allows_weighted_member_send: bool,
    pub preprocessed: Vec<SymbolicExpression<SymbolicVar, F>>,
    pub main: Vec<SymbolicExpression<SymbolicVar, F>>,
    pub public: Vec<SymbolicExpression<SymbolicVar, F>>,
    pub beta_powers: Vec<SymbolicExpression<SymbolicVar, F>>,

    pub precomputed_lc_output: Vec<SymbolicExpression<SymbolicVar, F>>,
    pub retained_columns: Vec<RetainedColumn<F>>,
    pub lookup_infos: Vec<LookupInfo<F>>,
    pub request_sites: Vec<crate::engine::global_rows::RequestTemplate<F>>,
    pub finite_lookups: Vec<FiniteSymbolicLookup<F>>,
    pub finite_provider: Option<crate::ir::air::FiniteLookupProvider>,
    pub gate: Vec<SymbolicExpression<SymbolicVar, F>>,
}

fn request_affine<F: Field + QuinticExtendable>(
    value: &SymbolicExpression<SymbolicVar, F>,
) -> crate::engine::global_rows::Affine<F> {
    use crate::engine::global_rows::{Affine, Column};
    use SymbolicExpression::{Add, Constant, Mul, Neg, Sub, Variable};

    fn collect<F: Field + QuinticExtendable>(
        value: &SymbolicExpression<SymbolicVar, F>,
        weight: F,
        form: &mut Affine<F>,
    ) {
        match value {
            Constant(c) => form.constant += weight * *c,
            Variable(SymbolicVar::Main(column)) => {
                form.terms.push((Column { source: 0, column: *column }, weight));
            }
            Add { x, y, .. } => {
                collect(x, weight, form);
                collect(y, weight, form);
            }
            Sub { x, y, .. } => {
                collect(x, weight, form);
                collect(y, -weight, form);
            }
            Neg { x, .. } => collect(x, -weight, form),
            Mul { x, y, .. } => match (x.as_ref(), y.as_ref()) {
                (Constant(c), other) | (other, Constant(c)) => collect(other, weight * *c, form),
                _ => panic!("global request must be base affine in Main"),
            },
            _ => panic!("global request may read only Main and base constants"),
        }
    }

    let mut form = Affine { constant: F::zero(), terms: Vec::new() };
    collect(value, F::one(), &mut form);
    form
}

impl<F: Field + QuinticExtendable> SymbolicAirBuilder<F> {
    pub(crate) fn is_request_byte(denominator: &SymbolicExpression<SymbolicVar, F>) -> bool {
        use ::protocol::interaction::NativeLookupKey;
        use SymbolicExpression::{Add, Constant, Mul, Variable};
        let Add { y: marker, .. } = denominator else { return false };
        let Mul { x: power, y: tag, .. } = marker.as_ref() else { return false };
        matches!(power.as_ref(), Variable(SymbolicVar::BetaPowers(7 | 18)))
            && matches!(tag.as_ref(), Constant(tag) if *tag == F::from_canonical_u32(NativeLookupKey::RequestByte as u32))
    }

    pub(crate) fn request_byte_mask(denominator: &SymbolicExpression<SymbolicVar, F>) -> u8 {
        use crate::schema::range::{byte_opcode_class, ALL_BYTE_DEMAND_MASK};
        use ::protocol::interaction::{ByteOpcode, NativeLookupKey};
        use SymbolicExpression::{Add, Constant, Mul, Variable};
        let Add { x: body, y: marker, .. } = denominator else { return 0 };
        let Mul { x: power, y: tag, .. } = marker.as_ref() else { return 0 };
        if !matches!(tag.as_ref(), Constant(tag) if *tag == F::from_canonical_u32(NativeLookupKey::RequestByte as u32))
        {
            return 0;
        }
        match power.as_ref() {
            Variable(SymbolicVar::BetaPowers(18)) => 1u8 << byte_opcode_class(ByteOpcode::BitVec),
            Variable(SymbolicVar::BetaPowers(7)) => {
                let mut cur = body.as_ref();
                while let Add { x, y, .. } = cur {
                    match y.as_ref() {
                        Variable(SymbolicVar::BetaPowers(2)) => {
                            return 1u8 << byte_opcode_class(ByteOpcode::OR);
                        }
                        Mul { x: lhs, y: rhs, .. }
                            if matches!(lhs.as_ref(), Variable(SymbolicVar::BetaPowers(2))) =>
                        {
                            if let Constant(op) = rhs.as_ref() {
                                for candidate in ByteOpcode::all() {
                                    if *op == F::from_canonical_u8(candidate as u8) {
                                        return 1u8 << byte_opcode_class(candidate);
                                    }
                                }
                                // Unassigned opcodes have no dictionary entry. They still
                                // need an integer bound to exclude characteristic-p sends.
                                return 1u8 << (crate::schema::range::BYTE_DEMAND_CLASSES - 1);
                            }
                            return ALL_BYTE_DEMAND_MASK;
                        }
                        _ => cur = x.as_ref(),
                    }
                }
                // `BetaPowers(2) * Constant(0)` folds away in `compress_lookup`;
                // opcode 0 is `ByteOpcode::AND`.
                1u8 << byte_opcode_class(ByteOpcode::AND)
            }
            _ => 0,
        }
    }

    fn compress_lookup(
        &self,
        encoding: ::protocol::interaction::NativeLookupKey,
        kind: SymbolicExpression<SymbolicVar, F>,
        values: impl IntoIterator<Item = SymbolicExpression<SymbolicVar, F>>,
    ) -> SymbolicExpression<SymbolicVar, F> {
        use ::protocol::interaction::{InteractionKind, NativeLookupKey};
        let encoding = match &kind {
            SymbolicExpression::Constant(kind)
                if encoding == NativeLookupKey::MemberBase
                    && [InteractionKind::Byte, InteractionKind::BitVec]
                        .into_iter()
                        .any(|namespace| *kind == F::from_canonical_u8(namespace as u8)) =>
            {
                NativeLookupKey::RequestByte
            }
            _ => encoding,
        };
        let mut denominator = self.alpha() + kind;
        // Native keys reserve the beta coefficient for the physical member.
        let mut power = if self.native_lookup_keys { 2 } else { 1 };
        for value in values {
            denominator += self.beta_powers[power].clone() * value;
            power += 1;
        }
        if self.native_lookup_keys {
            denominator += self.beta_powers[power].clone() * F::from_canonical_u32(encoding as u32);
        }
        denominator
    }

    pub fn owned_nodes(&self) -> usize {
        SymbolicExpression::reachable_nodes(
            self.preprocessed
                .iter()
                .chain(&self.main)
                .chain(&self.public)
                .chain(&self.beta_powers)
                .chain(&self.precomputed_lc_output)
                .chain(&self.gate)
                .chain(self.lookup_infos.iter().map(|lookup| &lookup.multiplicity))
                .chain(self.finite_lookups.iter().flat_map(|lookup| &lookup.values))
                .chain(self.retained_columns.iter().flat_map(|column| match column {
                    RetainedColumn::RequestLookup(_, selectors) => selectors.as_slice(),
                    _ => &[],
                })),
        )
    }

    /// Creates a new empty symbolic builder.
    pub fn new_empty() -> Self {
        Self {
            scoped: false,
            native_lookup_keys: false,
            allows_weighted_member_send: false,
            preprocessed: vec![],
            main: vec![],
            public: vec![],
            beta_powers: vec![],

            precomputed_lc_output: vec![],
            retained_columns: vec![],
            lookup_infos: vec![],
            request_sites: vec![],
            finite_lookups: vec![],
            finite_provider: None,
            gate: vec![],
        }
    }

    /// Sets the preprocessed trace width.
    pub fn with_preprocessed_width(&mut self, preprocessed_width: usize) {
        self.preprocessed = (0..preprocessed_width)
            .map(|i| SymbolicExpression::Variable(SymbolicVar::Preprocessed(i)))
            .collect();
    }

    /// Sets the main trace width.
    pub fn with_main_width(&mut self, main_width: usize) {
        self.main =
            (0..main_width).map(|i| SymbolicExpression::Variable(SymbolicVar::Main(i))).collect();
    }

    /// Sets the public values width.
    pub fn with_public_width(&mut self, public_width: usize) {
        self.public = (0..public_width)
            .map(|i| SymbolicExpression::Variable(SymbolicVar::Public(i)))
            .collect();
    }

    /// Sets the maximum beta power needed.
    pub fn width_max_beta_power(&mut self, max_beta_power: usize) {
        self.beta_powers = (0..(max_beta_power + 1))
            .map(|i| SymbolicExpression::Variable(SymbolicVar::BetaPowers(i)))
            .collect();
    }

    /// Returns the maximum degree of all constraints.
    pub fn get_max_degree(&self) -> usize {
        for (i, precomputed) in self.precomputed_lc_output.iter().enumerate() {
            assert!(
                precomputed.degree_multiple() <= 1,
                "degree > 1 for precomputed_lc[{i}] {:?}",
                self.precomputed_lc_output[i]
            )
        }
        for (i, lookup) in self.lookup_infos.iter().enumerate() {
            assert!(
                lookup.multiplicity.degree_multiple() <= 1,
                "degree > 1 for lookup[{i}].multiplicity"
            )
        }
        let mut max_degree = 0;
        for (i, gate) in self.gate.iter().enumerate() {
            if gate.degree_multiple() <= 1 {
                tracing::debug!("degree <= 1 for gate[{i}]");
            }
            max_degree = max_degree.max(gate.degree_multiple());
        }
        max_degree
    }

    pub(crate) fn build<A: NativeAir<Self> + AirSchema<F>>(air: &A, scoped: bool) -> Self {
        assert_eq!(NativeAir::width(air), BaseAir::width(air));
        let mut builder = Self::new_empty();
        builder.scoped = scoped;
        builder.native_lookup_keys = air.native_lookup_keys();
        builder.allows_weighted_member_send = air.allows_weighted_member_send();
        builder.finite_provider = air.finite_lookup_provider();
        builder.with_preprocessed_width(air.preprocessed_width());
        builder.with_main_width(NativeAir::width(air));
        builder.with_public_width(air.num_public_values());

        builder.width_max_beta_power(
            air.required_max_beta_power() + 2 * usize::from(builder.native_lookup_keys),
        );

        air.build(&mut builder);

        builder
    }

    fn retain_native_request(
        &mut self,
        kind: SymbolicExpression<SymbolicVar, F>,
        values: impl IntoIterator<Item = SymbolicExpression<SymbolicVar, F>>,
        mask: u32,
        selectors: Vec<SymbolicExpression<SymbolicVar, F>>,
    ) {
        assert!(self.native_lookup_keys);
        let lookup =
            self.compress_lookup(::protocol::interaction::NativeLookupKey::Request, kind, values);
        self.precomputed_lc_output.push(lookup);
        self.retained_columns.push(RetainedColumn::RequestLookup(mask, selectors));
    }
}

impl<F: Field + QuinticExtendable> NativeAirBuilder for SymbolicAirBuilder<F> {
    type F = F;

    type EF = F;

    type VarBase = SymbolicExpression<SymbolicVar, F>;

    type VarMaybeExt = SymbolicExpression<SymbolicVar, F>;

    type VarExt = SymbolicExpression<SymbolicVar, F>;

    type MatExt = RowMajorMatrix<Self::VarExt>;

    fn preprocessed(&self) -> &[Self::VarMaybeExt] {
        &self.preprocessed
    }

    fn main(&self) -> &[Self::VarMaybeExt] {
        &self.main
    }

    fn public(&self) -> &[Self::VarBase] {
        &self.public
    }

    fn alpha(&self) -> Self::VarExt {
        SymbolicExpression::Variable(SymbolicVar::Alpha)
    }

    fn beta_powers(&self) -> &[Self::VarExt] {
        &self.beta_powers
    }

    fn lookup_denominator<I>(&self, kind: Self::VarMaybeExt, values: I) -> Self::VarExt
    where
        I: IntoIterator<Item = Self::VarMaybeExt>,
    {
        self.compress_lookup(::protocol::interaction::NativeLookupKey::MemberBase, kind, values)
    }

    fn retain_global_request(
        &mut self,
        relation: ::protocol::interaction::native_request::Relation,
        tuple: Vec<Self::VarMaybeExt>,
        active: Self::VarMaybeExt,
        negative: bool,
    ) {
        use crate::engine::global_rows::RequestTemplate;
        assert!(tuple.len() + 2 <= ::protocol::interaction::NATIVE_LOOKUP_DEGREE_LIMIT);
        self.request_sites.push(RequestTemplate {
            relation,
            active: request_affine(&active),
            positive: tuple.iter().map(request_affine).collect(),
            opposite: None,
            negative,
            tally: false,
        });
    }

    fn retain_request_pair(
        &mut self,
        relation: ::protocol::interaction::native_request::Relation,
        positive: Vec<Self::VarMaybeExt>,
        negative: Vec<Self::VarMaybeExt>,
        active: Self::VarMaybeExt,
        tally: bool,
    ) {
        use crate::engine::global_rows::RequestTemplate;
        assert_eq!(positive.len(), negative.len());
        assert!(positive.len() + 2 <= ::protocol::interaction::NATIVE_LOOKUP_DEGREE_LIMIT);
        self.request_sites.push(RequestTemplate {
            relation,
            active: request_affine(&active),
            positive: positive.iter().map(request_affine).collect(),
            opposite: Some(negative.iter().map(request_affine).collect()),
            negative: false,
            tally,
        });
    }

    fn retain_request_lookup<I>(&mut self, kind: Self::VarMaybeExt, values: I)
    where
        I: IntoIterator<Item = Self::VarMaybeExt>,
    {
        let mask = match &kind {
            SymbolicExpression::Constant(label) => Relation::ALL
                .into_iter()
                .find(|&relation| *label == F::from_canonical_u16(relation as u16))
                .map_or(0, relation_bit),
            _ => 0,
        };
        self.retain_native_request(kind, values, mask, Vec::new());
    }

    fn retain_request_lookup_mux(
        &mut self,
        branches: &[(Relation, Self::VarMaybeExt)],
        values: impl IntoIterator<Item = Self::VarMaybeExt>,
    ) {
        let mut mask = 0;
        let mut selectors = Vec::with_capacity(branches.len());
        let kind = branches
            .iter()
            .map(|&(relation, ref selector)| {
                mask |= relation_bit(relation);
                selectors.push(selector.clone());
                selector.clone() * F::from_canonical_u16(relation as u16)
            })
            .sum();
        self.retain_native_request(kind, values, mask, selectors);
    }

    fn retain_cpu_effect_lookup(
        &mut self,
        kind: Self::VarMaybeExt,
        values: impl IntoIterator<Item = Self::VarMaybeExt>,
    ) {
        self.retain_native_request(kind, values, CPU_EFFECT_MASK, Vec::new());
    }

    fn retain_precomputed(&mut self, x: Self::VarExt) {
        self.precomputed_lc_output.push(x);
        self.retained_columns.push(RetainedColumn::Extension);
    }

    fn retain_byte_lookup_opcodes(
        &mut self,
        x: Self::VarExt,
        opcodes: &[::protocol::interaction::ByteOpcode],
    ) {
        self.precomputed_lc_output.push(x);
        let mask = crate::schema::range::byte_opcode_mask(opcodes);
        self.retained_columns.push(RetainedColumn::ByteLookup(mask));
    }

    fn uses_request_byte(&self) -> bool {
        self.native_lookup_keys
    }

    fn retain_mapped_finite_lookup(
        &mut self,
        namespace: crate::ir::air::FiniteLookupNamespace,
        values: &[Self::VarMaybeExt],
        address: fn(&[u32]) -> Option<usize>,
        mapping: crate::ir::air::FiniteLookupMapping,
    ) {
        self.retain_finite_lookup(namespace, values, address);
        self.finite_lookups.last_mut().unwrap().mapping = Some(mapping);
    }

    fn retain_finite_lookup(
        &mut self,
        namespace: crate::ir::air::FiniteLookupNamespace,
        values: &[Self::VarMaybeExt],
        address: fn(&[u32]) -> Option<usize>,
    ) {
        self.finite_lookups.push(FiniteSymbolicLookup {
            retained: self.precomputed_lc_output.len(),
            namespace,
            values: values.to_vec(),
            address,
            mapping: None,
        });
        let denominator = self.lookup_denominator(
            F::from_canonical_u32(namespace.kind).into(),
            core::iter::once(F::from_canonical_u32(namespace.schema).into())
                .chain(values.iter().cloned()),
        );
        self.retain_precomputed(denominator);
    }

    fn precomputed(&self) -> Self::MatExt {
        RowMajorMatrix::new_row(
            (0..self.precomputed_lc_output.len())
                .map(|i| SymbolicExpression::Variable(SymbolicVar::Precomputed(i)))
                .collect(),
        )
    }

    fn local_lookup(&mut self, multiplicity: Self::VarMaybeExt, is_send: bool) {
        self.lookup_infos.push(LookupInfo { multiplicity, is_send });
    }

    fn local_lookup_ext(&mut self, numerator: Self::VarExt, is_send: bool) {
        self.local_lookup(numerator, is_send);
    }

    fn row_index_limb(&self, origin: usize, high: bool) -> Self::VarMaybeExt {
        SymbolicExpression::Variable(SymbolicVar::RowIndexLimb { origin, high })
    }

    fn fragment_scope(&self) -> Self::VarMaybeExt {
        if self.scoped {
            SymbolicExpression::Variable(SymbolicVar::FragmentScope)
        } else {
            Self::zero_maybe()
        }
    }

    fn private_lookup_schema(&self, schema: Self::VarMaybeExt) -> Self::VarMaybeExt {
        if self.scoped {
            schema
                + self.fragment_scope()
                    * F::from_canonical_u32(crate::ir::air::PRIVATE_LOOKUP_SCHEMA_STRIDE)
        } else {
            schema
        }
    }

    fn is_first_row(&self) -> Self::VarMaybeExt {
        SymbolicExpression::Variable(SymbolicVar::IsFirstRow)
    }

    fn is_last_row(&self) -> Self::VarMaybeExt {
        SymbolicExpression::Variable(SymbolicVar::IsLastRow)
    }

    fn is_transition(&self) -> Self::VarMaybeExt {
        panic!("transition selectors are unsupported by NativeAir")
    }

    fn from_ef(ef: Self::EF) -> Self::VarExt {
        SymbolicExpression::Constant(ef)
    }

    fn pack_ext_limbs(limbs: &[Self::VarMaybeExt]) -> Self::VarExt {
        let degree = <F::EF as AbstractExtensionField<F>>::D;
        assert!(
            !limbs.is_empty() && limbs.len() <= degree,
            "extension limb count must be in 1..={degree}, got {}",
            limbs.len()
        );
        let theta = SymbolicExpression::from_ext(<F::EF as AbstractExtensionField<F>>::monomial(1));
        let mut limbs = limbs.iter().rev();
        let mut packed = limbs.next().expect("checked non-empty").clone();
        for limb in limbs {
            packed = theta.clone() * packed + limb.clone();
        }
        packed
    }

    fn assert_zero<I: Into<Self::VarMaybeExt>>(&mut self, x: I) {
        self.gate.push(x.into());
    }

    fn assert_zero_ext<I: Into<Self::VarExt>>(&mut self, x: I) {
        self.gate.push(x.into());
    }
}

#[cfg(test)]
mod selector_tests {
    use super::*;

    #[test]
    fn preflight_counts_shared_dag_without_unfolding() {
        type Expression = SymbolicExpression<SymbolicVar, crate::KoalaBear>;
        let mut expression = Arc::new(Expression::Constant(crate::KoalaBear::one()));
        for _ in 0..64 {
            expression = Arc::new(Expression::Add {
                x: expression.clone(),
                y: expression,
                degree_multiple: 0,
            });
        }
        assert_eq!(Expression::reachable_nodes([expression.as_ref(), expression.as_ref()]), 65);
    }

    #[test]
    #[should_panic(expected = "transition selectors are unsupported by NativeAir")]
    fn rejects_transition_at_symbolic_construction() {
        let builder = SymbolicAirBuilder::<crate::KoalaBear>::new_empty();
        builder.is_transition();
    }
}

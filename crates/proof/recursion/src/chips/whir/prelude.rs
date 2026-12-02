//! Fixed Core preparation geometry: original point, selectors, tail EQ and
//! complete input-height directory. Variable layout cursors close at the header.
use crate::{
    chips::{
        interaction_full_air::RecursionNativeAirBus, interaction_registry::*,
        transcript::bus::TranscriptEventBus, RecursionAirRows,
    },
    dsl::system::{RecursionProgram, RecursionRecord},
    seal::config::{EF, F},
};
use ::protocol::chip::{ChipIdentity, StaticChip};
use core::borrow::{Borrow, BorrowMut};
use derive::AlignedBorrow;
use p3_air::BaseAir;
use p3_field::{AbstractExtensionField, AbstractField, Field};
use p3_matrix::Matrix;
use prover_core::{
    engine::trace::CompressedMatrix,
    ir::air::{AirSchema, NativeAir, NativeAirBuilder, RowColumn},
};

fn inverse_count(n: usize) -> F {
    if n == 0 {
        F::zero()
    } else {
        f(n).inverse()
    }
}
fn f(n: usize) -> F {
    F::from_canonical_usize(n)
}
fn c<AB: NativeAirBuilder>(n: usize) -> AB::VarMaybeExt {
    AB::VarMaybeExt::from(AB::F::from_canonical_usize(n))
}
fn boolean<AB: NativeAirBuilder>(b: &mut AB, v: AB::VarMaybeExt) {
    b.assert_zero(v.clone() * (v - AB::one_maybe()));
}
fn unpack<AB: NativeAirBuilder>(bits: &[AB::VarMaybeExt]) -> AB::VarMaybeExt {
    bits.iter()
        .enumerate()
        .fold(AB::zero_maybe(), |s, (i, v)| s + v.clone() * AB::F::from_canonical_usize(1 << i))
}
fn bits<const N: usize>(n: usize) -> [F; N] {
    core::array::from_fn(|i| f((n >> i) & 1))
}
use crate::chips::whir::compact::{directory_capacity, OriginalSlots};
use pcs::whir::paired::MAX_TAIL_BITS;

pub const fn lookup_count(slots: OriginalSlots) -> usize {
    // Fixed edges, two order edges and one directory edge per slot, and
    // one pool count edge per slot for original-root readers.
    32 + MAX_TAIL_BITS + slots.count() * 4
}

#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct Geometry<T> {
    pub active: T,
    pub proof: T,
    pub header: T,
    pub selector: T,
    pub original: T,
    pub tail: T,
    pub catalog: T,
    pub index: T,
    pub source_height: T,
    pub tail_index: T,
    pub tail_bits: T,
    pub batch: T,
    pub height: T,
    pub first_catalog: T,
    pub last_catalog: T,
    pub selector_power: T,
    pub original_demand: T,
    pub air_live: [T; 24],
    pub pcs_live: [T; 20],
    pub tail_uses: [T; MAX_TAIL_BITS],
    pub tail_values: [T; MAX_TAIL_BITS],
    pub catalog_heights: [T; 20],
    pub leaf_coefficients: T,
}
const PREP: usize = Geometry::<u8>::width();
fn geometry(
    compact: pcs::whir::paired::CompactGeometry,
    contexts: usize,
    batches: usize,
) -> Vec<Geometry<F>> {
    let mut rows = Vec::new();
    for proof in 0..contexts {
        let base = Geometry {
            active: F::one(),
            proof: f(proof),
            header: F::zero(),
            selector: F::zero(),
            original: F::zero(),
            tail: F::zero(),
            catalog: F::zero(),
            index: F::zero(),
            source_height: F::zero(),
            tail_index: F::zero(),
            tail_bits: F::zero(),
            batch: F::zero(),
            height: F::zero(),
            first_catalog: F::zero(),
            last_catalog: F::zero(),
            selector_power: F::zero(),
            original_demand: F::zero(),
            air_live: [F::zero(); 24],
            pcs_live: [F::zero(); 20],
            tail_uses: [F::zero(); MAX_TAIL_BITS],
            tail_values: [F::zero(); MAX_TAIL_BITS],
            leaf_coefficients: F::zero(),
            catalog_heights: [F::zero(); 20],
        };
        rows.push(Geometry { header: F::one(), ..base.clone() });
        for index in 0..compact.prefix_bits() {
            rows.push(Geometry {
                selector: F::one(),
                index: f(index),
                selector_power: f(if compact.prefix_bits() == 5 && index >= 2 { 4 } else { 1 }),
                ..base.clone()
            });
        }
        for index in 0..compact.source_log_height() {
            rows.push(Geometry {
                original: F::one(),
                index: f(index),
                air_live: core::array::from_fn(|h| f(usize::from(h > index))),
                pcs_live: core::array::from_fn(|n| {
                    f(usize::from(n + 3 > index + compact.prefix_bits()))
                }),
                original_demand: if index >= compact.row_bits() {
                    f((index + 1..=compact.source_log_height())
                        .map(|h| 1 << h.saturating_sub(compact.row_bits()))
                        .sum())
                } else {
                    F::zero()
                },
                ..base.clone()
            });
        }
        for h in 0usize..=compact.source_log_height() {
            let t = h.saturating_sub(compact.row_bits());
            for u in 0..1 << t {
                rows.push(Geometry {
                    tail: F::one(),
                    source_height: f(h),
                    tail_index: f(u),
                    tail_bits: f(t),
                    tail_uses: core::array::from_fn(|i| f(usize::from(i < t))),
                    tail_values: core::array::from_fn(|i| {
                        if i < t {
                            f((u >> (t - 1 - i)) & 1)
                        } else {
                            F::zero()
                        }
                    }),
                    ..base.clone()
                });
            }
        }
        for batch in 0..batches {
            for h in (compact.prefix_bits()..=compact.physical_log_height()).rev() {
                rows.push(Geometry {
                    catalog: F::one(),
                    batch: f(batch),
                    height: f(h),
                    leaf_coefficients: f(if batch + 1 == batches { 5 } else { 1 }),
                    first_catalog: f(usize::from(h == compact.physical_log_height())),
                    last_catalog: f(usize::from(h == compact.prefix_bits())),
                    catalog_heights: core::array::from_fn(|i| f(usize::from(i + 3 == h))),
                    ..base.clone()
                });
            }
        }
    }
    rows
}
fn per_proof_rows(compact: pcs::whir::paired::CompactGeometry, batches: usize) -> usize {
    1 + compact.prefix_bits()
        + compact.source_log_height()
        + (0usize..=compact.source_log_height())
            .map(|h| 1 << h.saturating_sub(compact.row_bits()))
            .sum::<usize>()
        + directory_capacity(compact, batches)
}
pub fn info(
    proof: &crate::dsl::system::RecursionProofRecord,
    core: &crate::chips::whir::compact::CompactRecord,
) -> [F; 11] {
    [
        f(core.original_point.len()),
        f(core.inventory.physical_height),
        f(proof.proof_shape.chips.len()),
        F::zero(),
        f(core.inventory.layouts.iter().map(|l| l.pools().len()).sum()),
        f(core.preparation.blocks.len()),
        f(core.inventory.claim_count),
        f(core.claims_tidx),
        F::zero(),
        F::zero(),
        F::zero(),
    ]
}
#[cfg(test)]
pub(crate) fn height(compact: pcs::whir::paired::CompactGeometry) -> usize {
    height_for(compact, crate::chips::whir::CORE_SOURCE_CONTEXT_CAPACITY, 3)
}

fn height_for(
    compact: pcs::whir::paired::CompactGeometry,
    contexts: usize,
    batches: usize,
) -> usize {
    (per_proof_rows(compact, batches) * contexts).next_power_of_two()
}
#[repr(C)]
#[derive(Clone, Debug, AlignedBorrow)]
pub struct CorePreludeCols<
    T,
    const N: usize = { crate::chips::whir::compact::NATIVE_BATCHES },
    const M: usize = { lookup_count(OriginalSlots::Native) },
    const D: usize = 8,
> {
    pub lookup_mults: [T; M],
    pub active: T,
    pub air_heights: [T; 24],
    pub pcs_heights: [T; 20],
    pub chip_bits: [T; 8],
    pub id_base: T,
    pub prep_bits: [T; 8],
    pub has_prep: T,
    pub prep_inverse: T,
    pub pool_count_bits: [[T; 8]; N],
    pub block_bits: [T; 17],
    pub block_inverse: T,
    pub claim_bits: [T; 21],
    pub claims_tidx: T,
    pub layout_demand_bits: [T; 17],
    pub initial: [T; 5],
    pub value: [T; 5],
    pub tail_points: [[T; 5]; MAX_TAIL_BITS],
    pub tail_products: [[T; 5]; MAX_TAIL_BITS],
    pub demand_bits: [T; 17],
    pub query_slack: [T; 8],
    pub width_bits: [T; 21],
    pub nonempty: T,
    pub width_inverse: T,
    pub depth_in: T,
    pub depth_out: T,
    pub seen_out: T,
    pub seen_bits: [T; 5],
    pub first_height: T,
    pub seen_inverse: T,
    pub leaf_level: T,
    pub leaf_width: T,
    pub leaf_bits: [T; 8],
    pub leaf_slack: [T; 8],
    pub has_units: T,
    pub units_inverse: T,
    pub peak_count: T,
    pub peak_inverse: T,
    pub directory_count_bits: [[T; 5]; N],
    pub directory_base: T,
    pub directory_slack: [T; D],
    pub directory_demand_bits: [T; 9],
    pub directory_query_slack: [T; 8],
}

impl<T: AbstractField, const N: usize, const M: usize, const D: usize> CorePreludeCols<T, N, M, D> {
    fn integer(bits: &[T]) -> T {
        bits.iter()
            .enumerate()
            .fold(T::zero(), |s, (i, v)| s + v.clone() * T::from_canonical_usize(1 << i))
    }
    fn chips(&self) -> T {
        Self::integer(&self.chip_bits)
    }
    fn prep_count(&self) -> T {
        Self::integer(&self.prep_bits)
    }
    fn blocks(&self) -> T {
        Self::integer(&self.block_bits)
    }
    fn claims(&self) -> T {
        Self::integer(&self.claim_bits)
    }
    fn layout_demand(&self) -> T {
        Self::integer(&self.layout_demand_bits)
    }
    fn demand(&self) -> T {
        Self::integer(&self.demand_bits)
    }
    fn logical_width(&self) -> T {
        Self::integer(&self.width_bits)
    }
    fn seen_in(&self) -> T {
        Self::integer(&self.seen_bits)
    }
    fn leaf_demand(&self) -> T {
        Self::integer(&self.leaf_bits)
    }
    fn directory_demand(&self) -> T {
        Self::integer(&self.directory_demand_bits)
    }
    fn pool_count(&self, i: usize) -> T {
        Self::integer(&self.pool_count_bits[i])
    }
    fn pools(&self) -> T {
        (0..N).map(|i| self.pool_count(i)).fold(T::zero(), |sum, count| sum + count)
    }
    fn directory_count(&self, i: usize) -> T {
        Self::integer(&self.directory_count_bits[i])
    }
}

fn tc<T: AbstractField + From<F>>(n: usize) -> T {
    T::from(f(n))
}
fn tdot<T: AbstractField>(a: &[T], b: &[T]) -> T {
    a.iter().zip(b).fold(T::zero(), |s, (a, b)| s + a.clone() * b.clone())
}

fn core_prelude_mults<
    T: AbstractField + From<F> + core::ops::Mul<F, Output = T>,
    const N: usize,
    const M: usize,
    const D: usize,
>(
    g: &Geometry<T>,
    q: &CorePreludeCols<T, N, M, D>,
    slots: OriginalSlots,
) -> Vec<(bool, T)> {
    let mut out = Vec::with_capacity(lookup_count(slots));
    let a = q.active.clone();
    let hdr = a.clone() * g.header.clone();
    let sel = a.clone() * g.selector.clone();
    let orig = a.clone() * g.original.clone();
    let tail = a.clone() * g.tail.clone();
    let cat = a.clone() * g.catalog.clone();
    out.push((true, hdr.clone() * q.layout_demand().clone()));
    out.push((false, hdr.clone()));
    out.push((
        true,
        hdr.clone()
            * (q.pcs_heights
                .iter()
                .enumerate()
                .fold(T::zero(), |s, (i, v)| s + v.clone() * f(i + 3))
                + tc::<T>(2)),
    ));
    out.push((true, hdr.clone()));
    out.push((false, hdr.clone()));
    out.push((true, hdr.clone()));
    out.push((false, hdr.clone()));
    for _ in 0..slots.count() {
        out.push((true, hdr.clone()));
        out.push((false, hdr.clone()));
    }
    for _ in 0..5 {
        out.push((false, sel.clone()));
    }
    out.push((true, sel.clone() * g.selector_power.clone() * q.blocks().clone()));
    out.push((true, hdr.clone() * f(crate::chips::whir::batch_eq::CHALLENGE_READS)));
    let live = tdot::<T>(&g.air_live, &q.air_heights);
    out.push((false, a.clone() * live));
    out.push((true, orig * g.original_demand.clone()));
    let point_mult = g.selector.clone() + tdot::<T>(&g.pcs_live, &q.pcs_heights);
    out.push((true, a.clone() * point_mult));
    for i in 0..MAX_TAIL_BITS {
        out.push((false, tail.clone() * g.tail_uses[i].clone()));
    }
    out.push((true, tail * q.demand().clone()));
    out.push((false, cat.clone() * q.nonempty.clone()));
    out.push((true, cat.clone() * q.nonempty.clone() * q.demand().clone()));
    out.push((false, cat.clone() * (T::one() - g.first_catalog.clone())));
    out.push((true, cat.clone() * (T::one() - g.last_catalog.clone())));
    let at_peak = tdot::<T>(&g.catalog_heights, &q.pcs_heights);
    out.push((true, a.clone() * at_peak * q.nonempty.clone()));
    out.push((true, cat.clone() * g.last_catalog.clone() * q.has_units.clone()));
    out.push((true, cat.clone() * q.leaf_demand()));
    out.push((
        false,
        q.nonempty.clone() * q.leaf_demand() * (g.catalog.clone() - q.first_height.clone()),
    ));
    out.push((false, a - hdr.clone()));
    out.push((false, hdr.clone() * q.peak_count.clone()));
    out.push((true, T::zero()));
    out.push((true, T::zero()));
    out.push((true, cat.clone() * g.last_catalog.clone()));
    for _ in 0..slots.count() {
        out.push((false, hdr.clone()));
    }
    out.push((true, hdr.clone() * q.directory_demand().clone()));
    for batch in 0..N {
        out.push((true, hdr.clone() * q.pool_count(batch)));
    }
    out
}

fn ah<AB: NativeAirBuilder, const N: usize, const M: usize, const D: usize>(
    q: &CorePreludeCols<AB::VarMaybeExt, N, M, D>,
) -> AB::VarMaybeExt {
    q.air_heights
        .iter()
        .enumerate()
        .fold(AB::zero_maybe(), |s, (i, v)| s + v.clone() * AB::F::from_canonical_usize(i))
}
fn ph<AB: NativeAirBuilder, const N: usize, const M: usize, const D: usize>(
    q: &CorePreludeCols<AB::VarMaybeExt, N, M, D>,
) -> AB::VarMaybeExt {
    q.pcs_heights
        .iter()
        .enumerate()
        .fold(AB::zero_maybe(), |s, (i, v)| s + v.clone() * AB::F::from_canonical_usize(i + 3))
}
fn dot<AB: NativeAirBuilder>(a: &[AB::VarMaybeExt], b: &[AB::VarMaybeExt]) -> AB::VarMaybeExt {
    a.iter().zip(b).fold(AB::zero_maybe(), |s, (a, b)| s + a.clone() * b.clone())
}
fn layout<AB: NativeAirBuilder, const N: usize, const M: usize, const D: usize>(
    q: &CorePreludeCols<AB::VarMaybeExt, N, M, D>,
) -> Vec<AB::VarMaybeExt> {
    vec![
        ah::<AB, N, M, D>(q),
        ph::<AB, N, M, D>(q),
        q.chips().clone(),
        q.prep_count().clone(),
        q.pools().clone(),
        q.blocks().clone(),
        q.claims().clone(),
        q.claims_tidx.clone(),
        AB::zero_maybe(),
        AB::zero_maybe(),
        AB::zero_maybe(),
    ]
}
fn denominators<AB: NativeAirBuilder<F = F>, const N: usize, const M: usize, const D: usize>(
    b: &AB,
    g: &Geometry<AB::VarMaybeExt>,
    q: &CorePreludeCols<AB::VarMaybeExt, N, M, D>,
    pv: usize,
    compact: pcs::whir::paired::CompactGeometry,
    slots: OriginalSlots,
) -> Vec<AB::VarExt> {
    let bus = |s, p| RecursionNativeAirBus::new(s).denominator_for_proof(b, g.proof.clone(), p);
    let mut out = vec![
        bus(CORE_LAYOUT_INFO_SCHEMA, layout::<AB, N, M, D>(q)),
        bus(
            PROOF_SHAPE_SUMMARY_SCHEMA,
            vec![ah::<AB, N, M, D>(q), q.chips().clone(), c::<AB>(pv), q.id_base.clone()],
        ),
    ];
    let mut stmt =
        vec![ph::<AB, N, M, D>(q), ah::<AB, N, M, D>(q), q.claims().clone(), q.claims_tidx.clone()];
    stmt.extend(q.initial.iter().cloned());
    out.push(bus(CORE_STATEMENT_SCHEMA, stmt));
    out.push(bus(CORE_CLAIMS_CURSOR_SCHEMA, vec![AB::zero_maybe(), c::<AB>(0), c::<AB>(0)]));
    out.push(bus(CORE_CLAIMS_CURSOR_SCHEMA, vec![c::<AB>(N), c::<AB>(0), q.claims().clone()]));
    out.push(bus(CORE_GLOBAL_POOL_CHAIN_SCHEMA, vec![c::<AB>(0), c::<AB>(0), c::<AB>(0)]));
    out.push(bus(
        CORE_GLOBAL_POOL_CHAIN_SCHEMA,
        vec![q.pools().clone(), c::<AB>(0), q.blocks().clone()],
    ));
    for batch in 0..slots.count() {
        out.push(bus(
            CORE_POOL_ORDER_CHAIN_SCHEMA,
            vec![c::<AB>(batch), c::<AB>(0), c::<AB>(24), c::<AB>(0), c::<AB>(0), c::<AB>(0)],
        ));
        out.push(bus(
            CORE_POOL_ORDER_CHAIN_SCHEMA,
            vec![
                c::<AB>(batch),
                q.pool_count(batch).clone(),
                c::<AB>(24),
                c::<AB>(0),
                c::<AB>(0),
                c::<AB>(0),
            ],
        ));
    }
    for i in 0..5 {
        out.push(TranscriptEventBus::new().event(
            b,
            g.proof.clone(),
            q.claims_tidx.clone()
                + q.claims().clone() * f(5)
                + g.index.clone() * f(5)
                + c::<AB>(3 + i),
            c::<AB>(1),
            c::<AB>(0),
            q.value[i].clone(),
        ));
    }
    let mut sel = vec![g.index.clone()];
    sel.extend(q.value.iter().cloned());
    out.push(bus(CORE_SELECTOR_SCHEMA, sel));
    out.push(bus(
        CORE_BATCH_EQ_OFFSET_SCHEMA,
        vec![
            q.claims_tidx.clone()
                + q.claims().clone() * f(5)
                + c::<AB>(3 + 5 * compact.prefix_bits()),
        ],
    ));
    out.push(bus(
        BATCH_OPENING_POINT_SCHEMA,
        core::iter::once(g.index.clone()).chain(q.value.iter().cloned()).collect(),
    ));
    let mut original = vec![g.index.clone()];
    original.extend(q.value.iter().cloned());
    out.push(bus(CORE_ORIGINAL_POINT_SCHEMA, original));
    let mut point = vec![g.index.clone() + g.original.clone() * f(compact.prefix_bits())];
    point.extend(q.value.iter().cloned());
    out.push(bus(CORE_POINT_SCHEMA, point));
    for i in 0..MAX_TAIL_BITS {
        let mut v = vec![c::<AB>(compact.row_bits() + i)];
        v.extend(q.tail_points[i].iter().cloned());
        out.push(bus(CORE_ORIGINAL_POINT_SCHEMA, v));
    }
    let mut tail = vec![g.source_height.clone(), g.tail_index.clone()];
    tail.extend(q.value.iter().cloned());
    out.push(bus(CORE_TAIL_WEIGHT_SCHEMA, tail));
    out.push(bus(
        CORE_UNIT_WIDTH_SCHEMA,
        vec![g.batch.clone(), g.height.clone(), q.logical_width().clone()],
    ));
    out.push(bus(
        CORE_INPUT_CATALOG_SCHEMA,
        vec![
            q.directory_base.clone() + q.seen_in().clone(),
            g.batch.clone(),
            g.height.clone(),
            q.logical_width().clone(),
        ],
    ));
    out.push(bus(
        CORE_CATALOG_CHAIN_SCHEMA,
        vec![
            g.batch.clone(),
            g.height.clone(),
            q.depth_in.clone(),
            q.seen_in().clone(),
            q.directory_base.clone(),
        ],
    ));
    out.push(bus(
        CORE_CATALOG_CHAIN_SCHEMA,
        vec![
            g.batch.clone(),
            g.height.clone() - c::<AB>(1),
            q.depth_out.clone(),
            q.seen_out.clone(),
            q.directory_base.clone(),
        ],
    ));
    out.push(bus(CORE_PEAK_SCHEMA, vec![ph::<AB, N, M, D>(q)]));
    out.push(bus(
        CORE_MERKLE_SHAPE_SCHEMA,
        vec![
            g.batch.clone(),
            q.depth_out.clone() + q.seen_out.clone() - c::<AB>(1),
            q.seen_out.clone() - c::<AB>(1),
        ],
    ));
    out.push(bus(
        CORE_LEAF_GEOMETRY_SCHEMA,
        vec![
            g.batch.clone(),
            g.batch.clone() * f(32) + g.height.clone() + c::<AB>(2),
            q.leaf_level.clone(),
            q.leaf_width.clone(),
            q.seen_in() + q.first_height.clone() - c::<AB>(1),
        ],
    ));
    out.push(bus(MERKLE_INJECT_LEVEL_SCHEMA, vec![g.batch.clone(), q.leaf_level.clone()]));
    out.push(bus(CORE_LAYOUT_INFO_SCHEMA, layout::<AB, N, M, D>(q)));
    out.push(bus(CORE_PEAK_SCHEMA, vec![ph::<AB, N, M, D>(q)]));
    out.push(bus(CORE_PREP_WORD_SCHEMA, vec![c::<AB>(0), c::<AB>(1), c::<AB>(0)]));
    out.push(bus(CORE_PREP_WORD_SCHEMA, vec![c::<AB>(1), q.prep_count().clone(), c::<AB>(0)]));
    out.push(bus(
        CORE_DIRECTORY_BATCH_SCHEMA,
        vec![g.batch.clone(), q.directory_base.clone(), q.seen_out.clone()],
    ));
    let mut offset = AB::zero_maybe();
    for batch in 0..slots.count() {
        out.push(bus(
            CORE_DIRECTORY_BATCH_SCHEMA,
            vec![c::<AB>(batch), offset.clone(), q.directory_count(batch).clone()],
        ));
        offset = offset + q.directory_count(batch).clone();
    }
    out.push(bus(CORE_DIRECTORY_LENGTH_SCHEMA, vec![ph::<AB, N, M, D>(q), offset]));
    for batch in 0..N {
        out.push(bus(COMPOSITE_POOL_COUNT_SCHEMA, vec![c::<AB>(batch), q.pool_count(batch)]));
    }
    out.push(bus(CORE_PREFIX_SUM_SCHEMA, Vec::new()));
    out
}
#[derive(Clone, Debug)]
pub struct CorePreludeAir<
    const N: usize = { crate::chips::whir::compact::NATIVE_BATCHES },
    const M: usize = { lookup_count(OriginalSlots::Native) },
    const D: usize = 8,
> {
    contexts: usize,
    proof_start: usize,
    pv: usize,
    max_original_height: usize,
    compact: pcs::whir::paired::CompactGeometry,
    slots: OriginalSlots,
}
impl<const N: usize, const M: usize, const D: usize> CorePreludeAir<N, M, D> {
    pub(crate) fn program_parameters(&self) -> [usize; 10] {
        [
            N,
            M,
            D,
            self.contexts,
            self.proof_start,
            self.pv,
            self.max_original_height,
            self.compact.prefix_bits(),
            self.compact.source_log_height(),
            self.slots as usize,
        ]
    }
    pub fn with_contexts(mut self, contexts: usize) -> Self {
        assert!(contexts > 0 && contexts <= crate::chips::whir::CORE_SOURCE_CONTEXT_CAPACITY);
        self.contexts = contexts;
        self
    }
    /// The original-source reader authenticates all eleven layout fields,
    /// including the claims cursor, against its own setup-owned statement.
    pub fn for_original(
        pv: usize,
        role: crate::seal::config::ChildVerifierConfig,
        slots: OriginalSlots,
    ) -> Self {
        assert_eq!(N, slots.count());
        assert_eq!(M, lookup_count(slots));
        // Original role-specific height bounds are tied to the controller's
        // source directory. Prelude checks the shared physical layout; two
        // roles with the same layout must compile the same AIR inventory.
        Self {
            slots,
            max_original_height: role.compact_geometry().source_log_height(),
            contexts: crate::chips::whir::CORE_SOURCE_CONTEXT_CAPACITY,
            proof_start: 0,
            pv,
            compact: role.compact_geometry(),
        }
    }
    fn batches(&self) -> usize {
        N
    }
    pub(crate) fn for_bundle(mut self, proof: usize) -> Self {
        self.contexts = 1;
        self.proof_start = proof;
        self.compact = pcs::whir::paired::CompactGeometry::BUNDLE;
        self.max_original_height = self.compact.source_log_height();
        self
    }
    pub(crate) fn proof_start(&self) -> usize {
        self.proof_start
    }
    fn geometry(&self) -> Vec<Geometry<F>> {
        let mut rows = geometry(self.compact, self.contexts, self.batches());
        for row in &mut rows {
            row.proof += f(self.proof_start);
        }
        rows
    }
    fn height(&self) -> usize {
        height_for(self.compact, self.contexts, self.batches())
    }
}
impl<const N: usize, const M: usize, const D: usize> BaseAir<F> for CorePreludeAir<N, M, D> {
    fn width(&self) -> usize {
        CorePreludeCols::<u8, N, M, D>::width()
    }
}
impl<AB: NativeAirBuilder<F = F>, const N: usize, const M: usize, const D: usize> NativeAir<AB>
    for CorePreludeAir<N, M, D>
{
    fn width(&self) -> usize {
        CorePreludeCols::<u8, N, M, D>::width()
    }
    fn required_max_beta_power(&self) -> usize {
        13
    }
    fn build(&self, b: &mut AB) {
        {
            let g: &Geometry<AB::VarMaybeExt> = b.preprocessed().borrow();
            let q: &CorePreludeCols<AB::VarMaybeExt, N, M, D> = b.main().borrow();
            for d in denominators(b, g, q, self.pv, self.compact, self.slots) {
                b.retain_precomputed(d);
            }
        }
        {
            let r = b.project_columns({
                (0..PREP)
                    .map(RowColumn::Prep)
                    .chain((0..CorePreludeCols::<u8, N, M, D>::width()).map(RowColumn::Main))
            });
            let row = r.row_slice(0);
            let g: &Geometry<AB::VarMaybeExt> = row.as_ref()[..PREP].borrow();
            let q: &CorePreludeCols<AB::VarMaybeExt, N, M, D> = row.as_ref()[PREP..].borrow();
            for ((send, _), m) in
                core_prelude_mults(g, q, self.slots).into_iter().zip(&q.lookup_mults)
            {
                if send {
                    b.send(m.clone());
                } else {
                    b.recv(m.clone());
                }
            }
            b.local_lookup_ext(AB::pack_ext_limbs(&q.initial), false);
        }
        {
            let r = b.project_columns({
                (0..PREP)
                    .map(RowColumn::Prep)
                    .chain((0..CorePreludeCols::<u8, N, M, D>::width()).map(RowColumn::Main))
            });
            let row = r.row_slice(0);
            let g: &Geometry<AB::VarMaybeExt> = row.as_ref()[..PREP].borrow();
            let q: &CorePreludeCols<AB::VarMaybeExt, N, M, D> = row.as_ref()[PREP..].borrow();
            boolean(b, q.active.clone());
            b.assert_zero(q.active.clone() * (AB::one_maybe() - g.active.clone()));
            for flags in [&q.air_heights[..], &q.pcs_heights[..]] {
                for v in flags {
                    boolean(b, v.clone());
                }
                b.assert_eq(
                    flags.iter().cloned().fold(AB::zero_maybe(), |s, v| s + v),
                    q.active.clone(),
                );
            }
            for h in self.max_original_height + 1..q.air_heights.len() {
                b.assert_zero(q.air_heights[h].clone());
            }
            for flag in &q.pcs_heights[..self.compact.prefix_bits() - 3] {
                b.assert_zero(flag.clone());
            }
            for bit in &q.chip_bits {
                boolean(b, bit.clone());
            }
            for bit in &q.prep_bits {
                boolean(b, bit.clone());
            }
            boolean(b, q.has_prep.clone());
            b.assert_eq(q.prep_count().clone() * q.prep_inverse.clone(), q.has_prep.clone());
            b.assert_zero((q.active.clone() - q.has_prep.clone()) * q.prep_count().clone());
            for i in 0..N {
                for bit in &q.pool_count_bits[i] {
                    boolean(b, bit.clone());
                }
            }

            for bit in &q.block_bits {
                boolean(b, bit.clone());
            }
            b.assert_eq(q.blocks().clone() * q.block_inverse.clone(), q.active.clone());
            for bit in &q.claim_bits {
                boolean(b, bit.clone());
            }
            for bit in &q.layout_demand_bits {
                boolean(b, bit.clone());
            }
            for bit in &q.demand_bits {
                boolean(b, bit.clone());
            }
            // The original sumcheck transcript layout is the sole claims boundary.
            // Indexed predicates are affine selectors over the fixed geometry.
            let original_live = dot::<AB>(&g.air_live, &q.air_heights);
            for limb in 0..5 {
                b.assert_zero(
                    (q.active.clone() * g.original.clone() - original_live.clone())
                        * q.value[limb].clone(),
                );
            }
            for i in 0..MAX_TAIL_BITS {
                let used = g.tail_uses[i].clone();
                let bit = g.tail_values[i].clone();
                let z = AB::pack_ext_limbs(&q.tail_points[i]);
                let factor = AB::from_ef(AB::EF::one()) + z * (bit.clone() * f(2) - used.clone())
                    - AB::pack_ext_limbs(&[
                        bit,
                        AB::zero_maybe(),
                        AB::zero_maybe(),
                        AB::zero_maybe(),
                        AB::zero_maybe(),
                    ]);
                let previous = if i == 0 {
                    AB::from_ef(AB::EF::one())
                } else {
                    AB::pack_ext_limbs(&q.tail_products[i - 1])
                };
                b.assert_zero_ext(
                    (AB::pack_ext_limbs(&q.tail_products[i]) - previous * factor)
                        * g.tail.clone()
                        * q.active.clone(),
                );
            }
            b.assert_zero_ext(
                (AB::pack_ext_limbs(&q.value)
                    - AB::pack_ext_limbs(&q.tail_products[MAX_TAIL_BITS - 1]))
                    * g.tail.clone()
                    * q.active.clone(),
            );
            for bit in &q.width_bits {
                boolean(b, bit.clone());
            }
            boolean(b, q.nonempty.clone());
            b.assert_eq(q.logical_width().clone() * q.width_inverse.clone(), q.nonempty.clone());
            b.assert_zero((q.active.clone() - q.nonempty.clone()) * q.logical_width().clone());
            for h in 3..=22 {
                let taller = (3..h).fold(AB::zero_maybe(), |s, n| s + q.pcs_heights[n - 3].clone());
                b.assert_zero(g.catalog_heights[h - 3].clone() * q.nonempty.clone() * taller);
            }
            boolean(b, q.first_height.clone());
            for bit in &q.seen_bits {
                boolean(b, bit.clone());
            }
            b.assert_eq(
                q.seen_in().clone() * q.seen_inverse.clone(),
                q.active.clone() * g.catalog.clone() - q.first_height.clone(),
            );
            b.assert_zero(q.first_height.clone() * q.seen_in().clone());
            b.assert_zero(
                q.first_height.clone() * (AB::one_maybe() - q.active.clone() * g.catalog.clone()),
            );
            b.assert_zero(
                g.catalog.clone() * (q.seen_out.clone() - q.seen_in().clone() - q.nonempty.clone()),
            );
            b.assert_zero(
                g.catalog.clone()
                    * (q.depth_out.clone()
                        - q.depth_in.clone()
                        - q.first_height.clone()
                            * q.nonempty.clone()
                            * (g.height.clone() + c::<AB>(2) - q.depth_in.clone())),
            );
            b.assert_zero(g.first_catalog.clone() * q.depth_in.clone());
            b.assert_zero(g.first_catalog.clone() * q.seen_in().clone());
            for bit in &q.query_slack {
                boolean(b, bit.clone());
            }
            b.assert_zero(
                g.catalog.clone()
                    * (q.demand().clone() + unpack::<AB>(&q.query_slack)
                        - q.active.clone() * f(prover_core::protocol::COMPACT_NUM_QUERIES)),
            );
            b.assert_zero(
                g.catalog.clone()
                    * (q.leaf_level.clone() - q.depth_in.clone()
                        + q.active.clone() * (g.height.clone() + c::<AB>(3))
                        - q.seen_in().clone()
                        - q.first_height.clone() * (g.height.clone() + c::<AB>(3))),
            );
            b.assert_zero(
                g.catalog.clone()
                    * (q.leaf_width.clone()
                        - q.logical_width().clone() * g.leaf_coefficients.clone()),
            );
            for bit in &q.leaf_bits {
                boolean(b, bit.clone());
            }
            for bit in &q.leaf_slack {
                boolean(b, bit.clone());
            }
            b.assert_zero(
                g.catalog.clone()
                    * (q.leaf_demand().clone() + unpack::<AB>(&q.leaf_slack)
                        - q.active.clone() * f(prover_core::protocol::COMPACT_NUM_QUERIES)),
            );
            boolean(b, q.has_units.clone());
            b.assert_eq(q.seen_out.clone() * q.units_inverse.clone(), q.has_units.clone());
            b.assert_zero(
                (q.active.clone() * g.catalog.clone() - q.has_units.clone()) * q.seen_out.clone(),
            );
            // CORE_PEAK binds this value to one flag per nonempty root at the
            // maximum height. The authenticated root count is below the modulus.
            b.assert_zero(
                g.header.clone()
                    * (q.peak_count.clone() * q.peak_inverse.clone() - q.active.clone()),
            );
            for i in 0..self.batches() {
                for bit in &q.directory_count_bits[i] {
                    boolean(b, bit.clone());
                }
            }
            for bit in q.directory_slack.iter().chain(&q.directory_query_slack) {
                boolean(b, bit.clone());
            }
            for bit in &q.directory_demand_bits {
                boolean(b, bit.clone());
            }
            let length =
                (0..self.batches()).map(|i| q.directory_count(i)).reduce(|a, b| a + b).unwrap();
            b.assert_zero(
                g.header.clone()
                    * (length + unpack::<AB>(&q.directory_slack)
                        - q.active.clone() * f(directory_capacity(self.compact, self.batches()))),
            );
            b.assert_eq(
                q.directory_demand().clone() + unpack::<AB>(&q.directory_query_slack),
                g.header.clone() * q.active.clone() * f(prover_core::protocol::COMPACT_NUM_QUERIES),
            );
            for ((_, expected), actual) in
                core_prelude_mults(g, q, self.slots).into_iter().zip(&q.lookup_mults)
            {
                b.assert_eq(actual.clone(), expected);
            }
            b.assert_zero_ext(
                AB::pack_ext_limbs(&q.initial)
                    * (AB::one_maybe() - q.active.clone() * g.header.clone()),
            );
        }
    }
}
impl<const N: usize, const M: usize, const D: usize> AirSchema<F> for CorePreludeAir<N, M, D> {
    fn identity(&self) -> ChipIdentity {
        if self.compact == pcs::whir::paired::CompactGeometry::BUNDLE {
            return ChipIdentity::Static(StaticChip::WhirBundlePrelude);
        }
        match self.slots {
            OriginalSlots::Native => ChipIdentity::Static(StaticChip::WhirPrelude),
            OriginalSlots::Composite => ChipIdentity::Static(StaticChip::WhirRosterPrelude),
        }
    }
    fn preprocessed_width(&self) -> usize {
        PREP
    }
}

impl<const N: usize, const M: usize, const D: usize> RecursionAirRows for CorePreludeAir<N, M, D> {
    fn preprocessed_num_rows(&self, _: &RecursionProgram<F>, _: usize) -> Option<usize> {
        Some(self.height())
    }

    fn generate_preprocessed_trace(&self, _: &RecursionProgram<F>) -> Option<CompressedMatrix<F>> {
        let rows = self.geometry();
        let mut data = vec![F::zero(); rows.len() * PREP];
        for (dst, g) in data.chunks_exact_mut(PREP).zip(rows) {
            *<[_] as BorrowMut<Geometry<F>>>::borrow_mut(dst) = g;
        }
        Some(crate::chips::whir::common::compressed_values(data, PREP, self.height()))
    }

    fn included(&self, r: &RecursionRecord) -> bool {
        r.proof_records.iter().any(|p| {
            (self.proof_start..self.proof_start + self.contexts).contains(&p.proof_idx)
                && p.whir.compact.is_some()
        })
    }

    fn num_rows(&self, _: &RecursionRecord) -> Option<usize> {
        Some(self.height())
    }

    fn generate_trace(&self, r: &RecursionRecord) -> CompressedMatrix<F> {
        use p3_field::PrimeField32;
        let geometry = self.geometry();
        let populated = geometry
            .iter()
            .rposition(|g| {
                r.proof_records.iter().any(|p| {
                    p.proof_idx == g.proof.as_canonical_u32() as usize && p.whir.compact.is_some()
                })
            })
            .map_or(0, |i| i + 1);
        let mut data = vec![F::zero(); populated * CorePreludeCols::<u8, N, M, D>::width()];
        let proofs = r
            .proof_records
            .iter()
            .map(|p| (p.proof_idx, p))
            .collect::<std::collections::BTreeMap<_, _>>();
        let mut catalog_state = std::collections::BTreeMap::<(usize, usize), (usize, usize)>::new();
        for (dst, g) in data.chunks_exact_mut(CorePreludeCols::<u8, N, M, D>::width()).zip(geometry)
        {
            let proof_idx = g.proof.as_canonical_u32() as usize;
            let Some(proof) = proofs.get(&proof_idx) else {
                continue;
            };
            let Some(core) = &proof.whir.compact else {
                continue;
            };
            let q: &mut CorePreludeCols<F, N, M, D> = dst.borrow_mut();
            let h = core.original_point.len();
            let n = core.inventory.physical_height;
            let widths = crate::chips::whir::input::catalog_widths(core);
            let mut blocks_by_height = [0usize; 24];
            for layout in &core.inventory.layouts {
                for pool in layout.pools() {
                    blocks_by_height[pool.original_log_height] += pool.blocks;
                }
            }
            let counts: [usize; N] =
                core::array::from_fn(|i| widths[i].iter().filter(|&&n| n > 0).count());
            if !g.header.is_zero() {
                q.directory_count_bits = counts.map(bits);
                q.directory_slack = bits(
                    directory_capacity(self.compact, self.batches()) - counts.iter().sum::<usize>(),
                );
                let demand =
                    core.queries.iter().copied().collect::<std::collections::BTreeSet<_>>().len();

                q.directory_demand_bits = bits(demand);
                q.directory_query_slack = bits(prover_core::protocol::COMPACT_NUM_QUERIES - demand);
            }
            if !g.catalog.is_zero() {
                q.directory_base = f(counts[..g.batch.as_canonical_u32() as usize].iter().sum());
            }
            q.active = F::one();
            q.air_heights[h] = F::one();
            q.pcs_heights[n - 3] = F::one();

            q.chip_bits = bits(proof.proof_shape.chips.len());
            q.id_base = f(proof
                .proof_shape
                .chips
                .first()
                .map(|c| c.static_chip_id)
                .or_else(|| core.inventory.prep.first().map(|p| p.static_chip_id))
                .or_else(|| core.inventory.auxiliary.first().map(|p| p.0))
                .unwrap_or(0)
                / 128
                * 128);
            let prep = 0;

            q.prep_bits = bits(prep);
            q.has_prep = f(usize::from(prep != 0));
            q.prep_inverse = if prep == 0 { F::zero() } else { f(prep).inverse() };
            let pools = core.inventory.layouts.iter().map(|l| l.pools().len()).sum::<usize>();
            let blocks = core.preparation.blocks.len();

            q.pool_count_bits = core::array::from_fn(|b| bits(core.inventory.pool_count(b)));

            q.block_bits = bits(blocks);
            q.block_inverse = q.blocks().inverse();

            q.claim_bits = bits(core.inventory.claim_count);
            q.claims_tidx = f(core.claims_tidx);
            // Additional variable layout families add their actual request count
            // here; the accepted count is independently range constrained.
            let layout_demand = per_proof_rows(self.compact, self.batches())
                + pools
                + core
                    .inventory
                    .layouts
                    .iter()
                    .map(|layout| layout.source_dimensions().len())
                    .sum::<usize>();

            q.layout_demand_bits = bits(layout_demand);
            if !g.header.is_zero() {
                let initial = core.preparation.blocks.iter().map(|b| b.gamma * b.claim).sum::<EF>();
                q.initial.copy_from_slice(initial.as_base_slice());
            }
            let point = &core.original_point;
            if !g.selector.is_zero() {
                let i = g.index.as_canonical_u32() as usize;
                q.value.copy_from_slice(core.preparation.rho[i].as_base_slice());
            }
            if !g.original.is_zero() {
                let i = g.index.as_canonical_u32() as usize;
                q.value
                    .copy_from_slice(point.get(i).copied().unwrap_or(EF::zero()).as_base_slice());
            }
            if !g.tail.is_zero() {
                let h = g.source_height.as_canonical_u32() as usize;
                let t = h.saturating_sub(self.compact.row_bits());
                let u = g.tail_index.as_canonical_u32() as usize;
                let mut eta = EF::one();
                for i in 0..MAX_TAIL_BITS {
                    let z = point.get(self.compact.row_bits() + i).copied().unwrap_or(EF::zero());
                    q.tail_points[i].copy_from_slice(z.as_base_slice());
                    if i < t {
                        eta *= if (u >> (t - 1 - i)) & 1 == 1 { z } else { EF::one() - z };
                    }
                    q.tail_products[i].copy_from_slice(eta.as_base_slice());
                }
                q.value.copy_from_slice(eta.as_base_slice());

                q.demand_bits = bits(blocks_by_height[h]);
            }
            if !g.catalog.is_zero() {
                let batch = g.batch.as_canonical_u32() as usize;
                let n = g.height.as_canonical_u32() as usize;
                let width = widths[batch][n - 3];
                let state = catalog_state.entry((proof_idx, batch)).or_default();

                q.width_bits = bits(width);
                q.nonempty = f(usize::from(width > 0));
                q.width_inverse = if width == 0 { F::zero() } else { f(width).inverse() };
                q.leaf_level = f(if state.1 == 0 { 0 } else { state.0 - n - 2 + state.1 - 1 });
                q.leaf_width = f(width) * g.leaf_coefficients;
                q.depth_in = f(state.0);

                q.seen_bits = bits(state.1);
                q.seen_inverse = if state.1 == 0 { F::zero() } else { f(state.1).inverse() };
                q.first_height = f(usize::from(state.1 == 0));
                if width > 0 {
                    if state.1 == 0 {
                        state.0 = n + 2;
                    }
                    state.1 += 1;
                }
                q.depth_out = f(state.0);
                q.seen_out = f(state.1);
                let leaf_demand = if width == 0 {
                    0
                } else {
                    core.queries
                        .iter()
                        .map(|q| q >> (core.inventory.physical_height - n))
                        .collect::<std::collections::BTreeSet<_>>()
                        .len()
                };

                q.leaf_bits = bits(leaf_demand);
                q.leaf_slack = bits(prover_core::protocol::COMPACT_NUM_QUERIES - leaf_demand);
                q.has_units = f(usize::from(state.1 > 0));
                q.units_inverse = inverse_count(state.1);
                let demand =
                    core.queries.iter().copied().collect::<std::collections::BTreeSet<_>>().len();

                q.demand_bits = bits(demand);
                q.query_slack = bits(prover_core::protocol::COMPACT_NUM_QUERIES - demand);
            }
            let peaks = widths.iter().filter(|b| b[n - 3] > 0).count();

            q.peak_count = f(peaks);
            q.peak_inverse = q.peak_count.inverse();
            for (i, (_, multiplicity)) in
                core_prelude_mults(&g, q, self.slots).into_iter().enumerate()
            {
                q.lookup_mults[i] = multiplicity;
            }
        }
        crate::chips::whir::common::compressed_values(
            data,
            CorePreludeCols::<u8, N, M, D>::width(),
            self.height(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        chips::interaction_full_air::record_check::check_row, seal::config::ChildVerifierConfig,
    };

    #[test]
    fn claims_cursor_uses_the_trusted_child_transcript() {
        for role in
            [ChildVerifierConfig::Core, ChildVerifierConfig::Recursive, ChildVerifierConfig::Apex]
        {
            let batches = OriginalSlots::Native.count();
            let g = geometry(role.compact_geometry(), 1, batches).remove(0);
            let mut fixed = vec![F::zero(); PREP];
            *<[_] as BorrowMut<Geometry<F>>>::borrow_mut(fixed.as_mut_slice()) = g.clone();
            let air: CorePreludeAir = CorePreludeAir::for_original(18, role, OriginalSlots::Native);
            let mut row = vec![F::zero(); CorePreludeCols::<u8>::width()];
            let q: &mut CorePreludeCols<F> = row.as_mut_slice().borrow_mut();
            q.active = F::one();
            q.air_heights[10] = F::one();
            q.pcs_heights[13 - 3] = F::one();

            q.chip_bits = bits(1);

            q.pool_count_bits[0..3].copy_from_slice(&[bits(0), bits(1), bits(1)]);

            q.block_bits = bits(2);
            q.block_inverse = f(2).inverse();

            q.claim_bits = bits(16);
            q.layout_demand_bits = bits(1);
            q.claims_tidx = f(100);
            q.directory_slack = bits(directory_capacity(role.compact_geometry(), batches));
            q.directory_query_slack = bits(prover_core::protocol::COMPACT_NUM_QUERIES);

            q.peak_count = F::one();
            q.peak_inverse = F::one();
            q.lookup_mults = core_prelude_mults(&g, q, OriginalSlots::Native)
                .into_iter()
                .map(|(_, m)| m)
                .collect::<Vec<_>>()
                .try_into()
                .unwrap();
            let original = check_row(&air, &row, &fixed);
            assert_eq!(original.0, 0, "{role:?}");
            let q: &mut CorePreludeCols<F> = row.as_mut_slice().borrow_mut();
            q.claims_tidx += F::one();
            let shifted = check_row(&air, &row, &fixed);
            let layout = |terms: &[((u32, Vec<u32>), F)]| {
                terms
                    .iter()
                    .find(|((_, tuple), mult)| {
                        tuple[0] == CORE_LAYOUT_INFO_SCHEMA.interaction_idx.0 as u32
                            && !mult.is_zero()
                    })
                    .unwrap()
                    .0
                     .1[9]
            };
            assert_eq!(layout(&shifted.1), layout(&original.1) + 1);
        }
    }
}

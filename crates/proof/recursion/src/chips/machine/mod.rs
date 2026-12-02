//! Setup-owned arithmetic replay. Every wire occurrence is balanced against
//! its unique producer; transcript inputs consume real BLAKE event publications.
use crate::{
    chips::{
        interaction_full_air::RecursionNativeAirBus, interaction_registry::VERIFIER_WIRE_SCHEMA,
        RecursionAirRows,
    },
    dsl::{
        circuit::{BindingKind, Gate, Operation, Program, Witness},
        system::{RecursionProgram, RecursionRecord},
    },
    seal::config::{EF, F},
};
use ::protocol::chip::{BindingChip, StaticChip};
use p3_air::BaseAir;
use p3_field::{AbstractExtensionField, AbstractField, Field};
use p3_matrix::{dense::RowMajorMatrix, Matrix};
use prover_core::{
    engine::trace::{CompressedMatrix, PaddingRow},
    ir::air::{AirSchema, ChipIdentity, NativeAir, NativeAirBuilder, RowColumn},
};

mod arithmetic;
mod binding;
pub(crate) use arithmetic::RecordPrefix;
pub use arithmetic::{ArithmeticAir, ArithmeticRows};
pub use binding::{BindingAir, PublicAir};

pub type VerifierRecord = RecursionRecord;
pub type VerifierProgram = RecursionProgram<F>;
impl RecursionRecord {
    /// Immutable source publications for an inlined reader. Its arithmetic,
    /// bindings and public statement belong to the enclosing batch program.
    pub fn from_source_records(proofs: Vec<crate::dsl::system::RecursionProofRecord>) -> Self {
        let mut result = Self { proof_records: proofs, ..Default::default() };
        for proof in &result.proof_records {
            result.blake.record_transcript(proof.proof_idx, &proof.transcript);
            crate::chips::whir::coefficient::record_ranges(proof, &mut result.range);
            crate::chips::whir::group::record_ranges(proof, &mut result.range);
            crate::chips::whir::input::record_leaf_ranges(proof, &mut result.range);
            crate::chips::whir::layout::record_ranges(proof, &mut result.range);
            crate::chips::whir::terminal::record_ranges(proof, &mut result.range);
        }
        crate::chips::transcript::merkle_path::trace::register_merkle_source_hashes(&mut result);
        result
    }
    pub fn with_statement(mut self, statement: prover_core::schema::statement::Statement) -> Self {
        self.set_statement(statement);
        self
    }
}
fn f(n: usize) -> F {
    F::from_canonical_usize(n)
}

use crate::chips::whir::{
    compact::{OriginalSlots, COMPOSITE_BATCHES, COMPOSITE_DIRECTORY_BITS, NATIVE_BATCHES},
    prelude::{lookup_count, CorePreludeAir},
};

#[derive(Clone, Debug)]
pub enum VerificationAir {
    Scoped(Box<VerificationAir>),
    WhirRosterPrelude(
        CorePreludeAir<
            COMPOSITE_BATCHES,
            { lookup_count(OriginalSlots::Composite) },
            COMPOSITE_DIRECTORY_BITS,
        >,
    ),
    WhirRosterSource(crate::chips::whir::layout::CoreSourceAir<{ COMPOSITE_BATCHES }, 1>),
    WhirRosterPool(crate::chips::whir::layout::CorePoolAir<{ COMPOSITE_BATCHES }, 1>),
    WhirRosterLeafBase(
        crate::chips::whir::input::CoreLeafAir<
            1,
            COMPOSITE_BATCHES,
            { OriginalSlots::Composite as u8 },
        >,
    ),
    WhirRosterLeafExt(
        crate::chips::whir::input::CoreLeafAir<
            5,
            COMPOSITE_BATCHES,
            { OriginalSlots::Composite as u8 },
        >,
    ),
    WhirRosterInput(
        crate::chips::whir::input::CoreInputAir<
            COMPOSITE_BATCHES,
            COMPOSITE_DIRECTORY_BITS,
            { OriginalSlots::Composite as u8 },
        >,
    ),
    WhirHartSource(crate::chips::whir::layout::CoreSourceAir<NATIVE_BATCHES, 2>),
    WhirHartPool(crate::chips::whir::layout::CorePoolAir<NATIVE_BATCHES, 2>),
    WhirPrelude(CorePreludeAir<NATIVE_BATCHES, { lookup_count(OriginalSlots::Native) }, 8>),
    OriginalLeaf(
        crate::chips::whir::input::CoreLeafAir<1, NATIVE_BATCHES, { OriginalSlots::Native as u8 }>,
    ),
    OriginalLeafExt(
        crate::chips::whir::input::CoreLeafAir<5, NATIVE_BATCHES, { OriginalSlots::Native as u8 }>,
    ),
    OriginalInput(
        crate::chips::whir::input::CoreInputAir<NATIVE_BATCHES, 8, { OriginalSlots::Native as u8 }>,
    ),
    NativeBlake(crate::chips::compression::NativeBlake),
    Projection(crate::readers::reader::projection::ProjectionAir),
    Catalog(crate::readers::reader::projection::CatalogAir),
    Arithmetic(ArithmeticAir),
    Binding(BindingAir),
    Public(PublicAir),
    Shared(crate::chips::air::SharedAir),
    Round(crate::chips::whir::round::CoreRoundAir),
    Terminal(crate::chips::whir::terminal::CoreTerminalAir),
    Query(crate::chips::whir::query::CoreQueryAir),
    Merkle(crate::chips::whir::merkle::CoreMerkleAir),
}
macro_rules! dispatch {
    ($s:expr,$a:ident=>$e:expr) => {
        match $s {
            VerificationAir::Arithmetic($a) => $e,
            VerificationAir::Binding($a) => $e,
            VerificationAir::Public($a) => $e,
            VerificationAir::Shared($a) => $e,
            VerificationAir::WhirRosterPrelude($a) => $e,
            VerificationAir::WhirRosterSource($a) => $e,
            VerificationAir::WhirRosterPool($a) => $e,
            VerificationAir::WhirRosterLeafBase($a) => $e,
            VerificationAir::WhirRosterLeafExt($a) => $e,
            VerificationAir::WhirRosterInput($a) => $e,
            VerificationAir::WhirHartSource($a) => $e,
            VerificationAir::WhirHartPool($a) => $e,
            VerificationAir::WhirPrelude($a) => $e,
            VerificationAir::OriginalLeaf($a) => $e,
            VerificationAir::OriginalLeafExt($a) => $e,
            VerificationAir::OriginalInput($a) => $e,
            VerificationAir::NativeBlake($a) => $e,
            VerificationAir::Projection($a) => $e,
            VerificationAir::Catalog($a) => $e,
            VerificationAir::Round($a) => $e,
            VerificationAir::Terminal($a) => $e,
            VerificationAir::Query($a) => $e,
            VerificationAir::Merkle($a) => $e,
            VerificationAir::Scoped($a) => {
                let $a = $a.as_ref();
                $e
            }
        }
    };
}
macro_rules! inner_dispatch {
    ($s:expr,$a:ident=>$e:expr) => {
        match $s {
            VerificationAir::Shared($a) => $e,
            VerificationAir::WhirRosterPrelude($a) => $e,
            VerificationAir::WhirRosterSource($a) => $e,
            VerificationAir::WhirRosterPool($a) => $e,
            VerificationAir::WhirRosterLeafBase($a) => $e,
            VerificationAir::WhirRosterLeafExt($a) => $e,
            VerificationAir::WhirRosterInput($a) => $e,
            VerificationAir::WhirHartSource($a) => $e,
            VerificationAir::WhirHartPool($a) => $e,
            VerificationAir::WhirPrelude($a) => $e,
            VerificationAir::OriginalLeaf($a) => $e,
            VerificationAir::OriginalLeafExt($a) => $e,
            VerificationAir::OriginalInput($a) => $e,
            VerificationAir::NativeBlake($a) => $e,
            VerificationAir::Projection($a) => $e,
            VerificationAir::Catalog($a) => $e,
            VerificationAir::Round($a) => $e,
            VerificationAir::Terminal($a) => $e,
            VerificationAir::Query($a) => $e,
            VerificationAir::Merkle($a) => $e,
            VerificationAir::Scoped($a) => {
                let $a = $a.as_ref();
                $e
            }
            _ => unreachable!(),
        }
    };
}
#[derive(PartialEq, Eq, Hash)]
struct ChipProgramKey {
    family: std::mem::Discriminant<VerificationAir>,
    variant: Option<std::mem::Discriminant<crate::chips::air::SharedAir>>,
    scoped: bool,
    parameters: Vec<usize>,
    schemas: Vec<crate::chips::interaction_registry::RecursionInteractionSchema>,
}

impl ChipProgramKey {
    fn new(air: &VerificationAir) -> Self {
        use crate::chips::air::SharedAir as Shared;
        use VerificationAir::*;
        let scoped = matches!(air, Scoped(_));
        let air = air.unscoped();
        let mut key = Self {
            family: std::mem::discriminant(air),
            variant: None,
            scoped,
            parameters: Vec::new(),
            schemas: Vec::new(),
        };
        let geometry = |g: pcs::whir::paired::CompactGeometry, contexts: Option<usize>| {
            let mut fields = vec![g.prefix_bits(), g.source_log_height()];
            fields.extend(contexts);
            fields
        };
        key.parameters = match air {
            Scoped(_) => unreachable!("one scope around a verification AIR"),
            WhirRosterPrelude(a) => a.program_parameters().to_vec(),
            WhirPrelude(a) => a.program_parameters().to_vec(),
            WhirRosterPool(a) => geometry(a.0, a.1),
            WhirHartPool(a) => geometry(a.0, a.1),
            Arithmetic(a) => vec![*a as usize],
            Binding(a) => {
                key.schemas = a.0.clone();
                vec![a.1 as usize]
            }
            Public(a) => vec![a.0],
            NativeBlake(a) => vec![a.kind as usize, a.span],
            Round(a) => a.program_parameters().to_vec(),
            Query(a) => vec![a.contexts()],
            Shared(a) => {
                key.variant = Some(std::mem::discriminant(a));
                match a {
                    Shared::WhirGroupFold(a) => vec![a.slots() as usize],
                    Shared::WhirPrefix(a) => geometry(a.0, a.1),
                    Shared::CoreTerminalGeometry(a) => vec![usize::from(a.is_regional())],
                    Shared::MerklePath(_)
                    | Shared::WhirTwiddleTable(_)
                    | Shared::WhirCoefficient(_)
                    | Shared::WhirBatchEq(_)
                    | Shared::WhirColumn(_)
                    | Shared::Range8(_) => Vec::new(),
                }
            }
            WhirRosterSource(_)
            | WhirRosterLeafBase(_)
            | WhirRosterLeafExt(_)
            | WhirRosterInput(_)
            | WhirHartSource(_)
            | OriginalLeaf(_)
            | OriginalLeafExt(_)
            | OriginalInput(_)
            | Projection(_)
            | Catalog(_)
            | Terminal(_)
            | Merkle(_) => Vec::new(),
        };
        key
    }
}

impl VerificationAir {
    #[cfg(feature = "seal-bake")]
    pub(crate) fn seal_bake_universe() -> Vec<Self> {
        use crate::chips::interaction_registry::*;
        let optional = [
            REGION_PORT_PUBLISH,
            REGION_PORT_READ,
            REGION_REQUEST_SCHEMA,
            COMPOSITE_PROJECTION_SOURCE_SCHEMA,
            COMPOSITE_PROJECTION_COLUMN_SCHEMA,
            COMPOSITE_SOURCE_CATALOGUE_SCHEMA,
        ];
        let mut seen = std::collections::BTreeSet::new();
        let mut airs = Vec::new();
        for known in [false, true] {
            for mask in 0..1 << optional.len() {
                let program = Program {
                    bindings: optional
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| mask >> i & 1 == 1)
                        .map(|(_, schema)| crate::dsl::circuit::Binding {
                            schema: schema.interaction_idx.0,
                            send: false,
                            multiplicity: 0,
                            wires: Vec::new(),
                            kind: BindingKind::Base,
                        })
                        .collect(),
                    ..Program::default()
                };
                for air in Self::for_composite(&program, 1, known) {
                    if let Self::Binding(binding) = &air {
                        let schemas = binding
                            .0
                            .iter()
                            .map(|schema| schema.interaction_idx.0)
                            .collect::<Vec<_>>();
                        if !seen.insert((
                            binding.1,
                            binding.slots(),
                            binding.scope_class(),
                            schemas,
                        )) {
                            continue;
                        }
                    } else if mask != 0 {
                        continue;
                    }
                    airs.push(air);
                }
            }
        }
        airs.push(Self::Shared(crate::chips::air::SharedAir::CoreTerminalGeometry(
            crate::chips::whir::terminal::CoreTerminalGeometryAir::REGIONAL,
        )));
        airs
    }

    fn merge_bindings(airs: &mut Vec<Self>) {
        let mut groups = Vec::<BindingAir>::new();
        airs.retain(|air| {
            let Self::Binding(binding) = air else {
                return true;
            };
            if let Some(group) = groups.iter_mut().find(|group| {
                group.1 == binding.1
                    && group.slots() == binding.slots()
                    && group.scope_class() == binding.scope_class()
            }) {
                group.0.extend(binding.0.iter().copied());
            } else {
                groups.push(binding.clone());
            }
            false
        });
        airs.extend(groups.into_iter().map(Self::Binding));
    }
    pub(crate) fn regional(contexts: usize) -> Vec<Self> {
        use crate::chips::{
            air::SharedAir,
            interaction_registry::{REGION_PORT_PUBLISH, REGION_PORT_READ, REGION_REQUEST_SCHEMA},
            whir::{layout::CorePoolAir, prefix::CorePrefixAir},
        };
        use pcs::whir::paired::CompactGeometry;
        let program = Program::default();
        let mut airs = Self::for_original(&program, crate::seal::config::ChildVerifierConfig::Core);
        airs.extend(
            [REGION_PORT_PUBLISH, REGION_PORT_READ, REGION_REQUEST_SCHEMA]
                .map(|s| Self::Binding(BindingAir::single(s))),
        );
        Self::merge_bindings(&mut airs);
        let bundle = crate::readers::hart_rows::BUNDLE_PROOF_ID;
        let mut regional = Vec::new();
        for air in airs {
            match air {
                Self::WhirPrelude(air) => {
                    regional.push(Self::WhirPrelude(air.clone().with_contexts(1)));
                    regional.push(Self::WhirPrelude(air.for_bundle(bundle)));
                }
                Self::Round(air) => {
                    regional.push(Self::Round(air.with_contexts(1)));
                    regional.push(Self::Round(air.for_bundle(bundle)));
                }
                Self::WhirHartPool(_) => {
                    regional.push(Self::WhirHartPool(CorePoolAir(CompactGeometry::CORE, Some(0))));
                    regional.push(Self::WhirHartPool(CorePoolAir(
                        CompactGeometry::BUNDLE,
                        Some(bundle),
                    )));
                }
                Self::Shared(SharedAir::WhirPrefix(_)) => {
                    regional.push(Self::Shared(SharedAir::WhirPrefix(CorePrefixAir(
                        CompactGeometry::CORE,
                        Some(0),
                    ))));
                    regional.push(Self::Shared(SharedAir::WhirPrefix(CorePrefixAir(
                        CompactGeometry::BUNDLE,
                        Some(bundle),
                    ))));
                }
                Self::Shared(SharedAir::CoreTerminalGeometry(_)) => {
                    regional.push(Self::Shared(SharedAir::CoreTerminalGeometry(
                        crate::chips::whir::terminal::CoreTerminalGeometryAir::REGIONAL,
                    )))
                }
                air => regional.push(air.with_contexts(contexts)),
            }
        }
        regional.into_iter().map(Self::scope_private).collect()
    }

    pub(crate) fn scope_private(self) -> Self {
        if self.shared_region_provider() {
            self
        } else {
            Self::Scoped(Box::new(self))
        }
    }

    pub(crate) fn unscoped(&self) -> &Self {
        match self {
            Self::Scoped(air) => air,
            air => air,
        }
    }

    pub(crate) fn shared_region_provider(&self) -> bool {
        use crate::chips::{air::SharedAir, transcript::blake3::BlakeAir};
        matches!(
            self,
            Self::Shared(
                SharedAir::Range8(_)
                    | SharedAir::WhirTwiddleTable(_)
                    | SharedAir::CoreTerminalGeometry(_)
            )
        ) || matches!(
            self,
            Self::NativeBlake(crate::chips::compression::NativeBlake {
                kind: BlakeAir::Compression | BlakeAir::Initial | BlakeAir::Xor | BlakeAir::Mask,
                ..
            })
        )
    }

    pub(crate) fn scoped_name(name: &str) -> String {
        ChipIdentity::scoped_name(name)
    }

    pub fn with_contexts(self, contexts: usize) -> Self {
        match self {
            Self::WhirPrelude(air) => Self::WhirPrelude(air.with_contexts(contexts)),
            Self::WhirRosterPrelude(air) => Self::WhirRosterPrelude(air.with_contexts(contexts)),
            Self::Round(air) => Self::Round(air.with_contexts(contexts)),
            Self::Query(air) => Self::Query(air.with_contexts(contexts)),
            other => other,
        }
    }
    /// The recursive IR accepts lookup batches of two or four. A fixed degree
    /// five profile gives batch four for these AIRs and is shared by the
    /// native Bridge, its recording mirror and independent verification.
    pub fn chip(air: Self) -> prover_core::Chip<Self, F> {
        use prover_core::{Chip, CompiledAir};
        use std::{
            collections::HashMap,
            sync::{Arc, Mutex, OnceLock},
        };
        type Entry = Arc<OnceLock<Arc<CompiledAir<F>>>>;
        static CACHE: OnceLock<Mutex<HashMap<ChipProgramKey, Entry>>> = OnceLock::new();
        let key = ChipProgramKey::new(&air);
        let scoped = key.scoped;
        let entry =
            CACHE.get_or_init(Default::default).lock().unwrap().entry(key).or_default().clone();
        let compiled = entry.get_or_init(|| Arc::new(CompiledAir::new(&air, scoped))).clone();
        Chip::from_compiled(air, compiled, (!scoped).then_some(5))
    }
    /// The controller's child role fixes the Compact reader geometry.
    pub fn for_original(
        program: &Program,
        role: crate::seal::config::ChildVerifierConfig,
    ) -> Vec<Self> {
        Self::statement_registry(program, role, OriginalSlots::Native)
    }
    pub(crate) fn for_composite(program: &Program, contexts: usize, known: bool) -> Vec<Self> {
        use crate::chips::interaction_registry::*;
        let mut airs = Self::statement_registry(
            program,
            crate::seal::config::ChildVerifierConfig::Recursive,
            OriginalSlots::Composite,
        );
        if !known {
            for schema in [
                COMPOSITE_PROJECTION_SOURCE_SCHEMA,
                COMPOSITE_PROJECTION_COLUMN_SCHEMA,
                COMPOSITE_SOURCE_CATALOGUE_SCHEMA,
            ] {
                if !airs
                    .iter()
                    .any(|air| matches!(air, Self::Binding(binding) if binding.0.contains(&schema)))
                {
                    airs.push(Self::Binding(BindingAir::single(schema)));
                }
            }
        }
        Self::merge_bindings(&mut airs);
        if !known {
            airs.push(Self::Projection(crate::readers::reader::projection::ProjectionAir));
            airs.push(Self::Catalog(crate::readers::reader::projection::CatalogAir));
        }
        airs.into_iter().map(|air| air.with_contexts(contexts)).collect()
    }

    fn statement_registry(
        program: &Program,
        role: crate::seal::config::ChildVerifierConfig,
        slots: OriginalSlots,
    ) -> Vec<Self> {
        // Every role is verified by the same finite constraint universe. Role
        // differences live in preprocessing, never in witness-selected AIR IDs.
        use crate::chips::interaction_registry::*;
        let schemas = [
            PUBLIC_VALUE_SCHEMA,
            RANGE_CHECKER_SCHEMA,
            BLAKE_BLOCK_SCHEMA,
            BLAKE_RESULT_SCHEMA,
            BLAKE_TRANSCRIPT_EVENT_SCHEMA,
            BATCH_OPENING_POINT_SCHEMA,
            CORE_ACTIVE_CHIP_SCHEMA,
            COMPOSITE_PREP_SOURCE_SCHEMA,
            CORE_CLAIMS_CURSOR_SCHEMA,
            CORE_LAYOUT_INFO_SCHEMA,
            CORE_PREP_PRESENCE_SCHEMA,
            CORE_PREP_WORD_SCHEMA,
            MERKLE_COMMITMENT_ROOT_SCHEMA,
            PROOF_SHAPE_BATCH_DIM_SCHEMA,
            PROOF_SHAPE_SUMMARY_SCHEMA,
            WHIR_OPENED_EVAL_SCHEMA,
        ];
        let mut schemas = schemas.to_vec();
        for schema in [
            REGION_PORT_PUBLISH,
            REGION_PORT_READ,
            REGION_REQUEST_SCHEMA,
            COMPOSITE_PROJECTION_SOURCE_SCHEMA,
            COMPOSITE_PROJECTION_COLUMN_SCHEMA,
            COMPOSITE_SOURCE_CATALOGUE_SCHEMA,
        ] {
            if !schemas.contains(&schema)
                && program.bindings.iter().any(|b| b.schema == schema.interaction_idx.0)
            {
                schemas.push(schema);
            }
        }
        assert!(
            program
                .bindings
                .iter()
                .all(|b| schemas.iter().any(|s| s.interaction_idx.0 == b.schema)),
            "binding outside the trusted role registry"
        );
        let mut airs = Self::arithmetic_registry(program);
        airs.retain(|a| !matches!(a, Self::Binding(_) | Self::Public(_)));
        use crate::chips::{
            air::SharedAir,
            compression::NativeBlake,
            primitives::{bus::RangeCheckerBus, range::RangeCheckerAir},
            transcript::{blake3::BlakeAir, merkle_path::MerklePathAir},
            whir,
        };
        let geometry = role.compact_geometry();
        airs.extend(
            BlakeAir::ALL.into_iter().map(|kind| Self::NativeBlake(NativeBlake::new(kind))),
        );
        airs.extend([
            Self::Shared(SharedAir::MerklePath(MerklePathAir)),
            Self::Shared(SharedAir::WhirTwiddleTable(whir::WhirTwiddleTableAir::default())),
            Self::Shared(SharedAir::WhirGroupFold(whir::group::CoreGroupAir::for_original(slots))),
            Self::Shared(SharedAir::WhirCoefficient(whir::coefficient::CoreCoefficientAir)),
        ]);
        airs.extend(match slots {
            OriginalSlots::Native => [
                Self::OriginalLeaf(whir::input::CoreLeafAir),
                Self::OriginalLeafExt(whir::input::CoreLeafAir),
                Self::OriginalInput(whir::input::CoreInputAir),
            ],
            OriginalSlots::Composite => [
                Self::WhirRosterLeafBase(whir::input::CoreLeafAir),
                Self::WhirRosterLeafExt(whir::input::CoreLeafAir),
                Self::WhirRosterInput(whir::input::CoreInputAir),
            ],
        });
        airs.extend([
            Self::Shared(SharedAir::WhirPrefix(whir::prefix::CorePrefixAir(geometry, None))),
            Self::Shared(SharedAir::WhirBatchEq(whir::batch_eq::CoreBatchEqAir)),
            match slots {
                OriginalSlots::Native => Self::WhirHartSource(whir::layout::CoreSourceAir),
                OriginalSlots::Composite => Self::WhirRosterSource(whir::layout::CoreSourceAir),
            },
            Self::Shared(SharedAir::WhirColumn(whir::layout::CoreColumnAir)),
            match slots {
                OriginalSlots::Native => {
                    Self::WhirHartPool(whir::layout::CorePoolAir(geometry, None))
                }
                OriginalSlots::Composite => {
                    Self::WhirRosterPool(whir::layout::CorePoolAir(geometry, None))
                }
            },
            Self::Shared(SharedAir::CoreTerminalGeometry(
                whir::terminal::CoreTerminalGeometryAir::STANDALONE,
            )),
            Self::Shared(SharedAir::Range8(RangeCheckerAir::new(RangeCheckerBus::new()))),
            Self::NativeBlake(NativeBlake::compression_span(1)),
            Self::NativeBlake(NativeBlake::compression_span(2)),
            match slots {
                OriginalSlots::Native => {
                    Self::WhirPrelude(CorePreludeAir::for_original(18, role, slots))
                }
                OriginalSlots::Composite => {
                    Self::WhirRosterPrelude(CorePreludeAir::for_original(18, role, slots))
                }
            },
            Self::Round(whir::round::CoreRoundAir::for_original(role, slots)),
            Self::Terminal(whir::terminal::CoreTerminalAir),
            Self::Query(whir::query::CoreQueryAir::default()),
            Self::Merkle(whir::merkle::CoreMerkleAir),
        ]);
        airs.extend(schemas.into_iter().map(|s| Self::Binding(BindingAir::single(s))));
        airs.push(Self::Binding(BindingAir::transcript()));
        airs.push(Self::Public(PublicAir(prover_core::schema::statement::WIDTH)));
        Self::merge_bindings(&mut airs);
        airs
    }
    pub fn arithmetic_registry(program: &Program) -> Vec<Self> {
        let width = ::protocol::RECURSION_NUM_PV_ELTS;
        let mut airs = ArithmeticAir::ALL
            .into_iter()
            .filter(|a| program.gates.is_empty() || a.count(program) != 0)
            .map(Self::Arithmetic)
            .collect::<Vec<_>>();
        let ids =
            program.bindings.iter().map(|b| b.schema).collect::<std::collections::BTreeSet<_>>();
        for id in ids {
            let schema = crate::chips::interaction_registry::RECURSION_SCHEMAS
                .iter()
                .find(|s| s.interaction_idx.0 == id)
                .expect("registered binding");
            airs.push(Self::Binding(BindingAir::single(*schema)));
            if id == crate::chips::interaction_registry::PUBLIC_VALUE_SCHEMA.interaction_idx.0 {
                airs.push(Self::Public(PublicAir(width)));
            }
        }
        if program.bindings.iter().any(|b| b.kind == BindingKind::Transcript) {
            airs.push(Self::Binding(BindingAir::transcript()));
        }
        Self::merge_bindings(&mut airs);
        airs
    }

    pub fn required(program: &Program) -> Vec<ChipIdentity> {
        Self::for_original(program, crate::seal::config::ChildVerifierConfig::Core)
            .iter()
            .filter_map(|air| match air {
                Self::Arithmetic(a) if a.count(program) != 0 => Some(air.identity()),
                Self::Public(_)
                    if program.bindings.iter().any(|b| {
                        b.schema
                            == crate::chips::interaction_registry::PUBLIC_VALUE_SCHEMA
                                .interaction_idx
                                .0
                    }) =>
                {
                    Some(air.identity())
                }
                Self::Binding(a) if !a.bindings(program).is_empty() => Some(air.identity()),
                _ => None,
            })
            .collect()
    }
}
impl BaseAir<F> for VerificationAir {
    fn width(&self) -> usize {
        dispatch!(self,a=>BaseAir::<F>::width(a))
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for VerificationAir {
    fn width(&self) -> usize {
        dispatch!(self,a=>NativeAir::<AB>::width(a))
    }
    fn num_public_values(&self) -> usize {
        match self {
            Self::Public(air) => air.0,
            Self::Scoped(air) => NativeAir::<AB>::num_public_values(air.as_ref()),
            _ => 0,
        }
    }
    fn required_max_beta_power(&self) -> usize {
        dispatch!(self,a=>NativeAir::<AB>::required_max_beta_power(a))
    }
    fn finite_lookup_provider(&self) -> Option<prover_core::ir::air::FiniteLookupProvider> {
        dispatch!(self,a=>NativeAir::<AB>::finite_lookup_provider(a))
    }
    fn build(&self, b: &mut AB) {
        dispatch!(self,a=>a.build(b))
    }
}
impl AirSchema<F> for VerificationAir {
    fn identity(&self) -> ChipIdentity {
        match self {
            Self::Scoped(air) => ChipIdentity::Scoped(Box::new(air.identity())),
            _ => dispatch!(self,a=>AirSchema::<F>::identity(a)),
        }
    }
    fn preprocessed_width(&self) -> usize {
        dispatch!(self,a=>AirSchema::<F>::preprocessed_width(a))
    }
    fn padding_row(&self) -> Vec<F> {
        dispatch!(self,a=>AirSchema::<F>::padding_row(a))
    }
}

impl RecursionAirRows for VerificationAir {
    fn included(&self, r: &VerifierRecord) -> bool {
        match self {
            Self::Arithmetic(a) => a.included(r),
            Self::Binding(a) => a.included(r),
            Self::Public(a) => a.included(r),
            _ => inner_dispatch!(self,a=>a.included(r)),
        }
    }

    fn num_rows(&self, r: &VerifierRecord) -> Option<usize> {
        match self {
            Self::Arithmetic(a) => a.num_rows(r),
            Self::Binding(a) => a.num_rows(r),
            Self::Public(a) => a.num_rows(r),
            _ => inner_dispatch!(self,a=>a.num_rows(r)),
        }
    }

    fn generate_trace(&self, r: &VerifierRecord) -> CompressedMatrix<F> {
        if self.identity() == ChipIdentity::Static(StaticChip::Blake3CompressHead)
            && r.statement().is_none()
        {
            let sources = r.blake_sources();
            let layout = prover_core::schema::compression::Layout::new(
                sources.layout.compressions.len(),
                false,
            );
            if prover_core::diag_enabled() {
                tracing::debug!(
                    target: "zkdtvm::diagnostics",
                    "ZKDTVM_BRIDGE_BLAKE physical_compressions={} padded_compressions={} spans={:?}",
                    sources.layout.compressions.len(),
                    layout.heights.iter().sum::<usize>(),
                    layout.heights,
                );
                tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_BRIDGE_BLAKE_PURPOSES purposes={:?}", r.blake.purpose_census());
            }
        }
        match self {
            Self::Arithmetic(a) => a.generate_trace(r),
            Self::Binding(a) => a.generate_trace(r),
            Self::Public(a) => a.generate_trace(r),
            _ => inner_dispatch!(self,a=>a.generate_trace(r)),
        }
    }

    fn preprocessed_num_rows(&self, p: &VerifierProgram, n: usize) -> Option<usize> {
        match self {
            Self::Arithmetic(a) => a.preprocessed_num_rows(p, n),
            Self::Binding(a) => a.preprocessed_num_rows(p, n),
            Self::Public(a) => a.preprocessed_num_rows(p, n),
            _ => inner_dispatch!(self,a=>a.preprocessed_num_rows(p,n)),
        }
    }

    fn generate_preprocessed_trace(&self, p: &VerifierProgram) -> Option<CompressedMatrix<F>> {
        match self {
            Self::Arithmetic(a) => a.generate_preprocessed_trace(p),
            Self::Binding(a) => a.generate_preprocessed_trace(p),
            Self::Public(a) => a.generate_preprocessed_trace(p),
            _ => inner_dispatch!(self,a=>a.generate_preprocessed_trace(p)),
        }
    }
}

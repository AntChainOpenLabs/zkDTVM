//! Single-GPU specialized PQ signature proving engine unifying all 5 terminal modes
//! (`Direct`, `LeafSealSingle`, `LeafSealPair`, `LeafSealQuad`, `FoldSeal`) under one
//! 32-byte `PqSealKey`.
//!
//! Key architectural properties:
//! - Uses `recursion::chips::compression::NativeBlakeStage` so the entire `NativeBlake` group is
//!   staged directly through `NativeWitnessWriter` without CPU wide-trace materialization.
//! - Reserves formal `WorkingSet` -> `LocalWorkspace` leases on every stage (`DirectSeal`,
//!   `PqLeaf`, `LeafFold`, `TreeFold`, `LeafSeal*`, `FoldSeal`) with accurate host-resident byte
//!   accounting in `estimate_leaf_raw_bytes`.
//! - Uses a 1-deep CPU prefetch pipeline for single-GPU CUDA execution, overlapping CPU
//!   `LeafWitness` construction with GPU `PqLeaf` proving without background Rayon contention.

use std::sync::Arc;

use blake3_air::{
    blake3::NativeWitnessWriter,
    byte::{xor_fixed_trace, XOR_TABLE_HEIGHT, XOR_TABLE_PREP_WIDTH, XOR_TABLE_WIDTH},
};
use p3_field::AbstractField;
use p3_matrix::{
    compressed::{CompressedMatrix, PaddingRow},
    Dimensions,
};
use protocol::chip::{ChipIdentity, StaticChip};
use prover_core::{
    engine::{
        backend::{commit_named, Backend, Cpu, ReadyMainShape, SealBackend},
        proof::{ProvingKey, VerifyingKey},
        raw::{BackendTrace, RowBacking},
        recursive::SourceCatalog,
        row_protocol::prove_seal_with,
        working_set::{LocalWorkspace, WorkingSet},
    },
    ir::air::{stable_air_id, AirSchema},
    protocol::{NativeRecursiveSuite, SealSuite as TerminalSuite, Val as F},
    schema::{
        composite::{self, AirEntry, Authority, ComponentRole, PreparedComponent},
        compression::Layout as CompressionLayout,
        manifest::tree::Digest,
        statement::{self, Stage},
    },
    AirSet, Chip, PrepSource, ProofProtocol,
};
use recursion::{
    chips::{
        compression::NativeBlakeStage,
        machine::{PublicAir, VerificationAir, VerifierProgram, VerifierRecord},
        RecursionAirRows,
    },
    dsl::circuit::{ExecutionPlan, Program as CircuitProgram},
    readers::recursive::Key,
    seal::config::ChildVerifierConfig,
};

use crate::{
    air::{
        batch_agg::BatchPublicLayout,
        witness::{build_slh_dsa_witness, build_xmss_witness, LeafWitness},
        PqLeafAir,
    },
    hash::{blake3::Blake3Hash, PqHashSpec},
    recursion::{
        circuits::{
            compile_or_record_fold_seal, compile_or_record_leaf_fold, compile_or_record_leaf_seal,
            compile_or_record_tree_fold, COMPOSITE_CONTROLLER_ARITY, FOLD_SEAL_ARITY,
            LEAF_FOLD_ARITY, LEAF_SEAL_QUAD_ARITY, TREE_FOLD_ARITY,
        },
        compact_reader::{controller_authority, controller_key_from_vk, PqCertificate, PqRegistry},
    },
    spec::{
        build_recursive_statement, pq_application_id, slh_dsa::SlhDsaSignedMessage,
        xmss::XmssSignedMessage, BatchMode, PqStatement, Scheme, PQ_PUBLIC_LEN,
    },
    verifier::{
        codec::encode_pq_seal, derive_pq_seal_key, mode_pin, program::VerifierCatalog, PqModeVk,
        PqSealKey, PqSealMode,
    },
};

/// Bare `< 300 KB` proof artifact paired with its public statement.
#[derive(Clone, Debug)]
pub struct PqSeal {
    pub bytes: Vec<u8>,
    pub mode: PqSealMode,
    pub statement: PqStatement,
}

/// Construct the default CPU proving backend.
pub fn cpu_backend() -> Cpu {
    Cpu
}

/// Detect available host RAM from `/proc/meminfo`, defaulting to 128 GiB when unavailable.
pub fn default_working_set() -> Arc<WorkingSet> {
    let available = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|text| {
            text.lines().find_map(|line| {
                let rest = line.strip_prefix("MemAvailable:")?;
                let kb: usize = rest.split_whitespace().next()?.parse().ok()?;
                Some(kb.saturating_mul(1024))
            })
        })
        .unwrap_or(128usize << 30);
    WorkingSet::new(available)
}

/// Backend capable of proving all PQ stages (`Direct`, `PqLeaf`, `LeafFold`, `TreeFold`, `Seal`).
pub trait PqBackend:
    Backend<NativeRecursiveSuite, Ready: NativeWitnessWriter<Resident = Self::Resident>>
    + SealBackend<ReadySeal: NativeWitnessWriter<Resident = Self::Resident>>
{
}

impl<B> PqBackend for B where
    B: Backend<NativeRecursiveSuite, Ready: NativeWitnessWriter<Resident = Self::Resident>>
        + SealBackend<ReadySeal: NativeWitnessWriter<Resident = Self::Resident>>
{
}

/// Kind of intermediate Compact WHIR certificate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PqCertKind {
    Leaf,
    LeafFold,
    TreeFold,
}

/// Intermediate recursive proof node carrying its certificate and signature count.
#[derive(Clone)]
pub struct PqCert {
    pub kind: PqCertKind,
    pub sig_count: u32,
    pub(crate) certificate: PqCertificate,
}

/// One prepared terminal verification-circuit stage (`LeafSeal{Single,Pair,Quad}` or `FoldSeal`).
pub(crate) struct PreparedSealStage {
    mode: PqSealMode,
    plan: Arc<ExecutionPlan>,
    machine: AirSet<TerminalSuite, VerificationAir>,
    pk: ProvingKey<TerminalSuite>,
    vk: VerifyingKey<TerminalSuite>,
    catalog: SourceCatalog,
    mode_vk: PqModeVk,
}

/// One prepared Compact WHIR fold stage (`LeafFold` or `TreeFold`).
pub(crate) struct PreparedFoldStage {
    plan: Arc<ExecutionPlan>,
    machine: AirSet<NativeRecursiveSuite, VerificationAir>,
    #[cfg(feature = "cuda")]
    pk: ProvingKey<NativeRecursiveSuite>,
    key: Key,
    key_id: Digest,
    authority: Authority,
    component:
        Arc<PreparedComponent<prover_core::protocol::traits::ProverData<NativeRecursiveSuite>>>,
    catalog: SourceCatalog,
}

/// Unified single-GPU PQ signature proving & verification authority (`PqEngine` is the sole owner).
pub struct PqEngine {
    scheme: Scheme,
    scheme_tag: u32,
    working_set: Arc<WorkingSet>,

    // Mode 0: DirectSeal (0-layer PqLeafAir on TerminalSuite)
    direct_machine: AirSet<TerminalSuite, PqLeafAir>,
    direct_pk: ProvingKey<TerminalSuite>,
    direct_vk: VerifyingKey<TerminalSuite>,
    direct_catalog: SourceCatalog,
    direct_mode_vk: PqModeVk,

    // Compact WHIR PqLeaf + LeafOnly registry (11-15 chips)
    leaf_machine: AirSet<NativeRecursiveSuite, PqLeafAir>,
    #[cfg(feature = "cuda")]
    leaf_pk: ProvingKey<NativeRecursiveSuite>,
    leaf_key: Key,
    leaf_key_id: Digest,
    leaf_authority: Authority,
    leaf_component:
        Arc<PreparedComponent<prover_core::protocol::traits::ProverData<NativeRecursiveSuite>>>,
    leaf_catalog: SourceCatalog,
    leaf_registry: PqRegistry,

    // Modes 1..=3: Direct LeafOnly terminal seals (1, 2, 3..=4 leaves -> 0 fold hops)
    leaf_seal_single: PreparedSealStage,
    leaf_seal_pair: PreparedSealStage,
    leaf_seal_quad: PreparedSealStage,

    // High-fan-in LeafFold (1..=8 leaves -> 1 cert) + VerificationAir-only fold_registry
    leaf_fold: PreparedFoldStage,
    fold_registry: PqRegistry,

    // Homogeneous TreeFold (2..=4 folds -> 1 cert, for > 16 leaves)
    tree_fold: PreparedFoldStage,

    // Mode 4: Compact FoldSeal (1..=2 folds -> <= 285 KB PQ_SEAL)
    fold_seal: PreparedSealStage,

    // Unified external verifier catalog + 5 mode pins + single 32-byte PqSealKey
    catalog: VerifierCatalog,
    pins: [[u8; 32]; PqSealMode::COUNT],
    seal_key: PqSealKey,
}

fn xor_prep_source() -> Vec<PrepSource<'static, F>> {
    vec![PrepSource {
        identity: ChipIdentity::Static(StaticChip::Blake3Xor),
        dimensions: Dimensions { width: XOR_TABLE_PREP_WIDTH, height: XOR_TABLE_HEIGHT },
        generate: Box::new(
            || CompressedMatrix::from_full_matrix_no_padding(xor_fixed_trace::<F>()),
        ),
    }]
}

fn build_verification_machine<S: ProofProtocol>(
    suite: S,
    program: &CircuitProgram,
    contexts: usize,
    public_len: usize,
) -> AirSet<S, VerificationAir> {
    let mut airs = VerificationAir::for_original(program, ChildVerifierConfig::Recursive);
    for air in &mut airs {
        if let VerificationAir::Public(p) = air {
            *p = PublicAir(public_len);
        }
    }
    let chips: Vec<Chip<VerificationAir, F>> =
        airs.into_iter().map(|air| VerificationAir::chip(air.with_contexts(contexts))).collect();
    AirSet::new(suite, chips, public_len)
}

fn verification_prep_sources<'a, S: ProofProtocol>(
    machine: &'a AirSet<S, VerificationAir>,
    program: &'a VerifierProgram,
) -> Vec<PrepSource<'a, F>> {
    machine
        .chips
        .iter()
        .filter_map(|chip| {
            let height = chip.air.preprocessed_num_rows(program, 0)?;
            Some(PrepSource {
                identity: chip.identity(),
                dimensions: Dimensions { width: chip.air.preprocessed_width(), height },
                generate: Box::new(move || {
                    chip.air
                        .generate_preprocessed_trace(program)
                        .expect("declared PQ recursion Prep")
                }),
            })
        })
        .collect()
}

fn build_mode_vk<S: ProofProtocol, A: AirSchema<F>>(
    mode: PqSealMode,
    machine: &AirSet<S, A>,
    vk: &VerifyingKey<S>,
    mandatory: &[ChipIdentity],
    catalog: &VerifierCatalog,
) -> Result<PqModeVk, String>
where
    S::Pcs: pcs::whir::mlpcs::MlPCS<Commitment = prover_core::protocol::hash::ByteDigest>,
{
    let mut allowed_chips: Vec<u8> = machine
        .chips()
        .iter()
        .map(|c| catalog.chip_id(&c.name()))
        .collect::<Result<Vec<_>, _>>()
        .map_err(str::to_owned)?;
    allowed_chips.sort_unstable();

    let mut required_mask = 0u64;
    for id in mandatory {
        let cid = catalog.chip_id(&id.name()).map_err(str::to_owned)?;
        let rank = allowed_chips
            .binary_search(&cid)
            .map_err(|_| "mandatory chip missing from mode allowed set")?;
        required_mask |= 1u64 << rank;
    }

    let prep_chips = vk
        .chip_information
        .iter()
        .map(|(id, dims)| {
            let cid = catalog.chip_id(&id.name()).map_err(str::to_owned)?;
            let lh = u8::try_from(dims.height.ilog2()).map_err(|_| "prep height u8")?;
            Ok((cid, lh))
        })
        .collect::<Result<Vec<_>, String>>()?;

    Ok(PqModeVk {
        mode,
        commitment: vk.commit.into(),
        allowed_chips,
        required_mask,
        prep_chips,
        width_limit: whir_verify::MAX_PHYSICAL_WIDTH as u16,
    })
}

fn setup_fold_stage(
    compiled: crate::recursion::circuits::CompiledPqStage,
    contexts: usize,
    app_id: Digest,
    fold_registry: &PqRegistry,
    ws: &Arc<WorkingSet>,
) -> Result<PreparedFoldStage, String> {
    let plan = Arc::new(ExecutionPlan::new(Arc::clone(&compiled.program), compiled.tape));
    let program = VerifierProgram::for_arithmetic(compiled.program);
    let mut machine = build_verification_machine(
        NativeRecursiveSuite::default(),
        program.arithmetic(),
        contexts,
        statement::WIDTH,
    );
    machine.set_working_set(Some(Arc::clone(ws)))?;
    let (pk, vk) = machine.setup(F::zero(), verification_prep_sources(&machine, &program))?;
    let mandatory: Vec<String> = VerificationAir::required(program.arithmetic())
        .into_iter()
        .map(|id| id.name().into_owned())
        .collect();
    let key = controller_key_from_vk(Stage::Fold, COMPOSITE_CONTROLLER_ARITY, &vk, mandatory)
        .map_err(str::to_owned)?;
    let key_id = fold_registry.key_identity(&key).map_err(str::to_owned)?;
    let authority = controller_authority(app_id, key_id, &key);
    let component = Arc::new(PreparedComponent::from_key(
        &pk,
        key.prep.clone(),
        key.mandatory.clone(),
        ComponentRole::Controller { stage: Stage::Fold, arity: COMPOSITE_CONTROLLER_ARITY as u8 },
    ));
    let catalog = SourceCatalog::new(&machine, &vk);
    Ok(PreparedFoldStage {
        plan,
        machine,
        #[cfg(feature = "cuda")]
        pk,
        key,
        key_id,
        authority,
        component,
        catalog,
    })
}

fn setup_seal_stage_machine(
    compiled: crate::recursion::circuits::CompiledPqStage,
    contexts: usize,
    ws: &Arc<WorkingSet>,
) -> Result<
    (
        VerifierProgram,
        Arc<ExecutionPlan>,
        AirSet<TerminalSuite, VerificationAir>,
        ProvingKey<TerminalSuite>,
        VerifyingKey<TerminalSuite>,
        SourceCatalog,
    ),
    String,
> {
    let plan = Arc::new(ExecutionPlan::new(Arc::clone(&compiled.program), compiled.tape));
    let program = VerifierProgram::for_arithmetic(compiled.program);
    let mut machine = build_verification_machine(
        TerminalSuite::seal(),
        program.arithmetic(),
        contexts,
        PQ_PUBLIC_LEN,
    );
    machine.set_working_set(Some(Arc::clone(ws)))?;
    let (pk, vk) = machine.setup(F::zero(), verification_prep_sources(&machine, &program))?;
    let catalog = SourceCatalog::new(&machine, &vk);
    Ok((program, plan, machine, pk, vk, catalog))
}

fn active_record_shapes<S: ProofProtocol>(
    machine: &AirSet<S, VerificationAir>,
    record: &VerifierRecord,
) -> Result<Vec<(String, usize)>, String> {
    machine
        .chips
        .iter()
        .filter(|chip| chip.air.included(record))
        .map(|chip| {
            chip.air
                .num_rows(record)
                .map(|rows| (chip.name(), rows))
                .ok_or_else(|| format!("missing row count for {}", chip.name()))
        })
        .collect()
}

impl PqEngine {
    /// Recommended `DirectSeal` upper threshold for `XMSS-128` (`<= 285 KB`).
    pub const DEFAULT_XMSS_DIRECT_MAX: usize = 1024;
    /// Recommended recursive `PqLeaf` capacity for `XMSS-128` (`2^20` sweet spot).
    pub const DEFAULT_XMSS_LEAF_CAP: usize = 8192;
    /// Recommended `DirectSeal` upper threshold for `SLH-DSA-128s` (`<= 285 KB`).
    pub const DEFAULT_SLH_DIRECT_MAX: usize = 160;
    /// Recommended recursive `PqLeaf` capacity for `SLH-DSA-128s` (`2^20` sweet spot).
    pub const DEFAULT_SLH_LEAF_CAP: usize = 1024;

    /// Setup all stages and derive the unified 32-byte `PqSealKey` authenticating all 5 modes.
    pub fn setup(scheme: Scheme, working_set: Option<Arc<WorkingSet>>) -> Result<Self, String> {
        scheme.validate().map_err(str::to_owned)?;
        let ws = working_set.unwrap_or_else(default_working_set);
        let scheme_tag = scheme.tag(Blake3Hash::HASH_ID);
        let app_id = pq_application_id(scheme_tag);

        // 1. DirectSeal machine (TerminalSuite, 36 public words).
        let direct_chips: Vec<Chip<PqLeafAir, F>> =
            PqLeafAir::for_scheme(scheme).into_iter().map(Chip::new_terminal).collect();
        let mut direct_machine = AirSet::new(TerminalSuite::seal(), direct_chips, PQ_PUBLIC_LEN);
        direct_machine.set_working_set(Some(Arc::clone(&ws)))?;
        let (direct_pk, direct_vk) = direct_machine.setup(F::zero(), xor_prep_source())?;
        let direct_catalog = SourceCatalog::new(&direct_machine, &direct_vk);

        // 2. Compact WHIR PqLeaf machine + LeafOnly registry (11-15 chips only!).
        let leaf_chips: Vec<Chip<PqLeafAir, F>> =
            PqLeafAir::for_scheme_recursive(scheme).into_iter().map(Chip::new_terminal).collect();
        let mut leaf_machine =
            AirSet::new(NativeRecursiveSuite::default(), leaf_chips, statement::WIDTH);
        leaf_machine.set_working_set(Some(Arc::clone(&ws)))?;
        let (leaf_pk, leaf_vk) = leaf_machine.setup(F::zero(), xor_prep_source())?;
        let leaf_mandatory: Vec<String> =
            PqLeafAir::mandatory_identities_with_layout(scheme, BatchPublicLayout::Recursive)
                .into_iter()
                .map(|id| id.name().into_owned())
                .collect();
        let leaf_key = controller_key_from_vk(
            Stage::Fold,
            COMPOSITE_CONTROLLER_ARITY,
            &leaf_vk,
            leaf_mandatory,
        )
        .map_err(str::to_owned)?;
        let leaf_registry =
            PqRegistry::from_machine(leaf_machine.chips()).map_err(str::to_owned)?;
        let leaf_key_id = leaf_registry.key_identity(&leaf_key).map_err(str::to_owned)?;
        let leaf_authority = controller_authority(app_id, leaf_key_id, &leaf_key);
        let leaf_component = Arc::new(PreparedComponent::from_key(
            &leaf_pk,
            leaf_key.prep.clone(),
            leaf_key.mandatory.clone(),
            ComponentRole::Controller {
                stage: Stage::Fold,
                arity: COMPOSITE_CONTROLLER_ARITY as u8,
            },
        ));
        let leaf_catalog = SourceCatalog::new(&leaf_machine, &leaf_vk);

        // 3. VerificationAir-only `fold_registry` (zero PqLeafAir chips).
        let empty_prog = CircuitProgram::default();
        let fold_universe = build_verification_machine(
            NativeRecursiveSuite::default(),
            &empty_prog,
            LEAF_FOLD_ARITY,
            statement::WIDTH,
        );
        let fold_registry =
            PqRegistry::from_machine(fold_universe.chips()).map_err(str::to_owned)?;

        // 4. LeafSealSingle(1), LeafSealPair(2), LeafSealQuad(4) using LeafOnly static reader.
        let (ls1_prog, ls1_plan, ls1_mach, ls1_pk, ls1_vk, ls1_cat) = setup_seal_stage_machine(
            compile_or_record_leaf_seal(
                &leaf_registry,
                scheme_tag,
                &leaf_key,
                leaf_key_id,
                1,
                None,
                None,
            )?,
            1,
            &ws,
        )?;
        let (ls2_prog, ls2_plan, ls2_mach, ls2_pk, ls2_vk, ls2_cat) = setup_seal_stage_machine(
            compile_or_record_leaf_seal(
                &leaf_registry,
                scheme_tag,
                &leaf_key,
                leaf_key_id,
                2,
                None,
                None,
            )?,
            2,
            &ws,
        )?;
        let (ls4_prog, ls4_plan, ls4_mach, ls4_pk, ls4_vk, ls4_cat) = setup_seal_stage_machine(
            compile_or_record_leaf_seal(
                &leaf_registry,
                scheme_tag,
                &leaf_key,
                leaf_key_id,
                LEAF_SEAL_QUAD_ARITY,
                None,
                None,
            )?,
            LEAF_SEAL_QUAD_ARITY,
            &ws,
        )?;

        // 5. LeafFold (1..=8 leaves -> 1 cert, LeafOnly static reader).
        let leaf_fold = setup_fold_stage(
            compile_or_record_leaf_fold(
                &leaf_registry,
                scheme_tag,
                &leaf_key,
                leaf_key_id,
                None,
                None,
            )?,
            LEAF_FOLD_ARITY,
            app_id,
            &fold_registry,
            &ws,
        )?;

        // 6. TreeFold (2..=4 folds -> 1 cert, VerificationAir-only fold_registry).
        let tree_fold = setup_fold_stage(
            compile_or_record_tree_fold(
                &fold_registry,
                scheme_tag,
                leaf_fold.key_id,
                None,
                None,
                None,
            )?,
            TREE_FOLD_ARITY,
            app_id,
            &fold_registry,
            &ws,
        )?;

        // 7. FoldSeal (1..=2 folds -> <= 285 KB PQ_SEAL, VerificationAir-only fold_registry).
        let (fs_prog, fs_plan, fs_mach, fs_pk, fs_vk, fs_cat) = setup_seal_stage_machine(
            compile_or_record_fold_seal(
                &fold_registry,
                scheme_tag,
                leaf_fold.key_id,
                tree_fold.key_id,
                None,
                None,
            )?,
            FOLD_SEAL_ARITY,
            &ws,
        )?;

        // 8. Unified VerifierCatalog covering Direct + all 4 recursive terminal seals.
        let catalog_programs = direct_machine
            .chips()
            .iter()
            .map(|c| (c.name(), c.terminal_program()))
            .chain(ls1_mach.chips().iter().map(|c| (c.name(), c.terminal_program())))
            .chain(ls2_mach.chips().iter().map(|c| (c.name(), c.terminal_program())))
            .chain(ls4_mach.chips().iter().map(|c| (c.name(), c.terminal_program())))
            .chain(fs_mach.chips().iter().map(|c| (c.name(), c.terminal_program())));
        let catalog =
            VerifierCatalog::from_chip_programs(catalog_programs).map_err(str::to_owned)?;

        let direct_mandatory = PqLeafAir::mandatory_identities(scheme);
        let direct_mode_vk = build_mode_vk(
            PqSealMode::Direct,
            &direct_machine,
            &direct_vk,
            &direct_mandatory,
            &catalog,
        )?;

        let ls1_mode_vk = build_mode_vk(
            PqSealMode::LeafSealSingle,
            &ls1_mach,
            &ls1_vk,
            &VerificationAir::required(ls1_prog.arithmetic()),
            &catalog,
        )?;
        let ls2_mode_vk = build_mode_vk(
            PqSealMode::LeafSealPair,
            &ls2_mach,
            &ls2_vk,
            &VerificationAir::required(ls2_prog.arithmetic()),
            &catalog,
        )?;
        let ls4_mode_vk = build_mode_vk(
            PqSealMode::LeafSealQuad,
            &ls4_mach,
            &ls4_vk,
            &VerificationAir::required(ls4_prog.arithmetic()),
            &catalog,
        )?;
        let fs_mode_vk = build_mode_vk(
            PqSealMode::FoldSeal,
            &fs_mach,
            &fs_vk,
            &VerificationAir::required(fs_prog.arithmetic()),
            &catalog,
        )?;

        let pins = [
            mode_pin(&catalog.table_digest, &direct_mode_vk).map_err(|e| format!("{e:?}"))?,
            mode_pin(&catalog.table_digest, &ls1_mode_vk).map_err(|e| format!("{e:?}"))?,
            mode_pin(&catalog.table_digest, &ls2_mode_vk).map_err(|e| format!("{e:?}"))?,
            mode_pin(&catalog.table_digest, &ls4_mode_vk).map_err(|e| format!("{e:?}"))?,
            mode_pin(&catalog.table_digest, &fs_mode_vk).map_err(|e| format!("{e:?}"))?,
        ];
        let seal_key = derive_pq_seal_key(&catalog.protocol_id, scheme_tag, &pins);

        Ok(Self {
            scheme,
            scheme_tag,
            working_set: ws,
            direct_machine,
            direct_pk,
            direct_vk,
            direct_catalog,
            direct_mode_vk,
            leaf_machine,
            #[cfg(feature = "cuda")]
            leaf_pk,
            leaf_key,
            leaf_key_id,
            leaf_authority,
            leaf_component,
            leaf_catalog,
            leaf_registry,
            leaf_seal_single: PreparedSealStage {
                mode: PqSealMode::LeafSealSingle,
                plan: ls1_plan,
                machine: ls1_mach,
                pk: ls1_pk,
                vk: ls1_vk,
                catalog: ls1_cat,
                mode_vk: ls1_mode_vk,
            },
            leaf_seal_pair: PreparedSealStage {
                mode: PqSealMode::LeafSealPair,
                plan: ls2_plan,
                machine: ls2_mach,
                pk: ls2_pk,
                vk: ls2_vk,
                catalog: ls2_cat,
                mode_vk: ls2_mode_vk,
            },
            leaf_seal_quad: PreparedSealStage {
                mode: PqSealMode::LeafSealQuad,
                plan: ls4_plan,
                machine: ls4_mach,
                pk: ls4_pk,
                vk: ls4_vk,
                catalog: ls4_cat,
                mode_vk: ls4_mode_vk,
            },
            leaf_fold,
            fold_registry,
            tree_fold,
            fold_seal: PreparedSealStage {
                mode: PqSealMode::FoldSeal,
                plan: fs_plan,
                machine: fs_mach,
                pk: fs_pk,
                vk: fs_vk,
                catalog: fs_cat,
                mode_vk: fs_mode_vk,
            },
            catalog,
            pins,
            seal_key,
        })
    }

    /// Signature scheme configured for this engine.
    pub fn scheme(&self) -> Scheme {
        self.scheme
    }

    /// Compact 32-bit `(scheme, hash_id)` tag bound into statements and keys.
    pub fn scheme_tag(&self) -> u32 {
        self.scheme_tag
    }

    /// Authenticated verifier AIR catalog passed to `verify_pq_seal`.
    pub fn catalog(&self) -> &VerifierCatalog {
        &self.catalog
    }

    /// Unified 32-byte trusted verification key covering all five terminal Seal modes.
    pub fn seal_key(&self) -> PqSealKey {
        self.seal_key
    }

    /// Prepare one CUDA GPU device for single-GPU proving (optionally skipping `DirectSeal` NVRTC).
    #[cfg(feature = "cuda")]
    pub fn prepare_cuda_single(
        &self,
        device_id: usize,
        include_direct: bool,
    ) -> Result<cuda_backend::device::Device, String> {
        use prover_core::engine::backend::CoreBackend;
        let mut dev = cuda_backend::device::Device::new(device_id, self.working_set.clone())
            .map_err(str::to_owned)?;

        let mut seen = std::collections::BTreeSet::new();
        let mut all_prep = Vec::new();
        let mut push_prep = |traces: &[prover_core::engine::backend::OriginalMatrix]| {
            for m in traces {
                if seen.insert(m.id()) {
                    all_prep.push(m.clone());
                }
            }
        };
        if include_direct {
            push_prep(&self.direct_pk.traces);
        }
        push_prep(&self.leaf_pk.traces);
        push_prep(&self.leaf_seal_single.pk.traces);
        push_prep(&self.leaf_seal_pair.pk.traces);
        push_prep(&self.leaf_seal_quad.pk.traces);
        push_prep(&self.leaf_fold.pk.traces);
        push_prep(&self.tree_fold.pk.traces);
        push_prep(&self.fold_seal.pk.traces);
        dev.prepare_original_preprocessing(&all_prep).map_err(str::to_owned)?;

        let mut programs = Vec::new();
        if include_direct {
            for chip in self.direct_machine.chips() {
                programs.push((chip.terminal_program(), false));
            }
        }
        for chip in self.leaf_machine.chips() {
            programs.push((chip.terminal_program(), true));
        }
        for chip in self.leaf_fold.machine.chips() {
            programs.push((chip.terminal_program(), true));
        }
        for chip in self.tree_fold.machine.chips() {
            programs.push((chip.terminal_program(), true));
        }
        for seal_stage in
            [&self.leaf_seal_single, &self.leaf_seal_pair, &self.leaf_seal_quad, &self.fold_seal]
        {
            for chip in seal_stage.machine.chips() {
                programs.push((chip.terminal_program(), false));
            }
        }
        dev.prepare_programs(&programs).map_err(str::to_owned)?;
        Ok(dev)
    }

    // --------------------------------------------------------------------------------------------
    // DirectSeal (Mode 0)
    // --------------------------------------------------------------------------------------------

    /// Prove a small XMSS-128 batch directly with 0-layer `DirectSeal` (`PqSealMode::Direct`).
    pub fn prove_xmss_direct<B>(
        &self,
        batch: &[XmssSignedMessage],
        mode: BatchMode,
        backend: &B,
    ) -> Result<PqSeal, String>
    where
        B: SealBackend,
        B::ReadySeal: NativeWitnessWriter<Resident = B::Resident>,
    {
        let Scheme::Xmss128 { height } = self.scheme else {
            return Err("engine was set up for SLH-DSA, not XMSS".to_owned());
        };
        let witness = build_xmss_witness(height, batch, mode, BatchPublicLayout::Direct)?;
        self.prove_leaf_witness_direct(witness, backend)
    }

    /// Prove a small SLH-DSA-128s batch directly with 0-layer `DirectSeal` (`PqSealMode::Direct`).
    pub fn prove_slh_dsa_direct<B>(
        &self,
        batch: &[SlhDsaSignedMessage],
        mode: BatchMode,
        backend: &B,
    ) -> Result<PqSeal, String>
    where
        B: SealBackend,
        B::ReadySeal: NativeWitnessWriter<Resident = B::Resident>,
    {
        if self.scheme != Scheme::SlhDsa128s {
            return Err("engine was set up for XMSS, not SLH-DSA".to_owned());
        }
        let witness = build_slh_dsa_witness(batch, mode, BatchPublicLayout::Direct)?;
        self.prove_leaf_witness_direct(witness, backend)
    }

    fn prove_leaf_witness_direct<B>(
        &self,
        witness: LeafWitness,
        backend: &B,
    ) -> Result<PqSeal, String>
    where
        B: SealBackend,
        B::ReadySeal: NativeWitnessWriter<Resident = B::Resident>,
    {
        let LeafWitness { statement, chip_traces, compressions, mut aux_xor } = witness;
        let layout = CompressionLayout::new(compressions.len(), true);
        let public_values: Vec<F> = statement.to_fields().to_vec();

        let mut shapes: Vec<(String, usize)> =
            chip_traces.iter().map(|(name, m)| (name.clone(), m.total_height)).collect();
        for (name, _, height) in layout.spans(&compressions) {
            shapes.push((name.to_owned(), height));
        }
        shapes.push((
            ChipIdentity::Static(StaticChip::Blake3Xor).name().into_owned(),
            XOR_TABLE_HEIGHT,
        ));

        let inv = self.direct_catalog.inventory(&shapes, Stage::Seal).map_err(str::to_owned)?;
        let bounded_host = backend.execution_topology().device_offloaded_codewords;
        let [ws_bytes, early, rows, opening, base, device_algebra] =
            inv.workspace(self.direct_machine.config(), bounded_host).map_err(str::to_owned)?;
        let ws_lease = self.working_set.reserve(ws_bytes, "pq direct seal workspace")?;
        let local_ws = LocalWorkspace::admitted(Arc::new(ws_lease), early, rows, opening, None)
            .with_limits(base)
            .with_device_algebra(device_algebra);

        let stack = self.direct_machine.config().target_stack_log_height(
            Some(inv.height).max(self.direct_pk.preprocessed_pcs_stack_log_height),
        );
        let raw_bytes = estimate_leaf_raw_bytes(&chip_traces, &layout, bounded_host);

        let proof = backend
            .with_ready_seal(raw_bytes, Some(&local_ws), |ready, workspace| {
                let traces =
                    stage_leaf_traces(chip_traces, &compressions, layout, &mut aux_xor, ready)?;
                let data = commit_named(&self.direct_machine, traces, public_values, stack, ready)?;
                prove_seal_with(
                    &self.direct_machine,
                    &self.direct_pk,
                    data,
                    workspace,
                    ready,
                    |_, _| Ok(()),
                )
            })
            .map_err(str::to_owned)?;

        let bytes = encode_pq_seal(
            &proof,
            &self.direct_machine,
            &self.direct_vk,
            &self.catalog,
            &self.direct_mode_vk,
            &self.pins,
            &statement,
        )
        .map_err(str::to_owned)?;
        Ok(PqSeal { bytes, mode: PqSealMode::Direct, statement })
    }

    // --------------------------------------------------------------------------------------------
    // Compact WHIR PqLeaf
    // --------------------------------------------------------------------------------------------

    /// Prove one XMSS leaf chunk into a Compact WHIR `PqCert` (`PqCertKind::Leaf`).
    pub fn prove_xmss_leaf<B>(
        &self,
        batch: &[XmssSignedMessage],
        mode: BatchMode,
        backend: &B,
    ) -> Result<PqCert, String>
    where
        B: Backend<NativeRecursiveSuite>,
        B::Ready: NativeWitnessWriter<Resident = B::Resident>,
    {
        let Scheme::Xmss128 { height } = self.scheme else {
            return Err("engine was set up for SLH-DSA, not XMSS".to_owned());
        };
        let witness = build_xmss_witness(height, batch, mode, BatchPublicLayout::Recursive)?;
        self.prove_leaf_witness_compact(witness, backend)
    }

    /// Prove one SLH-DSA leaf chunk into a Compact WHIR `PqCert` (`PqCertKind::Leaf`).
    pub fn prove_slh_dsa_leaf<B>(
        &self,
        batch: &[SlhDsaSignedMessage],
        mode: BatchMode,
        backend: &B,
    ) -> Result<PqCert, String>
    where
        B: Backend<NativeRecursiveSuite>,
        B::Ready: NativeWitnessWriter<Resident = B::Resident>,
    {
        if self.scheme != Scheme::SlhDsa128s {
            return Err("engine was set up for XMSS, not SLH-DSA".to_owned());
        }
        let witness = build_slh_dsa_witness(batch, mode, BatchPublicLayout::Recursive)?;
        self.prove_leaf_witness_compact(witness, backend)
    }

    fn prove_leaf_witness_compact<B>(
        &self,
        witness: LeafWitness,
        backend: &B,
    ) -> Result<PqCert, String>
    where
        B: Backend<NativeRecursiveSuite>,
        B::Ready: NativeWitnessWriter<Resident = B::Resident>,
    {
        let LeafWitness { statement: pq_st, chip_traces, compressions, mut aux_xor } = witness;
        let layout = CompressionLayout::new(compressions.len(), false);
        let rec_statement = build_recursive_statement(
            pq_st.scheme_tag,
            pq_st.batch_commitment,
            pq_st.sig_count,
            pq_st.common_msg_flag,
            pq_st.common_msg_digest,
            false,
            [F::zero(); 16],
        )
        .map_err(str::to_owned)?;
        let public_values: Vec<F> = rec_statement.fields().to_vec();

        let mut shapes: Vec<(String, usize)> =
            chip_traces.iter().map(|(name, m)| (name.clone(), m.total_height)).collect();
        for (name, _, height) in layout.spans(&compressions) {
            shapes.push((name.to_owned(), height));
        }
        shapes.push((
            ChipIdentity::Static(StaticChip::Blake3Xor).name().into_owned(),
            XOR_TABLE_HEIGHT,
        ));

        let inv = self.leaf_catalog.inventory(&shapes, Stage::Fold).map_err(str::to_owned)?;
        let bounded_host = backend.execution_topology().device_offloaded_codewords;
        let [ws_bytes, early, rows, opening, base, device_algebra] =
            inv.workspace(self.leaf_machine.config(), bounded_host).map_err(str::to_owned)?;
        let ws_lease = self.working_set.reserve(ws_bytes, "pq leaf workspace")?;
        let local_ws = LocalWorkspace::admitted(Arc::new(ws_lease), early, rows, opening, None)
            .with_limits(base)
            .with_device_algebra(device_algebra);

        let prep_dims: Vec<Dimensions> =
            self.leaf_component.key.prep.iter().map(|(_, d)| *d).collect();
        let raw_bytes = estimate_leaf_raw_bytes(&chip_traces, &layout, bounded_host);
        let shape = ReadyMainShape {
            main: &inv.main,
            prep: &[&prep_dims],
            auxiliary: &inv.auxiliary,
            raw_bytes,
            cooperate: false,
        };

        let cert = backend
            .with_ready_main(
                self.leaf_machine.config(),
                shape,
                Some(&local_ws),
                |ready, workspace| {
                    let traces =
                        stage_leaf_traces(chip_traces, &compressions, layout, &mut aux_xor, ready)?;
                    let data =
                        commit_named(&self.leaf_machine, traces, public_values, None, ready)?;
                    let families = ordered_air_entries(&data);
                    let plan = composite::AdmittedPlan::new(
                        &self.leaf_machine,
                        &self.leaf_authority,
                        Vec::new(),
                        families,
                        data.public_values.clone(),
                    )?;
                    composite::prove_with(
                        plan,
                        |_| Arc::clone(&self.leaf_component),
                        None,
                        data,
                        workspace,
                        ready,
                        |_| {},
                    )
                },
            )
            .map_err(str::to_owned)?;

        Ok(PqCert { kind: PqCertKind::Leaf, sig_count: pq_st.sig_count, certificate: cert })
    }

    /// Independently verify any Compact WHIR `PqCert` (`Leaf`, `LeafFold`, or `TreeFold`).
    pub fn verify_cert(&self, cert: &PqCert) -> Result<(), &'static str> {
        match cert.kind {
            PqCertKind::Leaf => {
                composite::verify(&self.leaf_machine, &self.leaf_authority, &cert.certificate)
            }
            PqCertKind::LeafFold => composite::verify(
                &self.leaf_fold.machine,
                &self.leaf_fold.authority,
                &cert.certificate,
            ),
            PqCertKind::TreeFold => composite::verify(
                &self.tree_fold.machine,
                &self.tree_fold.authority,
                &cert.certificate,
            ),
        }
    }

    // --------------------------------------------------------------------------------------------
    // Fold stages (`LeafFold` & `TreeFold`) staged via `NativeBlakeStage`
    // --------------------------------------------------------------------------------------------

    /// Fold `1..=8` `PqLeaf` certificates into 1 `LeafFold` certificate.
    pub fn prove_leaf_fold<B>(&self, leaves: Vec<PqCert>, backend: &B) -> Result<PqCert, String>
    where
        B: Backend<NativeRecursiveSuite>,
        B::Ready: NativeWitnessWriter<Resident = B::Resident>,
    {
        if !(1..=LEAF_FOLD_ARITY).contains(&leaves.len()) {
            return Err(format!("prove_leaf_fold expects 1..={LEAF_FOLD_ARITY} leaves"));
        }
        let mut total_sigs = 0u32;
        let mut certs = Vec::with_capacity(leaves.len());
        for c in leaves {
            if c.kind != PqCertKind::Leaf {
                return Err("prove_leaf_fold accepts Leaf certificates only".to_owned());
            }
            total_sigs = total_sigs
                .checked_add(c.sig_count)
                .ok_or_else(|| "LeafFold signature count overflow".to_owned())?;
            certs.push(c.certificate);
        }
        let recorded = compile_or_record_leaf_fold(
            &self.leaf_registry,
            self.scheme_tag,
            &self.leaf_key,
            self.leaf_key_id,
            Some(certs),
            Some(&self.leaf_fold.plan),
        )?;
        let record = recorded.record.expect("live LeafFold record");
        self.prove_verification_fold(
            &self.leaf_fold,
            PqCertKind::LeafFold,
            total_sigs,
            record,
            backend,
        )
    }

    /// Fold `2..=4` `LeafFold` / `TreeFold` certificates into 1 `TreeFold` certificate.
    pub fn prove_tree_fold<B>(&self, children: Vec<PqCert>, backend: &B) -> Result<PqCert, String>
    where
        B: Backend<NativeRecursiveSuite>,
        B::Ready: NativeWitnessWriter<Resident = B::Resident>,
    {
        if !(2..=TREE_FOLD_ARITY).contains(&children.len()) {
            return Err(format!("prove_tree_fold expects 2..={TREE_FOLD_ARITY} fold children"));
        }
        let mut total_sigs = 0u32;
        let mut keyed = Vec::with_capacity(children.len());
        for c in children {
            let k = match c.kind {
                PqCertKind::LeafFold => &self.leaf_fold.key,
                PqCertKind::TreeFold => &self.tree_fold.key,
                PqCertKind::Leaf => {
                    return Err(
                        "prove_tree_fold accepts LeafFold/TreeFold certificates only".to_owned()
                    )
                }
            };
            total_sigs = total_sigs
                .checked_add(c.sig_count)
                .ok_or_else(|| "TreeFold signature count overflow".to_owned())?;
            keyed.push((k, c.certificate));
        }
        let recorded = compile_or_record_tree_fold(
            &self.fold_registry,
            self.scheme_tag,
            self.leaf_fold.key_id,
            Some(self.tree_fold.key_id),
            Some(keyed),
            Some(&self.tree_fold.plan),
        )?;
        let record = recorded.record.expect("live TreeFold record");
        self.prove_verification_fold(
            &self.tree_fold,
            PqCertKind::TreeFold,
            total_sigs,
            record,
            backend,
        )
    }

    fn prove_verification_fold<B>(
        &self,
        stage: &PreparedFoldStage,
        kind: PqCertKind,
        total_sigs: u32,
        record: VerifierRecord,
        backend: &B,
    ) -> Result<PqCert, String>
    where
        B: Backend<NativeRecursiveSuite>,
        B::Ready: NativeWitnessWriter<Resident = B::Resident>,
    {
        let public_values: Vec<F> = record.public_values();
        let shapes = active_record_shapes(&stage.machine, &record)?;
        let staged = NativeBlakeStage::prepare(&stage.machine, &record, &shapes);

        let inv = stage.catalog.inventory(&shapes, Stage::Fold).map_err(str::to_owned)?;
        let bounded_host = backend.execution_topology().device_offloaded_codewords;
        let [ws_bytes, early, rows, opening, base, device_algebra] =
            inv.workspace(stage.machine.config(), bounded_host).map_err(str::to_owned)?;
        let ws_lease = self.working_set.reserve(ws_bytes, "pq fold workspace")?;
        let local_ws = LocalWorkspace::admitted(Arc::new(ws_lease), early, rows, opening, None)
            .with_limits(base)
            .with_device_algebra(device_algebra);

        let prep_dims: Vec<Dimensions> = stage.component.key.prep.iter().map(|(_, d)| *d).collect();
        let shape = ReadyMainShape {
            main: &inv.main,
            prep: &[&prep_dims],
            auxiliary: &inv.auxiliary,
            raw_bytes: staged.raw_bytes(),
            cooperate: false,
        };

        let cert = backend
            .with_ready_main(stage.machine.config(), shape, Some(&local_ws), |ready, workspace| {
                let traces = staged.finish(&record, ready)?;
                drop(record);
                let data = commit_named(&stage.machine, traces, public_values, None, ready)?;
                let families = ordered_air_entries(&data);
                let plan = composite::AdmittedPlan::new(
                    &stage.machine,
                    &stage.authority,
                    Vec::new(),
                    families,
                    data.public_values.clone(),
                )?;
                composite::prove_with(
                    plan,
                    |_| Arc::clone(&stage.component),
                    None,
                    data,
                    workspace,
                    ready,
                    |_| {},
                )
            })
            .map_err(str::to_owned)?;

        Ok(PqCert { kind, sig_count: total_sigs, certificate: cert })
    }

    // --------------------------------------------------------------------------------------------
    // Terminal Recursive Seals (`LeafSeal{Single,Pair,Quad}` & `FoldSeal`)
    // --------------------------------------------------------------------------------------------

    /// Seal `1..=4` `PqLeaf` certificates directly via `LeafSealSingle` / `Pair` / `Quad`.
    pub fn prove_leaf_seal<B>(&self, leaves: Vec<PqCert>, backend: &B) -> Result<PqSeal, String>
    where
        B: SealBackend,
        B::ReadySeal: NativeWitnessWriter<Resident = B::Resident>,
    {
        let n = leaves.len();
        let (stage, arity) = match n {
            1 => (&self.leaf_seal_single, 1),
            2 => (&self.leaf_seal_pair, 2),
            3..=4 => (&self.leaf_seal_quad, LEAF_SEAL_QUAD_ARITY),
            _ => return Err(format!("prove_leaf_seal expects 1..=4 leaves, got {n}")),
        };
        let mut certs = Vec::with_capacity(n);
        for c in leaves {
            if c.kind != PqCertKind::Leaf {
                return Err("prove_leaf_seal accepts Leaf certificates only".to_owned());
            }
            certs.push(c.certificate);
        }
        let recorded = compile_or_record_leaf_seal(
            &self.leaf_registry,
            self.scheme_tag,
            &self.leaf_key,
            self.leaf_key_id,
            arity,
            Some(certs),
            Some(&stage.plan),
        )?;
        let record = recorded.record.expect("live LeafSeal record");
        let statement = recorded.pq_statement.expect("live LeafSeal statement");
        self.prove_terminal_verification_seal(stage, record, statement, backend)
    }

    /// Seal `1..=2` `LeafFold`/`TreeFold` certificates via compact `FoldSeal` (`<= 285 KB`).
    pub fn prove_fold_seal<B>(&self, folds: Vec<PqCert>, backend: &B) -> Result<PqSeal, String>
    where
        B: SealBackend,
        B::ReadySeal: NativeWitnessWriter<Resident = B::Resident>,
    {
        let n = folds.len();
        if !(1..=FOLD_SEAL_ARITY).contains(&n) {
            return Err(format!("prove_fold_seal expects 1..={FOLD_SEAL_ARITY} folds, got {n}"));
        }
        let mut keyed = Vec::with_capacity(n);
        for c in folds {
            let k = match c.kind {
                PqCertKind::LeafFold => &self.leaf_fold.key,
                PqCertKind::TreeFold => &self.tree_fold.key,
                PqCertKind::Leaf => {
                    return Err(
                        "prove_fold_seal accepts LeafFold/TreeFold certificates only".to_owned()
                    )
                }
            };
            keyed.push((k, c.certificate));
        }
        let recorded = compile_or_record_fold_seal(
            &self.fold_registry,
            self.scheme_tag,
            self.leaf_fold.key_id,
            self.tree_fold.key_id,
            Some(keyed),
            Some(&self.fold_seal.plan),
        )?;
        let record = recorded.record.expect("live FoldSeal record");
        let statement = recorded.pq_statement.expect("live FoldSeal statement");
        self.prove_terminal_verification_seal(&self.fold_seal, record, statement, backend)
    }

    fn prove_terminal_verification_seal<B>(
        &self,
        stage: &PreparedSealStage,
        record: VerifierRecord,
        statement: PqStatement,
        backend: &B,
    ) -> Result<PqSeal, String>
    where
        B: SealBackend,
        B::ReadySeal: NativeWitnessWriter<Resident = B::Resident>,
    {
        let public_values: Vec<F> = statement.to_fields().to_vec();
        let shapes = active_record_shapes(&stage.machine, &record)?;
        let staged = NativeBlakeStage::prepare(&stage.machine, &record, &shapes);

        let inv = stage.catalog.inventory(&shapes, Stage::Seal).map_err(str::to_owned)?;
        let bounded_host = backend.execution_topology().device_offloaded_codewords;
        let [ws_bytes, early, rows, opening, base, device_algebra] =
            inv.workspace(stage.machine.config(), bounded_host).map_err(str::to_owned)?;
        let ws_lease = self.working_set.reserve(ws_bytes, "pq terminal seal workspace")?;
        let local_ws = LocalWorkspace::admitted(Arc::new(ws_lease), early, rows, opening, None)
            .with_limits(base)
            .with_device_algebra(device_algebra);

        let stack = stage.machine.config().target_stack_log_height(
            Some(inv.height).max(stage.pk.preprocessed_pcs_stack_log_height),
        );
        let raw_bytes = staged.raw_bytes();

        let proof = backend
            .with_ready_seal(raw_bytes, Some(&local_ws), |ready, workspace| {
                let traces = staged.finish(&record, ready)?;
                drop(record);
                let data = commit_named(&stage.machine, traces, public_values, stack, ready)?;
                prove_seal_with(&stage.machine, &stage.pk, data, workspace, ready, |_, _| Ok(()))
            })
            .map_err(str::to_owned)?;

        let bytes = encode_pq_seal(
            &proof,
            &stage.machine,
            &stage.vk,
            &self.catalog,
            &stage.mode_vk,
            &self.pins,
            &statement,
        )
        .map_err(str::to_owned)?;
        Ok(PqSeal { bytes, mode: stage.mode, statement })
    }

    // --------------------------------------------------------------------------------------------
    // Automatic & Recursive Single-GPU Pipelines
    // --------------------------------------------------------------------------------------------

    /// Automatically route an XMSS-128 batch (`DirectSeal` <= 1024, otherwise recursive).
    pub fn prove_xmss_auto<B: PqBackend + Sync>(
        &self,
        batch: &[XmssSignedMessage],
        mode: BatchMode,
        backend: &B,
    ) -> Result<PqSeal, String> {
        if batch.len() <= Self::DEFAULT_XMSS_DIRECT_MAX {
            self.prove_xmss_direct(batch, mode, backend)
        } else {
            self.prove_xmss_recursive(batch, mode, Self::DEFAULT_XMSS_LEAF_CAP, backend)
        }
    }

    /// Automatically route an SLH-DSA-128s batch (`DirectSeal` <= 160, otherwise recursive).
    pub fn prove_slh_dsa_auto<B: PqBackend + Sync>(
        &self,
        batch: &[SlhDsaSignedMessage],
        mode: BatchMode,
        backend: &B,
    ) -> Result<PqSeal, String> {
        if batch.len() <= Self::DEFAULT_SLH_DIRECT_MAX {
            self.prove_slh_dsa_direct(batch, mode, backend)
        } else {
            self.prove_slh_dsa_recursive(batch, mode, Self::DEFAULT_SLH_LEAF_CAP, backend)
        }
    }

    /// Prove an arbitrary XMSS-128 batch via the single-GPU 1-deep prefetch pipeline.
    pub fn prove_xmss_recursive<B: PqBackend + Sync>(
        &self,
        batch: &[XmssSignedMessage],
        mode: BatchMode,
        leaf_cap: usize,
        backend: &B,
    ) -> Result<PqSeal, String> {
        let Scheme::Xmss128 { height } = self.scheme else {
            return Err("engine was set up for SLH-DSA, not XMSS".to_owned());
        };
        if batch.is_empty() || !leaf_cap.is_power_of_two() {
            return Err("invalid recursive XMSS batch or non-power-of-two leaf_cap".to_owned());
        }
        crate::air::witness::check_leaf_capacity(leaf_cap, self.scheme, false)?;
        let chunks: Vec<&[XmssSignedMessage]> = batch.chunks(leaf_cap).collect();
        self.prove_recursive_single_gpu(&chunks, backend, |slice| {
            build_xmss_witness(height, slice, mode, BatchPublicLayout::Recursive)
        })
    }

    /// Prove an arbitrary SLH-DSA-128s batch via the single-GPU 1-deep prefetch pipeline.
    pub fn prove_slh_dsa_recursive<B: PqBackend + Sync>(
        &self,
        batch: &[SlhDsaSignedMessage],
        mode: BatchMode,
        leaf_cap: usize,
        backend: &B,
    ) -> Result<PqSeal, String> {
        if self.scheme != Scheme::SlhDsa128s {
            return Err("engine was set up for XMSS, not SLH-DSA".to_owned());
        }
        if batch.is_empty() || !leaf_cap.is_power_of_two() {
            return Err("invalid recursive SLH-DSA batch or non-power-of-two leaf_cap".to_owned());
        }
        crate::air::witness::check_leaf_capacity(leaf_cap, self.scheme, false)?;
        let chunks: Vec<&[SlhDsaSignedMessage]> = batch.chunks(leaf_cap).collect();
        self.prove_recursive_single_gpu(&chunks, backend, |slice| {
            build_slh_dsa_witness(slice, mode, BatchPublicLayout::Recursive)
        })
    }

    /// Single-GPU 1-deep CPU prefetch pipeline:
    /// - 1..=4 leaves -> `LeafSeal{Single,Pair,Quad}` directly (0 fold hops);
    /// - 5..=8 leaves -> 1 x `LeafFold(5..=8)` -> `FoldSeal(1)`;
    /// - 9..=16 leaves -> `LeafFold(8)` + `LeafFold(1..=8)` -> `FoldSeal(2)`;
    /// - > 16 leaves -> `LeafFold(8)` chunks -> `TreeFold(2..=4)` waves -> `FoldSeal(1..=2)`.
    fn prove_recursive_single_gpu<T: Sync, B: PqBackend + Sync>(
        &self,
        chunks: &[&[T]],
        backend: &B,
        build_witness: impl Fn(&[T]) -> Result<LeafWitness, String> + Sync,
    ) -> Result<PqSeal, String> {
        let n_chunks = chunks.len();
        if n_chunks == 0 {
            return Err("cannot seal empty leaf list".to_owned());
        }

        // 1-deep CPU prefetch: while GPU proves Leaf[i], CPU builds LeafWitness[i + 1].
        let leaves: Vec<PqCert> = if n_chunks == 1 {
            vec![self.prove_leaf_witness_compact(build_witness(chunks[0])?, backend)?]
        } else {
            let (tx, rx) = std::sync::mpsc::sync_channel::<Result<LeafWitness, String>>(1);
            std::thread::scope(|s| -> Result<Vec<PqCert>, String> {
                let build_witness = &build_witness;
                s.spawn(move || {
                    for chunk in chunks {
                        let res = build_witness(chunk);
                        let is_err = res.is_err();
                        if tx.send(res).is_err() || is_err {
                            break;
                        }
                    }
                });
                let mut out = Vec::with_capacity(n_chunks);
                for _ in 0..n_chunks {
                    let w = rx
                        .recv()
                        .map_err(|_| "leaf witness producer terminated early".to_owned())??;
                    out.push(self.prove_leaf_witness_compact(w, backend)?);
                }
                Ok(out)
            })?
        };

        // Fast path: 1..=4 leaves seal directly without any fold stage.
        if leaves.len() <= LEAF_SEAL_QUAD_ARITY {
            return self.prove_leaf_seal(leaves, backend);
        }

        // Group leaves into canonical chunks of up to 8 for `LeafFold`.
        let mut fold_nodes: Vec<PqCert> =
            Vec::with_capacity(leaves.len().div_ceil(LEAF_FOLD_ARITY));
        let mut it = leaves.into_iter();
        loop {
            let mut group = Vec::with_capacity(LEAF_FOLD_ARITY);
            for _ in 0..LEAF_FOLD_ARITY {
                if let Some(leaf) = it.next() {
                    group.push(leaf);
                } else {
                    break;
                }
            }
            if group.is_empty() {
                break;
            }
            fold_nodes.push(self.prove_leaf_fold(group, backend)?);
        }

        // Reduce upper waves with 4-ary `TreeFold` until 1..=2 nodes remain.
        while fold_nodes.len() > FOLD_SEAL_ARITY {
            let mut next_wave = Vec::with_capacity(fold_nodes.len().div_ceil(TREE_FOLD_ARITY));
            let mut it = fold_nodes.into_iter();
            loop {
                let mut group = Vec::with_capacity(TREE_FOLD_ARITY);
                for _ in 0..TREE_FOLD_ARITY {
                    if let Some(node) = it.next() {
                        group.push(node);
                    } else {
                        break;
                    }
                }
                match group.len() {
                    0 => break,
                    1 => {
                        next_wave.push(group.pop().unwrap());
                        break;
                    }
                    _ => next_wave.push(self.prove_tree_fold(group, backend)?),
                }
            }
            fold_nodes = next_wave;
        }

        self.prove_fold_seal(fold_nodes, backend)
    }
}

/// Host-side raw trace byte budget for `PqLeaf` / `DirectSeal`.
fn estimate_leaf_raw_bytes(
    chip_traces: &[(String, CompressedMatrix<F>)],
    layout: &CompressionLayout,
    device_offloaded_codewords: bool,
) -> usize {
    let f_bytes = core::mem::size_of::<F>();
    let host_chips: usize = chip_traces.iter().map(|(_, m)| m.main.values.len() * f_bytes).sum();
    let xor_bytes = XOR_TABLE_HEIGHT * XOR_TABLE_WIDTH * f_bytes;
    if device_offloaded_codewords {
        // Compression traces are written directly in VRAM via NativeWitnessWriter.
        host_chips + xor_bytes
    } else {
        let comp_bytes = layout.heights.iter().sum::<usize>() * blake3_air::blake3::WIDTH * f_bytes;
        host_chips + xor_bytes + comp_bytes
    }
}

fn stage_leaf_traces<W: NativeWitnessWriter>(
    chip_traces: Vec<(String, CompressedMatrix<F>)>,
    compressions: &[(blake3_air::blake3::CompressionInput, u32)],
    layout: CompressionLayout,
    aux_xor: &mut blake3_air::byte::XorByteCounts,
    ready: &W,
) -> Result<Vec<(String, BackendTrace<W::Resident>)>, &'static str> {
    let comp_traces = ready.compressions(compressions, layout, aux_xor)?;
    let xor_matrix = CompressedMatrix::new(
        aux_xor.trace::<F>(),
        PaddingRow::Zero { width: XOR_TABLE_WIDTH },
        XOR_TABLE_HEIGHT,
    );
    let mut traces: Vec<(String, BackendTrace<W::Resident>)> =
        chip_traces.into_iter().map(|(name, m)| (name, BackendTrace::from(m))).collect();
    for (name, trace) in comp_traces {
        traces.push((name.to_owned(), trace));
    }
    traces.push((
        ChipIdentity::Static(StaticChip::Blake3Xor).name().into_owned(),
        BackendTrace::from(xor_matrix),
    ));
    Ok(traces)
}

fn ordered_air_entries<S: ProofProtocol, R, D>(
    data: &prover_core::engine::proof::UnitMainData<S, BackendTrace<R>, D>,
) -> Vec<AirEntry> {
    let mut families: Vec<AirEntry> = data
        .compressed_traces
        .iter()
        .map(|(name, m)| AirEntry {
            air: stable_air_id(name.name().as_ref()),
            log_height: m.rows().height().ilog2() as u8,
            pieces: Vec::new(),
        })
        .collect();
    families.sort_unstable_by_key(|family| {
        data.chip_ordering
            .iter()
            .find(|(name, _)| stable_air_id(name.name().as_ref()) == family.air)
            .map(|(_, &i)| i)
            .unwrap()
    });
    families
}

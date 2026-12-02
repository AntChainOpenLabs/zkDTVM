//! Finite Fold pins, complete authorities, and the BLAKE3 Seal.
pub use crate::readers::forest::PhysicalProfile;
use crate::{
    chips::RecursionAirRows,
    dsl::{
        circuit,
        error::{RecursionAssemblyError, RecursionAssemblyResult},
        system::RecursionProgram,
    },
    readers::{
        forest::{self, FOLD_ARITY},
        reader::composite::Certificate,
        recursive::{self, ChildWork, Key, Registry},
    },
    seal::{
        config::{NativeRecursiveSuite, TerminalSuite, F},
        proof::SealSizePlan,
        seal_authority::ModeAuthority,
    },
    SealProof,
};
use blake3_air::blake3::NativeWitnessWriter;
use p3_field::{AbstractField, PrimeField32};
use prover_core::{
    engine::{
        backend::{self, Backend, Cpu, SealBackend},
        proof::{ProvingKey, VerifyingKey},
        working_set::{Discovery, Lease, WorkingSet},
    },
    ir::air::{stable_air_id, AirSchema},
    protocol::{
        hash::{digest_limbs, BlakePurpose},
        NativeCompositeApexSuite,
    },
    schema::{
        composite::{self, AirEntry, Authority, ComponentKey, ComponentRole, PreparedComponent},
        manifest::{
            physical::Header,
            profile::{COUNT, TAIL_MEMBERS},
            tree::Digest,
        },
        range::{Ends, Execution, Presence, Selected, Summary, INPUT_END_WIDTH, MEMORY_END_WIDTH},
        statement::{self, Stage},
    },
    ProofProtocol,
};
use serde::{Deserialize, Serialize};
use std::{sync::Arc, time::Instant};
pub use zkdtvm_verifier::SealMode;
use zkdtvm_verifier::{air::BakedCatalog, derive_seal_key, mode_pin, OutputHash, SealKey};

pub use prover_core::schema::composite::MAX_FRONTIER_CHILDREN as FRONTIER_CAPACITY;

pub trait RecursionBackend:
    Backend<NativeRecursiveSuite, Ready: NativeWitnessWriter>
    + Backend<NativeCompositeApexSuite, Ready: NativeWitnessWriter>
    + SealBackend<ReadySeal: NativeWitnessWriter>
{
}
impl<B> RecursionBackend for B where
    B: Backend<NativeRecursiveSuite, Ready: NativeWitnessWriter>
        + Backend<NativeCompositeApexSuite, Ready: NativeWitnessWriter>
        + SealBackend<ReadySeal: NativeWitnessWriter>
{
}
fn frontier_mode(children: usize) -> Result<SealMode, &'static str> {
    match children {
        1 => Ok(SealMode::Single),
        2 => Ok(SealMode::Pair),
        3..=FRONTIER_CAPACITY => Ok(SealMode::Multi),
        _ => Err("Frontier arity"),
    }
}

#[derive(Serialize, Deserialize)]
pub enum ChildKind {
    Regional,
    Fold,
}
#[derive(Serialize, Deserialize)]
pub struct Node {
    #[serde(skip)]
    prepared: Option<(ChildWork, crate::chips::whir::compact::PreparedInputPaths)>,
    pub kind: ChildKind,
    pub proof: Certificate,
    pub summary: Summary,
    #[serde(skip)]
    pub storage: Option<Lease>,
}

pub enum FrontierChild {
    Complete(Node),
    Regional {
        body: Arc<composite::CertificateBody>,
        summary: Summary,
        finish: Box<dyn FnOnce() -> Result<Node, String>>,
    },
}

impl Node {
    pub fn regional(proof: Certificate, storage: Option<Lease>, summary: Summary) -> Self {
        Self { kind: ChildKind::Regional, proof, storage, summary, prepared: None }
    }
}

#[derive(Serialize)]
pub struct CompleteProof {
    #[serde(with = "crate::seal::proof::SealModeWire")]
    pub mode: SealMode,
    pub proof: Certificate,
    #[serde(skip)]
    pub storage: Option<Lease>,
}

#[derive(Clone)]
pub struct CompleteKey {
    pub(crate) regional: Arc<Authority>,
    pub(crate) frontier: [Authority; SealMode::COUNT - 1],
    pin: [u32; 16],
}
impl CompleteKey {
    pub(crate) fn new(
        regional: Arc<Authority>,
        frontier: [Authority; SealMode::COUNT - 1],
    ) -> Self {
        let mut key = Self { regional, frontier, pin: [0; 16] };
        let material = crate::seal::apex_key::encode(&key).expect("complete authority");
        key.pin = digest_limbs::<F>(&prover_core::protocol::statement::hash_bytes(
            BlakePurpose::VerifyingKey,
            &material,
        ))
        .map(|v| v.as_canonical_u32());
        key
    }
    pub fn to_bytes(&self) -> RecursionAssemblyResult<Vec<u8>> {
        crate::seal::apex_key::encode(self).map_err(invalid)
    }
    pub fn from_bytes(bytes: &[u8]) -> RecursionAssemblyResult<Self> {
        crate::seal::apex_key::decode(bytes).map_err(invalid)
    }
    pub fn pin(&self) -> [u32; 16] {
        self.pin
    }
    pub fn verify(&self, proof: &CompleteProof, application: Digest) -> Result<(), &'static str> {
        if self.regional.application != application
            || statement::Statement::from_fields(&proof.proof.statement)?.stage != Stage::Apex
        {
            return Err("CPU complete application or stage");
        }
        let suite = NativeCompositeApexSuite::default();
        if let Some(capacity) = proof.mode.frontier_capacity() {
            let empty = circuit::Program::default();
            let authority = &self.frontier[proof.mode.index() - 1];
            if authority.application != application {
                return Err("CPU Apex application");
            }
            let machine = recursive::scoped_composite_machine(suite, &empty, capacity);
            composite::verify(&machine, authority, &proof.proof)
        } else {
            let machine = crate::readers::reader::regional::machine(
                suite,
                crate::readers::reader::regional::CONTEXTS,
            );
            composite::verify(&machine, &self.regional, &proof.proof)
        }
    }
}

struct Prepared<S: ProofProtocol> {
    program: RecursionProgram<F>,
    machine: recursive::Verifier<S>,
    pk: Option<ProvingKey<S>>,
    vk: VerifyingKey<S>,
    plan: Option<Arc<circuit::ExecutionPlan>>,
    _plan_storage: Option<Lease>,
    catalog: recursive::SourceCatalog,
}
impl<S: ProofProtocol> Prepared<S> {
    fn setup(
        suite: S,
        contexts: usize,
        compiled: forest::Compiled,
        budget: Option<Arc<WorkingSet>>,
        seal_mode: Option<SealMode>,
        retention: RetentionMode,
    ) -> RecursionAssemblyResult<Self>
    where
        prover_core::protocol::traits::ProverData<S>: Send + Sync + serde::Serialize,
    {
        let _plan_storage = budget
            .as_ref()
            .filter(|_| retention.keeps_prover())
            .map(|b| {
                b.reserve(
                    circuit::ExecutionPlan::activation_bytes(&compiled.program, &compiled.tape),
                    "native parent plan",
                )
            })
            .transpose()
            .map_err(invalid)?;
        let plan = retention.keeps_prover().then(|| {
            Arc::new(circuit::ExecutionPlan::new(Arc::clone(&compiled.program), compiled.tape))
        });
        let program = crate::dsl::system::RecursionProgram::for_arithmetic(compiled.program);
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_APEX_SETUP mode={seal_mode:?} capacity={contexts} arithmetic={:?} bindings={}",
            program.arithmetic().arithmetic_counts(), program.arithmetic().bindings.len());
        }
        let mut machine = if let Some(mode) = seal_mode {
            recursive::composite_reader_machine(
                suite,
                program.arithmetic(),
                contexts,
                mode.frontier_capacity().is_some(),
            )
        } else {
            recursive::scoped_composite_machine(suite, program.arithmetic(), contexts)
        };
        machine.set_working_set(budget).map_err(invalid)?;
        let prep = machine
            .chips
            .iter()
            .filter_map(|chip| {
                let height = chip.air.preprocessed_num_rows(&program, 0)?;
                let program = &program;
                Some(prover_core::PrepSource {
                    identity: chip.identity(),
                    dimensions: p3_matrix::Dimensions {
                        width: chip.air.preprocessed_width(),
                        height,
                    },
                    generate: Box::new(move || {
                        chip.air
                            .generate_preprocessed_trace(program)
                            .expect("declared recursive Prep")
                    }),
                })
            })
            .collect();
        let (pk, vk) = if retention.keeps_prover() {
            let (pk, vk) = machine.setup(F::zero(), prep).map_err(invalid)?;
            (Some(pk), vk)
        } else {
            (None, machine.setup_verifier_key(F::zero(), prep).map_err(invalid)?)
        };
        let catalog = recursive::SourceCatalog::new(&machine, &vk);
        Ok(Self { program, machine, pk, vk, plan, _plan_storage, catalog })
    }

    fn plan(&self) -> &Arc<circuit::ExecutionPlan> {
        self.plan.as_ref().expect("retained recursion plan")
    }

    fn pk(&self) -> &ProvingKey<S> {
        self.pk.as_ref().expect("retained recursion proving key")
    }
}

struct Controller<S: ProofProtocol> {
    stage: Prepared<S>,
    key: Key,
    authority: Authority,
    component: Option<Arc<PreparedComponent<prover_core::protocol::traits::ProverData<S>>>>,
}

impl<S> Controller<S>
where
    S: ProofProtocol,
    S::Pcs: pcs::whir::MlPCS<
        Commitment = prover_core::protocol::hash::ByteDigest,
        BatchProof = crate::seal::config::ChildOpeningProof,
    >,
    prover_core::protocol::traits::ProverData<S>: Send + Sync + serde::Serialize,
{
    fn setup(
        stage: Prepared<S>,
        reader: &Registry,
        application: Digest,
        role: Stage,
        arity: usize,
    ) -> RecursionAssemblyResult<Self> {
        let mut key =
            Key::from_vk(role, arity, &stage.vk, stage.program.arithmetic()).map_err(invalid)?;
        key.mandatory = key
            .mandatory
            .iter()
            .map(|name| crate::chips::machine::VerificationAir::scoped_name(name))
            .collect();
        let id = reader.key_identity(&key).map_err(invalid)?;
        let role = ComponentRole::Controller { stage: role, arity: arity as u8 };
        let component = stage.pk.as_ref().map(|pk| {
            Arc::new(PreparedComponent::from_key(pk, key.prep.clone(), key.mandatory.clone(), role))
        });
        let facts = ComponentKey {
            role,
            root: stage.vk.commit,
            prep: key.prep.clone(),
            common_prep: Vec::new(),
            required: key.mandatory.clone(),
        };
        let authority = Authority::controller(application, id, facts);
        Ok(Self { stage, key, authority, component })
    }

    fn prove(
        &self,
        mut record: crate::dsl::system::RecursionRecord,
        credit: Option<recursive::Discovery>,
        backend: &impl Backend<S, Ready: NativeWitnessWriter>,
        cooperate: bool,
        publish_rows: impl FnOnce(&Arc<composite::CertificateBody>),
    ) -> RecursionAssemblyResult<(Certificate, Option<Lease>)> {
        let stage = &self.stage;
        let component = self.component.as_ref().expect("retained controller preprocessing");
        let (record_lease, workspace, storage, shapes) = recursive::finish_admission(
            &stage.machine,
            &stage.catalog,
            self.key.role,
            &mut record,
            credit,
            backend.execution_topology().device_offloaded_codewords,
        )
        .map_err(invalid)?;
        let staged = crate::chips::compression::prepare(&stage.machine, &record, &shapes);
        let statement = record.public_values();
        use prover_core::engine::raw::RowBacking;
        let main = staged.main.clone();
        let prep = component.key.prep.iter().map(|(_, dimensions)| *dimensions).collect::<Vec<_>>();
        let auxiliary = stage.catalog.inventory(&shapes, self.key.role).map_err(invalid)?.auxiliary;
        let shape = backend::ReadyMainShape {
            main: &main,
            prep: &[&prep],
            auxiliary: &auxiliary,
            raw_bytes: staged.raw_bytes,
            cooperate,
        };
        let proof = backend
            .with_ready_main(
                stage.machine.config(),
                shape,
                workspace.as_ref(),
                |ready, workspace| {
                    let traces = staged.finish(&record, ready)?;
                    drop(record);
                    drop(record_lease);
                    let data =
                        backend::commit_named(&stage.machine, traces, statement, None, ready)?;
                    let mut families = data
                        .compressed_traces
                        .iter()
                        .map(|(name, m)| AirEntry {
                            air: stable_air_id(name.name().as_ref()),
                            log_height: m.rows().height().ilog2() as u8,
                            pieces: Vec::new(),
                        })
                        .collect::<Vec<_>>();
                    families.sort_unstable_by_key(|family| {
                        data.chip_ordering
                            .iter()
                            .find(|(name, _)| stable_air_id(name.name().as_ref()) == family.air)
                            .map(|(_, &i)| i)
                            .unwrap()
                    });
                    let plan = composite::AdmittedPlan::new(
                        &stage.machine,
                        &self.authority,
                        Vec::new(),
                        families,
                        data.public_values.clone(),
                    )?;
                    composite::prove_with(
                        plan,
                        |_| Arc::clone(component),
                        None,
                        data,
                        workspace,
                        ready,
                        publish_rows,
                    )
                },
            )
            .map_err(invalid)?;
        drop(workspace);
        if let Some(lease) = &storage {
            lease
                .shrink(
                    proof.owned_bytes(prover_core::protocol::compact_opening_owned_bytes)
                        + std::mem::size_of::<CompleteProof>(),
                )
                .map_err(invalid)?;
            lease.retain();
        }
        Ok((proof, storage))
    }
}

pub struct Ladder {
    regional: Arc<Authority>,
    profile: PhysicalProfile,
    reader: Registry,
    seal_readers: [Registry; SealMode::COUNT],
    fold: Controller<NativeRecursiveSuite>,
    fold_pin: Digest,
    frontier: [Controller<NativeCompositeApexSuite>; SealMode::COUNT - 1],
    seals: [Prepared<TerminalSuite>; SealMode::COUNT],
    seal_authorities: [ModeAuthority; SealMode::COUNT],
    seal_size_upper_bounds: [Option<usize>; SealMode::COUNT],
    keys: LadderKeys,
    elf_sha256: [u8; 32],
    output_hash: OutputHash,
    budget: Option<Arc<WorkingSet>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetentionMode {
    KeyOnly,
    Proving,
}

impl RetentionMode {
    pub const fn keeps_prover(self) -> bool {
        matches!(self, Self::Proving)
    }
}

#[derive(Clone)]
pub struct LadderKeys {
    pub complete: CompleteKey,
    pub seal: SealKey,
    pins: [[u8; 32]; SealMode::COUNT],
}

fn invalid(message: impl Into<String>) -> RecursionAssemblyError {
    RecursionAssemblyError::InvalidProgram(message.into())
}

pub(crate) fn template_summary(index: u64, total: u64) -> Summary {
    Summary {
        start: index,
        count: 1,
        total,
        root: [F::zero(); 16],
        presence: Presence { execution: F::one(), memory: F::zero(), input: F::zero() },
        sigma: [crate::seal::config::EF::zero();
            prover_core::engine::auxiliary::NATIVE_FINGERPRINTS],
        byte_demand: [0; prover_core::schema::range::BYTE_BUDGETS],
        lookup_poles: 0,
        input_global_sites: 0,
        relation_sites: [0; ::protocol::interaction::native_request::NATIVE_RELATION_BUDGETS],
        execution: Execution {
            start_pc: 0,
            end_pc: 0,
            start_step: 0,
            end_step: 0,
            steps: 0,
            start_micro: F::zero(),
            end_micro: F::zero(),
            initial_rf: [F::zero(); 16],
            final_rf: [F::zero(); 16],
        },
        memory: Ends {
            before: vec![F::zero(); MEMORY_END_WIDTH],
            after: vec![F::zero(); MEMORY_END_WIDTH],
        },
        input: Ends {
            before: vec![F::zero(); INPUT_END_WIDTH],
            after: vec![F::zero(); INPUT_END_WIDTH],
        },
        input_required: 0,
        input_actual: 0,
        selected: std::array::from_fn(|_| Selected { blocks: 0, first: 0, last: 0 }),
    }
}

impl Ladder {
    pub fn setup_with_budget(
        regional: Arc<Authority>,
        profile: PhysicalProfile,
        budget: Option<Arc<WorkingSet>>,
        elf_sha256: [u8; 32],
        output_hash: OutputHash,
        catalog: &BakedCatalog,
        retention: RetentionMode,
    ) -> RecursionAssemblyResult<(LadderKeys, Option<Self>)> {
        let proving = retention.keeps_prover();
        let empty = circuit::compile(|| ()).0;
        let scoped = crate::readers::reader::regional::machine(
            NativeRecursiveSuite::default(),
            crate::readers::reader::regional::CONTEXTS,
        );
        let direct_reader = Registry::new(&scoped).map_err(invalid)?;
        if direct_reader.identity() != regional.registry
            || regional.application != profile.application
        {
            return Err(invalid("regional authority differs from prepared machine"));
        }
        let controller =
            recursive::scoped_composite_machine(NativeRecursiveSuite::default(), &empty, 1);
        let reader = Registry::composite(&scoped, &controller).map_err(invalid)?;
        drop((scoped, controller));
        let compiled = forest::join(
            Stage::Fold,
            FOLD_ARITY,
            &reader,
            Vec::new(),
            &profile,
            [F::zero(); 16],
            &regional,
            None,
            None,
            None,
        )
        .map_err(invalid)?;
        let stage = Prepared::setup(
            NativeRecursiveSuite::default(),
            FOLD_ARITY,
            compiled,
            budget.clone(),
            None,
            retention,
        )?;
        let fold = Controller::setup(stage, &reader, profile.application, Stage::Fold, FOLD_ARITY)?;
        let fold_pin = fold.authority.identity().map_err(invalid)?;
        let fold = proving.then_some(fold);
        let mut counts = vec![0; COUNT];
        counts[0] = 1;
        counts[prover_core::schema::manifest::profile::Profile::Byte as usize] = 1;
        let header = Header {
            application: profile.application,
            counts,
            tail_assignment: vec![0; TAIL_MEMBERS],
            output: [0; 32],
            exit: 0,
            lookup_nonce: 0,
        };
        let prepare_frontier = |capacity| -> RecursionAssemblyResult<_> {
            let compiled = forest::join(
                Stage::Apex,
                capacity,
                &reader,
                Vec::new(),
                &profile,
                fold_pin,
                &regional,
                Some((&header, [F::zero(); 16])),
                None,
                None,
            )
            .map_err(invalid)?;
            let stage = Prepared::setup(
                NativeCompositeApexSuite::default(),
                capacity,
                compiled,
                budget.clone(),
                None,
                retention,
            )?;
            let frontier =
                Controller::setup(stage, &reader, profile.application, Stage::Apex, capacity)?;
            let frontier_reader = Registry::new(&frontier.stage.machine).map_err(invalid)?;
            let pin = frontier.authority.identity().map_err(invalid)?;
            Ok((frontier, frontier_reader, pin))
        };
        let prepare_seal = |reader: &Registry,
                            known: Option<(&Key, Digest)>,
                            mode: SealMode|
         -> RecursionAssemblyResult<_> {
            let compiled = forest::seal(reader, &regional, None, known, profile.application, None)
                .map_err(invalid)?;
            Prepared::setup(
                TerminalSuite::default(),
                1,
                compiled,
                budget.clone(),
                Some(mode),
                retention,
            )
        };
        let mut matched = std::collections::HashMap::new();
        let mut seal_pins = [[0; 32]; SealMode::COUNT];
        let mut seals = Vec::new();
        let mut seal_readers = Vec::new();
        let mut seal_authorities = Vec::new();
        let mut seal_size_upper_bounds = [None; SealMode::COUNT];
        let mut frontier = Vec::new();
        let mut frontier_authorities = Vec::with_capacity(SealMode::COUNT - 1);
        for mode in SealMode::ALL {
            let previous = mode.frontier_capacity().map(prepare_frontier).transpose()?;
            let (seal_reader, known) = match &previous {
                Some((stage, registry, pin)) => (registry, Some((&stage.key, *pin))),
                None => (&direct_reader, None),
            };
            let seal = prepare_seal(seal_reader, known, mode)?;
            let authority = ModeAuthority::project(
                mode,
                catalog,
                &seal.machine,
                seal.program.arithmetic(),
                &seal.vk,
                seal.catalog.seal_width_limit().map_err(invalid)? as u16,
                &mut matched,
            )
            .map_err(invalid)?;
            seal_pins[mode.index()] = mode_pin(&catalog.table_digest, &authority.vk)
                .map_err(|_| invalid("Seal mode key encoding"))?;
            if proving {
                seal_size_upper_bounds[mode.index()] =
                    SealSizePlan::for_unmaterialized_mode(&seal.machine, &seal.vk, &authority.vk)
                        .map(|plan| plan.upper_bound());
                seals.push(seal);
                seal_authorities.push(authority);
            }
            if let Some((stage, registry, _)) = previous {
                frontier_authorities.push(stage.authority.clone());
                if proving {
                    frontier.push(stage);
                    seal_readers.push(registry);
                }
            }
        }
        let application = prover_core::protocol::statement::digest_bytes(&profile.application)
            .map_err(invalid)?;
        let seal_key = derive_seal_key(
            &catalog.protocol_id,
            &elf_sha256,
            output_hash,
            &application,
            &seal_pins,
        );
        let complete = CompleteKey::new(
            Arc::clone(&regional),
            frontier_authorities.try_into().expect("three frontier Seal modes"),
        );
        let keys = LadderKeys { complete, seal: seal_key, pins: seal_pins };
        let ladder = fold.map(|fold| Self {
            regional,
            profile,
            reader,
            seal_readers: std::iter::once(direct_reader)
                .chain(seal_readers)
                .collect::<Vec<_>>()
                .try_into()
                .ok()
                .expect("four Seal readers"),
            fold,
            fold_pin,
            frontier: frontier.try_into().ok().expect("three frontier stages"),
            seals: seals.try_into().ok().expect("four Seal stages"),
            seal_authorities: seal_authorities.try_into().ok().expect("four Seal authorities"),
            seal_size_upper_bounds,
            keys: keys.clone(),
            elf_sha256,
            output_hash,
            budget,
        });
        Ok((keys, ladder))
    }

    pub fn seal_key(&self) -> SealKey {
        self.keys.seal
    }

    pub fn apex_verifier_key(&self) -> CompleteKey {
        self.keys.complete.clone()
    }
    pub fn seal_preprocessing(
        &self,
    ) -> impl Iterator<Item = &prover_core::engine::backend::OriginalMatrix> {
        self.seals.iter().flat_map(|seal| seal.pk().traces.iter())
    }

    pub fn terminal_programs(
        &self,
    ) -> Vec<(&prover_core::ir::program::Program<crate::seal::config::EF>, bool)> {
        let mut out = Vec::new();
        for chip in &self.fold.stage.machine.chips {
            out.push((chip.terminal_program(), false));
            out.push((chip.terminal_program(), true));
        }
        for frontier in &self.frontier {
            for chip in &frontier.stage.machine.chips {
                out.push((chip.terminal_program(), false));
                out.push((chip.terminal_program(), true));
            }
        }
        for seal in &self.seals {
            for chip in &seal.machine.chips {
                out.push((chip.terminal_program(), false));
            }
        }
        out
    }

    pub fn prepare_child(&self, child: &mut Node) -> RecursionAssemblyResult<ChildWork> {
        let authority = match child.kind {
            ChildKind::Regional => &self.regional,
            ChildKind::Fold => &self.fold.authority,
        };
        let (work, inputs) =
            self.reader.composite_work_and_inputs(authority, &child.proof).map_err(invalid)?;
        let bytes = 3
            * (work.leaf + work.node + work.merkle_results)
            * size_of::<crate::dsl::system::RecursionMerklePathRow>()
            + 2 * work.parents * size_of::<crate::chips::transcript::blake3::MergeSource>();
        let lease = self
            .budget
            .as_ref()
            .map(|b| b.reserve(bytes, "frontier Merkle inputs"))
            .transpose()
            .map_err(invalid)?;
        let paths = crate::chips::whir::compact::PreparedInputPaths::new(
            &child.proof.opening,
            inputs,
            lease,
        )
        .map_err(|e| invalid(format!("frontier Merkle inputs: {e:?}")))?;
        child.prepared = Some((work, paths));
        Ok(work)
    }

    pub fn child_work(&self, child: &Node) -> RecursionAssemblyResult<ChildWork> {
        if let Some((work, _)) = &child.prepared {
            return Ok(*work);
        }
        let authority = match child.kind {
            ChildKind::Regional => &self.regional,
            ChildKind::Fold => &self.fold.authority,
        };
        self.reader.composite_work(authority, &child.proof).map_err(invalid)
    }
    pub fn fold_work(
        &self,
        input: ChildWork,
        bounded_host: bool,
    ) -> Result<recursive::ProducerWork, &'static str> {
        let stage = &self.fold.stage;
        recursive::producer_work(
            &stage.catalog,
            stage.machine.config(),
            Stage::Fold,
            input,
            None,
            bounded_host,
        )
    }
    pub fn terminal_work(
        &self,
        input: ChildWork,
        children: usize,
        wants_seal: bool,
        bounded_host: bool,
    ) -> Result<(recursive::ProducerWork, Option<recursive::ProducerWork>), &'static str> {
        let mode = frontier_mode(children)?;
        let stage = &self.frontier[mode.index() - 1].stage;
        let pre = recursive::producer_work(
            &stage.catalog,
            stage.machine.config(),
            Stage::Apex,
            input,
            None,
            bounded_host,
        )?;
        let seal = wants_seal.then(|| self.seal_work(mode, pre.next, bounded_host)).transpose()?;
        Ok((pre, seal))
    }
    pub fn seal_work(
        &self,
        mode: SealMode,
        input: ChildWork,
        bounded_host: bool,
    ) -> Result<recursive::ProducerWork, &'static str> {
        let seal = &self.seals[mode.index()];
        let mut work = recursive::producer_work(
            &seal.catalog,
            seal.machine.config(),
            Stage::Seal,
            input,
            Some((&seal.machine, &seal.vk, &self.seal_authorities[mode.index()].vk)),
            bounded_host,
        )?;
        work.seal_size_upper_bound = self.seal_size_upper_bounds[mode.index()];
        Ok(work)
    }
    fn child(&self, child: Node) -> forest::Child<'_> {
        let key = match child.kind {
            ChildKind::Regional => None,
            ChildKind::Fold => Some(&self.fold.key),
        };
        (key, child.proof, child.summary, child.storage, child.prepared.map(|(_, paths)| paths))
    }
    fn reserve_reader(
        &self,
        program: &RecursionProgram<F>,
        input: ChildWork,
    ) -> RecursionAssemblyResult<Option<recursive::Discovery>> {
        let Some(budget) = &self.budget else { return Ok(None) };
        let bytes = 2 * input.record_bytes + 2 * program.arithmetic().record_bytes() + (64 << 20);
        budget.discover(bytes).map(Some).map_err(invalid)
    }
    fn group_work(&self, children: &[Node]) -> RecursionAssemblyResult<ChildWork> {
        let mut input = ChildWork::default();
        for child in children {
            input.add(self.child_work(child)?);
        }
        Ok(input)
    }
    pub fn fold(&self, children: Vec<Node>) -> RecursionAssemblyResult<Node> {
        self.fold_with(children, &Cpu, false)
    }
    pub fn fold_with(
        &self,
        children: Vec<Node>,
        backend: &impl Backend<NativeRecursiveSuite, Ready: NativeWitnessWriter>,
        cooperate: bool,
    ) -> RecursionAssemblyResult<Node> {
        let start = Instant::now();
        let arity = children.len();
        let stage = &self.fold;
        let credit = self.reserve_reader(&stage.stage.program, self.group_work(&children)?)?;
        let children = children.into_iter().map(|node| self.child(node)).collect();
        let compiled = forest::join(
            Stage::Fold,
            arity,
            &self.reader,
            children,
            &self.profile,
            self.fold_pin,
            &self.regional,
            None,
            Some(stage.stage.plan()),
            credit.as_ref().map(Discovery::record_credit),
        )
        .map_err(invalid)?;
        let (proof, storage) = stage.prove(
            compiled.record.expect("live Fold record"),
            credit,
            backend,
            cooperate,
            |_| (),
        )?;
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics",
                "ZKDTVM_FOLD_STAGE stage=Fold arity={arity} seconds={:.6}",
                start.elapsed().as_secs_f64()
            );
        }
        Ok(Node {
            kind: ChildKind::Fold,
            proof,
            storage,
            prepared: None,
            summary: compiled.summary.unwrap(),
        })
    }
    pub fn apex(
        &self,
        children: Vec<Node>,
        header: &Header,
        final_cv: Digest,
    ) -> RecursionAssemblyResult<CompleteProof> {
        self.apex_with(children, header, final_cv, &Cpu)
    }
    pub fn apex_with(
        &self,
        children: Vec<Node>,
        header: &Header,
        final_cv: Digest,
        backend: &impl Backend<NativeCompositeApexSuite, Ready: NativeWitnessWriter>,
    ) -> RecursionAssemblyResult<CompleteProof> {
        let arity = children.len();
        let mut children = children.into_iter();
        self.apex_stream(
            arity,
            || {
                children
                    .next()
                    .map(FrontierChild::Complete)
                    .ok_or_else(|| "missing frontier child".into())
            },
            header,
            final_cv,
            backend,
            |_, _| (),
        )
    }

    /// Replay the prepared parent program in slot order as final frontier children arrive.
    pub fn apex_stream(
        &self,
        arity: usize,
        mut receive: impl FnMut() -> Result<FrontierChild, String>,
        header: &Header,
        final_cv: Digest,
        backend: &impl Backend<NativeCompositeApexSuite, Ready: NativeWitnessWriter>,
        publish_rows: impl FnOnce(SealMode, &Arc<composite::CertificateBody>),
    ) -> RecursionAssemblyResult<CompleteProof> {
        let mode = frontier_mode(arity).map_err(invalid)?;
        let stage = &self.frontier[mode.index() - 1];
        let first = receive().map_err(invalid)?;
        let initial = match &first {
            FrontierChild::Complete(node) => self.child_work(node)?,
            FrontierChild::Regional { .. } => ChildWork::default(),
        };
        let credit = self.reserve_reader(&stage.stage.program, initial)?;
        let work = std::cell::Cell::new(ChildWork::default());
        let fixed = 2 * stage.stage.program.arithmetic().record_bytes() + (64 << 20);
        let admit = |child: &Node| -> Result<(), String> {
            let mut total = work.get();
            total.add(self.child_work(child).map_err(|e| e.to_string())?);
            if let Some(credit) = &credit {
                credit.ensure(fixed + 2 * total.record_bytes)?;
            }
            work.set(total);
            Ok(())
        };
        let mut first = Some(first);
        let compiled = forest::join_reading(
            Stage::Apex,
            mode.frontier_capacity().unwrap(),
            &self.reader,
            arity,
            || match first.take().map_or_else(&mut receive, Ok)? {
                FrontierChild::Complete(node) => {
                    admit(&node)?;
                    let (key, cert, summary, storage, paths) = self.child(node);
                    let (head, opening) = cert.into_parts();
                    Ok((
                        key,
                        head,
                        summary,
                        Box::new(move || {
                            Ok(forest::OpeningCompletion { opening: Some(opening), paths, storage })
                        }),
                    ))
                }
                FrontierChild::Regional { body, summary, finish } => {
                    let admit = &admit;
                    Ok((
                        None,
                        body,
                        summary,
                        Box::new(move || {
                            let node = finish()?;
                            admit(&node)?;
                            Ok(forest::OpeningCompletion {
                                opening: Some(node.proof.opening),
                                paths: node.prepared.map(|(_, paths)| paths),
                                storage: node.storage,
                            })
                        }),
                    ))
                }
            },
            &self.profile,
            self.fold_pin,
            &self.regional,
            Some((header, final_cv)),
            Some(stage.stage.plan()),
            credit.as_ref().map(Discovery::record_credit),
        )
        .map_err(invalid)?;
        let (proof, storage) = stage.prove(
            compiled.record.expect("live frontier record"),
            credit,
            backend,
            true,
            |body| publish_rows(mode, body),
        )?;
        Ok(CompleteProof { mode, proof, storage })
    }

    pub fn seal(&self, proof: CompleteProof) -> RecursionAssemblyResult<SealProof> {
        self.seal_with(proof, &Cpu).map(|(proof, _)| proof)
    }
    pub fn seal_with(
        &self,
        proof: CompleteProof,
        backend: &impl SealBackend<ReadySeal: NativeWitnessWriter>,
    ) -> RecursionAssemblyResult<(SealProof, Option<prover_core::engine::working_set::Lease>)> {
        self.seal_with_plan(proof, backend, None::<fn(usize)>)
    }

    pub fn seal_with_plan(
        &self,
        proof: CompleteProof,
        backend: &impl SealBackend<ReadySeal: NativeWitnessWriter>,
        plan_ready: Option<impl FnOnce(usize)>,
    ) -> RecursionAssemblyResult<(SealProof, Option<prover_core::engine::working_set::Lease>)> {
        let mode = proof.mode;
        let registry = &self.seal_readers[mode.index()];
        let authority = mode
            .frontier_capacity()
            .map_or(self.regional.as_ref(), |_| &self.frontier[mode.index() - 1].authority);
        let work = registry.composite_work(authority, &proof.proof).map_err(invalid)?;
        let CompleteProof { proof, storage, .. } = proof;
        let (body, opening) = proof.into_parts();
        let reader = self.reserve_reader(&self.seals[mode.index()].program, work)?;
        self.prove_seal_body(
            mode,
            body,
            reader,
            |_| Ok(forest::OpeningCompletion { opening: Some(opening), paths: None, storage }),
            backend,
            plan_ready,
        )
    }

    pub fn seal_reading(
        &self,
        mode: SealMode,
        body: Arc<composite::CertificateBody>,
        receive: impl FnOnce() -> Result<CompleteProof, String>,
        backend: &impl SealBackend<ReadySeal: NativeWitnessWriter>,
        plan_ready: Option<impl FnOnce(usize)>,
    ) -> RecursionAssemblyResult<(SealProof, Option<prover_core::engine::working_set::Lease>)> {
        let stage = &self.seals[mode.index()];
        let registry = &self.seal_readers[mode.index()];
        let frontier = mode.frontier_capacity().map(|_| &self.frontier[mode.index() - 1]);
        let authority = frontier.map_or(self.regional.as_ref(), |frontier| &frontier.authority);
        let reader = self.reserve_reader(&stage.program, ChildWork::default())?;
        let fixed = 2 * stage.program.arithmetic().record_bytes() + (64 << 20);
        let finish = |credit: Option<&recursive::Discovery>| {
            let proof = receive()?;
            if proof.mode != mode {
                return Err("Seal reader mode changed".into());
            }
            let work = registry.composite_work(authority, &proof.proof)?;
            if let Some(credit) = credit {
                credit.ensure(fixed + 2 * work.record_bytes)?;
            }
            let CompleteProof { proof, storage, .. } = proof;
            Ok(forest::OpeningCompletion { opening: Some(proof.opening), paths: None, storage })
        };
        self.prove_seal_body(mode, body, reader, finish, backend, plan_ready)
    }

    fn prove_seal_body(
        &self,
        mode: SealMode,
        body: Arc<composite::CertificateBody>,
        reader: Option<recursive::Discovery>,
        finish: impl FnOnce(Option<&recursive::Discovery>) -> Result<forest::OpeningCompletion, String>,
        backend: &impl SealBackend<ReadySeal: NativeWitnessWriter>,
        plan_ready: Option<impl FnOnce(usize)>,
    ) -> RecursionAssemblyResult<(SealProof, Option<prover_core::engine::working_set::Lease>)> {
        let start = Instant::now();
        let stage = &self.seals[mode.index()];
        let registry = &self.seal_readers[mode.index()];
        let known = mode
            .frontier_capacity()
            .map(|_| {
                let frontier = &self.frontier[mode.index() - 1];
                frontier.authority.identity().map(|pin| (&frontier.key, pin))
            })
            .transpose()
            .map_err(invalid)?;
        let compiled = forest::seal_reading(
            registry,
            &self.regional,
            Some(body),
            Box::new(|| finish(reader.as_ref())),
            known,
            self.profile.application,
            Some(stage.plan()),
            reader.as_ref().map(Discovery::record_credit),
        )
        .map_err(invalid)?;
        let mut record = compiled.record.expect("live Seal record");
        let (record_credit, workspace, output, shapes) = recursive::finish_admission(
            &stage.machine,
            &stage.catalog,
            Stage::Seal,
            &mut record,
            reader,
            backend.execution_topology().device_offloaded_codewords,
        )
        .map_err(invalid)?;
        use prover_core::engine::row_protocol as protocol;
        let staged = crate::chips::compression::prepare(&stage.machine, &record, &shapes);
        let width = prover_core::engine::row_protocol::seal_stacked_width([
            stage.catalog.prep.as_slice(),
            staged.main.as_slice(),
        ])
        .map_err(invalid)?;
        let width_limit = usize::from(self.seal_authorities[mode.index()].vk.width_limit);
        if width > width_limit {
            return Err(crate::dsl::error::RecursionAssemblyError::SealTooWide {
                width,
                limit: width_limit,
            });
        }
        let statement = record.public_values();
        let suite = stage.machine.config();
        let batch = staged.main.iter().map(|d| d.height.ilog2() as usize).max();
        let stack =
            suite.target_stack_log_height(batch.max(stage.pk().preprocessed_pcs_stack_log_height));
        let proof = backend
            .with_ready_seal(staged.raw_bytes, workspace.as_ref(), |ready, workspace| {
                let traces = staged.finish(&record, ready)?;
                drop(record);
                drop(record_credit);
                let data = backend::commit_named(&stage.machine, traces, statement, stack, ready)?;
                protocol::prove_seal_with(
                    &stage.machine,
                    stage.pk(),
                    data,
                    workspace,
                    ready,
                    |terminal, main| {
                        if let Some(notify) = plan_ready {
                            let plan = SealSizePlan::for_terminal(
                                &stage.vk,
                                &self.seal_authorities[mode.index()].vk,
                                main,
                                terminal,
                            )?;
                            notify(plan.upper_bound());
                        }
                        Ok(())
                    },
                )
            })
            .map_err(invalid)?;
        let bare = crate::seal::proof::encode_seal(
            &proof,
            &stage.machine,
            &stage.vk,
            &self.seal_authorities[mode.index()],
            &self.keys.pins,
            &self.elf_sha256,
            self.output_hash,
        )
        .map_err(|error| invalid(error.to_string()))?;
        let limit = crate::seal::proof::MAX_SEAL_PROOF_BYTES;
        if bare.len() > limit {
            return Err(crate::dsl::error::RecursionAssemblyError::SealTooLarge {
                bytes: bare.len(),
                limit,
            });
        }
        let proof =
            SealProof::from_owned_bytes(bare).map_err(|error| invalid(error.to_string()))?;
        if let Some(lease) = &output {
            lease.retain();
        }
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_FOLD_STAGE stage=Seal mode={mode:?} stack_log={stack:?} width={width} width_limit={width_limit} seconds={:.6}", start.elapsed().as_secs_f64());
        }
        Ok((proof, output))
    }
}

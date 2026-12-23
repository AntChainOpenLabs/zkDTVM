//! Storage and numerical seams of the native proving graph.

use crate::{
    engine::{
        auxiliary::{self, CpuSource},
        global_rows::LinearClaim,
        hart_rows::{stride_dimensions, stride_matrix, NativePacking},
        multilinear::numeric_eq_table,
        openings::evaluate_columns,
        proof::UnitMainData,
        raw::{BackendTrace, IdentifiedMatrix, RowBacking, Rows},
        row_protocol::{CpuTerminal, TerminalNumerics},
        rows::{self, JointProof, LocalAuxiliaryInput, RowSources},
        twist::{self, REGISTERS, WORD_LIMBS},
        working_set::{LocalWorkspace, WorkingSet},
    },
    ir::program::{Affine, Program},
    protocol::{
        hash::ByteDigest,
        staged::ProtocolDriver,
        traits::{OpeningProof, ProverData},
        Challenge as E, HartSuite, TerminalSuite, Val as F,
    },
    ProofProtocol,
};
use p3_matrix::{compressed::CompressedMatrix, Dimensions};
use pcs::whir::{
    mlpcs::{MlCommitOptions, MlOpeningContext, MlPCS, OpeningStorage},
    paired::CompactGeometry,
    PairedBatchKind,
};
use std::sync::Arc;

pub type Raw = Arc<CompressedMatrix<F>>;
pub type OriginalMatrix = IdentifiedMatrix<F>;

pub trait TraceBackend {
    type Resident: Send + Sync + 'static;

    fn execution_topology(&self) -> super::cost::ExecutionTopology {
        super::cost::ExecutionTopology::CPU
    }

    fn device_rates(&self) -> super::cost::DeviceRates {
        super::cost::DeviceRates::cpu()
    }
}

pub type LocalAuxiliaryWrite<'a, R> =
    (&'a auxiliary::SourceLayout, &'a [Affine<E>], RowSources<'a, F, R>);

pub enum Original<'a, S: ProofProtocol, Data> {
    Prepared(&'a ProverData<S>),
    Request(Data),
}

pub struct Batch<'a, S: ProofProtocol, B: MatrixBackend<S>> {
    pub raw: Vec<BackendTrace<B::Resident>>,
    pub original: Original<'a, S, B::Data>,
}
impl<'a, S: ProofProtocol, B: MatrixBackend<S>> Batch<'a, S, B> {
    pub fn rebind<T: MatrixBackend<S, Resident = B::Resident, Data = B::Data>>(
        self,
    ) -> Batch<'a, S, T> {
        Batch { raw: self.raw, original: self.original }
    }

    pub fn prepared(raw: Vec<OriginalMatrix>, storage: &'a ProverData<S>) -> Self {
        Self {
            raw: raw.into_iter().map(BackendTrace::from).collect(),
            original: Original::Prepared(storage),
        }
    }
}

pub type TwistResult = (twist::Proof<E>, [LinearClaim<E>; 2]);

#[derive(Clone, Copy)]
pub struct TwistInput<'a, R> {
    pub rows: Rows<'a, F, R>,
    pub initial: &'a [[F; WORD_LIMBS]; REGISTERS],
    pub final_: &'a [[F; WORD_LIMBS]; REGISTERS],
}

pub trait MatrixBackend<S: ProofProtocol>: TraceBackend + Sync + Sized {
    type Data: Send + Sync;

    fn commit(
        &self,
        suite: &S,
        raw: &[Raw],
        stack: Option<usize>,
    ) -> Result<(ByteDigest, Self::Data), &'static str> {
        self.commit_traces(
            suite,
            &raw.iter().cloned().map(BackendTrace::from).collect::<Vec<_>>(),
            stack,
        )
    }

    fn commit_traces(
        &self,
        suite: &S,
        raw: &[BackendTrace<Self::Resident>],
        stack: Option<usize>,
    ) -> Result<(ByteDigest, Self::Data), &'static str>;

    fn evaluate(&self, raw: &CompressedMatrix<F>, point: &[E]) -> Result<Vec<E>, &'static str>;
}

pub trait Backend<S: ProofProtocol>: MatrixBackend<S> {
    type Aux;
    type Ready: Backend<S, Data = Self::Data, Aux = Self::Aux, Resident = Self::Resident>;

    fn grind_lookup(
        &self,
        challenger: &crate::protocol::traits::Challenger<S>,
        bits: usize,
    ) -> Result<F, &'static str> {
        use pcs::whir::transcript::GrindingChallenger;
        Ok(challenger.clone().grind(bits))
    }

    fn with_auxiliary_phase<R>(
        &self,
        workspace: Option<&LocalWorkspace>,
        profile: Option<crate::schema::manifest::profile::Profile>,
        run: impl FnOnce(&Self::Ready) -> Result<R, &'static str>,
    ) -> Result<R, &'static str>;

    /// Share staged Main originals between the row proof and its PCS opening.
    fn stage_native_main(
        &self,
        _: &mut Batch<'_, S, Self>,
    ) -> Result<Vec<(usize, BackendTrace<Self::Resident>)>, &'static str> {
        Ok(Vec::new())
    }

    /// Prove Twist register-file consistency over the committed Main register columns.
    fn prove_twist(
        &self,
        main: Rows<'_, F, Self::Resident>,
        first_column: usize,
        initial_registers: &[[F; WORD_LIMBS]; REGISTERS],
        final_registers: &[[F; WORD_LIMBS]; REGISTERS],
        tape: &mut ProtocolDriver<S>,
    ) -> Result<TwistResult, &'static str> {
        let (proof, claims) = twist::prove_original(
            main.height(),
            |row, column| main.get(row, first_column + column),
            initial_registers,
            final_registers,
            tape,
        )?;
        Ok((proof, claims.main_openings(0, first_column)))
    }

    fn prove_twists(
        &self,
        group: &[TwistInput<'_, Self::Resident>],
        first_column: usize,
        tapes: &mut [ProtocolDriver<S>],
    ) -> Result<Vec<TwistResult>, &'static str> {
        assert_eq!(group.len(), tapes.len());
        group
            .iter()
            .zip(tapes)
            .map(|(input, tape)| {
                self.prove_twist(input.rows, first_column, input.initial, input.final_, tape)
            })
            .collect()
    }

    fn commit_auxiliary<'a>(
        &self,
        suite: &S,
        columns: &[&Self::Aux],
        packing: Option<NativePacking>,
    ) -> Result<(ByteDigest, Batch<'a, S, Self>), &'static str>;

    fn native_stride_claims(
        &self,
        batch: &Batch<'_, S, Self>,
        logical: &[Dimensions],
        coefficients: usize,
        point: &[E],
        packing: NativePacking,
    ) -> Result<Vec<Vec<E>>, &'static str>;

    fn write_local_auxiliary(
        &self,
        layout: &auxiliary::SourceLayout,
        forms: &[Affine<E>],
        rows: RowSources<'_, F, Self::Resident>,
    ) -> Result<Self::Aux, &'static str>;

    fn write_local_auxiliary_batch(
        &self,
        writes: &[LocalAuxiliaryWrite<'_, Self::Resident>],
        _member: Option<(&[RowSources<'_, F, Self::Resident>], &[Program<E>])>,
    ) -> Result<Vec<Self::Aux>, &'static str> {
        writes
            .iter()
            .map(|&(layout, forms, rows)| self.write_local_auxiliary(layout, forms, rows))
            .collect()
    }

    fn write_native_auxiliary(
        &self,
        source: &auxiliary::NativeSource<E>,
        rows: RowSources<'_, F, Self::Resident>,
    ) -> Result<Self::Aux, &'static str>;

    fn auxiliary_totals(auxiliary: &Self::Aux) -> (&[E], &[u64]);

    fn prove_local_auxiliary(
        &self,
        inputs: &mut [LocalAuxiliaryInput<'_, F, E, Self::Aux, Self::Resident>],
        tape: &mut ProtocolDriver<S>,
    ) -> Result<Vec<LocalRows>, &'static str>;

    fn evaluate_rows(
        &self,
        rows: RowSources<'_, F, Self::Resident>,
        width: usize,
        prep: bool,
        point: &[E],
    ) -> Result<Vec<E>, &'static str>;

    /// Execute the admitted Main commitment and its immediately ready readers together.
    fn with_ready_main<R>(
        &self,
        suite: &S,
        shape: ReadyMainShape<'_>,
        workspace: Option<&LocalWorkspace>,
        run: impl FnOnce(&Self::Ready, Option<&LocalWorkspace>) -> Result<R, &'static str>,
    ) -> Result<R, &'static str>;

    fn open(
        &self,
        suite: &S,
        tape: &mut ProtocolDriver<S>,
        batches: Vec<Batch<'_, S, Self>>,
        point: &[E],
        values: &[Vec<Vec<E>>],
        context: &MlOpeningContext,
        storage: OpeningStorage,
    ) -> Result<OpeningProof<S>, &'static str>;
}

pub struct LocalRows {
    pub proof: JointProof<E>,
    pub point: Vec<E>,
    pub endpoint: E,
    pub inverses: Vec<Vec<E>>,
    pub main: Vec<Vec<E>>,
    pub prep: Vec<Vec<E>>,
}

#[derive(Clone, Copy)]
pub struct ReadyMainShape<'a> {
    pub main: &'a [Dimensions],
    pub prep: &'a [&'a [Dimensions]],
    pub auxiliary: &'a [Dimensions],
    pub raw_bytes: usize,
    pub cooperate: bool,
}

pub trait SealBackend: MatrixBackend<TerminalSuite> {
    type ReadySeal: SealBackend<Data = Self::Data, Resident = Self::Resident>;

    fn grind_seal_lookup(
        &self,
        challenger: &crate::protocol::SealChallenger,
    ) -> Result<F, &'static str> {
        use pcs::whir::transcript::GrindingChallenger;
        Ok(challenger.clone().grind(crate::schema::range::LOCAL_LOOKUP_POW_BITS))
    }

    fn seal_algebra<'a>(
        &'a self,
        original: &'a Self::Data,
        workspace: Option<&'a LocalWorkspace>,
    ) -> Result<impl TerminalNumerics<F, E, Self::Resident> + 'a, &'static str>;

    fn with_ready_seal<R>(
        &self,
        raw_bytes: usize,
        workspace: Option<&LocalWorkspace>,
        run: impl FnOnce(&Self::ReadySeal, Option<&LocalWorkspace>) -> Result<R, &'static str>,
    ) -> Result<R, &'static str>;

    fn open_functional(
        &self,
        suite: &TerminalSuite,
        tape: &mut ProtocolDriver<TerminalSuite>,
        batches: Vec<Batch<'_, TerminalSuite, Self>>,
        point: &[E],
        coefficients: &[Vec<Vec<E>>],
        target: E,
        storage: OpeningStorage,
    ) -> Result<OpeningProof<TerminalSuite>, &'static str>;
}

#[derive(Clone, Copy)]
pub enum OriginalUse {
    DigestOnly,
    Late,
    Early { workspace: usize },
}

pub struct NativeGroupRows<'a, R> {
    pub main: &'a BackendTrace<R>,
    pub program: &'a Program<E>,
    pub auxiliary: Option<&'a auxiliary::NativeSource<E>>,
    pub linear_points: usize,
}

pub trait CoreBackend: Backend<HartSuite> {
    fn worker_count(&self) -> usize {
        self.execution_topology().worker_count
    }
    fn worker(&self, index: usize) -> &Self {
        assert_eq!(index, 0);
        self
    }
    fn original_owner(&self, _: &BackendTrace<Self::Resident>) -> Option<usize> {
        None
    }
    fn original_portable(&self, _: &Self::Data) -> bool {
        false
    }
    fn set_native_cpu_group_width(&self, _width: usize) {}
    fn resident_group_capacity(&self) -> Result<usize, &'static str> {
        Ok(0)
    }

    fn resident_group_row_bytes(
        &self,
        _: &[NativeGroupRows<'_, Self::Resident>],
        _: usize,
        _: usize,
    ) -> Result<usize, &'static str> {
        Err("resident native group unavailable")
    }

    /// Host storage owned by an already committed batch, excluding its raw rows.
    fn parked_bytes(
        &self,
        suite: &HartSuite,
        dims: &[Dimensions],
        geometry: CompactGeometry,
    ) -> Result<usize, &'static str> {
        suite.pcs().retained_memory_need(
            dims,
            MlCommitOptions::paired_with_geometry(PairedBatchKind::Main, geometry),
        )
    }

    fn commit_original_traces(
        &self,
        suite: &HartSuite,
        raw: &[BackendTrace<Self::Resident>],
        host: Option<&Arc<WorkingSet>>,
        usage: OriginalUse,
        native: Option<CompactGeometry>,
    ) -> Result<(ByteDigest, Self::Data), &'static str>;

    /// Move GPU-resident packed originals to host RAM when device VRAM headroom is low.
    fn park_original_traces(
        &self,
        _raw: &mut [BackendTrace<Self::Resident>],
        _data: &mut Self::Data,
        _profile: crate::schema::manifest::profile::Profile,
    ) -> Result<(), &'static str> {
        Ok(())
    }

    fn uses_packed_originals(&self) -> bool {
        false
    }

    fn record_ram_events(&self, _additional: usize) {}

    /// Returns whether the batch owns device-local uploads on this worker.
    fn prefetch_originals(
        &self,
        _originals: &mut [&mut Self::Data],
        _headroom: usize,
    ) -> Result<bool, &'static str> {
        Ok(false)
    }

    fn prepare_original_preprocessing(&mut self, _: &[OriginalMatrix]) -> Result<(), &'static str> {
        Ok(())
    }

    fn prepare_programs(
        &self,
        _programs: &[(&crate::ir::program::Program<E>, bool)],
    ) -> Result<(), &'static str> {
        Ok(())
    }

    fn evaluate_columns(
        &self,
        raw: &CompressedMatrix<F>,
        point: &[E],
        columns: &[usize],
    ) -> Result<Vec<E>, &'static str>;
}

pub struct Cpu;

impl TraceBackend for Cpu {
    type Resident = std::convert::Infallible;
}

impl CoreBackend for Cpu {
    fn commit_original_traces(
        &self,
        suite: &HartSuite,
        raw: &[BackendTrace<Self::Resident>],
        _: Option<&Arc<WorkingSet>>,
        _: OriginalUse,
        native: Option<CompactGeometry>,
    ) -> Result<(ByteDigest, Self::Data), &'static str> {
        let Some(geometry) = native else {
            return self.commit_traces(suite, raw, None);
        };
        let traces = raw
            .iter()
            .map(|trace| match trace {
                BackendTrace::Compressed(m) => {
                    Ok(crate::engine::hart_rows::stride_matrix(&m.original(), 1, geometry))
                }
                _ => Err("native Main CPU requires compressed rows"),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(suite.pcs().commit_with_options(
            traces.iter().map(AsRef::as_ref).collect(),
            MlCommitOptions::paired_with_geometry(PairedBatchKind::Main, geometry),
        ))
    }

    fn evaluate_columns(
        &self,
        raw: &CompressedMatrix<F>,
        point: &[E],
        columns: &[usize],
    ) -> Result<Vec<E>, &'static str> {
        Ok(evaluate_columns(raw, &numeric_eq_table(point), columns))
    }
}

impl<S> MatrixBackend<S> for Cpu
where
    S: ProofProtocol<ProverData: Send + Sync>,
    S::Pcs: MlPCS<Commitment = ByteDigest>,
{
    type Data = ProverData<S>;

    fn commit_traces(
        &self,
        suite: &S,
        raw: &[BackendTrace<Self::Resident>],
        stack: Option<usize>,
    ) -> Result<(ByteDigest, Self::Data), &'static str> {
        let raw = raw
            .iter()
            .map(|trace| match trace {
                BackendTrace::Compressed(m) => Ok(m.as_ref()),
                _ => Err("CPU writer received CUDA rows"),
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(suite
            .pcs()
            .commit_with_options(raw, suite.batch_commit_options(PairedBatchKind::Main, stack)))
    }

    fn evaluate(&self, raw: &CompressedMatrix<F>, point: &[E]) -> Result<Vec<E>, &'static str> {
        Ok(evaluate_columns(raw, &numeric_eq_table(point), &(0..raw.width()).collect::<Vec<_>>()))
    }
}

impl<S> Backend<S> for Cpu
where
    S: ProofProtocol<ProverData: Send + Sync>,
    S::Pcs: MlPCS<Commitment = ByteDigest>,
{
    type Aux = CpuSource<F, E>;
    type Ready = Self;

    fn with_auxiliary_phase<R>(
        &self,
        _: Option<&LocalWorkspace>,
        _: Option<crate::schema::manifest::profile::Profile>,
        run: impl FnOnce(&Self) -> Result<R, &'static str>,
    ) -> Result<R, &'static str> {
        run(self)
    }

    fn write_local_auxiliary(
        &self,
        layout: &auxiliary::SourceLayout,
        forms: &[Affine<E>],
        rows: RowSources<'_, F>,
    ) -> Result<Self::Aux, &'static str> {
        CpuSource::write_local(layout, forms, rows)
    }

    fn write_native_auxiliary(
        &self,
        source: &auxiliary::NativeSource<E>,
        rows: RowSources<'_, F>,
    ) -> Result<Self::Aux, &'static str> {
        CpuSource::write_native(source, rows)
    }

    fn auxiliary_totals(auxiliary: &Self::Aux) -> (&[E], &[u64]) {
        (&auxiliary.sums, &auxiliary.counts)
    }

    fn prove_local_auxiliary(
        &self,
        inputs: &mut [LocalAuxiliaryInput<'_, F, E, Self::Aux>],
        tape: &mut ProtocolDriver<S>,
    ) -> Result<Vec<LocalRows>, &'static str> {
        for input in inputs.iter_mut() {
            if input.linear.is_none() {
                if let Some(spec) = input.linear_spec.take() {
                    let mut linear = crate::engine::global_rows::LinearRows::from_claims(
                        input.layout.height,
                        spec.claims,
                        spec.weights,
                        |row, crate::engine::global_rows::Column { source, column }| {
                            input.sources[source].main().get(row, column)
                        },
                    );
                    for (adjacent, weights, target) in spec.adjacency {
                        linear.push_adjacent(
                            target,
                            adjacent.stride_log,
                            adjacent.relations,
                            weights,
                            |row, column| input.sources[adjacent.rank].main().get(row, column),
                        );
                    }
                    input.linear = Some(linear);
                }
            }
        }
        rows::prove_auxiliary_many(inputs, tape)?
            .into_iter()
            .zip(inputs.iter())
            .map(|(rows::AuxiliaryRowResult { proof, point, endpoint, inverses }, input)| {
                let mut main = Vec::with_capacity(input.programs.len());
                let mut prep = Vec::with_capacity(input.programs.len());
                for (p, &rows) in input.programs.iter().zip(input.sources) {
                    let at = &point[..rows.main().height().ilog2() as usize];
                    main.push(<Self as Backend<S>>::evaluate_rows(
                        self,
                        rows,
                        p.main_width,
                        false,
                        at,
                    )?);
                    prep.push(<Self as Backend<S>>::evaluate_rows(
                        self,
                        rows,
                        p.prep_width,
                        true,
                        at,
                    )?);
                }
                Ok(LocalRows { proof, point, endpoint, inverses, main, prep })
            })
            .collect()
    }

    fn evaluate_rows(
        &self,
        rows: RowSources<'_, F>,
        width: usize,
        prep: bool,
        point: &[E],
    ) -> Result<Vec<E>, &'static str> {
        if width == 0 {
            return Ok(Vec::new());
        }
        let matrix = if prep {
            match rows.prep().ok_or("missing original Prep")? {
                rows::PrepRows::Original(matrix) => matrix,
                rows::PrepRows::Virtual(matrix) => return Ok(matrix.evaluate(point)),
            }
        } else {
            let Rows::Compressed(matrix) = rows.main() else {
                return Err("CPU rows require compressed originals");
            };
            matrix
        };
        let columns = (0..width).collect::<Vec<_>>();
        Ok(evaluate_columns(matrix.matrix, &numeric_eq_table(point), &columns))
    }

    fn commit_auxiliary<'a>(
        &self,
        suite: &S,
        columns: &[&Self::Aux],
        packing: Option<NativePacking>,
    ) -> Result<(ByteDigest, Batch<'a, S, Self>), &'static str> {
        let raw = columns
            .iter()
            .map(|column| {
                if let Some(packing) = packing {
                    stride_matrix(&column.coefficients, auxiliary::COEFFICIENTS, packing)
                } else {
                    Arc::clone(&column.coefficients)
                }
            })
            .collect::<Vec<_>>();
        let options = packing.map_or_else(
            || suite.batch_commit_options(PairedBatchKind::P, None),
            |packing| MlCommitOptions::paired_with_geometry(PairedBatchKind::P, packing.geometry),
        );
        let (root, original) = auxiliary::commit_cpu(suite, &raw, options);
        Ok((
            root,
            Batch {
                raw: raw.into_iter().map(BackendTrace::from).collect(),
                original: Original::Request(original),
            },
        ))
    }

    fn native_stride_claims(
        &self,
        batch: &Batch<'_, S, Self>,
        logical: &[Dimensions],
        coefficients: usize,
        point: &[E],
        packing: NativePacking,
    ) -> Result<Vec<Vec<E>>, &'static str> {
        use p3_field::AbstractExtensionField;
        batch
            .raw
            .iter()
            .zip(logical)
            .filter_map(|(trace, &dims)| {
                let split = stride_dimensions(dims, coefficients, packing);
                (split.width != dims.width).then_some((trace, split))
            })
            .map(|(trace, split)| {
                let BackendTrace::Compressed(matrix) = trace else {
                    return Err("native PCS CPU rows");
                };
                let matrix = stride_matrix(&matrix.original(), coefficients, packing);
                let weights = numeric_eq_table(&point[..split.height.ilog2() as usize]);
                let columns = (0..split.width).collect::<Vec<_>>();
                let values = evaluate_columns(&matrix, &weights, &columns);
                Ok(values
                    .chunks_exact(coefficients)
                    .map(|column| {
                        column
                            .iter()
                            .enumerate()
                            .map(|(k, &value)| {
                                value * <E as AbstractExtensionField<F>>::monomial(k)
                            })
                            .sum::<E>()
                    })
                    .collect())
            })
            .collect()
    }

    fn with_ready_main<R>(
        &self,
        _: &S,
        _: ReadyMainShape<'_>,
        workspace: Option<&LocalWorkspace>,
        run: impl FnOnce(
            &<Self as Backend<S>>::Ready,
            Option<&LocalWorkspace>,
        ) -> Result<R, &'static str>,
    ) -> Result<R, &'static str> {
        run(self, workspace)
    }

    fn open(
        &self,
        suite: &S,
        tape: &mut ProtocolDriver<S>,
        batches: Vec<Batch<'_, S, Self>>,
        point: &[E],
        values: &[Vec<Vec<E>>],
        context: &MlOpeningContext,
        storage: OpeningStorage,
    ) -> Result<OpeningProof<S>, &'static str> {
        let (mut raw, originals) = cpu_batches(batches)?;
        for (batch, layout) in raw.iter_mut().zip(&context.layouts) {
            for (matrix, dims) in batch.iter_mut().zip(layout.source_dimensions()) {
                if matrix.dimensions() != dims {
                    let coefficients = if layout.kind() == PairedBatchKind::P { 5 } else { 1 };
                    *matrix = crate::engine::hart_rows::stride_matrix(
                        matrix,
                        coefficients,
                        layout.geometry(),
                    );
                }
            }
        }
        tape.open_cpu_whir(suite.pcs(), raw, originals, point, values, context, storage)
            .map_err(|_| "native original PCS opening")
    }
}

impl SealBackend for Cpu {
    type ReadySeal = Self;
    fn seal_algebra<'a>(
        &'a self,
        _: &'a Self::Data,
        workspace: Option<&'a LocalWorkspace>,
    ) -> Result<impl TerminalNumerics<F, E> + 'a, &'static str> {
        if let Some(w) = workspace {
            w.before_early()?;
        }
        Ok(CpuTerminal(workspace))
    }
    fn with_ready_seal<R>(
        &self,
        _: usize,
        workspace: Option<&LocalWorkspace>,
        run: impl FnOnce(&Self, Option<&LocalWorkspace>) -> Result<R, &'static str>,
    ) -> Result<R, &'static str> {
        run(self, workspace)
    }

    fn open_functional(
        &self,
        suite: &TerminalSuite,
        tape: &mut ProtocolDriver<TerminalSuite>,
        batches: Vec<Batch<'_, TerminalSuite, Self>>,
        point: &[E],
        coefficients: &[Vec<Vec<E>>],
        target: E,
        storage: OpeningStorage,
    ) -> Result<OpeningProof<TerminalSuite>, &'static str> {
        let (raw, originals) = cpu_batches(batches)?;
        tape.open_terminal_whir(suite.pcs(), raw, originals, point, coefficients, target, storage)
            .map_err(|_| "native functional PCS opening")
    }
}

fn cpu_batches<S: ProofProtocol>(
    batches: Vec<Batch<'_, S, Cpu>>,
) -> Result<(Vec<Vec<Arc<CompressedMatrix<F>>>>, Vec<ProverData<S>>), &'static str>
where
    S::Pcs: MlPCS<Commitment = ByteDigest>,
    S::ProverData: Send + Sync,
{
    let mut raw = Vec::with_capacity(batches.len());
    let mut originals = Vec::with_capacity(batches.len());
    for b in batches {
        raw.push(
            b.raw
                .into_iter()
                .map(|trace| match trace {
                    BackendTrace::Compressed(m) => Ok(m.original()),
                    _ => Err("CPU opening received CUDA rows"),
                })
                .collect::<Result<Vec<_>, _>>()?,
        );
        originals.push(match b.original {
            Original::Prepared(data) => data.clone(),
            Original::Request(data) => data,
        });
    }
    Ok((raw, originals))
}

pub fn commit_named<S, A, B>(
    machine: &crate::AirSet<S, A>,
    mut traces: Vec<(String, BackendTrace<B::Resident>)>,
    statement: Vec<F>,
    stack: Option<usize>,
    backend: &B,
) -> Result<UnitMainData<S, BackendTrace<B::Resident>, B::Data>, &'static str>
where
    S: ProofProtocol,
    S::Pcs: MlPCS<Commitment = ByteDigest>,
    A: crate::ir::air::AirSchema<F>,
    B: MatrixBackend<S>,
{
    traces
        .sort_unstable_by(|a, b| b.1.rows().height().cmp(&a.1.rows().height()).then(a.0.cmp(&b.0)));
    let matrices = traces.iter().map(|(_, m)| m.clone()).collect::<Vec<_>>();
    let (main_commit, main_data) = backend.commit_traces(machine.config(), &matrices, stack)?;
    let registry = machine.chip_index()?;
    let traces = traces
        .into_iter()
        .map(|(name, trace)| {
            let tag = crate::ir::air::stable_air_id(&name);
            let chip = registry.get(&tag).ok_or("unregistered Main original")?;
            Ok((crate::ir::air::AirSchema::identity(&machine.chips[*chip]), trace))
        })
        .collect::<Result<Vec<_>, &'static str>>()?;
    let chip_ordering =
        traces.iter().enumerate().map(|(rank, (id, _))| (id.clone(), rank)).collect();
    Ok(UnitMainData {
        compressed_traces: traces,
        chip_ordering,
        main_commit,
        main_data,
        public_values: statement,
        pcs_stack_log_height: stack,
    })
}

pub fn opening_storage<S: ProofProtocol>(
    workspace: Option<&LocalWorkspace>,
    suite: &S,
    dims: &[Dimensions],
    options: MlCommitOptions,
) -> Result<OpeningStorage, &'static str> {
    Ok(workspace
        .map(|w| w.opening_storage(suite.pcs(), dims, options))
        .transpose()?
        .unwrap_or_default())
}

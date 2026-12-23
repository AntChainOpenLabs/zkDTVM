//! Physical native packing, original-root late closure and consecutive recursion.
use super::{
    early::{EarlyLane, NativeOutput},
    HartProofBundle,
};
use crate::{application::ApplicationProver, backend::CoreBackend, bridge::join_index};
use p3_field::{AbstractExtensionField, AbstractField, PrimeField32};
use prover_core::{
    protocol::{Challenge as E, Val as F},
    schema::manifest::{
        physical,
        tree::{Digest, NativeHasher},
        GlobalChallenges,
    },
};
use recursion::{
    dsl::error::RecursionAssemblyError,
    readers::{physical::RegionalRequest, recursive::ChildWork},
    seal::ladder::{CompleteProof, FrontierChild, Ladder, Node, RecursionBackend, SealMode},
};
use rv64::execution::{RunOutcome, RunPolicy, RunRequest, RunStatus};
use rv64_vm::{rv64::CapturedRun, ExecutionConfig};
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, OnceLock,
    },
    time::Instant,
};

struct Ready {
    node: Node,
    bytes: usize,
    work: ChildWork,
}
fn publish(ladder: &Ladder, mut node: Node) -> Result<Ready, String> {
    let work = ladder.prepare_child(&mut node).map_err(|e| e.to_string())?;
    let bytes = if prover_core::diag_enabled() {
        let bytes = bincode::serialized_size(&node).map_err(|e| e.to_string())? as usize;
        tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_FOLD_READY start={} covered={} bytes={bytes} leaf={} node={} auxiliary_leaf_tiles={} transcript_fields={} forecast_transcript_blocks={}",
        node.summary.start, node.summary.count, work.leaf, work.node, work.auxiliary_leaf_tiles, work.transcript_fields,
        work.transcript_flush_work);
        bytes
    } else {
        0
    };
    Ok(Ready { node, bytes, work })
}

type RegionBody = Arc<prover_core::schema::composite::CertificateBody>;
type RegionSummary = prover_core::schema::range::Summary;

enum SlotMessage {
    Body(RegionBody, RegionSummary),
    Ready(Ready, Option<Instant>),
}

type SlotWriters = std::collections::BTreeMap<(u64, u64), std::sync::mpsc::Sender<SlotMessage>>;

fn route_frontier(slots: &mut SlotWriters, frontier: &mut Vec<Ready>, child: Ready) {
    let start = child.node.summary.start;
    let end = start + child.node.summary.count;
    if let Some(writer) = slots.remove(&(start, end)) {
        let _ =
            writer.send(SlotMessage::Ready(child, prover_core::diag_enabled().then(Instant::now)));
    } else {
        frontier.push(child);
    }
}

fn fold_start(frontier: &[Ready], job: crate::bridge::FoldJob) -> Option<usize> {
    let first = frontier.iter().position(|r| r.node.summary.start == job.start)?;
    let group = frontier.get(first..first + 2)?;
    let mut cursor = job.start;
    for node in group {
        if node.node.summary.start != cursor {
            return None;
        }
        cursor += node.node.summary.count;
    }
    (cursor == job.end).then_some(first)
}

fn prove_interval<B: CoreBackend + RecursionBackend>(
    app: &ApplicationProver<B>,
    children: Vec<Ready>,
    started: Instant,
    cooperate: bool,
) -> Result<Ready, String> {
    let timing = prover_core::diag_enabled().then(|| {
        let bytes = children.iter().map(|c| c.bytes).sum::<usize>();
        let begin = started.elapsed().as_secs_f64();
        let start = children[0].node.summary.start;
        tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_FOLD_ADMIT start={start} covered={} arity={} input_bytes={bytes} begin={begin:.6}",
        children.iter().map(|c| c.node.summary.count).sum::<u64>(), children.len());
        (start, begin)
    });
    pcs::whir::profile::reset();
    let nodes = children.into_iter().map(|r| r.node).collect();
    let result = app
        .ladder()
        .fold_with(nodes, &app.prepared_backend.backend, cooperate)
        .map_err(|e| e.to_string())?;
    let result = publish(app.ladder(), result)?;
    if let Some((start, begin)) = timing {
        tracing::debug!(target: "zkdtvm::diagnostics",
            "ZKDTVM_FOLD_RUN start={start} begin={begin:.6} end={:.6} profile_ms={:?}",
            started.elapsed().as_secs_f64(),
            pcs::whir::profile::take()
        );
    }
    Ok(result)
}

enum Event {
    RegionalBody(RegionBody, RegionSummary),
    Regional(Ready),
    Direct(CompleteProof),
    Fold(Ready),
    RegionalDone,
    Failure { fold: Option<u64>, error: String },
}

// A Regional worker can already be waiting when the producer unwinds.
fn close_native(done: &OnceLock<Result<(), String>>, produce: impl FnOnce() -> Result<(), String>) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(produce))
        .unwrap_or_else(|_| Err("native close worker panicked".into()));
    done.set(result).expect("single native close producer");
}

type RecordReply = std::sync::mpsc::SyncSender<Result<crate::bridge::RecordedFragment, String>>;
type SealResult =
    (recursion::seal::proof::SealProof, Option<prover_core::engine::working_set::Lease>);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    Hart,
    Seal,
}

enum StageProof {
    Hart(Arc<HartProofBundle>),
    Seal(recursion::SealProof),
}

pub struct Output<P> {
    pub proof: P,
    pub public_values: Vec<u8>,
    pub cycles: u64,
    public_storage: rv64_vm::rv64::CaptureStorage,
    pub storage: Vec<prover_core::engine::working_set::Lease>,
}
impl<P> Output<P> {
    fn map<Q>(self, f: impl FnOnce(P) -> Q) -> Output<Q> {
        Output {
            proof: f(self.proof),
            public_values: self.public_values,
            cycles: self.cycles,
            storage: self.storage,
            public_storage: self.public_storage,
        }
    }
}

impl<B: CoreBackend + RecursionBackend> ApplicationProver<B> {
    fn record_original(
        &self,
        request: &RegionalRequest<'_>,
        original: &NativeOutput,
    ) -> Result<crate::bridge::RecordedFragment, String> {
        let fragment = match original {
            NativeOutput::Single(shard) => {
                self.regions().record_fragment(self.registry(), request, shard)?
            }
            NativeOutput::Shared { group, .. } => {
                self.regions().record_group(self.registry(), request, group)?
            }
        };
        Ok(self.regions().prepare_fragment_rows(fragment))
    }

    fn seal_alternate(
        &self,
        graph: crate::bridge::RequestPlan,
        originals: &[(usize, Arc<NativeOutput>)],
        request: &RegionalRequest<'_>,
        started: Instant,
    ) -> Result<SealResult, String> {
        let mut frontier = Vec::new();
        for region in graph.regions {
            let first = originals.partition_point(|(at, _)| *at < region.start);
            let last = originals.partition_point(|(at, _)| *at < region.end);
            let span = &originals[first..last];
            if span.first().is_none_or(|(at, _)| *at != region.start)
                || span.last().is_none_or(|(at, output)| *at + output.covered() != region.end)
            {
                return Err("alternate region crosses a committed shared opening".into());
            }
            let fragments = span
                .iter()
                .map(|(_, output)| self.record_original(request, output))
                .collect::<Result<Vec<_>, _>>()?;
            let join = self.regions().open_join(region.len(), graph.direct)?;
            let (proof, storage, summary) = self.regions().prove_recorded(
                self.registry(),
                request,
                fragments,
                graph.direct,
                join,
                &self.prepared_backend.backend,
            )?;
            if graph.direct {
                let proof = CompleteProof { mode: SealMode::Direct, proof, storage };
                let result = self.ladder().seal_with(proof, &self.prepared_backend.backend);
                return result.map_err(|e| e.to_string());
            }
            frontier.push(publish(self.ladder(), Node::regional(proof, storage, summary))?);
        }
        for job in graph.folds {
            let first = fold_start(&frontier, job).ok_or("alternate Fold interval")?;
            let children = frontier.drain(first..first + 2).collect();
            frontier.insert(first, prove_interval(self, children, started, true)?);
        }
        let children = frontier.into_iter().map(|ready| ready.node).collect();
        let proof = self
            .ladder()
            .apex_with(children, request.header, request.root, &self.prepared_backend.backend)
            .map_err(|e| e.to_string())?;
        let result = self.ladder().seal_with(proof, &self.prepared_backend.backend);
        result.map_err(|e| e.to_string())
    }

    pub fn prove_hart(
        &self,
        input: Vec<Vec<u8>>,
        config: ExecutionConfig,
        policy: RunPolicy,
    ) -> Result<Output<Arc<HartProofBundle>>, String> {
        self.prove_from(input, config, policy, Stage::Hart, Instant::now()).map(|output| {
            output.map(|proof| {
                let StageProof::Hart(bundle) = proof else { unreachable!() };
                bundle
            })
        })
    }

    /// Use the SDK request clock across the runtime dispatch and native pipeline.
    pub fn prove_seal_from(
        &self,
        input: Vec<Vec<u8>>,
        config: ExecutionConfig,
        policy: RunPolicy,
        started: Instant,
    ) -> Result<Output<recursion::SealProof>, String> {
        self.prove_from(input, config, policy, Stage::Seal, started).map(|output| {
            output.map(|proof| {
                let StageProof::Seal(proof) = proof else { unreachable!() };
                proof
            })
        })
    }

    fn prove_from(
        &self,
        stdin: Vec<Vec<u8>>,
        config: ExecutionConfig,
        policy: RunPolicy,
        kind: Stage,
        started: Instant,
    ) -> Result<Output<StageProof>, String> {
        if prover_core::diag_enabled() {
            let (live, _) = self.proving().working_set.snapshot();
            tracing::debug!(target: "zkdtvm::diagnostics",
                "ZKDTVM_HART_REQUEST_START kind={kind:?} live_bytes={live} rayon_threads={}",
                rayon::current_num_threads()
            );
        }
        std::thread::scope(|scope| self.prove_scoped(scope, stdin, config, policy, kind, started))
    }

    pub(super) fn commit_request(
        backend: &B,
        hash: crate::application::OutputHash,
        application: Digest,
        lane: &mut EarlyLane<'_, '_, B>,
        outcome: &RunOutcome,
        started: Instant,
    ) -> Result<(physical::Header, Digest, Digest, GlobalChallenges<E>), String> {
        let RunStatus { exit_code } = outcome.status;
        let output = outcome.committed_digest_bytes();
        if output != hash.digest(&outcome.public_output) {
            return Err(format!(
                "guest commitment differs from {hash:?} of public output; check guest features and the application output hash"
            ));
        }
        let main_ready = lane.commit_facts()?;
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_HART_MAIN_READY seconds={:.6}", main_ready.as_secs_f64());
        }
        let (mut header, final_cv) = lane.originals.manifest(application, output, exit_code)?;
        let base =
            physical::context(&mut NativeHasher, &header.digest(&mut NativeHasher)?, &final_cv)?;
        let lookup = physical::lookup_transcript(&base);
        let grinding = prover_core::diag_enabled().then(Instant::now);
        header.lookup_nonce = <B as prover_core::engine::backend::Backend<
            prover_core::protocol::HartSuite,
        >>::grind_lookup(
            backend, &lookup, prover_core::schema::range::NATIVE_POW_BITS
        )?
        .as_canonical_u32();
        let gamma = physical::lookup_challenges(lookup, header.lookup_nonce)?;
        if let Some(grinding) = grinding {
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_HART_LOOKUP_POW seconds={:.6}", grinding.elapsed().as_secs_f64());
        }
        let context = physical::challenged_context(
            &mut NativeHasher,
            &base,
            physical::field(F::from_canonical_u32(header.lookup_nonce)),
        )?;
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics",
                "ZKDTVM_HART_CONTEXT_FIXED items={} counts={:?} seconds={:.6}",
                lane.originals.entries.len(),
                header.counts,
                started.elapsed().as_secs_f64()
            );
        }
        Ok((header, final_cv, context, gamma))
    }

    fn prove_scoped<'scope, 'env>(
        &'env self,
        scope: &'scope std::thread::Scope<'scope, 'env>,
        stdin: Vec<Vec<u8>>,
        config: ExecutionConfig,
        policy: RunPolicy,
        kind: Stage,
        started: Instant,
    ) -> Result<Output<StageProof>, String> {
        pcs::whir::profile::reset();
        let ingress = prover_core::engine::working_set::Ingress::new(
            &self.proving().working_set,
            self.prepared_backend.runtime.manifest + 1,
            self.proving().payload_slot_bytes,
        )?;
        let mut lane = EarlyLane::new(
            scope,
            self.registry(),
            &self.prepared_backend.backend,
            ingress,
            (kind != Stage::Hart).then_some(self.regions()),
            &self.prepared_backend.runtime,
            started,
        )?;
        let request = RunRequest { input: stdin, policy };
        let CapturedRun { outcome, public_storage } = self.registry().execute_windows(
            &self.execution.window_runner,
            &self.prepared_backend.device_inputs,
            request,
            config,
            &mut lane,
            started,
        )?;
        let (header, final_cv, context, gamma) = Self::commit_request(
            &self.prepared_backend.backend,
            self.proving().output_hash,
            self.registry().application,
            &mut lane,
            &outcome,
            started,
        )?;
        let finish = |proof, storage| {
            if prover_core::diag_enabled() {
                tracing::debug!(target: "zkdtvm::diagnostics",
                    "ZKDTVM_HART_COMPLETE stage={kind:?} seconds={:.6}", started.elapsed().as_secs_f64());
                let (live, peak) = self.proving().working_set.snapshot();
                tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_HART_WORKING_SET limit_bytes={} accounted_live_bytes={live} accounted_peak_bytes={peak} estimates_are_not_RSS=true",self.proving().working_set.limit());
            }
            Ok(Output {
                proof,
                public_values: outcome.public_output,
                cycles: outcome.cycles,
                storage,
                public_storage,
            })
        };
        if kind == Stage::Hart {
            let proof = std::thread::scope(|close| {
                close
                    .spawn(|| lane.close_hart(header, final_cv, &context.map(E::from_base), &gamma))
                    .join()
                    .map_err(|_| "native close worker panicked")?
            })?;
            return finish(StageProof::Hart(Arc::new(proof)), Vec::new());
        }
        let regional_request =
            RegionalRequest::from_commitment(&header, final_cv, context, gamma.clone())?;
        let context = context.map(E::from_base);
        let mut frontier: Vec<Ready> = Vec::new();
        let native_count = lane.originals.entries.len();
        use crate::bridge::RequestPlan;
        let (graph, alternatives, group_choices) = {
            let group_start = prover_core::diag_enabled().then(Instant::now);
            let (choices, early_device_bytes) = lane.group_candidates(&gamma)?;
            let timing = group_start.map(|start| (start.elapsed().as_micros(), Instant::now()));
            let fragments = lane
                .originals
                .entries
                .iter()
                .map(|entry| entry.fragment_work.expect("regional estimate at Main commitment"))
                .collect::<Vec<_>>();
            let topology = self.prepared_backend.backend.execution_topology();
            let mut graphs = self.regions().partition(
                &fragments,
                &choices,
                self.ladder(),
                topology,
                self.prepared_backend.backend.device_rates(),
                early_device_bytes,
                #[cfg(feature = "test-utils")]
                self.qualification_mode,
                #[cfg(not(feature = "test-utils"))]
                None,
            )?;
            let graph = graphs.remove(0);
            if let Some((group_us, planning)) = timing {
                tracing::debug!(target: "zkdtvm::diagnostics",
                    "ZKDTVM_RECURSIVE_PLAN direct={} regions={} folds={} predicted_bytes={:?} peak={} alternates={}",
                    graph.direct, graph.regions.len(), graph.folds.len(),
                    graph.seal_work.predicted_seal_bytes, graph.peak, graphs.len());
                tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_APEX_GRAPH_PLANNER duration_us={} group_us={group_us} begin={:.6} end={:.6}",
                    planning.elapsed().as_micros(), planning.duration_since(started).as_secs_f64(),
                    started.elapsed().as_secs_f64());
            }
            (graph, graphs, choices)
        };
        let RequestPlan {
            native_order,
            regions: region_jobs,
            direct,
            mut folds,
            seal_work,
            deferred_regions,
            ..
        } = graph;
        lane.start_proofs(native_order, &group_choices)?;
        let expected = region_jobs.len();
        let mut joins = std::collections::BTreeMap::new();
        {
            for region in &region_jobs {
                let index = join_index(region.len()).ok_or("regional Join arity")?;
                joins.entry(index).or_insert_with(std::sync::OnceLock::new);
            }
        }
        let mut slots = SlotWriters::new();
        let mut readers = Vec::new();
        if !direct {
            let mut cursor = 0;
            for region in &region_jobs {
                if region.start < cursor {
                    continue;
                }
                let start = region.start as u64;
                let end = folds
                    .iter()
                    .filter(|f| f.start == start)
                    .map(|f| f.end)
                    .max()
                    .unwrap_or(region.end as u64);
                let (tx, rx) = std::sync::mpsc::channel();
                slots.insert((start, end), tx);
                readers.push(rx);
                cursor = end as usize;
            }
        }
        let regional_slots = slots.keys().copied().collect::<std::collections::BTreeSet<_>>();
        let retry_limit = recursion::seal::proof::TARGET_SEAL_PROOF_BYTES;
        let retain_for_retry = !alternatives.is_empty()
            && seal_work.seal_size_upper_bound.is_none_or(|bytes| bytes > retry_limit);
        let mut retry_originals = Vec::new();
        let (seal_body_tx, seal_open_tx, seal_worker, seal_plan_rx) =
            if self.prepared_backend.backend.execution_topology().streaming_seal {
                let (body_tx, body_rx) = std::sync::mpsc::channel();
                let (open_tx, open_rx) = std::sync::mpsc::channel();
                let (plan_tx, plan_rx) = retain_for_retry.then(std::sync::mpsc::channel).unzip();
                let worker = scope.spawn(move || {
                    let (mode, body) = body_rx.recv().map_err(|_| {
                        RecursionAssemblyError::Record("Seal body publisher stopped".into())
                    })?;
                    pcs::whir::profile::reset();
                    let before =
                        prover_core::diag_enabled().then(|| started.elapsed().as_secs_f64());
                    let seal = self.ladder().seal_reading(
                        mode,
                        body,
                        || open_rx.recv().map_err(|_| "Seal opening publisher stopped".to_owned()),
                        &self.prepared_backend.backend,
                        plan_tx.map(|tx| {
                            move |bytes| {
                                let _ = tx.send(bytes);
                            }
                        }),
                    )?;
                    if let Some(before) = before {
                        tracing::debug!(target: "zkdtvm::diagnostics",
                            "ZKDTVM_SEAL_RUN begin={before:.6} end={:.6} profile_ms={:?}",
                                started.elapsed().as_secs_f64(),
                            pcs::whir::profile::take()
                        );
                    }
                    Ok::<_, RecursionAssemblyError>(seal)
                });
                (Some(body_tx), Some(open_tx), Some(worker), plan_rx)
            } else {
                (None, None, None, None)
            };
        let apex = (!readers.is_empty()).then(|| {
            let reader_header = header.clone();
            let frontier_seal_body = seal_body_tx.clone();
            scope.spawn(move || {
                let arity = readers.len();
                let mut readers = readers.into_iter();
                let stats = prover_core::diag_enabled().then(|| {
                    std::rc::Rc::new(std::cell::Cell::new((ChildWork::default(), started)))
                });
                pcs::whir::profile::reset();
                let proof = self
                    .ladder()
                    .apex_stream(
                        arity,
                        || {
                            let rx = readers.next().unwrap();
                            let stats = stats.clone();
                            let accept = move |child: Ready, published: Option<Instant>| {
                                if let Some(stats) = stats {
                                    let (mut work, last) = stats.get();
                                    work.add(child.work);
                                    stats.set((work, last.max(published.unwrap_or(last))));
                                }
                                child.node
                            };
                            match rx.recv().map_err(|_| "frontier publisher ended early")? {
                                SlotMessage::Ready(child, published) => {
                                    Ok(FrontierChild::Complete(accept(child, published)))
                                }
                                SlotMessage::Body(body, summary) => Ok(FrontierChild::Regional {
                                    body,
                                    summary,
                                    finish: Box::new(move || {
                                        match rx
                                            .recv()
                                            .map_err(|_| "Regional opening publisher stopped")?
                                        {
                                            SlotMessage::Ready(child, published) => {
                                                Ok(accept(child, published))
                                            }
                                            SlotMessage::Body(..) => {
                                                Err("duplicate Regional body".into())
                                            }
                                        }
                                    }),
                                }),
                            }
                        },
                        &reader_header,
                        final_cv,
                        &self.prepared_backend.backend,
                        |mode, body| {
                            if let Some(tx) = &frontier_seal_body {
                                let _ = tx.send((mode, body.clone()));
                            }
                        },
                    )
                    .map_err(|e| e.to_string())?;
                if let Some(stats) = stats {
                    let end = started.elapsed().as_secs_f64();
                    let (work, last_published) = stats.get();
                    let begin = last_published.duration_since(started).as_secs_f64();
                    let estimate = self.ladder().terminal_work(
                        work,
                        arity,
                        true,
                        self.prepared_backend.backend.execution_topology().device_offloaded_codewords,
                    );
                    tracing::debug!(target: "zkdtvm::diagnostics", "ZKDTVM_APEX_TERMINAL children={arity} estimate={estimate:?}");
                    tracing::debug!(target: "zkdtvm::diagnostics",
                        "ZKDTVM_APEX_CLOSE begin={begin:.6} end={end:.6} profile_ms={:?}",
                        pcs::whir::profile::take()
                    );
                }
                Ok::<_, String>(proof)
            })
        });
        let mut complete = None;
        let native_done = OnceLock::new();
        std::thread::scope(|close_scope| -> Result<(), String> {
            for (&index, ready) in &joins {
                close_scope.spawn(move || {
                    let opening = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        if prover_core::diag_enabled() {
                            tracing::debug!(target: "zkdtvm::diagnostics", "regional Join Prep index={index} direct={direct}");
                        }
                        self.regions().open_join_at(index, direct)
                    }))
                    .unwrap_or_else(|_| Err("regional Join Prep panicked".into()));
                    let _ = ready.set(opening);
                });
            }
            // Close each ready native fragment once. The region job consumes
            // its ordered fragment records directly, without an intermediate proof.
            let (sender, receiver) = std::sync::mpsc::channel();
            let (events_tx, events_rx) = std::sync::mpsc::channel();
            let cancelled = Arc::new(AtomicBool::new(false));
            let native_done = &native_done;
            let stop = Arc::clone(&cancelled);
            let wake_on_cancel = lane.wake_on_cancel();
            let lane = &mut lane;
            let request_ref = &regional_request;
            let (record_tx, record_rx) =
                std::sync::mpsc::channel::<(Arc<NativeOutput>, RecordReply)>();
            // Bound the active readers independently of the Rayon workers
            // their trace writers use. The receiver lock covers only dequeue.
            let record_rx = Arc::new(std::sync::Mutex::new(record_rx));
            for _ in 0..4.min(native_count) {
                let record_rx = Arc::clone(&record_rx);
                close_scope.spawn(move || loop {
                    let next = record_rx.lock().unwrap().recv();
                    let Ok((closed, status)) = next else {
                        break;
                    };
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        self.record_original(request_ref, &closed)
                    }))
                    .unwrap_or_else(|_| Err("native fragment recorder panicked".into()));
                    let _ = status.send(result);
                });
            }
            drop(record_rx);
            let retained = &mut retry_originals;
            let region_jobs = &region_jobs;
            let producer = close_scope.spawn(move || {
                close_native(native_done, || {
                    let mut destinations = std::collections::BTreeMap::new();
                    let mut assembled = Vec::new();
                    for (job, region) in region_jobs.iter().enumerate() {
                        for (i, index) in region.clone().enumerate() {
                            destinations.insert(index, (job, i));
                        }
                        assembled.push((
                            region.start,
                            region.len(),
                            (0..region.len()).map(|_| None).collect::<Vec<_>>(),
                        ));
                    }
                    let mut covered = 0;
                    while covered < native_count {
                        let Some((at, closed)) = lane.ready_leaf(&stop, &context, &gamma)? else {
                            break;
                        };
                        let (job, part) =
                            destinations.remove(&at).ok_or("unassigned native fragment")?;
                        let size = closed.covered();
                        for index in at + 1..at + size {
                            if destinations
                                .remove(&index)
                                .is_none_or(|(assigned, _)| assigned != job)
                            {
                                return Err(
                                    "shared native opening crossed a regional boundary".into()
                                );
                            }
                        }
                        let (first, remaining, fragments) = &mut assembled[job];
                        let (status, record) = std::sync::mpsc::sync_channel(1);
                        let closed = Arc::new(closed);
                        if retain_for_retry {
                            retained.push((at, Arc::clone(&closed)));
                        }
                        record_tx
                            .send((closed, status))
                            .map_err(|_| "native fragment recorder stopped")?;
                        fragments[part] = Some(record);
                        *remaining -= size;
                        covered += size;
                        if *remaining == 0 {
                            let roster =
                                fragments.iter_mut().filter_map(|f| f.take()).collect::<Vec<_>>();
                            if sender.send((*first, roster)).is_err() {
                                break;
                            }
                        }
                    }
                    if stop.load(Ordering::Acquire) {
                        Err("native close cancelled".into())
                    } else {
                        lane.join()
                    }
                });
            });
            let receiver = Arc::new(std::sync::Mutex::new(receiver));
            let deferred_regions = &deferred_regions;
            let undispatched = Arc::new(std::sync::atomic::AtomicUsize::new(expected));
            let mut region_workers = Vec::new();
            for _ in 0..2 {
                let region_tx = events_tx.clone();
                let receiver = Arc::clone(&receiver);
                let region_backend = &self.prepared_backend.backend;
                let joins = &joins;
                let undispatched = Arc::clone(&undispatched);
                let seal_body_tx = seal_body_tx.clone();
                let regional_slots = &regional_slots;
                region_workers.push(close_scope.spawn(move || {
                    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<(), String> {
                        loop {
                            let Ok((at, roster)) = receiver.lock().unwrap().recv() else { break };
                            let records = roster.into_iter().map(|record| {
                                record.recv().map_err(|_| "native fragment recorder stopped".to_owned())?
                            }).collect::<Result<Vec<_>, _>>()?;
                            let count = records.iter().map(|record| record.port_count()).sum::<usize>();
                            let prepare = prover_core::diag_enabled().then(Instant::now);
                            let staged = self.regions().prepare_recorded(
                                self.registry(), request_ref, records, direct,
                            )?;
                            let prepare_ms = prepare.map(|start| start.elapsed().as_millis());
                            let region_index = region_jobs.binary_search_by_key(&at, |range| range.start).unwrap();
                            let deferred = deferred_regions[region_index];
                            let single_worker = region_backend.worker_count() == 1;
                            if deferred && !single_worker {
                                native_done.wait().clone()?;
                            }
                            pcs::whir::profile::reset();
                            let timing = prepare_ms.map(|ms| (ms, Instant::now()));
                            let index = join_index(count).ok_or("regional Join arity")?;
                            let opening = joins[&index].wait().as_ref().map_err(Clone::clone)?;
                            let final_region = undispatched.fetch_sub(1, Ordering::Relaxed) == 1;
                            let cooperate = final_region || deferred;
                            let (proof, storage, summary) = self.regions().prove_prepared_region(
                                staged, direct, opening, region_backend, cooperate,
                                || {
                                    if single_worker {
                                        let gate = prover_core::diag_enabled().then(Instant::now);
                                        native_done.wait().clone()?;
                                        if let Some(gate) = gate {
                                            tracing::debug!(target: "zkdtvm::diagnostics",
                                                "ZKDTVM_BRIDGE_GATE start={at} wait_us={}", gate.elapsed().as_micros());
                                        }
                                    }
                                    Ok(())
                                },
                                |body, summary| {
                                    if direct {
                                        if let Some(tx) = &seal_body_tx {
                                            let _ = tx.send((SealMode::Direct, body.clone()));
                                        }
                                    } else if regional_slots.contains(&(summary.start, summary.start + summary.count)) {
                                        let _ = region_tx.send(Event::RegionalBody(body.clone(), summary.clone()));
                                    }
                                },
                            )?;
                            if let Some((prepare_ms, begin)) = timing {
                                tracing::debug!(target: "zkdtvm::diagnostics",
                                    "ZKDTVM_BRIDGE_RUN start={at} fragments={count} direct={direct} prepare_ms={prepare_ms} begin={:.6} end={:.6} profile_ms={:?}",
                                    begin.duration_since(started).as_secs_f64(),
                                    started.elapsed().as_secs_f64(), pcs::whir::profile::take());
                            }
                            let event = if direct {
                                Event::Direct(CompleteProof { mode: SealMode::Direct, proof, storage })
                            } else {
                                Event::Regional(publish(self.ladder(),
                                    Node::regional(proof, storage, summary))?)
                            };
                            if region_tx.send(event).is_err() { break; }
                        }
                        Ok(())
                    })).unwrap_or_else(|_| Err("native Regional worker panicked".into()));
                    if let Err(error) = result { let _ = region_tx.send(Event::Failure { fold:None,error }); }
                    let _ = region_tx.send(Event::RegionalDone);
                }));
            }
            drop(receiver);
            let mut region_count = 0;
            let mut in_flight = Vec::new();
            let mut finished = 0;
            let mut failure = None;
            while (finished < 2 && (failure.is_some() || region_count < expected))
                || !in_flight.is_empty()
            {
                match events_rx.recv().map_err(|_| "native proof publisher ended early")? {
                    Event::RegionalBody(body, summary) => {
                        if let Some(writer) =
                            slots.get(&(summary.start, summary.start + summary.count))
                        {
                            let _ = writer.send(SlotMessage::Body(body, summary));
                        }
                    }
                    Event::Regional(ready) => {
                        region_count += 1;
                        if failure.is_none() {
                            route_frontier(&mut slots, &mut frontier, ready);
                        }
                    }
                    Event::Direct(proof) => {
                        region_count += 1;
                        complete = Some(proof);
                    }
                    Event::Fold(ready) => {
                        let slot = in_flight
                            .iter()
                            .position(|&start| start == ready.node.summary.start)
                            .ok_or("missing running Fold interval")?;
                        in_flight.remove(slot);
                        if failure.is_none() {
                            route_frontier(&mut slots, &mut frontier, ready);
                        }
                    }
                    Event::RegionalDone => {
                        finished += 1;
                    }
                    Event::Failure { fold, error } => {
                        if let Some(start) = fold {
                            in_flight.retain(|&job| job != start);
                        }
                        failure.get_or_insert(error);
                        cancelled.store(true, Ordering::Release);
                        wake_on_cancel();
                        frontier.clear();
                    }
                }
                if direct || failure.is_some() || (finished == 2 && region_count < expected) {
                    continue;
                }
                frontier.sort_unstable_by_key(|r| r.node.summary.start);
                while in_flight.len() < 2 {
                    let available = self.proving().working_set.available();
                    let Some((i, first)) = folds.iter().enumerate().find_map(|(i, &job)| {
                        if job.work.workspace + job.work.output_bytes > available {
                            return None;
                        }
                        fold_start(&frontier, job).map(|first| (i, first))
                    }) else {
                        break;
                    };
                    let job = folds.remove(i);
                    let start = job.start;
                    if prover_core::diag_enabled() {
                        tracing::debug!(target: "zkdtvm::diagnostics",
                            "ZKDTVM_FOLD_CHOSEN start={start} end={} estimate={:?}",
                            job.end, job.work
                        );
                    }
                    let cooperate =
                        region_count == expected && in_flight.is_empty() && folds.is_empty();
                    in_flight.push(start);
                    let children = frontier.drain(first..first + 2).collect();
                    let tx = events_tx.clone();
                    close_scope.spawn(move || {
                        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            prove_interval(self, children, started, cooperate)
                        }))
                        .unwrap_or_else(|_| Err("native Fold worker panicked".into()));
                        let event = match result {
                            Ok(ready) => Event::Fold(ready),
                            Err(error) => Event::Failure { fold: Some(start), error },
                        };
                        let _ = tx.send(event);
                    });
                }
            }
            for worker in region_workers {
                worker.join().map_err(|_| "native Regional worker panicked")?;
            }
            producer.join().map_err(|_| "native close worker panicked")?;
            if let Some(error) = failure {
                return Err(error);
            }
            native_done.wait().clone()?;
            if region_count != expected {
                return Err("native Regional publishers ended early".into());
            }
            Ok(())
        })?;
        frontier.sort_unstable_by_key(|r| r.node.summary.start);
        for job in folds {
            let first = fold_start(&frontier, job).ok_or("missing approved Fold children")?;
            let children = frontier.drain(first..first + 2).collect();
            let child = prove_interval(self, children, started, true)?;
            route_frontier(&mut slots, &mut frontier, child);
            frontier.sort_unstable_by_key(|r| r.node.summary.start);
        }
        let mut storage = Vec::with_capacity(1);
        let proof = {
            if !frontier.is_empty() || !slots.is_empty() {
                return Err("missing final frontier interval".into());
            }
            let pre = match (complete, apex) {
                (Some(pre), None) => pre,
                (None, Some(worker)) => worker.join().map_err(|_| "frontier reader panicked")??,
                _ => return Err("incomplete terminal frontier".into()),
            };
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_PRESEAL_READY seconds={:.9}", started.elapsed().as_secs_f64());
            pcs::whir::profile::reset();
            let initial = if let (Some(worker), Some(opening)) = (seal_worker, seal_open_tx) {
                drop(seal_body_tx);
                let _ = opening.send(pre);
                drop(opening);
                if seal_plan_rx
                    .is_some_and(|plan| plan.recv().is_ok_and(|bytes| bytes <= retry_limit))
                {
                    retry_originals.clear();
                }
                worker.join().map_err(|_| "Seal reader panicked")?
            } else {
                let before = prover_core::diag_enabled().then(|| started.elapsed().as_secs_f64());
                let result = self.ladder().seal_with_plan(
                    pre,
                    &self.prepared_backend.backend,
                    retain_for_retry.then_some(|bytes| {
                        if bytes <= retry_limit {
                            retry_originals.clear();
                        }
                    }),
                );
                if let Some(before) = before {
                    tracing::debug!(target: "zkdtvm::diagnostics",
                        "ZKDTVM_SEAL_RUN begin={before:.6} end={:.6} profile_ms={:?}",
                        started.elapsed().as_secs_f64(),
                        pcs::whir::profile::take()
                    );
                }
                result
            };
            let (seal, retained) = match initial {
                Ok(seal) => seal,
                Err(
                    reason @ (RecursionAssemblyError::SealTooLarge { .. }
                    | RecursionAssemblyError::SealTooWide { .. }),
                ) if !retry_originals.is_empty() => {
                    retry_originals.sort_unstable_by_key(|(at, _)| *at);
                    let mut rejected = vec![reason.to_string()];
                    if prover_core::diag_enabled() {
                        tracing::debug!(target: "zkdtvm::diagnostics",
                            "ZKDTVM_SEAL_REPLAN reason={reason} candidates={}",
                            alternatives.len()
                        );
                    }
                    let mut replacement = None;
                    for graph in alternatives {
                        let roster =
                            graph.regions.iter().map(std::ops::Range::len).collect::<Vec<_>>();
                        match self.seal_alternate(
                            graph,
                            &retry_originals,
                            &regional_request,
                            started,
                        ) {
                            Ok(seal) => {
                                replacement = Some(seal);
                                break;
                            }
                            Err(error) => rejected.push(format!("regions {roster:?}: {error}")),
                        }
                    }
                    replacement.ok_or_else(|| rejected.join(" | "))?
                }
                Err(error) => return Err(error.to_string()),
            };
            storage.extend(retained);
            StageProof::Seal(seal)
        };
        finish(proof, storage)
    }
}

#[test]
fn native_close_reports_failure_to_regional_waiters() {
    for panic in [false, true] {
        let done = OnceLock::new();
        std::thread::scope(|scope| {
            let worker = scope.spawn(|| {
                close_native(&done, || {
                    if panic {
                        panic!("interrupted native close");
                    }
                    Err("native close failed".into())
                })
            });
            worker.join().unwrap();
            let error =
                done.get().expect("regional admission must be released").as_ref().unwrap_err();
            assert_eq!(
                error,
                if panic { "native close worker panicked" } else { "native close failed" }
            );
        });
    }
}

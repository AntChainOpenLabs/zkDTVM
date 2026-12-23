//! Consecutive native recursion ranges with an exact finite Fold key vector.
use crate::{
    chips::machine::VerifierRecord,
    dsl::{
        bounded::IntegerRecorder,
        circuit::{self, Variable as V},
        hash::HashRecorder,
    },
    readers::{
        coverage,
        physical::RegionalRequest,
        reader::composite::Certificate,
        recursive::{Key, Registry},
        statement::Variables,
    },
    seal::config::{EF, F},
};
use p3_field::{AbstractExtensionField, AbstractField, Field};
use prover_core::{
    engine::working_set::RecordCredit,
    protocol::hash::BlakePurpose,
    schema::{
        composite::Authority,
        manifest::{
            physical::Header,
            tree::{Digest, Hasher},
        },
        range::Summary,
        statement::{self, Stage},
    },
};
use std::sync::Arc;

pub const FOLD_ARITY: usize = 2;
pub type Child<'a> = (
    Option<&'a Key>,
    Certificate,
    Summary,
    Option<prover_core::engine::working_set::Lease>,
    Option<crate::chips::whir::compact::PreparedInputPaths>,
);

#[derive(Default)]
pub(crate) struct OpeningCompletion {
    pub opening: Option<crate::seal::config::ChildOpeningProof>,
    pub paths: Option<crate::chips::whir::compact::PreparedInputPaths>,
    pub storage: Option<prover_core::engine::working_set::Lease>,
}

pub(crate) type OpenChild<'a> = Box<dyn FnOnce() -> Result<OpeningCompletion, String> + 'a>;
pub(crate) type ChildBody<'a> =
    (Option<&'a Key>, Arc<prover_core::schema::composite::CertificateBody>, Summary, OpenChild<'a>);

pub struct PhysicalProfile {
    pub application: Digest,
    pub entry_pc: u32,
}

fn n(value: usize) -> V {
    V::from_canonical_usize(value)
}
fn input(value: F) -> V {
    V::input_base(value)
}
fn constants<const N: usize>(values: [F; N]) -> [V; N] {
    values.map(|v| V::constant(EF::from_base(v)))
}
fn same(enabled: V, left: &[V], right: &[V]) {
    for (&a, &b) in left.iter().zip(right) {
        (enabled * (a - b)).assert_zero();
    }
}
fn digest(fields: &[V; statement::WIDTH], offset: usize) -> Digest<V> {
    fields[offset..offset + 16].try_into().unwrap()
}

fn seal_statement(
    application: Digest<V>,
    output: Digest<V>,
    exit: [V; 2],
    integers: &mut IntegerRecorder,
    hash: &mut HashRecorder,
) -> Result<statement::Statement, &'static str> {
    Variables {
        application,
        output,
        exit,
        fold_key: [V::zero(); 16],
        context: [V::zero(); 16],
        node: [V::zero(); 16],
    }
    .bind(Stage::Seal, integers, hash)
}
fn pin_words(application: Digest<V>, pin: Digest<V>) -> Vec<V> {
    let mut words =
        vec![n(0x3458), n(0x0046), n(prover_core::protocol::authority::NATIVE_VERSION as usize)];
    words.extend(application);
    words.extend([n(FOLD_ARITY), n(Stage::Fold.tag() as usize)]);
    words.extend(pin);
    words
}

pub struct Compiled {
    pub program: Arc<circuit::Program>,
    pub tape: circuit::ReplayTape,
    pub record: Option<VerifierRecord>,
    pub summary: Option<Summary>,
}

fn finish(
    program: Arc<circuit::Program>,
    tape: circuit::ReplayTape,
    witness: circuit::Witness,
    mut record: VerifierRecord,
    statement: statement::Statement,
    summary: Option<Summary>,
    integers: IntegerRecorder,
    hash: HashRecorder,
    live: bool,
    prefix: Option<crate::chips::machine::RecordPrefix>,
) -> Result<Compiled, String> {
    if !live {
        return Ok(Compiled { program, tape, record: None, summary: None });
    }
    if let Some(index) = witness.first_failed_assertion {
        return Err(format!("native parent controller equation {index:?}"));
    }
    let mut controller = match prefix {
        Some(prefix) => prefix.finish(&program, &witness),
        None => program.record(&witness),
    };
    record.merge_dependencies(&mut controller);
    let mut record = integers.attach(hash.attach(record)).with_statement(statement);
    crate::chips::transcript::merkle_path::trace::register_merkle_padding(&mut record);
    Ok(Compiled { program, tape, record: Some(record), summary })
}

/// Compile or record the regional join for a capacity. A complete region
/// closes the request directly; it does not read a regional certificate.
pub fn join_fragments(
    ports: &[coverage::FragmentPort],
    capacity: usize,
    application: Digest,
    entry_pc: u32,
    request: &RegionalRequest<'_>,
    complete: bool,
    plan: Option<&Arc<circuit::ExecutionPlan>>,
    credit: Option<Arc<RecordCredit>>,
) -> Result<Compiled, String> {
    if ports.is_empty()
        || ports.len() > capacity
        || capacity > prover_core::schema::composite::MAX_FRAGMENTS
    {
        return Err("regional port arity".into());
    }
    let stage = if complete { Stage::Apex } else { Stage::Bridge };
    let (program, witness, result, tape) =
        circuit::execute_recording(plan, plan.is_none(), || -> Result<_, String> {
            let mut integers = IntegerRecorder::new(plan.is_some());
            let mut hash = HashRecorder::for_reader(31, plan.is_some());
            let (header, root, member, challenge_record) =
                request.record(application, &mut integers, &mut hash, credit)?;
            let node = if capacity > 1 {
                let dummy =
                    coverage::FragmentPort { summary: crate::seal::ladder::template_summary(0, 2) };
                let mut active_ports = V::zero();
                let leaves = (0..capacity)
                    .map(|slot| {
                        let port = ports.get(slot);
                        let active = input(F::from_bool(port.is_some()));
                        (active * (active - V::one())).assert_zero();
                        active_ports += active;
                        Ok((active, port.unwrap_or(&dummy).read(slot, active, &mut integers)?))
                    })
                    .collect::<Result<Vec<_>, &'static str>>()?;
                // The port lookup binds each active bit to its producer slot.
                active_ports.inverse_witness();
                coverage::join_capacity(&leaves, &mut integers, &mut hash)?
            } else {
                ports[0].read(0, V::one(), &mut integers)?
            };
            member.bind_window(&node.start, &node.count, complete, &mut integers)?;
            if complete {
                coverage::complete(&node, &header, &root, entry_pc, &mut integers)?;
            }
            let statement = Variables {
                application: constants(application),
                output: statement::pack_bytes(&header.output),
                exit: statement::pack_bytes(&header.exit),
                context: member.context,
                fold_key: [V::zero(); 16],
                node: coverage::digest(&node, &mut integers, &mut hash)?,
            }
            .bind(stage, &mut integers, &mut hash)?;
            Ok((statement, coverage::native(&node), integers, hash, challenge_record))
        });
    let (statement, summary, integers, hash, challenge_record) = result?;
    finish(
        program,
        tape,
        witness,
        VerifierRecord::from_source_records(vec![challenge_record]),
        statement,
        Some(summary),
        integers,
        hash,
        plan.is_some(),
        None,
    )
}

pub fn prepare_fragment_join(
    capacity: usize,
    application: Digest,
    entry_pc: u32,
    request: &RegionalRequest<'_>,
    complete: bool,
) -> Result<Compiled, String> {
    let ports = (0..capacity)
        .map(|i| coverage::FragmentPort {
            summary: crate::seal::ladder::template_summary(i as u64, capacity as u64),
        })
        .collect::<Vec<_>>();
    join_fragments(&ports, capacity, application, entry_pc, request, complete, None, None)
}

fn frontier_schedule(
    spans: &[(usize, usize)],
    capacity: usize,
) -> Result<(Vec<(usize, usize)>, Option<usize>), &'static str> {
    fn subtree(
        spans: &[(usize, usize)],
        first: usize,
        capacity: usize,
        steps: &mut Vec<(usize, usize)>,
    ) -> Result<usize, &'static str> {
        if spans.len() == 1 {
            return Ok(first);
        }
        let start = spans[0].0;
        let count = spans.iter().map(|&(_, count)| count).sum::<usize>();
        let cut = start + prover_core::schema::manifest::physical::left_count(count);
        let split = spans.partition_point(|&(start, _)| start < cut);
        if split == 0 || split == spans.len() || spans[split].0 != cut {
            return Err("frontier child straddles a canonical split");
        }
        let left = subtree(&spans[..split], first, capacity, steps)?;
        let right = subtree(&spans[split..], first + split, capacity, steps)?;
        let index = capacity + steps.len();
        steps.push((left, right));
        Ok(index)
    }
    if spans.is_empty() {
        return Ok((Vec::new(), None));
    }
    if spans.iter().any(|&(_, count)| count == 0)
        || spans.windows(2).any(|w| w[0].0 + w[0].1 != w[1].0)
    {
        return Err("nonconsecutive frontier children");
    }
    let mut steps = Vec::with_capacity(spans.len() - 1);
    let root = subtree(spans, 0, capacity, &mut steps)?;
    Ok((steps, Some(root)))
}

fn close_frontier(
    mut nodes: Vec<coverage::Variables>,
    mut produced: Vec<V>,
    steps: &[(usize, usize)],
    root: Option<usize>,
    integers: &mut IntegerRecorder,
    hash: &mut HashRecorder,
) -> Result<coverage::Variables, &'static str> {
    let capacity = nodes.len();
    let mut consumed = vec![V::zero(); capacity];
    let selectors = |target: Option<usize>, len, enabled: V| {
        let bits = (0..len)
            .map(|i| {
                let on = input(F::from_bool(target == Some(i)));
                (on * (on - V::one())).assert_zero();
                on
            })
            .collect::<Vec<_>>();
        (bits.iter().copied().sum::<V>() - enabled).assert_zero();
        bits
    };
    // Inactive operations use a valid dummy pair. Their result cannot feed a
    // live edge, because consumption is exactly balanced against production.
    let mut dummy = Vec::with_capacity(2);
    for i in 0..2 {
        let mut node = crate::seal::ladder::template_summary(i, 2);
        node.presence.execution = F::zero();
        dummy.push(coverage::input(&node, integers)?);
    }
    for i in 0..capacity - 1 {
        let pair = steps.get(i).copied();
        let active = input(F::from_bool(pair.is_some()));
        (active * (active - V::one())).assert_zero();
        let mut operands = Vec::with_capacity(2);
        for (side, target) in [pair.map(|p| p.0), pair.map(|p| p.1)].into_iter().enumerate() {
            let mut mask = selectors(target, nodes.len(), active);
            for (count, &on) in consumed.iter_mut().zip(&mask) {
                *count += on;
            }
            mask.push(V::one() - active);
            nodes.push(dummy[side].clone());
            operands.push(coverage::select_node(&mask, &nodes));
            nodes.pop();
        }
        nodes.push(coverage::merge(&operands[0], &operands[1], integers, hash)?);
        produced.push(active);
        consumed.push(V::zero());
    }
    let mut final_mask = selectors(root, nodes.len(), V::one());
    for ((used, root), made) in consumed.into_iter().zip(&final_mask).zip(produced) {
        (used + *root - made).assert_zero();
    }
    // Supply a canonical witness during setup as well as when recording live.
    final_mask.push(V::one() - final_mask.iter().copied().sum::<V>());
    nodes.push(dummy[0].clone());
    Ok(coverage::select_node(&final_mask, &nodes))
}

pub fn join(
    role: Stage,
    capacity: usize,
    registry: &Registry,
    children: Vec<Child<'_>>,
    profile: &PhysicalProfile,
    fold_pin: Digest,
    authority: &Authority,
    complete: Option<(&Header, Digest)>,
    plan: Option<&Arc<circuit::ExecutionPlan>>,
    credit: Option<Arc<RecordCredit>>,
) -> Result<Compiled, String> {
    let child_count = children.len();
    let mut children = children.into_iter();
    join_reading(
        role,
        capacity,
        registry,
        child_count,
        || {
            let (key, cert, summary, storage, paths) = children.next().unwrap();
            let (head, opening) = cert.into_parts();
            Ok((
                key,
                head,
                summary,
                Box::new(move || Ok(OpeningCompletion { opening: Some(opening), paths, storage })),
            ))
        },
        profile,
        fold_pin,
        authority,
        complete,
        plan,
        credit,
    )
}

pub(crate) fn join_reading<'a>(
    role: Stage,
    capacity: usize,
    registry: &Registry,
    child_count: usize,
    mut next_child: impl FnMut() -> Result<ChildBody<'a>, String>,
    profile: &PhysicalProfile,
    fold_pin: Digest,
    authority: &Authority,
    complete: Option<(&Header, Digest)>,
    plan: Option<&Arc<circuit::ExecutionPlan>>,
    credit: Option<Arc<RecordCredit>>,
) -> Result<Compiled, String> {
    let fold = role == Stage::Fold;
    let live = plan.is_some();
    let many = !fold && capacity == crate::seal::ladder::FRONTIER_CAPACITY;
    if (fold && (capacity != FOLD_ARITY || complete.is_some()))
        || (!fold
            && (role != Stage::Apex
                || !matches!(capacity, 1 | 2 | crate::seal::ladder::FRONTIER_CAPACITY)
                || complete.is_none()))
        || (live
            && if many { !(3..=capacity).contains(&child_count) } else { child_count != capacity })
    {
        return Err("native parent arity or role".into());
    }
    let mut prefix = plan.map(|p| p.program.record_prefix());
    let (program, witness, result, tape) =
        circuit::execute_recording(plan, !live, || -> Result<_, String> {
            let mut integers = IntegerRecorder::default();
            let mut hash = HashRecorder::new(31);
            let application = constants(profile.application);
            let pin = if fold { fold_pin.map(input) } else { constants(fold_pin) };
            let threaded = hash.hash(BlakePurpose::ChildKey, &pin_words(application, pin))?;
            let mut sources = VerifierRecord::default();
            let mut spans = Vec::with_capacity(child_count);
            let mut merged = None;
            let mut nodes = Vec::new();
            let mut produced = Vec::new();
            let mut first = None;
            for slot in 0..capacity {
                let actual = (slot < child_count).then(&mut next_child).transpose()?;
                let present = input(F::from_bool(actual.is_some()));
                if let Some(&previous) = produced.last().filter(|_| many && slot >= 3) {
                    (present * (V::one() - previous)).assert_zero();
                } else {
                    (present - V::one()).assert_zero();
                }
                let (key, head, summary, opening) =
                    if let Some((key, head, summary, opening)) = actual {
                        spans.push((summary.start as usize, summary.count as usize));
                        (key, Some(head), summary, opening)
                    } else {
                        let empty: OpenChild<'_> = Box::new(|| Ok(OpeningCompletion::default()));
                        (
                            None,
                            None,
                            crate::seal::ladder::template_summary(slot as u64, capacity as u64),
                            empty,
                        )
                    };
                let checked = registry.read_body(
                    authority,
                    Stage::Bridge,
                    slot,
                    present,
                    head,
                    opening,
                    crate::readers::reader::composite::ControllerReader::Dynamic(key, &mut hash),
                    &mut integers,
                    credit.clone(),
                )?;
                let fields = checked.fields;
                let folded = present
                    * crate::dsl::bounded::is_zero(
                        fields[statement::STAGE_COLUMN] - n(Stage::Fold.tag() as usize),
                    );
                let regional = present - folded;
                fields[statement::COMPLETE].assert_zero();
                same(present, &digest(&fields, statement::APPLICATION), &application);
                same(folded, &digest(&fields, statement::FOLD_KEY), &threaded);
                for word in digest(&fields, statement::FOLD_KEY) {
                    (regional * word).assert_zero();
                }

                (folded * (checked.arity - n(FOLD_ARITY))).assert_zero();
                same(folded, &checked.key, &pin);
                let node = coverage::input(&summary, &mut integers)?;
                same(
                    present,
                    &coverage::digest_when(&node, present, &mut integers, &mut hash)?,
                    &digest(&fields, statement::NODE),
                );
                if let Some(first) = &first {
                    let first: &[V; statement::WIDTH] = first;
                    same(
                        present,
                        &fields[statement::OUTPUT..statement::APPLICATION],
                        &first[statement::OUTPUT..statement::APPLICATION],
                    );
                    same(
                        present,
                        &fields[statement::EXIT..statement::DIGEST],
                        &first[statement::EXIT..statement::DIGEST],
                    );
                    same(
                        present,
                        &digest(&fields, statement::CONTEXT),
                        &digest(first, statement::CONTEXT),
                    );
                } else {
                    first = Some(fields);
                }
                if many {
                    nodes.push(node);
                    produced.push(present);
                } else {
                    merged = Some(match merged {
                        None => node,
                        Some(ref previous) => {
                            coverage::merge(previous, &node, &mut integers, &mut hash)?
                        }
                    });
                }
                if !present.value().is_zero() {
                    let source = || {
                        let mut record = VerifierRecord::from_source_records(vec![checked.record]);
                        record.blake.presort_inputs();
                        record
                    };
                    let mut source = if let (Some(prefix), Some(plan)) = (&mut prefix, plan) {
                        circuit::with_replayed_values(|values, bindings| {
                            p3_maybe_rayon::prelude::join(source, || {
                                prefix.advance(&plan.program, values, bindings)
                            })
                            .0
                        })
                    } else {
                        source()
                    };
                    sources.merge_dependencies(&mut source);
                }
            }
            let node = if many {
                let (frontier, root) = frontier_schedule(&spans, capacity)?;
                close_frontier(nodes, produced, &frontier, root, &mut integers, &mut hash)?
            } else {
                merged.ok_or("empty native parent capacity")?
            };
            let fields = first.unwrap();
            let context = digest(&fields, statement::CONTEXT);
            let (output, exit) = if let Some((header, cv)) = complete {
                let header = crate::readers::physical::record_header(
                    header,
                    profile.application,
                    &mut integers,
                    &mut hash,
                )?;
                let output = statement::pack_bytes::<_, 16>(&header.output);
                let exit = statement::pack_bytes::<_, 2>(&header.exit);
                same(V::one(), &output, &fields[statement::OUTPUT..statement::APPLICATION]);
                same(V::one(), &exit, &fields[statement::EXIT..statement::DIGEST]);
                let cv = cv.map(input);
                for v in cv {
                    integers.range(v, 16)?;
                }
                let (_, claimed_context) =
                    crate::readers::physical::record_context(&header, &cv, &mut hash)?;
                same(V::one(), &claimed_context, &context);
                coverage::complete(&node, &header, &cv, profile.entry_pc, &mut integers)?;
                (output, exit)
            } else {
                (
                    fields[statement::OUTPUT..statement::APPLICATION].try_into().unwrap(),
                    fields[statement::EXIT..statement::DIGEST].try_into().unwrap(),
                )
            };
            let statement = Variables {
                output,
                exit,
                application,
                context,
                fold_key: if fold { threaded } else { [V::zero(); 16] },
                node: coverage::digest(&node, &mut integers, &mut hash)?,
            }
            .bind(role, &mut integers, &mut hash)?;
            Ok((sources, statement, coverage::native(&node), integers, hash))
        });
    let (sources, statement, summary, integers, hash) = result?;
    let mut program = program;
    if !live {
        Arc::get_mut(&mut program).unwrap().catalogue = registry.source_catalogue(authority)?;
    }
    finish(program, tape, witness, sources, statement, Some(summary), integers, hash, live, prefix)
}

pub fn seal(
    registry: &Registry,
    authority: &Authority,
    proof: Option<Certificate>,
    known: Option<(&Key, Digest)>,
    application: Digest,
    plan: Option<&Arc<circuit::ExecutionPlan>>,
) -> Result<Compiled, String> {
    let (body, opening) = proof.map(Certificate::into_parts).unzip();
    seal_reading(
        registry,
        authority,
        body,
        Box::new(|| Ok(OpeningCompletion { opening, ..OpeningCompletion::default() })),
        known,
        application,
        plan,
        None,
    )
}

pub(crate) fn seal_reading(
    registry: &Registry,
    authority: &Authority,
    body: Option<Arc<prover_core::schema::composite::CertificateBody>>,
    finish_opening: OpenChild<'_>,
    known: Option<(&Key, Digest)>,
    application: Digest,
    plan: Option<&Arc<circuit::ExecutionPlan>>,
    credit: Option<Arc<RecordCredit>>,
) -> Result<Compiled, String> {
    let live = plan.is_some();
    let started = std::time::Instant::now();
    // The reader reservation covers the controller before the opening arrives.
    // Materialize only the replayed prefix. The remaining wires, bindings and
    // assertions still go through the normal completed-witness path.
    let mut prefix = None;
    let (program, witness, result, tape) =
        circuit::execute_recording(plan, !live, || -> Result<_, String> {
            let finish_with_prefix = || {
                if let Some(plan) = plan {
                    let mut rows = plan.program.record_prefix();
                    circuit::with_replayed_values(|values, bindings| {
                        rows.advance(&plan.program, values, bindings)
                    });
                    prefix = Some(rows);
                }
                finish_opening()
            };
            let mut integers = IntegerRecorder::default();
            let mut hash = HashRecorder::new(31);
            let present = input(F::from_bool(body.is_some()));
            (present - V::one()).assert_zero();
            let (child, expected) = if let Some((key, pin)) = known {
                (
                    registry.read_body(
                        authority,
                        Stage::Apex,
                        0,
                        present,
                        body,
                        finish_with_prefix,
                        crate::readers::reader::composite::ControllerReader::Known(key, pin),
                        &mut integers,
                        credit,
                    )?,
                    pin,
                )
            } else {
                if authority.registry != registry.identity() {
                    return Err("composite regional reader registry".into());
                }
                (
                    registry.read_body(
                        authority,
                        Stage::Apex,
                        0,
                        present,
                        body,
                        finish_with_prefix,
                        crate::readers::reader::composite::ControllerReader::Regional,
                        &mut integers,
                        credit,
                    )?,
                    authority.identity()?,
                )
            };
            let fields = child.fields;
            same(V::one(), &child.key, &constants(expected));
            let application = constants(application);
            same(V::one(), &digest(&fields, statement::APPLICATION), &application);
            (fields[statement::STAGE_COLUMN] - n(Stage::Apex.tag() as usize)).assert_zero();
            (fields[statement::COMPLETE] - V::one()).assert_zero();
            for v in digest(&fields, statement::FOLD_KEY) {
                v.assert_zero();
            }
            let statement = seal_statement(
                application,
                fields[statement::OUTPUT..statement::APPLICATION].try_into().unwrap(),
                fields[statement::EXIT..statement::DIGEST].try_into().unwrap(),
                &mut integers,
                &mut hash,
            )?;
            Ok((child.record, statement, integers, hash))
        });
    if live && prover_core::diag_enabled() {
        tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_SEAL_REPLAY seconds={:.6}", started.elapsed().as_secs_f64());
    }
    let (record, statement, integers, hash) = result?;
    let mut program = program;
    if !live && known.is_none() {
        Arc::get_mut(&mut program).unwrap().catalogue = registry.source_catalogue(authority)?;
    }
    finish(
        program,
        tape,
        witness,
        VerifierRecord::from_source_records(if live { vec![record] } else { Vec::new() }),
        statement,
        None,
        integers,
        hash,
        live,
        prefix,
    )
}

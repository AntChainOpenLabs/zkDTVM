//! Signature-specific single-GPU recursive verification circuits:
//! - `LeafSeal{Single(1), Pair(2), Quad(3..=4)}`: terminal circuits using the `LeafOnly` static
//!   Prep reader (`PqLeafAir`-only registry, zero dynamic Prep/ChildKey hashing, folded Statement)
//!   to seal `1..=4` `PqLeaf` certificates directly with zero `PqFold` hops.
//! - `LeafFold(1..=8 -> 1)`: high-fan-in leaf aggregator using the `LeafOnly` static Prep reader
//!   (compresses up to 8 leaves in one fold hop: XMSS up to 65,536 sigs at `cap=8192`).
//! - `TreeFold(2..=4 -> 1)`: homogeneous upper-level fold over `LeafFold` / `TreeFold` certificates
//!   using a `VerificationAir`-only registry (supports arbitrary batches beyond 16 leaves).
//! - `FoldSeal(1..=2 -> 1)`: compact 2-slot terminal seal over `LeafFold` / `TreeFold` certificates,
//!   keeping bare terminal proof size comfortably `<= 285 KB` across all batch sizes.

use std::sync::Arc;

use p3_field::{AbstractExtensionField, AbstractField, Field, PrimeField32};
use prover_core::{
    protocol::hash::{digest_limbs, BlakePurpose},
    schema::{
        manifest::tree::Digest,
        statement::{self, Stage, Statement},
    },
};
use recursion::{
    chips::{machine::VerifierRecord, transcript::merkle_path::trace::register_merkle_padding},
    dsl::{
        bounded::{select, Counter, IntegerRecorder, Prefix},
        circuit::{self, ExecutionPlan, Program, ReplayTape, Variable as V},
        hash::HashRecorder,
    },
    readers::{recursive::Key, statement::Variables as StatementVariables},
    seal::config::{EF, F},
};

use crate::{
    recursion::compact_reader::{PqCertificate, PqRegistry},
    spec::{
        limbs_to_bytes32, pq_application_id, PqStatement, PQ_PROTOCOL_VERSION, PQ_PUBLIC_LEN,
        PV_BATCH_COMMITMENT, PV_COMMON_MSG_DIGEST, PV_COMMON_MSG_FLAG, PV_SCHEME_TAG, PV_SIG_COUNT,
        PV_VERSION,
    },
};

/// Maximum fan-in of `LeafFold` (`1..=8` `PqLeaf` -> 1 `LeafFold`).
pub const LEAF_FOLD_ARITY: usize = 8;
/// Maximum fan-in of `TreeFold` (`2..=4` `LeafFold`/`TreeFold` -> 1 `TreeFold`).
pub const TREE_FOLD_ARITY: usize = 4;
/// Maximum fan-in of `FoldSeal` (`1..=2` `LeafFold`/`TreeFold` -> `< 285 KB PQ_SEAL`).
pub const FOLD_SEAL_ARITY: usize = 2;
/// Maximum fan-in of direct `LeafSealQuad` (`3..=4` `PqLeaf` -> `< 285 KB PQ_SEAL`).
pub const LEAF_SEAL_QUAD_ARITY: usize = 4;
/// Controller metadata tag required by `prover_core::schema::composite::Authority::role`.
pub const COMPOSITE_CONTROLLER_ARITY: usize = 2;

/// Compiled (or recorded) PQ recursion circuit stage.
pub struct CompiledPqStage {
    pub program: Arc<Program>,
    pub tape: ReplayTape,
    pub record: Option<VerifierRecord>,
    pub pq_statement: Option<PqStatement>,
}

fn n(v: usize) -> V {
    V::from_canonical_usize(v)
}

fn constants<const K: usize>(vals: [F; K]) -> [V; K] {
    vals.map(|v| V::constant(EF::from_base(v)))
}

fn same(enabled: V, lhs: &[V], rhs: &[V]) {
    for (&a, &b) in lhs.iter().zip(rhs) {
        (enabled * (a - b)).assert_zero();
    }
}

fn slice_digest(fields: &[V; statement::WIDTH], offset: usize) -> [V; 16] {
    fields[offset..offset + 16].try_into().unwrap()
}

fn read_u16_digest(vars: &[V; 16]) -> Result<[u8; 32], &'static str> {
    let mut limbs = [0u16; 16];
    for i in 0..16 {
        let val = vars[i].value();
        let base: &[F] = val.as_base_slice();
        if base[1..].iter().any(|x| !x.is_zero()) {
            return Err("non-base digest limb");
        }
        limbs[i] = u16::try_from(base[0].as_canonical_u32()).map_err(|_| "digest limb u16")?;
    }
    Ok(limbs_to_bytes32(&limbs))
}

fn read_u32(v: V) -> Result<u32, &'static str> {
    let val = v.value();
    let base: &[F] = val.as_base_slice();
    if base[1..].iter().any(|x| !x.is_zero()) {
        return Err("non-base scalar value");
    }
    Ok(base[0].as_canonical_u32())
}

struct ChildSummary {
    commitment: [V; 16],
    count: Counter,
    common_flag: V,
    common_msg: [V; 16],
}

/// Extract & check child PQ metadata from a statically-authenticated `PqLeaf` statement.
fn check_static_leaf_binding(
    present: V,
    fields: &[V; statement::WIDTH],
    integers: &mut IntegerRecorder,
) -> Result<ChildSummary, &'static str> {
    let common_flag = fields[statement::NODE];
    let common_msg = slice_digest(fields, statement::CONTEXT);
    for word in common_msg {
        ((V::one() - common_flag) * word).assert_zero();
    }
    let count = integers.check([fields[statement::EXIT], V::zero(), V::zero(), V::zero()])?;
    let eff_count = Counter::select(present, &count, &Counter::constant(1));
    integers.difference(&eff_count, &Counter::constant(1))?;

    Ok(ChildSummary {
        commitment: slice_digest(fields, statement::OUTPUT),
        count,
        common_flag,
        common_msg,
    })
}

/// Extract & verify child PQ metadata for a `LeafFold` (`node[2] == 0`) or `TreeFold` (`node[2] == 1`).
fn check_fold_child_binding(
    present: V,
    fields: &[V; statement::WIDTH],
    child_key_id: &[V; 16],
    leaf_fold_key_id: &[V; 16],
    tree_fold_key_id: &[V; 16],
    integers: &mut IntegerRecorder,
) -> Result<ChildSummary, &'static str> {
    let common_flag = fields[statement::NODE];
    let is_fold = fields[statement::NODE + 1];
    let is_tree_fold = fields[statement::NODE + 2];
    (common_flag * (common_flag - V::one())).assert_zero();
    (common_flag * (V::one() - present)).assert_zero();
    (is_fold - present).assert_zero();
    (is_tree_fold * (is_tree_fold - V::one())).assert_zero();
    (is_tree_fold * (V::one() - present)).assert_zero();
    for i in 3..16 {
        fields[statement::NODE + i].assert_zero();
    }

    let is_leaf_fold = present - is_tree_fold;
    let child_fold_key = slice_digest(fields, statement::FOLD_KEY);
    same(is_leaf_fold, child_key_id, leaf_fold_key_id);
    for word in child_fold_key {
        (is_leaf_fold * word).assert_zero();
    }
    same(is_tree_fold, child_key_id, tree_fold_key_id);
    same(is_tree_fold, &child_fold_key, tree_fold_key_id);

    let common_msg = slice_digest(fields, statement::CONTEXT);
    for word in common_msg {
        ((V::one() - common_flag) * word).assert_zero();
    }

    let count = integers.check([
        fields[statement::EXIT],
        fields[statement::EXIT + 1],
        V::zero(),
        V::zero(),
    ])?;
    let eff_count = Counter::select(present, &count, &Counter::constant(1));
    integers.difference(&eff_count, &Counter::constant(1))?;

    Ok(ChildSummary {
        commitment: slice_digest(fields, statement::OUTPUT),
        count,
        common_flag,
        common_msg,
    })
}

/// Merge `(left, optional right)` enforcing the canonical largest-power-of-two batch tree invariant.
fn merge_pq_children(
    left: &ChildSummary,
    right: &ChildSummary,
    right_present: V,
    integers: &mut IntegerRecorder,
    hash: &mut HashRecorder,
) -> Result<ChildSummary, &'static str> {
    (right_present * (left.common_flag - right.common_flag)).assert_zero();
    same(right_present, &left.common_msg, &right.common_msg);

    let k = if left.count.value() > 0 { (left.count.value().ilog2() as usize).min(30) } else { 0 };
    let k_prefix = Prefix::new(k, 30)?;
    let pow2 = integers.power_of_two(&k_prefix)?;
    for i in 0..4 {
        (right_present * (pow2.limbs[i] - left.count.limbs[i])).assert_zero();
    }
    let eff_left = Counter::select(right_present, &left.count, &Counter::constant(1));
    let eff_right = Counter::select(right_present, &right.count, &Counter::constant(1));
    integers.difference(&eff_right, &Counter::constant(1))?;
    integers.difference(&eff_left, &eff_right)?;

    let added_right = Counter::select(right_present, &right.count, &Counter::constant(0));
    let parent_count = integers.add(&left.count, &added_right)?;
    integers.difference(&Counter::constant(u64::from(F::ORDER_U32) - 1), &parent_count)?;

    let mut words = Vec::with_capacity(32);
    words.extend_from_slice(&left.commitment);
    words.extend_from_slice(&right.commitment);
    let merged = hash.hash_bounded(
        BlakePurpose::ManifestNode,
        right_present,
        &words,
        &Prefix { enabled: vec![V::one(); 32], length: n(32) },
    )?;
    let commitment: [V; 16] =
        core::array::from_fn(|i| select(right_present, merged[i], left.commitment[i]));

    Ok(ChildSummary {
        commitment,
        count: parent_count,
        common_flag: left.common_flag,
        common_msg: left.common_msg,
    })
}

/// Canonical binary tree merge over a power-of-two slice (`1`, `2`, `4`, or `8` children).
fn merge_slice(
    summaries: &[ChildSummary],
    present: &[V],
    integers: &mut IntegerRecorder,
    hash: &mut HashRecorder,
) -> Result<ChildSummary, &'static str> {
    let len = summaries.len();
    debug_assert!(len.is_power_of_two() && len == present.len());
    if len == 1 {
        return Ok(ChildSummary {
            commitment: summaries[0].commitment,
            count: summaries[0].count.clone(),
            common_flag: summaries[0].common_flag,
            common_msg: summaries[0].common_msg,
        });
    }
    let half = len / 2;
    let left = merge_slice(&summaries[..half], &present[..half], integers, hash)?;
    let right = merge_slice(&summaries[half..], &present[half..], integers, hash)?;
    merge_pq_children(&left, &right, present[half], integers, hash)
}

fn bind_terminal_pq_statement(
    scheme_tag: u32,
    merged: &ChildSummary,
    integers: &mut IntegerRecorder,
    live: bool,
) -> Result<Option<PqStatement>, &'static str> {
    let sig_count_scalar =
        merged.count.limbs[0] + V::from_canonical_u32(65536) * merged.count.limbs[1];
    integers.bind_field(&merged.count, sig_count_scalar)?;

    let mut pv = [V::zero(); PQ_PUBLIC_LEN];
    pv[PV_VERSION] = V::from_canonical_u32(PQ_PROTOCOL_VERSION);
    pv[PV_SCHEME_TAG] = V::from_canonical_u32(scheme_tag);
    pv[PV_SIG_COUNT] = sig_count_scalar;
    pv[PV_BATCH_COMMITMENT..PV_BATCH_COMMITMENT + 16].copy_from_slice(&merged.commitment);
    pv[PV_COMMON_MSG_FLAG] = merged.common_flag;
    pv[PV_COMMON_MSG_DIGEST..PV_COMMON_MSG_DIGEST + 16].copy_from_slice(&merged.common_msg);
    for (idx, &val) in pv.iter().enumerate() {
        circuit::bind_public(idx, val);
    }

    if live {
        Ok(Some(PqStatement {
            version: PQ_PROTOCOL_VERSION,
            scheme_tag,
            sig_count: read_u32(sig_count_scalar)?,
            batch_commitment: read_u16_digest(&merged.commitment)?,
            common_msg_flag: read_u32(merged.common_flag)?,
            common_msg_digest: read_u16_digest(&merged.common_msg)?,
        }))
    } else {
        Ok(None)
    }
}

fn seal_marker_statement() -> Statement {
    Statement {
        output: [0u8; 32],
        application: digest_limbs(&[0u8; 32]),
        fold_key: [F::zero(); 16],
        context: [F::zero(); 16],
        node: [F::zero(); 16],
        stage: Stage::Seal,
        exit_code: 0,
        digest: [F::zero(); 16],
    }
}

/// Finalize a compiled or live-recorded recursive stage into `CompiledPqStage`.
fn finalize_stage(
    label: &str,
    live: bool,
    program: Arc<Program>,
    witness: recursion::dsl::circuit::Witness,
    tape: ReplayTape,
    proof_records: Vec<recursion::dsl::system::RecursionProofRecord>,
    statement_for_record: Statement,
    pq_statement: Option<PqStatement>,
    integers: IntegerRecorder,
    hash: HashRecorder,
) -> Result<CompiledPqStage, String> {
    if !live {
        return Ok(CompiledPqStage { program, tape, record: None, pq_statement: None });
    }
    if let Some(failed) = witness.first_failed_assertion {
        return Err(format!("{label} circuit assertion failed: {failed:?}"));
    }
    let mut record = VerifierRecord::from_source_records(proof_records);
    let mut controller = program.record(&witness);
    record.merge_dependencies(&mut controller);
    let mut record = integers.attach(hash.attach(record)).with_statement(statement_for_record);
    register_merkle_padding(&mut record);
    record.presort_blake_inputs();
    Ok(CompiledPqStage { program, tape, record: Some(record), pq_statement })
}

/// Compile or record a direct `LeafOnly` terminal Seal (`arity` in `{1, 2, 4}`).
#[allow(clippy::too_many_arguments)]
pub fn compile_or_record_leaf_seal(
    leaf_registry: &PqRegistry,
    scheme_tag: u32,
    leaf_key: &Key,
    leaf_key_id: Digest,
    arity: usize,
    children: Option<Vec<PqCertificate>>,
    plan: Option<&Arc<ExecutionPlan>>,
) -> Result<CompiledPqStage, String> {
    debug_assert!(matches!(arity, 1 | 2 | 4));
    let live = plan.is_some();
    if let Some(ref c) = children {
        if !(1..=arity).contains(&c.len()) {
            return Err(format!("LeafSeal({arity}) expects 1..={arity} children, got {}", c.len()));
        }
    }
    let app_id = pq_application_id(scheme_tag);
    let (program, witness, result, tape) =
        circuit::execute_recording(plan, !live, || -> Result<_, String> {
            let mut integers = IntegerRecorder::new(live);
            let mut hash = HashRecorder::for_reader(31, live);

            let mut child_iter = children.into_iter().flatten();
            let mut summaries = Vec::with_capacity(arity);
            let mut present_flags = Vec::with_capacity(arity);
            let mut proof_records = Vec::with_capacity(arity);

            for slot in 0..arity {
                let actual = child_iter.next();
                let present = V::input_base(F::from_bool(actual.is_some()));
                if slot == 0 || (arity == 2 && slot == 1) {
                    (present - V::one()).assert_zero();
                } else {
                    (present * (present - V::one())).assert_zero();
                    (present * (V::one() - present_flags[slot - 1])).assert_zero();
                }
                present_flags.push(present);
                let checked = leaf_registry.read_static_leaf_certificate(
                    slot,
                    present,
                    app_id,
                    leaf_key,
                    leaf_key_id,
                    actual,
                    &mut integers,
                )?;
                let summary = check_static_leaf_binding(present, &checked.fields, &mut integers)?;
                summaries.push(summary);
                if live && !present.value().is_zero() {
                    proof_records.push(checked.record);
                }
            }

            let merged = merge_slice(&summaries, &present_flags, &mut integers, &mut hash)?;
            let pq_stmt = bind_terminal_pq_statement(scheme_tag, &merged, &mut integers, live)?;
            Ok((proof_records, pq_stmt, integers, hash))
        });

    let (proof_records, pq_statement, integers, hash) = result?;
    finalize_stage(
        &format!("LeafSeal({arity})"),
        live,
        program,
        witness,
        tape,
        proof_records,
        seal_marker_statement(),
        pq_statement,
        integers,
        hash,
    )
}

/// Compile or record `LeafFold` (`1..=8` `PqLeaf` -> 1 Compact `LeafFold` cert) using `LeafOnly`.
#[allow(clippy::too_many_arguments)]
pub fn compile_or_record_leaf_fold(
    leaf_registry: &PqRegistry,
    scheme_tag: u32,
    leaf_key: &Key,
    leaf_key_id: Digest,
    children: Option<Vec<PqCertificate>>,
    plan: Option<&Arc<ExecutionPlan>>,
) -> Result<CompiledPqStage, String> {
    let live = plan.is_some();
    if let Some(ref c) = children {
        if !(1..=LEAF_FOLD_ARITY).contains(&c.len()) {
            return Err(format!("LeafFold expects 1..={LEAF_FOLD_ARITY} leaves, got {}", c.len()));
        }
    }
    let app_id = pq_application_id(scheme_tag);
    let (program, witness, result, tape) =
        circuit::execute_recording(plan, !live, || -> Result<_, String> {
            let mut integers = IntegerRecorder::new(live);
            let mut hash = HashRecorder::for_reader(31, live);

            let mut child_iter = children.into_iter().flatten();
            let mut summaries = Vec::with_capacity(LEAF_FOLD_ARITY);
            let mut present_flags = Vec::with_capacity(LEAF_FOLD_ARITY);
            let mut proof_records = Vec::with_capacity(LEAF_FOLD_ARITY);

            for slot in 0..LEAF_FOLD_ARITY {
                let actual = child_iter.next();
                let present = V::input_base(F::from_bool(actual.is_some()));
                if slot == 0 {
                    (present - V::one()).assert_zero();
                } else {
                    (present * (present - V::one())).assert_zero();
                    (present * (V::one() - present_flags[slot - 1])).assert_zero();
                }
                present_flags.push(present);
                let checked = leaf_registry.read_static_leaf_certificate(
                    slot,
                    present,
                    app_id,
                    leaf_key,
                    leaf_key_id,
                    actual,
                    &mut integers,
                )?;
                let summary = check_static_leaf_binding(present, &checked.fields, &mut integers)?;
                summaries.push(summary);
                if live && !present.value().is_zero() {
                    proof_records.push(checked.record);
                }
            }

            let merged = merge_slice(&summaries, &present_flags, &mut integers, &mut hash)?;
            let mut node = [V::zero(); 16];
            node[0] = merged.common_flag;
            node[1] = V::one(); // is_fold = 1
                                // node[2] = 0 (is_tree_fold = 0), fold_key = [0; 16].
            let statement = StatementVariables {
                output: merged.commitment,
                application: constants(app_id),
                fold_key: [V::zero(); 16],
                context: merged.common_msg,
                node,
                exit: [merged.count.limbs[0], merged.count.limbs[1]],
            }
            .bind(Stage::Fold, &mut integers, &mut hash)?;
            Ok((proof_records, statement, integers, hash))
        });

    let (proof_records, statement, integers, hash) = result?;
    finalize_stage(
        "LeafFold",
        live,
        program,
        witness,
        tape,
        proof_records,
        statement,
        None,
        integers,
        hash,
    )
}

/// Compile or record `TreeFold` (`2..=4` `LeafFold`/`TreeFold` -> 1 `TreeFold`) for `> 16` leaves.
#[allow(clippy::too_many_arguments)]
pub fn compile_or_record_tree_fold(
    fold_registry: &PqRegistry,
    scheme_tag: u32,
    leaf_fold_key_id: Digest,
    threaded_tree_fold_key: Option<Digest>,
    children: Option<Vec<(&Key, PqCertificate)>>,
    plan: Option<&Arc<ExecutionPlan>>,
) -> Result<CompiledPqStage, String> {
    let live = plan.is_some();
    if let Some(ref c) = children {
        if !(2..=TREE_FOLD_ARITY).contains(&c.len()) {
            return Err(format!(
                "TreeFold expects 2..={TREE_FOLD_ARITY} children, got {}",
                c.len()
            ));
        }
    }
    let app_id = pq_application_id(scheme_tag);
    let (program, witness, result, tape) =
        circuit::execute_recording(plan, !live, || -> Result<_, String> {
            let mut integers = IntegerRecorder::new(live);
            let mut hash = HashRecorder::for_reader(31, live);

            let leaf_fold_pin = constants(leaf_fold_key_id);
            let threaded: [V; 16] = core::array::from_fn(|i| {
                V::input_base(threaded_tree_fold_key.map_or(F::zero(), |k| k[i]))
            });
            for &word in &threaded {
                integers.range(word, 16)?;
            }

            let mut child_iter = children.into_iter().flatten();
            let mut summaries = Vec::with_capacity(TREE_FOLD_ARITY);
            let mut present_flags = Vec::with_capacity(TREE_FOLD_ARITY);
            let mut proof_records = Vec::with_capacity(TREE_FOLD_ARITY);

            for slot in 0..TREE_FOLD_ARITY {
                let actual = child_iter.next();
                let present = V::input_base(F::from_bool(actual.is_some()));
                if slot < 2 {
                    (present - V::one()).assert_zero();
                } else {
                    (present * (present - V::one())).assert_zero();
                    (present * (V::one() - present_flags[slot - 1])).assert_zero();
                }
                present_flags.push(present);
                let (key, cert) = actual.unzip();
                let checked = fold_registry.read_controller_certificate(
                    slot,
                    present,
                    app_id,
                    key,
                    cert,
                    &mut hash,
                    &mut integers,
                )?;
                let summary = check_fold_child_binding(
                    present,
                    &checked.fields,
                    &checked.key,
                    &leaf_fold_pin,
                    &threaded,
                    &mut integers,
                )?;
                summaries.push(summary);
                if live && !present.value().is_zero() {
                    proof_records.push(checked.record);
                }
            }

            let merged = merge_slice(&summaries, &present_flags, &mut integers, &mut hash)?;
            let mut node = [V::zero(); 16];
            node[0] = merged.common_flag;
            node[1] = V::one(); // is_fold = 1
            node[2] = V::one(); // is_tree_fold = 1
            let statement = StatementVariables {
                output: merged.commitment,
                application: constants(app_id),
                fold_key: threaded,
                context: merged.common_msg,
                node,
                exit: [merged.count.limbs[0], merged.count.limbs[1]],
            }
            .bind(Stage::Fold, &mut integers, &mut hash)?;
            Ok((proof_records, statement, integers, hash))
        });

    let (proof_records, statement, integers, hash) = result?;
    finalize_stage(
        "TreeFold",
        live,
        program,
        witness,
        tape,
        proof_records,
        statement,
        None,
        integers,
        hash,
    )
}

/// Compile or record `FoldSeal` (`1..=2` `LeafFold`/`TreeFold` -> `< 285 KB PQ_SEAL`).
#[allow(clippy::too_many_arguments)]
pub fn compile_or_record_fold_seal(
    fold_registry: &PqRegistry,
    scheme_tag: u32,
    leaf_fold_key_id: Digest,
    tree_fold_key_id: Digest,
    children: Option<Vec<(&Key, PqCertificate)>>,
    plan: Option<&Arc<ExecutionPlan>>,
) -> Result<CompiledPqStage, String> {
    let live = plan.is_some();
    if let Some(ref c) = children {
        if !(1..=FOLD_SEAL_ARITY).contains(&c.len()) {
            return Err(format!(
                "FoldSeal expects 1..={FOLD_SEAL_ARITY} fold children, got {}",
                c.len()
            ));
        }
    }
    let app_id = pq_application_id(scheme_tag);
    let (program, witness, result, tape) =
        circuit::execute_recording(plan, !live, || -> Result<_, String> {
            let mut integers = IntegerRecorder::new(live);
            let mut hash = HashRecorder::for_reader(31, live);

            let leaf_fold_pin = constants(leaf_fold_key_id);
            let tree_fold_pin = constants(tree_fold_key_id);

            let mut child_iter = children.into_iter().flatten();
            let mut summaries = Vec::with_capacity(FOLD_SEAL_ARITY);
            let mut present_flags = Vec::with_capacity(FOLD_SEAL_ARITY);
            let mut proof_records = Vec::with_capacity(FOLD_SEAL_ARITY);

            for slot in 0..FOLD_SEAL_ARITY {
                let actual = child_iter.next();
                let present = V::input_base(F::from_bool(actual.is_some()));
                if slot == 0 {
                    (present - V::one()).assert_zero();
                } else {
                    (present * (present - V::one())).assert_zero();
                }
                present_flags.push(present);
                let (key, cert) = actual.unzip();
                let checked = fold_registry.read_controller_certificate(
                    slot,
                    present,
                    app_id,
                    key,
                    cert,
                    &mut hash,
                    &mut integers,
                )?;
                let summary = check_fold_child_binding(
                    present,
                    &checked.fields,
                    &checked.key,
                    &leaf_fold_pin,
                    &tree_fold_pin,
                    &mut integers,
                )?;
                summaries.push(summary);
                if live && !present.value().is_zero() {
                    proof_records.push(checked.record);
                }
            }

            let merged = merge_slice(&summaries, &present_flags, &mut integers, &mut hash)?;
            let pq_stmt = bind_terminal_pq_statement(scheme_tag, &merged, &mut integers, live)?;
            Ok((proof_records, pq_stmt, integers, hash))
        });

    let (proof_records, pq_statement, integers, hash) = result?;
    finalize_stage(
        "FoldSeal",
        live,
        program,
        witness,
        tape,
        proof_records,
        seal_marker_statement(),
        pq_statement,
        integers,
        hash,
    )
}

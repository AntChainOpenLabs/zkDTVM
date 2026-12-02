//! Mixed-profile regional qualification with externally saved authority.

use prover::{bridge, pipeline::CpuApplication};
use prover_core::schema::manifest::physical;
use rv32_vm::{ExecutionConfig, Image};
use sha2::{Digest, Sha256};
use std::{path::PathBuf, sync::Arc};

#[test]
fn endpoints_stay_with_their_source() {
    use ::protocol::chip::{ChipIdentity, StaticChip};
    use recursion::readers::recursive::{forecast_rows, ChildWork};
    let mut work = ChildWork { leaf: 15, node: 1, merkle_results: 2, ..Default::default() };
    work.add(ChildWork {
        transcript_fields: 32,
        flushes: 2,
        transcript_results: 1,
        ..Default::default()
    });
    assert_eq!(forecast_rows(&ChipIdentity::Static(StaticChip::Blake3MerklePath), work), 18);
    assert_eq!(forecast_rows(&ChipIdentity::Static(StaticChip::Blake3TranscriptInput), work), 5);
}

fn directory() -> PathBuf {
    std::env::var_os("ZKDTVM_TEST_BRIDGE_ARTIFACTS").unwrap().into()
}

#[test]
#[ignore = "release qualification using the existing mixed-profile ELF"]
fn direct_complete_mixed() {
    let elf = std::fs::read(std::env::var_os("ZKDTVM_TEST_BRIDGE_ELF").unwrap()).unwrap();
    let host = std::env::var("ZKDTVM_TEST_HOST_GIB").unwrap().parse().unwrap();
    let image = Arc::new(Image::from_elf_bytes(&elf).unwrap());
    let app = CpuApplication::prepare(image, Sha256::digest(&elf).into(), host).unwrap();
    let prepared = app.regions();
    let dir = directory();
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("region.authority"), bincode::serialize(prepared.authority()).unwrap())
        .unwrap();
    let mode = std::env::var("ZKDTVM_TEST_BRIDGE_MODE").unwrap_or_default();
    let fold = mode == "fold";
    let frontier = fold || mode == "single";
    let direct_seal = mode == "direct";
    if frontier || direct_seal {
        std::fs::write(
            dir.join("application.key"),
            bincode::serialize(&app.verifying_key()).unwrap(),
        )
        .unwrap();
        std::fs::write(dir.join("apex.key"), app.ladder().apex_verifier_key().to_bytes().unwrap())
            .unwrap();
        std::fs::write(dir.join("application.id"), app.seal_key().as_bytes()).unwrap();
    }
    let mut stdin = Vec::new();
    stdin.push(1u32.to_le_bytes().to_vec());
    stdin.push(vec![1, 2, 3, 4, 5]);
    let output = app.prove_hart(stdin, ExecutionConfig::default(), Default::default()).unwrap();
    let bundle = output.proof;
    let bundle = Arc::try_unwrap(bundle).ok().unwrap();
    let mut fragments = bundle
        .regions
        .into_iter()
        .map(prover::packet::ClosedOutput::from_region)
        .collect::<Vec<_>>();
    let pos = fragments.len();
    if frontier {
        use recursion::seal::ladder::Node;
        let jobs = if fold {
            let right = fragments.split_off(physical::left_count(fragments.len()));
            vec![fragments, right]
        } else {
            vec![fragments]
        };
        let mut regions = jobs
            .into_iter()
            .map(|fragments| {
                let (proof, storage, summary) = prepared
                    .prove(app.registry(), &bundle.header, bundle.final_cv, fragments, false)
                    .unwrap();
                Node::regional(proof, storage, summary)
            })
            .collect::<Vec<_>>();
        if fold {
            regions = vec![app.ladder().fold(regions).unwrap()];
        }
        let complete = app.ladder().apex(regions, &bundle.header, bundle.final_cv).unwrap();
        std::fs::write(dir.join("complete.proof"), bincode::serialize(&complete).unwrap()).unwrap();
        std::fs::write(
            dir.join("public.values"),
            bincode::serialize(&output.public_values).unwrap(),
        )
        .unwrap();
        if fold {
            let seal = app.ladder().seal(complete).unwrap();
            std::fs::write(dir.join("seal.proof"), bincode::serialize(&seal).unwrap()).unwrap();
        }
        let verify = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "verify_saved_frontier", "--ignored", "--nocapture"])
            .status()
            .unwrap();
        assert!(verify.success());
        return;
    }
    let partial = std::env::var("ZKDTVM_TEST_BRIDGE_MODE").is_ok_and(|mode| mode == "partial");
    if partial {
        fragments.truncate(2);
    }
    eprintln!(
        "ZKDTVM_TEST_BRIDGE complete={} fragments={} request_members={pos}",
        !partial,
        fragments.len()
    );
    let (proof, _storage, _) = prepared
        .prove(app.registry(), &bundle.header, bundle.final_cv, fragments, !partial)
        .unwrap();
    if direct_seal {
        use recursion::seal::ladder::{CompleteProof, SealMode};
        let complete = CompleteProof { mode: SealMode::Direct, proof, storage: _storage };
        std::fs::write(dir.join("complete.proof"), bincode::serialize(&complete).unwrap()).unwrap();
        std::fs::write(
            dir.join("public.values"),
            bincode::serialize(&output.public_values).unwrap(),
        )
        .unwrap();
        let seal = app.ladder().seal(complete).unwrap();
        std::fs::write(dir.join("seal.proof"), bincode::serialize(&seal).unwrap()).unwrap();
        let verify = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "verify_saved_frontier", "--ignored", "--nocapture"])
            .status()
            .unwrap();
        assert!(verify.success());
        return;
    }
    eprintln!(
        "ZKDTVM_TEST_BRIDGE_PROOF prep_roots={} main_sources={} auxiliary_sources={} row_rounds={}",
        proof.prep.len(),
        proof.families.len(),
        proof.auxiliary.as_ref().map_or(0, |claims| claims.values.len()),
        proof.joint.rounds.len()
    );
    std::fs::write(dir.join("region.proof"), bincode::serialize(&proof).unwrap()).unwrap();
    let verify = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "verify_saved_region", "--ignored", "--nocapture"])
        .status()
        .unwrap();
    assert!(verify.success());
}

#[test]
#[ignore = "independent regional verifier entry"]
fn verify_saved_region() {
    let dir = directory();
    let authority =
        bincode::deserialize(&std::fs::read(dir.join("region.authority")).unwrap()).unwrap();
    let proof = bincode::deserialize(&std::fs::read(dir.join("region.proof")).unwrap()).unwrap();
    bridge::verify(&authority, &proof).unwrap();
}

#[test]
#[ignore = "replay the externally saved composite proof through the bounded circuit"]
fn replay_saved_region() {
    use p3_field::AbstractField;
    use prover_core::{protocol::NativeRecursiveSuite, schema::statement::Statement};
    use recursion::{
        dsl::{bounded::IntegerRecorder, circuit},
        readers::recursive::Registry,
    };
    let dir = directory();
    let authority =
        bincode::deserialize(&std::fs::read(dir.join("region.authority")).unwrap()).unwrap();
    let proof: bridge::Certificate =
        bincode::deserialize(&std::fs::read(dir.join("region.proof")).unwrap()).unwrap();
    let role = Statement::from_fields(&proof.statement).unwrap().stage;
    let reader = Registry::new(&recursion::readers::reader::regional::machine(
        NativeRecursiveSuite::default(),
        recursion::readers::reader::regional::CONTEXTS,
    ))
    .unwrap();
    let (program, witness, record) = circuit::execute(None, || {
        reader.read_composite(
            &authority,
            role,
            0,
            circuit::Variable::one(),
            Some(proof),
            &mut IntegerRecorder::default(),
        )
    });
    assert!(record.is_ok(), "{:?}", record.err());
    assert_eq!(program.first_failed_equation(&witness), None);
}

#[test]
#[ignore = "independent Apex verifier entry"]
fn verify_saved_frontier() {
    use prover::application::ApplicationKey;
    use recursion::seal::ladder::CompleteKey;
    let dir = directory();
    let app: ApplicationKey =
        bincode::deserialize(&std::fs::read(dir.join("application.key")).unwrap()).unwrap();
    let key = CompleteKey::from_bytes(&std::fs::read(dir.join("apex.key")).unwrap()).unwrap();
    let proof = bincode::deserialize(&std::fs::read(dir.join("complete.proof")).unwrap()).unwrap();
    let public: Vec<u8> =
        bincode::deserialize(&std::fs::read(dir.join("public.values")).unwrap()).unwrap();
    app.verify_apex(&proof, &public, key).unwrap();
    if dir.join("seal.proof").exists() {
        let seal = bincode::deserialize(&std::fs::read(dir.join("seal.proof")).unwrap()).unwrap();
        app.verify_seal(&seal, &public).unwrap();
    }
    eprintln!("ZKDTVM_TEST_APEX_RELOAD PASS apex=true seal={}", dir.join("seal.proof").exists());
}

//! Reload mixed-profile proofs with authority saved before proving.

#[path = "support/mixed.rs"]
mod mixed;

use prover::application::{derive_seal_key, OutputHash};
use prover::{bridge, pipeline::CpuApplication};
use prover_core::engine::backend::Cpu;
use prover_core::schema::manifest::physical;
use recursion::seal::ladder::{CompleteProof, SealMode};
use rv64_vm::{ExecutionConfig, Image};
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

fn mode() -> String {
    match std::env::var("ZKDTVM_TEST_BRIDGE_MODE") {
        Err(std::env::VarError::NotPresent) => "regional".into(),
        Ok(value)
            if matches!(value.as_str(), "regional" | "partial" | "single" | "fold" | "direct") =>
        {
            value
        }
        other => panic!("invalid ZKDTVM_TEST_BRIDGE_MODE: {other:?}"),
    }
}

fn verify_saved(dir: &std::path::Path, mode: &str, name: &str) {
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .env("ZKDTVM_TEST_BRIDGE_ARTIFACTS", dir)
        .env("ZKDTVM_TEST_BRIDGE_MODE", mode)
        .args(["--exact", name, "--ignored", "--format", "pretty", "--color", "never"])
        .output()
        .unwrap();
    let passed = format!("test {name} ... ok");
    assert!(
        output.status.success()
            && String::from_utf8_lossy(&output.stdout).lines().any(|line| line == passed),
        "{output:?}"
    );
    eprintln!("{passed} mode={mode} dir={}", dir.display());
}

#[test]
#[ignore = "mixed-profile regional and terminal artifact reload"]
fn mixed_profile_artifacts() {
    let mode = mode();
    let external = std::env::var_os("ZKDTVM_TEST_BRIDGE_ELF");
    let elf = match &external {
        Some(path) => std::fs::read(path).unwrap(),
        None => mixed::fixture_elf(false, mixed::DEFAULT_BASE),
    };
    let host = std::env::var("ZKDTVM_TEST_HOST_GIB").unwrap().parse().unwrap();
    let (image, cells) = Image::from_rv64_elf_bytes(&elf, None).unwrap();
    let image = (Arc::new(image), cells.into());
    let digest = Sha256::digest(&elf).into();
    let expected = derive_seal_key(image.clone(), digest, OutputHash::Sha256).unwrap();
    let app = CpuApplication::prepare(image, digest, host).unwrap();
    assert_eq!(app.seal_key(), expected);
    let prepared = app.regions();
    let parent = directory();
    std::fs::create_dir_all(&parent).unwrap();
    let run = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap();
    let dir = parent.canonicalize().unwrap().join(format!("{mode}-{}", run.as_nanos()));
    std::fs::create_dir(&dir).unwrap();
    let regional = matches!(mode.as_str(), "regional" | "partial");
    if regional {
        std::fs::write(
            dir.join("region.authority"),
            bincode::serialize(prepared.authority()).unwrap(),
        )
        .unwrap();
    } else {
        std::fs::write(
            dir.join("application.key"),
            bincode::serialize(&app.verifying_key()).unwrap(),
        )
        .unwrap();
        std::fs::write(dir.join("apex.key"), app.ladder().apex_verifier_key().to_bytes().unwrap())
            .unwrap();
        std::fs::write(dir.join("application.id"), expected.as_bytes()).unwrap();
    }
    let stdin = vec![1u32.to_le_bytes().to_vec(), vec![1, 2, 3, 4, 5]];
    let output = app.prove_hart(stdin, ExecutionConfig::default(), Default::default()).unwrap();
    if external.is_none() {
        assert!(output.public_values.is_empty());
    }
    let bundle = Arc::try_unwrap(output.proof).ok().unwrap();
    let mut fragments = bundle
        .regions
        .into_iter()
        .map(prover::packet::ClosedOutput::from_region)
        .collect::<Vec<_>>();
    let fold = mode == "fold";
    eprintln!("request members={} external_elf={}", fragments.len(), external.is_some());
    let complete = if fold || mode == "single" {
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
            regions = vec![app.ladder().fold_with(regions, &Cpu, false).unwrap()];
        }
        app.ladder().apex_with(regions, &bundle.header, bundle.final_cv, &Cpu).unwrap()
    } else {
        let partial = mode == "partial";
        if partial {
            assert!(fragments.len() > 2);
            fragments.truncate(2);
        }
        let (proof, storage, _) = prepared
            .prove(app.registry(), &bundle.header, bundle.final_cv, fragments, !partial)
            .unwrap();
        if regional {
            std::fs::write(dir.join("region.proof"), bincode::serialize(&proof).unwrap()).unwrap();
            verify_saved(&dir, &mode, "verify_saved_region");
            return;
        }
        CompleteProof { mode: SealMode::Direct, proof, storage }
    };
    std::fs::write(dir.join("complete.proof"), bincode::serialize(&complete).unwrap()).unwrap();
    std::fs::write(dir.join("public.values"), bincode::serialize(&output.public_values).unwrap())
        .unwrap();
    if mode != "single" {
        let seal = app.ladder().seal_with(complete, &Cpu).unwrap().0;
        std::fs::write(dir.join("seal.proof"), bincode::serialize(&seal).unwrap()).unwrap();
    }
    verify_saved(&dir, &mode, "verify_saved_frontier");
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
    assert_eq!(
        app.seal_key().as_bytes().as_slice(),
        std::fs::read(dir.join("application.id")).unwrap()
    );
    if std::env::var_os("ZKDTVM_TEST_BRIDGE_ELF").is_none() {
        assert!(public.is_empty());
    }
    app.verify_apex(&proof, &public, key).unwrap();
    let mode = mode();
    match mode.as_str() {
        "direct" => assert_eq!(proof.mode, SealMode::Direct),
        "single" | "fold" => assert_eq!(proof.mode, SealMode::Single),
        _ => panic!("expected a terminal mode"),
    }
    if mode != "single" {
        let seal = bincode::deserialize(&std::fs::read(dir.join("seal.proof")).unwrap()).unwrap();
        app.verify_seal(&seal, &public).unwrap();
    }
}

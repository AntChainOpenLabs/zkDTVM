use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

use anyhow::{ensure, Context, Result};
use clap::{Parser, Subcommand, ValueEnum};

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    action: Action,
}

#[derive(Subcommand)]
enum Action {
    Check,
    #[command(disable_help_flag = true)]
    Bench {
        #[arg(trailing_var_arg = true, allow_hyphen_values = true)]
        args: Vec<String>,
    },
    BuildGuests {
        #[arg(long)]
        output: Option<PathBuf>,
    },
    TestUnit,
    ProveSuite {
        tier: Tier,
    },
    SealModes,
    VerifyWasm,
    /// Export protocol-spec.json and run the pinned model with python3 from PATH.
    ///
    /// Use the model's Python environment and compare the export's SHA-256
    /// with the release reference separately. Require a successful exit and
    /// the final overall_rbr, joint_unique and joint_list summary.
    Soundness {
        /// Clean checkout of the model at the revision pinned by scripts/soundness.py.
        #[arg(long)]
        model_dir: PathBuf,
    },
    BakeCatalog,
    VerifyCatalog,
}

#[derive(Clone, Copy, ValueEnum)]
enum Tier {
    Smoke,
    Precompiles,
    Full,
}

impl Tier {
    fn name(self) -> &'static str {
        match self {
            Self::Smoke => "smoke",
            Self::Precompiles => "precompiles",
            Self::Full => "full",
        }
    }
}

const E2E: &str = "tests/e2e/Cargo.toml";
const BENCH_HOST: &str = "benches/host/Cargo.toml";
const BENCH_GUESTS: &str = "benches/guests/Cargo.toml";
const CATALOG: &str = "crates/verifier/seal/seal-air.deflate";

fn run(command: &mut Command) -> Result<()> {
    let status = command.status().with_context(|| format!("start {command:?}"))?;
    ensure!(status.success(), "{command:?} exited {status}");
    Ok(())
}

fn cargo(args: &[&str]) -> Result<()> {
    run(Command::new("cargo").args(args))
}

fn e2e(args: &[&str], internal_modes: bool) -> Result<()> {
    let mut command = Command::new("cargo");
    command.args(["run", "--release", "--locked", "--manifest-path", E2E, "--bin", "e2e"]);
    if internal_modes {
        command.args(["--features", "internal-modes"]);
    }
    run(command.arg("--").args(args))
}

fn test_unit() -> Result<()> {
    cargo(&["test", "--release", "--locked", "--workspace", "--exclude", "xtask"])?;
    let metadata = metadata("Cargo.toml", false)?;
    let packages = metadata["packages"].as_array().context("Cargo package metadata")?;
    for name in ["whir-pcs", "whir-verify"] {
        let mut matches = packages.iter().filter(|package| package["name"] == name);
        let manifest = matches.next().with_context(|| format!("{name} dependency"))?
            ["manifest_path"]
            .as_str()
            .with_context(|| format!("{name} dependency manifest path"))?;
        ensure!(matches.next().is_none(), "more than one {name} dependency");
        cargo(&["test", "--release", "--locked", "--manifest-path", manifest])?;
    }
    Ok(())
}

fn check() -> Result<()> {
    cargo(&["fmt", "--check"])?;
    run(Command::new("python3").arg("scripts/check-includes.py"))?;
    for manifest in [
        BENCH_HOST,
        BENCH_GUESTS,
        E2E,
        "examples/batch-settlement/program/Cargo.toml",
        "examples/fibonacci/program/Cargo.toml",
        "examples/tendermint/program/Cargo.toml",
    ] {
        cargo(&["fmt", "--manifest-path", manifest, "--check"])?;
    }
    let guests = metadata("tests/guests/Cargo.toml", true)?;
    let members = guests["workspace_members"].as_array().context("guest workspace members")?;
    ensure!(!members.is_empty(), "empty guest workspace");
    let packages = guests["packages"].as_array().context("guest packages")?;
    for id in members {
        let package = packages.iter().find(|p| p["id"] == *id).context("guest member")?;
        let manifest = package["manifest_path"].as_str().context("guest member manifest")?;
        cargo(&["fmt", "--manifest-path", manifest, "--check"])?;
    }
    for features in [None, Some("cpu")] {
        let mut args = vec![
            "check",
            "--release",
            "--locked",
            "-p",
            "zkdtvm",
            "--lib",
            "--no-default-features",
        ];
        if let Some(features) = features {
            args.extend(["--features", features]);
        }
        cargo(&args)?;
    }
    cargo(&["check", "--release", "--locked", "-p", "cuda-backend", "--no-default-features"])?;
    cargo(&[
        "check",
        "--release",
        "--locked",
        "--target",
        "wasm32-unknown-unknown",
        "-p",
        "zkdtvm-verifier-wasm",
    ])?;
    cargo(&[
        "clippy",
        "--release",
        "--locked",
        "--no-deps",
        "--keep-going",
        "--workspace",
        "--exclude",
        "cuda-kernels",
        "--exclude",
        "cuda-backend",
        "--exclude",
        "zkdtvm-verifier-wasm",
        "--",
        "-D",
        "warnings",
    ])?;
    cargo(&[
        "clippy",
        "--release",
        "--locked",
        "--no-deps",
        "--keep-going",
        "-p",
        "cuda-kernels",
        "-p",
        "cuda-backend",
        "--no-default-features",
        "--",
        "-D",
        "warnings",
    ])?;
    cargo(&[
        "clippy",
        "--release",
        "--locked",
        "--no-deps",
        "--target",
        "wasm32-unknown-unknown",
        "-p",
        "zkdtvm-verifier-wasm",
        "--",
        "-D",
        "warnings",
    ])?;
    cargo(&["run", "--release", "--locked", "-p", "seal-bake", "--", "--verify", CATALOG])?;
    let target = target_dir()?;
    for manifest in [BENCH_HOST, E2E] {
        let mut lint = Command::new("cargo");
        lint.env("CARGO_TARGET_DIR", &target).args([
            "clippy",
            "--release",
            "--locked",
            "--manifest-path",
            manifest,
            "--no-deps",
        ]);
        if manifest == E2E {
            lint.args(["--all-targets", "--features", "internal-modes"]);
        }
        run(lint.args(["--", "-D", "warnings"]))?;
    }
    run(Command::new("cargo").env("RUSTDOCFLAGS", "-D warnings").args([
        "doc",
        "--release",
        "--locked",
        "--no-deps",
        "-p",
        "zkdtvm",
        "-p",
        "zkdtvm-verifier",
        "-p",
        "zkdtvm-build",
        "-p",
        "zkdtvm-guest",
        "-p",
        "zkdtvm-cli",
        "-p",
        "zkdtvm-verify",
    ]))?;
    run(Command::new("cargo").env("RUSTDOCFLAGS", "-D warnings").args([
        "doc",
        "--release",
        "--locked",
        "--no-deps",
        "--target",
        "wasm32-unknown-unknown",
        "-p",
        "zkdtvm-verifier-wasm",
    ]))?;
    test_unit()
}

fn cargo_stdout(command: &mut Command) -> Result<Vec<u8>> {
    let output =
        command.stderr(Stdio::inherit()).output().with_context(|| format!("start {command:?}"))?;
    ensure!(output.status.success(), "{command:?} exited {}", output.status);
    Ok(output.stdout)
}

fn metadata(manifest: &str, no_deps: bool) -> Result<serde_json::Value> {
    let mut command = Command::new("cargo");
    command.args(["metadata", "--locked", "--format-version", "1", "--manifest-path", manifest]);
    if no_deps {
        command.arg("--no-deps");
    }
    Ok(serde_json::from_slice(&cargo_stdout(&mut command)?)?)
}

fn target_dir() -> Result<PathBuf> {
    metadata("Cargo.toml", true)?["target_directory"]
        .as_str()
        .map(PathBuf::from)
        .context("Cargo target directory")
}

fn verifier_artifact(package: &str, args: &[&str]) -> Result<PathBuf> {
    let stdout = cargo_stdout(
        Command::new("cargo")
            .args(["build", "--locked", "--message-format=json-render-diagnostics", "-p", package])
            .args(args),
    )?;
    let mut paths = Vec::new();
    for line in std::str::from_utf8(&stdout)?.lines() {
        let message: serde_json::Value = serde_json::from_str(line)?;
        if message["reason"] != "compiler-artifact" {
            continue;
        }
        let target = &message["target"];
        if package == "zkdtvm-verify" {
            if target["name"] == package && target["kind"] == serde_json::json!(["bin"]) {
                let path = message["executable"].as_str().context("verifier executable")?;
                paths.push(PathBuf::from(path));
            }
        } else if target["name"] == "zkdtvm_verifier_wasm"
            && target["kind"] == serde_json::json!(["cdylib"])
        {
            for file in message["filenames"].as_array().context("WASM outputs")? {
                let path = file.as_str().context("WASM output path")?;
                if path.ends_with(".wasm") {
                    paths.push(PathBuf::from(path));
                }
            }
        }
    }
    ensure!(paths.len() == 1, "expected one {package} artifact, got {paths:?}");
    Ok(paths.remove(0))
}

fn bench(args: &[String]) -> Result<()> {
    let mut command = Command::new("cargo");
    command.env("CARGO_TARGET_DIR", target_dir()?).args([
        "run",
        "--release",
        "--locked",
        "--manifest-path",
        BENCH_HOST,
        "--bin",
        "zkdtvm-bench",
    ]);
    if args.first().is_some_and(|arg| matches!(arg.as_str(), "build-guests" | "help"))
        || args.iter().any(|arg| matches!(arg.as_str(), "--cpu" | "--help" | "-h"))
    {
        command.arg("--no-default-features");
    } else {
        command.args(["--features", "cuda"]);
    }
    run(command.arg("--").args(args))
}

fn seal_modes(output: &Path) -> Result<()> {
    let verifier = verifier_artifact("zkdtvm-verify", &["--release"])?;
    for mode in ["direct", "single", "pair", "multi"] {
        let output = output.join(mode);
        let cli_path = output.to_str().context("non-UTF-8 Seal output path")?;
        e2e(&["seal", "--mode", mode, "--output", cli_path], true)?;
        run(Command::new(&verifier)
            .arg(output.join("application.id"))
            .arg(output.join("proof.seal"))
            .arg(output.join("public.bin")))?;
    }
    Ok(())
}

fn verify_wasm(output: &Path) -> Result<()> {
    let wasm = verifier_artifact(
        "zkdtvm-verifier-wasm",
        &["--profile", "wasm-release", "--target", "wasm32-unknown-unknown"],
    )?;
    for (mode, tag) in [("direct", "0"), ("single", "1"), ("pair", "2"), ("multi", "3")] {
        run(Command::new("node")
            .arg("scripts/verify-wasm.mjs")
            .arg(&wasm)
            .arg(output.join(mode))
            .arg(tag))?;
    }
    Ok(())
}

fn soundness(model_dir: &Path) -> Result<()> {
    let dir = target_dir()?;
    fs::create_dir_all(&dir)?;
    let spec = dir.join("protocol-spec.json");
    let file = fs::File::create(&spec)?;
    run(Command::new("cargo")
        .args(["run", "--release", "--locked", "-p", "prover-core", "--bin", "protocol-spec"])
        .stdout(file))?;
    run(Command::new("python3").arg("scripts/soundness.py").arg(spec).arg(model_dir))
}

fn main() -> Result<()> {
    let action = Cli::parse().action;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    std::env::set_current_dir(root)?;
    match action {
        Action::Check => check(),
        Action::Bench { args } => bench(&args),
        Action::BuildGuests { output } => {
            let output = match output {
                Some(path) => path,
                None => target_dir()?.join("guest-elfs"),
            };
            e2e(&["build-guests", output.to_str().context("non-UTF-8 guest output path")?], false)
        }
        Action::TestUnit => test_unit(),
        Action::ProveSuite { tier } => e2e(&["hart", tier.name()], false),
        Action::SealModes => seal_modes(&target_dir()?.join("seal-modes")),
        Action::VerifyWasm => verify_wasm(&target_dir()?.join("seal-modes")),
        Action::Soundness { model_dir } => soundness(&model_dir),
        Action::BakeCatalog => {
            cargo(&["run", "--release", "--locked", "-p", "seal-bake", "--", CATALOG])
        }
        Action::VerifyCatalog => {
            cargo(&["run", "--release", "--locked", "-p", "seal-bake", "--", "--verify", CATALOG])
        }
    }
}

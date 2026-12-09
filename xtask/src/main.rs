use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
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
    Soundness {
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
    let metadata =
        Command::new("cargo").args(["metadata", "--format-version", "1", "--locked"]).output()?;
    ensure!(
        metadata.status.success(),
        "cargo metadata failed: {}",
        String::from_utf8_lossy(&metadata.stderr)
    );
    let metadata: serde_json::Value = serde_json::from_slice(&metadata.stdout)?;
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
    cargo(&["fmt", "--manifest-path", BENCH_HOST, "--check"])?;
    cargo(&["fmt", "--manifest-path", BENCH_GUESTS, "--check"])?;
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
        "-p",
        "abi",
        "-p",
        "protocol",
        "-p",
        "curves",
        "-p",
        "rv32",
        "-p",
        "rv32-vm",
        "-p",
        "prover-core",
        "-p",
        "rv32-air",
        "-p",
        "blake3-air",
        "-p",
        "recursion",
        "-p",
        "pq-signature",
        "-p",
        "prover",
        "-p",
        "derive",
        "-p",
        "seal-bake",
        "-p",
        "xtask",
        "-p",
        "zkdtvm",
        "-p",
        "zkdtvm-build",
        "-p",
        "zkdtvm-cli",
        "-p",
        "zkdtvm-verifier",
        "-p",
        "zkdtvm-verify",
        "-p",
        "aot",
        "-p",
        "zkdtvm-guest",
        "-p",
        "fibonacci-host",
        "-p",
        "batch-settlement-host",
        "-p",
        "batch-settlement-types",
        "-p",
        "tendermint-host",
        "-p",
        "tendermint-types",
        "-p",
        "sdk-workflows",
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
    run(Command::new("cargo").env("CARGO_TARGET_DIR", target_dir()).args([
        "clippy",
        "--release",
        "--locked",
        "--manifest-path",
        BENCH_HOST,
        "--no-deps",
        "--",
        "-D",
        "warnings",
    ]))?;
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
        "-p",
        "pq-signature",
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

fn target_dir() -> PathBuf {
    std::env::var_os("CARGO_TARGET_DIR")
        .filter(|dir| !dir.is_empty())
        .map_or_else(|| PathBuf::from("target"), PathBuf::from)
}

fn bench(args: &[String]) -> Result<()> {
    let mut command = Command::new("cargo");
    command.env("CARGO_TARGET_DIR", target_dir()).args([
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
    cargo(&["build", "--release", "--locked", "-p", "zkdtvm-verify"])?;
    let verifier = target_dir().canonicalize()?.join("release/zkdtvm-verify");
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
    cargo(&[
        "build",
        "--locked",
        "--profile",
        "wasm-release",
        "--target",
        "wasm32-unknown-unknown",
        "-p",
        "zkdtvm-verifier-wasm",
    ])?;
    let wasm = target_dir().join("wasm32-unknown-unknown/wasm-release/zkdtvm_verifier_wasm.wasm");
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
    let dir = target_dir();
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
    let modes = target_dir().join("seal-modes");
    match action {
        Action::Check => check(),
        Action::Bench { args } => bench(&args),
        Action::BuildGuests { output } => {
            let output = output.unwrap_or_else(|| target_dir().join("guest-elfs"));
            e2e(&["build-guests", output.to_str().context("non-UTF-8 guest output path")?], false)
        }
        Action::TestUnit => test_unit(),
        Action::ProveSuite { tier } => e2e(&["hart", tier.name()], false),
        Action::SealModes => seal_modes(&modes),
        Action::VerifyWasm => verify_wasm(&modes),
        Action::Soundness { model_dir } => soundness(&model_dir),
        Action::BakeCatalog => {
            cargo(&["run", "--release", "--locked", "-p", "seal-bake", "--", CATALOG])
        }
        Action::VerifyCatalog => {
            cargo(&["run", "--release", "--locked", "-p", "seal-bake", "--", "--verify", CATALOG])
        }
    }
}

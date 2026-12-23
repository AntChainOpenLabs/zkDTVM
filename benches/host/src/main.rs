use std::{
    collections::BTreeSet,
    fs::{self, File, OpenOptions},
    io::{ErrorKind, Write},
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};

#[cfg(unix)]
use std::os::unix::fs::DirBuilderExt;

use anyhow::{ensure, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use k256::ecdsa::SigningKey;
use rand::{RngCore, SeedableRng};
use rand_chacha::ChaCha20Rng;
use sha3::{Digest, Keccak256};
use zkdtvm::{App, CpuConfig, Input, OutputHash, Prover};
use zkdtvm_build::{execute_build_program, resolve_prebuilt_elf, BuildArgs};
use zkdtvm_verifier::{Receipt, SealKey, Verifier, MAX_SEAL_BYTES};

const SEED: [u8; 32] = *b"zkdtvm whitepaper benchmark seed";
const RAM_SEED: u32 = 0x9e37_79b9;
const RATE: usize = 136;
const CHUNK_BLOCKS: usize = 400;

#[derive(Parser)]
#[command(about = "Measure subsystem proving through terminal Seal generation")]
struct Cli {
    #[command(subcommand)]
    command: Option<Action>,
}

#[derive(Subcommand)]
enum Action {
    /// Build all benchmark guests with the pinned RV64IM toolchain.
    BuildGuests {
        #[arg(long)]
        output: Option<PathBuf>,
    },
    /// Prove, verify, and summarize a suite of workloads.
    Run(RunOptions),
}

#[derive(Args, Default)]
struct RunOptions {
    #[arg(long, value_enum, default_value = "paper")]
    suite: Suite,
    #[arg(long, value_enum)]
    workload: Option<Workload>,
    /// Override the scales for the selected workloads.
    #[arg(long, value_delimiter = ',', value_parser = clap::value_parser!(u32).range(1..))]
    scales: Vec<u32>,
    #[arg(long)]
    warmup: Option<usize>,
    #[arg(long)]
    repeat: Option<NonZeroUsize>,
    /// Use the CPU prover for small-scale runs.
    #[arg(long)]
    cpu: bool,
    /// Select one or two visible CUDA device ordinals (default: 0).
    #[arg(long, value_delimiter = ',', conflicts_with = "cpu")]
    devices: Vec<usize>,
    /// Set the CUDA host memory budget in GiB.
    #[arg(long, conflicts_with = "cpu")]
    host_memory_gb: Option<NonZeroUsize>,
    /// Write verified per-sample timings and proof sizes to a CSV file.
    #[arg(long)]
    csv: Option<PathBuf>,
    /// Save the trusted key, public output, and raw Seals by workload and scale.
    #[arg(long)]
    out_dir: Option<PathBuf>,
    /// Also verify every Seal with this standalone zkdtvm-verify executable.
    #[arg(long)]
    verifier_bin: Option<PathBuf>,
}

#[derive(Clone, Copy, Default, ValueEnum)]
enum Suite {
    #[default]
    Paper,
    Smoke,
}

#[derive(Clone, Copy, ValueEnum)]
#[value(rename_all = "snake_case")]
enum Workload {
    FibWrapping,
    RamRandomRmw,
    #[value(name = "keccak256_64b")]
    Keccak256Short,
    KeccakPermStream,
    Secp256k1Recover,
}

impl Workload {
    const ALL: [Self; 5] = [
        Self::FibWrapping,
        Self::RamRandomRmw,
        Self::Keccak256Short,
        Self::KeccakPermStream,
        Self::Secp256k1Recover,
    ];

    fn name(self) -> &'static str {
        match self {
            Self::FibWrapping => "fib_wrapping",
            Self::RamRandomRmw => "ram_random_rmw",
            Self::Keccak256Short => "keccak256_64b",
            Self::KeccakPermStream => "keccak_perm_stream",
            Self::Secp256k1Recover => "secp256k1_recover",
        }
    }

    fn scales(self, suite: Suite) -> &'static [u32] {
        match (self, suite) {
            (Self::FibWrapping, Suite::Paper) => &[50_000_000, 150_000_000],
            (Self::RamRandomRmw, Suite::Paper) => &[4_000_000, 10_000_000],
            (Self::Keccak256Short, Suite::Paper) => &[50_000, 150_000, 300_000],
            (Self::KeccakPermStream, Suite::Paper) => &[150_000, 350_000],
            (Self::Secp256k1Recover, Suite::Paper) => &[1_000, 2_500, 5_000],
            (Self::FibWrapping, Suite::Smoke) => &[1_000_000],
            (Self::RamRandomRmw, Suite::Smoke) => &[100_000],
            (Self::Keccak256Short | Self::KeccakPermStream, Suite::Smoke) => &[2_000],
            (Self::Secp256k1Recover, Suite::Smoke) => &[32],
        }
    }

    fn instances(self, scale: u32) -> u64 {
        match self {
            Self::FibWrapping | Self::RamRandomRmw => 0,
            Self::KeccakPermStream => u64::from(scale) + 1,
            Self::Keccak256Short | Self::Secp256k1Recover => u64::from(scale),
        }
    }
}

fn fib_reference(mut n: u32, a: u32, b: u32) -> [u32; 2] {
    fn dot(row: [u32; 2], column: [u32; 2]) -> u32 {
        row[0].wrapping_mul(column[0]).wrapping_add(row[1].wrapping_mul(column[1]))
    }

    let mut values = [a, b];
    let mut power = [[0, 1], [1, 1]];
    while n != 0 {
        if n & 1 != 0 {
            values = power.map(|row| dot(row, values));
        }
        power = power.map(|row| {
            [dot(row, [power[0][0], power[1][0]]), dot(row, [power[0][1], power[1][1]])]
        });
        n >>= 1;
    }
    values
}

fn xorshift(mut state: u32) -> u32 {
    state ^= state << 13;
    state ^= state >> 17;
    state ^ (state << 5)
}

fn ram_reference(steps: u32) -> [u32; 2] {
    let mut buffer = (0..(1u32 << 24)).map(|i| RAM_SEED.wrapping_add(i)).collect::<Vec<_>>();
    let mut state = RAM_SEED;
    let mut acc = 0;
    for _ in 0..steps {
        state = xorshift(state);
        let slot = &mut buffer[(state % (1 << 24)) as usize];
        *slot = slot.wrapping_add(state).rotate_left(7);
        acc ^= *slot;
    }
    [state, acc]
}

fn short_reference(count: u32) -> [u8; 32] {
    let mut input = [0; 64];
    input[..32].copy_from_slice(&SEED);
    input[32..].copy_from_slice(&SEED);
    for index in 0..count {
        input[32..40].copy_from_slice(&u64::from(index).to_le_bytes());
        let digest = Keccak256::digest(input);
        input[..32].copy_from_slice(&digest);
    }
    input[..32].try_into().unwrap()
}

fn stream_reference(blocks: u32) -> [u8; 32] {
    let mut state = 0x6d2b_79f5;
    let mut chunk = [0; CHUNK_BLOCKS * RATE];
    for (word, seed) in chunk.chunks_exact_mut(4).zip(SEED.chunks_exact(4).cycle()) {
        state = xorshift(state ^ u32::from_le_bytes(seed.try_into().unwrap()));
        word.copy_from_slice(&state.to_le_bytes());
    }
    let mut digest = Keccak256::new();
    for block in chunk.chunks_exact(RATE).cycle().take(blocks as usize) {
        digest.update(block);
    }
    digest.finalize().into()
}

fn recover_reference(count: u32, input: &mut Vec<u8>) -> Result<[u8; 32]> {
    let mut rng = ChaCha20Rng::from_seed(SEED);
    let mut acc = [0; 32];
    for _ in 0..count {
        let mut secret = [0; 32];
        rng.fill_bytes(&mut secret);
        let signing = SigningKey::from_slice(&secret)?;
        let mut digest = [0; 32];
        rng.fill_bytes(&mut digest);
        let (signature, id) = signing.sign_prehash_recoverable(&digest)?;
        ensure!(!id.is_x_reduced(), "recovery ID is outside the guest ABI");
        input.extend_from_slice(&digest);
        let signature = signature.to_bytes();
        // The guest ABI uses little-endian signature scalars.
        input.extend(signature[..32].iter().rev());
        input.extend(signature[32..].iter().rev());
        input.push(u8::from(id.is_y_odd()));
        let point = signing.verifying_key().to_encoded_point(false);
        let point = &point.as_bytes()[1..];
        for (byte, (x, y)) in acc.iter_mut().zip(point[..32].iter().zip(&point[32..])) {
            *byte ^= x ^ y;
        }
    }
    Ok(acc)
}

fn reference(workload: Workload, scale: u32) -> Result<(Input, Vec<u8>)> {
    let mut input = scale.to_le_bytes().to_vec();
    let mut public = input.clone();
    match workload {
        Workload::FibWrapping => {
            let seeds = [1u32, 1];
            input.extend(seeds.into_iter().flat_map(u32::to_le_bytes));
            let [a, b] = seeds;
            public.extend(fib_reference(scale, a, b).into_iter().flat_map(u32::to_le_bytes));
        }
        Workload::RamRandomRmw => {
            input.extend(RAM_SEED.to_le_bytes());
            public.extend(ram_reference(scale).into_iter().flat_map(u32::to_le_bytes));
        }
        Workload::Keccak256Short => {
            input.extend(SEED);
            public.extend(short_reference(scale));
        }
        Workload::KeccakPermStream => {
            input.extend(SEED);
            public.extend(stream_reference(scale));
        }
        Workload::Secp256k1Recover => public.extend(recover_reference(scale, &mut input)?),
    }
    Ok((Input::from_frames(vec![input]), public))
}

fn build_guests(target: &Path, output: &Path, binaries: Vec<String>) -> Result<()> {
    let workspace = Path::new(env!("CARGO_MANIFEST_DIR")).join("../guests").canonicalize()?;
    let args = BuildArgs {
        binaries,
        workspace_target_directory: Some(target.join("bench-guests-target")),
        output_directory: Some(output.to_str().context("non-UTF-8 ELF output directory")?.into()),
        ..BuildArgs::default()
    };
    execute_build_program(&args, Some(workspace))?;
    println!("Benchmark guest ELFs written to {}", output.display());
    Ok(())
}

fn prover(options: &RunOptions) -> Result<Prover> {
    if options.cpu {
        return Ok(Prover::cpu(CpuConfig::default())?);
    }
    #[cfg(feature = "cuda")]
    {
        let devices = if options.devices.is_empty() { vec![0] } else { options.devices.clone() };
        let mut config = zkdtvm::GpuConfig::new(devices);
        if let Some(memory) = options.host_memory_gb {
            config = config.with_host_memory_gb(memory.get());
        }
        Ok(Prover::cuda(config)?)
    }
    #[cfg(not(feature = "cuda"))]
    anyhow::bail!("CUDA support is disabled; enable the cuda feature or pass --cpu")
}

struct VerifierScratch(PathBuf);

impl VerifierScratch {
    fn new(target: &Path) -> Result<Self> {
        fs::create_dir_all(target)?;
        let directory = target.join(format!("bench-verify-{:016x}", rand::random::<u64>()));
        let builder = &mut fs::DirBuilder::new();
        #[cfg(unix)]
        builder.mode(0o700);
        builder.create(&directory)?;
        Ok(Self(directory))
    }
}

impl Drop for VerifierScratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn create_csv(path: &Path) -> Result<File> {
    if let Some(parent) = path.parent().filter(|parent| !parent.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .with_context(|| format!("create CSV parent directory {}", parent.display()))?;
    }
    let mut file = match OpenOptions::new().write(true).create_new(true).open(path) {
        Err(error) if error.kind() == ErrorKind::AlreadyExists => anyhow::bail!(
            "CSV already exists at {}. Choose another --csv path or remove the existing file.",
            path.display()
        ),
        result => result.with_context(|| format!("create CSV {}", path.display()))?,
    };
    writeln!(file, "workload,scale,phase,sample,prove_secs,cycles,instances,mode,seal_bytes")?;
    Ok(file)
}

fn scales_for(options: &RunOptions, workload: Workload) -> &[u32] {
    if options.scales.is_empty() {
        workload.scales(options.suite)
    } else {
        &options.scales
    }
}

fn scale_dir(out_dir: &Path, workload: &str, scale: u32) -> PathBuf {
    out_dir.join(workload).join(scale.to_string())
}

fn create_scale_dir(out_dir: &Path, workload: &str, scale: u32) -> Result<PathBuf> {
    let leaf = scale_dir(out_dir, workload, scale);
    let parent = leaf.parent().unwrap();
    fs::create_dir_all(parent)
        .with_context(|| format!("create benchmark output parent {}", parent.display()))?;
    match fs::create_dir(&leaf) {
        Err(error) if error.kind() == ErrorKind::AlreadyExists => anyhow::bail!(
            "Benchmark output directory already exists at {}. Choose another --out-dir or remove the existing scale directory.",
            leaf.display()
        ),
        result => result.with_context(|| format!("create benchmark output {}", leaf.display()))?,
    }
    Ok(leaf)
}

fn verify_external(program: &Path, key: &SealKey, seal: &Path, public: &Path) -> Result<()> {
    let output = Command::new(program)
        .env("CUDA_VISIBLE_DEVICES", "")
        .arg(key.to_uri())
        .arg(seal)
        .arg(public)
        .output()
        .with_context(|| format!("start verifier {}", program.display()))?;
    ensure!(
        output.status.success(),
        "standalone verifier exited {}: {}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
    Ok(())
}

struct Sample {
    seconds: f64,
    mode: &'static str,
    seal_bytes: usize,
}

fn summary(workload: Workload, scale: u32, cycles: u64, samples: &mut [Sample]) -> String {
    samples.sort_unstable_by(|a, b| a.seconds.total_cmp(&b.seconds));
    let count = samples.len();
    let mean = samples.iter().map(|sample| sample.seconds).sum::<f64>() / count as f64;
    let median = (samples[(count - 1) / 2].seconds + samples[count / 2].seconds) / 2.0;
    let mut modes = samples.iter().map(|sample| sample.mode).collect::<Vec<_>>();
    modes.sort_unstable();
    modes.dedup();
    let mode = modes.join("/");
    let max_size = samples.iter().map(|sample| sample.seal_bytes).max().unwrap();
    let instances = workload.instances(scale);
    let throughput = if instances == 0 {
        format!("{:.3} M cycles/s", (cycles as f64 / 1e6) / mean)
    } else {
        format!("{:.1} instances/s", instances as f64 / mean)
    };
    format!(
        "{:<20} | {scale:>9} | {cycles:>9} | {mode:<6} | {max_size:>8} | {mean:>8.3} | {median:>10.3} | {throughput}",
        workload.name()
    )
}

struct Run<'a> {
    options: &'a RunOptions,
    verifier: Verifier,
    scratch: Option<VerifierScratch>,
    csv: Option<File>,
}

impl Run<'_> {
    fn scale(
        &mut self,
        app: &App,
        key: &SealKey,
        elf: &[u8],
        workload: Workload,
        scale: u32,
    ) -> Result<String> {
        let name = workload.name();
        let (input, expected_public) = reference(workload, scale)?;
        let execution = zkdtvm::execute(elf, input.clone())?;
        ensure!(execution.exit_code == 0, "reference execution exited {}", execution.exit_code);
        ensure!(
            execution.public_output == expected_public,
            "execution public output differs from the reference"
        );
        let cycles = execution.cycles;

        let output = self
            .options
            .out_dir
            .as_ref()
            .map(|dir| create_scale_dir(dir, name, scale))
            .transpose()?;
        let directory =
            output.as_deref().or(self.scratch.as_ref().map(|scratch| scratch.0.as_path()));
        let public_path = directory.map(|dir| dir.join("expected.pub"));
        if let Some(dir) = &output {
            fs::write(dir.join("application.key"), key.as_bytes())?;
        }
        if let Some(path) = &public_path {
            fs::write(path, &expected_public)?;
        }

        let warmup = self.options.warmup.unwrap_or(1);
        let repeat = self.options.repeat.map_or_else(
            || match self.options.suite {
                Suite::Paper => 5,
                Suite::Smoke => 1,
            },
            NonZeroUsize::get,
        );
        let mut samples = Vec::new();
        for (phase, count) in [("warmup", warmup), ("formal", repeat)] {
            for index in 1..=count {
                let sample_input = input.clone();
                let started = Instant::now();
                let receipt = app.prove(sample_input)?;
                let seconds = started.elapsed().as_secs_f64();

                self.verify(key, &receipt, &expected_public, cycles)
                    .with_context(|| format!("{phase} sample {index}"))?;
                if let (Some(dir), Some(public)) = (directory, &public_path) {
                    let filename = if output.is_some() {
                        format!("{phase}-{index}.seal")
                    } else {
                        "sample.seal".into()
                    };
                    let seal = dir.join(filename);
                    fs::write(&seal, receipt.seal_bytes())?;
                    if let Some(program) = &self.options.verifier_bin {
                        verify_external(program, key, &seal, public)
                            .with_context(|| format!("{phase} sample {index}"))?;
                    }
                }

                let mode = receipt.mode().name();
                let seal_bytes = receipt.seal_bytes().len();
                let instances = workload.instances(scale);
                if let Some(csv) = &mut self.csv {
                    writeln!(csv, "{name},{scale},{phase},{index},{seconds:.9},{cycles},{instances},{mode},{seal_bytes}")?;
                }
                println!(
                    "{name} {scale} {phase} {index} | {seconds:.3} s | {mode} | {seal_bytes} B | verified"
                );
                if phase == "formal" {
                    samples.push(Sample { seconds, mode, seal_bytes });
                }
            }
        }
        Ok(summary(workload, scale, cycles, &mut samples))
    }

    fn verify(&self, key: &SealKey, receipt: &Receipt, public: &[u8], cycles: u64) -> Result<()> {
        ensure!(receipt.exit_code() == 0, "receipt exit code is {}", receipt.exit_code());
        ensure!(receipt.cycles() == Some(cycles), "receipt cycles differ from execution");
        ensure!(
            receipt.public_bytes() == public,
            "receipt public output differs from the reference"
        );
        let seal = receipt.seal_bytes();
        ensure!(
            seal.len() <= MAX_SEAL_BYTES,
            "bare Seal exceeds {MAX_SEAL_BYTES} B ({} B)",
            seal.len()
        );
        let verified = self.verifier.verify_seal(key, seal, Some(public))?;
        ensure!(verified.exit_code == 0, "Seal exit code is {}", verified.exit_code);
        Ok(())
    }
}

fn run(
    options: &RunOptions,
    target: &Path,
    elf_dir: &Path,
    override_dir: Option<&Path>,
) -> Result<()> {
    let selected = options.workload.as_slice();
    let workloads = if selected.is_empty() { &Workload::ALL } else { selected };
    if let Some(out_dir) = &options.out_dir {
        let mut leaves = BTreeSet::new();
        for &workload in workloads {
            for &scale in scales_for(options, workload) {
                let leaf = scale_dir(out_dir, workload.name(), scale);
                ensure!(
                    leaves.insert((workload.name(), scale)),
                    "Duplicate benchmark output directory {}",
                    leaf.display()
                );
                ensure!(
                    !leaf.try_exists()?,
                    "Benchmark output directory already exists at {}. Choose another --out-dir or remove the existing scale directory.",
                    leaf.display()
                );
            }
        }
    }

    let directory = override_dir.unwrap_or(elf_dir);
    if override_dir.is_none() {
        for workload in workloads {
            if !elf_dir.join(workload.name()).try_exists()? {
                let binaries = workloads.iter().map(|w| w.name().to_owned()).collect();
                build_guests(target, elf_dir, binaries)?;
                break;
            }
        }
    }
    let mut paths = Vec::with_capacity(workloads.len());
    for workload in workloads {
        let name = workload.name();
        if override_dir.is_some() {
            let expected = directory.join(name);
            ensure!(
                expected.try_exists()?,
                "missing benchmark ELF {} (ZKDTVM_BENCH_ELF_DIR is set)",
                expected.display()
            );
            paths.push(resolve_prebuilt_elf(directory, name).with_context(|| {
                format!(
                    "invalid benchmark ELF {} (ZKDTVM_BENCH_ELF_DIR is set)",
                    expected.display()
                )
            })?);
        } else {
            paths.push(resolve_prebuilt_elf(directory, name)?);
        }
    }
    let csv = options.csv.as_deref().map(create_csv).transpose()?;
    let prover = prover(options)?;
    let mut run = Run {
        options,
        verifier: Verifier::new()?,
        scratch: if options.verifier_bin.is_some() && options.out_dir.is_none() {
            Some(VerifierScratch::new(target)?)
        } else {
            None
        },
        csv,
    };

    let mut rows = Vec::new();
    for (&workload, path) in workloads.iter().zip(paths) {
        let name = workload.name();
        let elf = fs::read(&path).with_context(|| format!("read {}", path.display()))?;
        println!("Preparing {name}");
        let trusted_key = zkdtvm::derive_seal_key(&elf, OutputHash::Sha256)
            .with_context(|| format!("derive trusted Seal key for {name}"))?;
        let app =
            prover.prepare(&elf, OutputHash::Sha256).with_context(|| format!("prepare {name}"))?;
        ensure!(app.seal_key() == trusted_key, "{name} prepared key differs from the trusted key");

        if matches!(workload, Workload::KeccakPermStream) {
            println!("Streaming Keccak counts scale + 1 instances, including the final empty padded block.");
        }
        for &scale in scales_for(options, workload) {
            rows.push(
                run.scale(&app, &trusted_key, &elf, workload, scale)
                    .with_context(|| format!("{name} at scale {scale}"))?,
            );
        }
    }
    println!("\nFormal samples only. Seal size is the maximum per scale.");
    println!("Workload             |     Scale |    Cycles | Mode   | Seal (B) | Mean (s) | Median (s) | Throughput (to Seal)");
    for row in rows {
        println!("{row}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let current_dir = std::env::current_dir()?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize()?;
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .filter(|dir| !dir.is_empty())
        .map_or_else(|| root.join("target"), |dir| current_dir.join(dir));
    for (variable, path) in [
        ("ZKDTVM_BUILD_CACHE_DIR", "bench-build-cache"),
        ("ZKDTVM_AOT_CACHE_DIR", "bench-aot-cache"),
        ("ZKDTVM_CUDA_CACHE_DIR", "bench-cuda-cache"),
        ("CUDA_CACHE_PATH", "bench-driver-cache"),
    ] {
        if std::env::var_os(variable).filter(|value| !value.is_empty()).is_none() {
            std::env::set_var(variable, target.join(path));
        }
    }
    let elf_dir = target.join("bench-elfs");
    let override_dir = std::env::var_os("ZKDTVM_BENCH_ELF_DIR")
        .filter(|dir| !dir.is_empty())
        .map(|dir| current_dir.join(dir));
    match cli.command {
        Some(Action::BuildGuests { output }) => {
            build_guests(&target, output.as_deref().unwrap_or(&elf_dir), Vec::new())
        }
        Some(Action::Run(options)) => run(&options, &target, &elf_dir, override_dir.as_deref()),
        None => run(&RunOptions::default(), &target, &elf_dir, override_dir.as_deref()),
    }
}

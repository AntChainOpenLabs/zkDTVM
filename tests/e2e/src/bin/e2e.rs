use std::{fs, path::PathBuf};

use anyhow::{anyhow, ensure, Result};
use clap::{ArgMatches, Args, CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
use prover::pipeline::CpuApplication;
use zkdtvm::{derive_seal_key, CpuConfig, Input, OutputHash, Prover, Receipt, SealKey, Verifier};
use zkdtvm_e2e::{guest_image, Guest};

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    BuildGuests { output: PathBuf },
    Hart { tier: Tier },
    Seal(Seal),
}

#[derive(Clone, Copy, ValueEnum)]
enum Tier {
    Smoke,
    Precompiles,
    Full,
}

#[derive(Args)]
struct Seal {
    #[arg(long)]
    elf: Option<PathBuf>,
    #[arg(long = "frame")]
    frames: Vec<PathBuf>,
    #[arg(long = "u32")]
    words: Vec<u32>,
    #[arg(long, requires = "elf")]
    expected_public: Option<PathBuf>,
    #[arg(long)]
    expected_cycles: Option<u64>,
    #[arg(long)]
    output: PathBuf,
    #[arg(long)]
    cuda: bool,
    #[arg(long, default_value_t = 96)]
    host_gib: usize,
    #[cfg(feature = "internal-modes")]
    #[arg(long)]
    mode: Option<String>,
}

impl Seal {
    fn input(&self, matches: &ArgMatches) -> Result<Input> {
        let frames = matches
            .indices_of("frames")
            .into_iter()
            .flatten()
            .zip(&self.frames)
            .map(|(index, path)| Ok((index, fs::read(path)?)));
        let words = matches
            .indices_of("words")
            .into_iter()
            .flatten()
            .zip(&self.words)
            .map(|(index, word)| Ok((index, word.to_le_bytes().to_vec())));
        let mut items = frames.chain(words).collect::<std::io::Result<Vec<_>>>()?;
        items.sort_unstable_by_key(|(index, _)| *index);
        Ok(Input::from_frames(items.into_iter().map(|(_, bytes)| bytes).collect()))
    }
}

fn hart(tier: Tier) -> Result<()> {
    if matches!(tier, Tier::Smoke | Tier::Full) {
        prove_hart(
            Guest::Minimal,
            Input::new(),
            &[55u32.to_le_bytes(), 89u32.to_le_bytes()].concat(),
        )?;
    }
    if matches!(tier, Tier::Precompiles | Tier::Full) {
        for (guest, case) in [(Guest::Hash, 0), (Guest::Bigint, 7), (Guest::Curves, 63)] {
            let mut input = Input::new();
            input.write_u32(case);
            let expected = if matches!(guest, Guest::Curves) {
                let (compressed_bls, expected_bls) = zkdtvm_e2e::bls12381_decompress_fixture();
                input.write_frame(compressed_bls);
                expected_bls
            } else {
                Vec::new()
            };
            prove_hart(guest, input, &expected)?;
        }
    }
    Ok(())
}

fn prove_hart(guest: Guest, input: Input, public: &[u8]) -> Result<()> {
    let elf = guest.elf()?;
    let identity = OutputHash::Sha256.digest(elf);
    let image = guest_image(elf)?;
    let app = CpuApplication::prepare(image, identity, CpuConfig::default().try_memory_gb()?)
        .map_err(|error| anyhow!(error))?;
    let key = app.verifying_key();
    let output = app
        .prove_hart(input.into_frames(), Default::default(), Default::default())
        .map_err(|error| anyhow!(error))?;
    ensure!(output.public_values == public, "unexpected public output for {}", guest.artifact());
    output.proof.verify(&key, public).map_err(|error| anyhow!(error))?;
    Ok(())
}

fn ordinary_proof(args: &Seal, elf: &[u8], input: Input) -> Result<(SealKey, Receipt)> {
    let prover = if args.cuda {
        #[cfg(feature = "cuda")]
        {
            Prover::cuda(zkdtvm::GpuConfig::new(vec![0]).with_host_memory_gb(args.host_gib))?
        }
        #[cfg(not(feature = "cuda"))]
        anyhow::bail!("enable the cuda feature to use --cuda");
    } else {
        Prover::cpu(CpuConfig::new(args.host_gib)?)?
    };
    let app = prover.prepare(elf, OutputHash::Sha256)?;
    Ok((app.seal_key(), app.prove(input)?))
}

#[cfg(feature = "internal-modes")]
fn forced_proof(
    args: &Seal,
    elf: &[u8],
    input: Input,
    mode: zkdtvm::SealMode,
    identity: [u8; 32],
) -> Result<(SealKey, Receipt)> {
    use std::time::Instant;

    let image = guest_image(elf)?;
    let started = Instant::now();
    if args.cuda {
        #[cfg(feature = "cuda")]
        {
            use prover::application::ApplicationProver;
            use prover_core::engine::working_set::WorkingSet;
            let bytes =
                args.host_gib.checked_mul(1 << 30).ok_or_else(|| anyhow!("host memory budget"))?;
            let host = WorkingSet::new(bytes);
            let device = cuda_backend::device::Device::new(0, host.clone())
                .map_err(|error| anyhow!(error))?;
            let mut app = ApplicationProver::prepare_on(device.clone(), image, identity, &host)
                .map_err(|error| anyhow!(error))?;
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            app.prepare_fixed_windows().map_err(|error| anyhow!(error))?;
            app.force_seal_mode(mode);
            device.begin_request()?;
            let output = app
                .prove_seal_from(
                    input.into_frames(),
                    Default::default(),
                    Default::default(),
                    started,
                )
                .map_err(|error| anyhow!(error))?;
            let key = app.seal_key();
            return Ok((
                key,
                Receipt::from_parts(
                    key,
                    output.proof.into_bytes(),
                    output.public_values,
                    output.cycles,
                )?,
            ));
        }
        #[cfg(not(feature = "cuda"))]
        anyhow::bail!("enable the cuda feature to use --cuda");
    }
    let mut app =
        CpuApplication::prepare(image, identity, args.host_gib).map_err(|error| anyhow!(error))?;
    app.force_seal_mode(mode);
    let output = app
        .prove_seal_from(input.into_frames(), Default::default(), Default::default(), started)
        .map_err(|error| anyhow!(error))?;
    let key = app.seal_key();
    Ok((
        key,
        Receipt::from_parts(key, output.proof.into_bytes(), output.public_values, output.cycles)?,
    ))
}

fn seal(args: Seal, matches: &ArgMatches) -> Result<()> {
    let owned;
    let elf = if let Some(path) = &args.elf {
        owned = fs::read(path)?;
        &owned
    } else {
        Guest::Minimal.elf()?
    };
    let public = if let Some(path) = &args.expected_public {
        fs::read(path)?
    } else {
        ensure!(args.elf.is_none(), "supply --expected-public for a custom ELF");
        [55u32.to_le_bytes(), 89u32.to_le_bytes()].concat()
    };
    let input = args.input(matches)?;
    let key = derive_seal_key(elf, OutputHash::Sha256)?;
    #[cfg(feature = "internal-modes")]
    let requested = args
        .mode
        .as_deref()
        .map(|name| {
            zkdtvm::SealMode::ALL
                .into_iter()
                .find(|mode| mode.name() == name)
                .ok_or_else(|| anyhow!("unknown Seal mode {name}"))
        })
        .transpose()?;
    #[cfg(feature = "internal-modes")]
    let identity = OutputHash::Sha256.digest(elf);
    #[cfg(feature = "internal-modes")]
    let (proving_key, receipt) = if let Some(mode) = requested {
        forced_proof(&args, elf, input, mode, identity)?
    } else {
        ordinary_proof(&args, elf, input)?
    };
    #[cfg(not(feature = "internal-modes"))]
    let (proving_key, receipt) = ordinary_proof(&args, elf, input)?;
    ensure!(proving_key == key, "Proving and KeyOnly keys differ");
    if let Some(cycles) = args.expected_cycles {
        ensure!(receipt.cycles() == Some(cycles), "unexpected guest cycle count");
    }
    ensure!(receipt.public_bytes() == public, "unexpected public output");
    ensure!(
        receipt.seal_bytes().len() <= prover::proof::TARGET_SEAL_PROOF_BYTES,
        "Seal exceeds the release size budget"
    );
    fs::create_dir_all(&args.output)?;
    #[cfg(feature = "internal-modes")]
    if requested.is_some() {
        fs::write(args.output.join("elf.sha256"), identity)?;
    }
    let path = args.output.join("proof.seal");
    fs::write(&path, receipt.seal_bytes())?;
    fs::write(args.output.join("public.bin"), &public)?;
    let key_file = args.output.join("application.id");
    fs::write(&key_file, key.as_bytes())?;
    let mut encoded = receipt.to_bytes();
    let decoded = Receipt::from_bytes(&encoded)?;
    assert_eq!(decoded.to_bytes(), encoded);
    #[cfg(feature = "internal-modes")]
    if requested == Some(zkdtvm::SealMode::Direct) {
        fs::write(args.output.join("proof.receipt"), &encoded)?;
    }
    encoded.push(0);
    assert_eq!(
        Receipt::from_bytes(&encoded).unwrap_err(),
        zkdtvm_verifier::VerifyError::ReceiptFormat
    );

    use zkdtvm_verifier::files::{read_key, read_proof, verify_public};
    let proof = read_proof(&path)?;
    let verifier = Verifier::new()?;
    verifier.verify_receipt(&key, &decoded)?;
    let from_file = read_key(&key_file).map_err(|error| anyhow!("{error}"))?;
    let from_uri =
        read_key(std::path::Path::new(&key.to_uri())).map_err(|error| anyhow!("{error}"))?;
    assert_eq!(from_file, key);
    assert_eq!(from_uri, key);
    let verified = verifier.verify_seal(&from_file, &proof, None)?;
    verify_public(&verified, fs::File::open(args.output.join("public.bin"))?)
        .map_err(|error| anyhow!("{error}"))?;
    #[cfg(feature = "internal-modes")]
    ensure!(requested.is_none_or(|mode| mode == verified.mode), "unexpected Seal mode");
    println!("verified mode={} seal_bytes={}", verified.mode.name(), receipt.seal_bytes().len());
    Ok(())
}

fn main() -> Result<()> {
    let matches = Cli::command().get_matches();
    match Cli::from_arg_matches(&matches)?.command {
        Command::BuildGuests { output } => Guest::build_all(&output),
        Command::Hart { tier } => hart(tier),
        Command::Seal(args) => seal(args, matches.subcommand_matches("seal").unwrap()),
    }
}

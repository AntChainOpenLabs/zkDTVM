use std::{
    fs,
    path::{Path, PathBuf},
};

use clap::{ArgMatches, Args, ValueEnum};
use zkdtvm::{CpuConfig, Input, OutputHash, Prover, SealKey};

use crate::{output, Result};

#[derive(Clone, Copy, Default, ValueEnum)]
enum Hash {
    #[default]
    Sha256,
    Blake3,
}

impl From<Hash> for OutputHash {
    fn from(value: Hash) -> Self {
        match value {
            Hash::Sha256 => Self::Sha256,
            Hash::Blake3 => Self::Blake3,
        }
    }
}

#[derive(Args)]
#[group(skip)]
#[cfg_attr(feature = "build", command(group(clap::ArgGroup::new("key_source").required(true).args(["elf", "program"])) ))]
pub(crate) struct Key {
    #[arg(long)]
    #[cfg_attr(not(feature = "build"), arg(required = true))]
    elf: Option<PathBuf>,
    /// Build with default features. For custom features, build first and use --elf.
    #[cfg(feature = "build")]
    #[arg(long)]
    program: Option<String>,
    #[arg(long, value_enum, default_value = "sha256")]
    output_hash: Hash,
    #[arg(long)]
    uri: bool,
}

#[derive(Args)]
struct Frames {
    #[arg(long = "frame", alias = "input", value_name = "PATH")]
    frames: Vec<PathBuf>,
    #[arg(long = "u32", value_name = "WORD")]
    words: Vec<u32>,
}

impl Frames {
    fn read(self, matches: &ArgMatches) -> Result<Input> {
        let files = matches
            .indices_of("frames")
            .into_iter()
            .flatten()
            .zip(self.frames)
            .map(|(index, path)| Ok((index, fs::read(path)?)));
        let words = matches
            .indices_of("words")
            .into_iter()
            .flatten()
            .zip(self.words)
            .map(|(index, word)| Ok((index, word.to_le_bytes().to_vec())));
        let mut frames = files.chain(words).collect::<Result<Vec<_>>>()?;
        frames.sort_unstable_by_key(|(index, _)| *index);
        Ok(Input::from_frames(frames.into_iter().map(|(_, frame)| frame).collect()))
    }
}

#[derive(Args)]
pub(crate) struct Execute {
    /// Forward merged guest diagnostics, including available panic text, to stderr.
    #[arg(long)]
    guest_debug: bool,
    #[arg(long)]
    elf: PathBuf,
    #[command(flatten)]
    frames: Frames,
    /// Check the guest's public_digest against this hash of all public bytes.
    #[arg(long, value_enum, default_value = "sha256")]
    output_hash: Hash,
    /// Save the public bytes only after successful execution and a matching digest.
    #[arg(long)]
    public_out: Option<PathBuf>,
}

#[derive(Args)]
pub(crate) struct Prove {
    #[arg(long)]
    elf: PathBuf,
    #[command(flatten)]
    frames: Frames,
    #[arg(long, value_enum, default_value = "sha256")]
    output_hash: Hash,
    #[arg(long, conflicts_with = "cuda")]
    cpu: bool,
    #[arg(long)]
    cuda: bool,
    #[arg(short, long)]
    output: PathBuf,
    #[arg(long)]
    receipt: Option<PathBuf>,
    #[arg(long)]
    public_out: Option<PathBuf>,
    /// Cap guest instructions, including HALT. Proof capacity limits still apply.
    #[arg(long)]
    max_cycles: Option<u64>,
    /// Cap expanded ELF words, rounding each LOAD memory size up to four-byte words.
    #[arg(long)]
    max_elf_words: Option<u64>,
}

pub(crate) fn key(args: Key) -> Result {
    let print = |key: SealKey| {
        if args.uri {
            println!("{}", key.to_uri());
        } else {
            println!("{key}");
        }
    };
    if let Some(elf) = args.elf {
        print(zkdtvm::derive_seal_key(&fs::read(elf)?, args.output_hash.into())?);
        return Ok(());
    }
    #[cfg(feature = "build")]
    if let Some(package) = args.program {
        let build = zkdtvm_build::BuildArgs { packages: vec![package], ..Default::default() };
        let outputs = zkdtvm_build::execute_build_program(&build, None)?;
        let [(_, elf)] = outputs.as_slice() else {
            return Err(
                "--program must build exactly one ELF; use --elf for a specific binary".into()
            );
        };
        print(zkdtvm::derive_seal_key(&fs::read(elf)?, args.output_hash.into())?);
        return Ok(());
    }
    Err("specify an ELF path".into())
}

pub(crate) fn execute(args: Execute, matches: &ArgMatches) -> Result {
    if let Some(path) = args.public_out.as_deref() {
        output::check(
            [path],
            [args.elf.as_path()].into_iter().chain(args.frames.frames.iter().map(PathBuf::as_path)),
        )?;
    }
    let elf = fs::read(args.elf)?;
    let input = args.frames.read(matches)?;
    let report = if args.guest_debug {
        zkdtvm::execute_with_debug(&elf, input, std::io::stderr().lock())?
    } else {
        zkdtvm::execute(&elf, input)?
    };
    let hash = OutputHash::from(args.output_hash);
    if report.committed_digest != hash.digest(&report.public_output) {
        return Err(format!(
            "guest commitment differs from {hash:?} of public output; check guest features and --output-hash"
        )
        .into());
    }
    write_optional(args.public_out.as_deref(), &report.public_output)?;
    print!("cycles={} exit_code={} public_digest=", report.cycles, report.exit_code);
    for byte in report.committed_digest {
        print!("{byte:02x}");
    }
    println!();
    Ok(())
}

pub(crate) fn prove(args: Prove, matches: &ArgMatches) -> Result {
    output::check(
        [Some(args.output.as_path()), args.receipt.as_deref(), args.public_out.as_deref()]
            .into_iter()
            .flatten(),
        [args.elf.as_path()].into_iter().chain(args.frames.frames.iter().map(PathBuf::as_path)),
    )?;

    let elf = fs::read(args.elf)?;
    let frames = args.frames.read(matches)?;
    let prover = if args.cuda {
        #[cfg(feature = "cuda")]
        {
            let mut config = zkdtvm::GpuConfig::default();
            if let Some(cycles) = args.max_cycles {
                config = config.with_cycle_limit(cycles);
            }
            if let Some(words) = args.max_elf_words {
                config = config.with_max_elf_words(words);
            }
            Prover::cuda(config)?
        }
        #[cfg(not(feature = "cuda"))]
        return Err("build zkdtvm-cli with the cuda feature to use --cuda".into());
    } else {
        let mut config = CpuConfig::default();
        if let Some(cycles) = args.max_cycles {
            config = config.with_cycle_limit(cycles);
        }
        if let Some(words) = args.max_elf_words {
            config = config.with_max_elf_words(words);
        }
        Prover::cpu(config)?
    };
    let app = prover.prepare(&elf, args.output_hash.into())?;
    drop(elf);
    let receipt = app.prove(frames)?;
    zkdtvm_verifier::Verifier::new()?.verify_receipt(&app.seal_key(), &receipt)?;
    output::write(&args.output, receipt.seal_bytes())?;
    write_optional(args.public_out.as_deref(), receipt.public_bytes())?;
    if let Some(path) = args.receipt.as_deref() {
        output::write_with(path, |file| receipt.write_to(file))?;
    }
    println!(
        "key={} mode={} exit_code={}",
        app.seal_key(),
        receipt.mode().name(),
        receipt.exit_code()
    );
    Ok(())
}

fn write_optional(path: Option<&Path>, bytes: &[u8]) -> Result {
    if let Some(path) = path {
        output::write(path, bytes)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use clap::{CommandFactory, FromArgMatches};

    use super::*;

    #[test]
    fn output_paths_reject_input_and_output_aliases() -> Result {
        let dir = tempfile::tempdir()?;
        let input = dir.path().join("input");
        let alias = dir.path().join("alias");
        let receipt = dir.path().join("proof.receipt");
        let key = receipt.with_extension("key");
        fs::write(&input, b"input")?;
        fs::hard_link(&input, &alias)?;
        fs::hard_link(&input, &key)?;
        assert!(output::check([alias.as_path()], [input.as_path()]).is_err());
        assert!(output::check([alias.as_path(), key.as_path()], []).is_err());
        assert!(output::check(
            [receipt.as_path(), dir.path().join("./proof.receipt").as_path()],
            []
        )
        .is_err());
        #[cfg(unix)]
        {
            let link = dir.path().join("link");
            std::os::unix::fs::symlink(&input, &link)?;
            assert!(output::check([link.as_path()], [input.as_path()]).is_err());
        }
        output::check([receipt.as_path()], [input.as_path()])?;
        output::write(&receipt, b"receipt")?;
        assert_eq!(fs::read(&receipt)?, b"receipt");
        assert_eq!(fs::read(&input)?, b"input");
        Ok(())
    }

    #[test]
    fn word_and_file_options_preserve_command_line_order() {
        let file = concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml");
        let matches = crate::Cli::command()
            .try_get_matches_from([
                "zkdtvm", "execute", "--elf", "guest", "--u32", "19", "--frame", file, "--u32",
                "258",
            ])
            .unwrap();
        let (_, matches) = matches.subcommand().unwrap();
        let frames = Frames::from_arg_matches(matches).unwrap().read(matches).unwrap();
        assert_eq!(
            frames.into_frames(),
            [
                19u32.to_le_bytes().to_vec(),
                include_bytes!("../Cargo.toml").to_vec(),
                258u32.to_le_bytes().to_vec(),
            ]
        );
    }
}

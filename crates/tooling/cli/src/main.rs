#![allow(clippy::print_stdout)]
#![forbid(unsafe_code)]

use std::{fs::File, num::NonZeroUsize, path::PathBuf, time::Instant};

use clap::{Args, Parser, Subcommand};
use zkdtvm_verifier::{files, Verifier};

#[cfg(feature = "cpu")]
mod host;
#[cfg(feature = "cpu")]
mod output;

type Result<T = ()> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Parser)]
#[command(version, about = "Build, execute, prove, and verify zkDTVM applications")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    #[cfg(feature = "build")]
    Setup {
        #[arg(long)]
        check: bool,
    },
    #[cfg(feature = "build")]
    Build(zkdtvm_build::BuildArgs),
    #[cfg(feature = "cpu")]
    Key(host::Key),
    /// Interpret an RV64IM ELF with the default execution and ELF limits.
    ///
    /// Machine limits apply. This command has no configurable cycle, ELF expansion
    /// or I/O budgets. Constrain standalone runs in the host environment. For
    /// proving, use --max-cycles and --max-elf-words on the prove command.
    /// The SDK also supports per-write and total I/O budgets.
    #[cfg(feature = "cpu")]
    Execute(host::Execute),
    #[cfg(feature = "cpu")]
    Prove(host::Prove),
    Verify(Verify),
}

#[derive(Args)]
struct Verify {
    #[arg(long)]
    key: PathBuf,
    #[arg(long)]
    seal: PathBuf,
    #[arg(long)]
    public: Option<PathBuf>,
    #[arg(long)]
    json: bool,
    #[arg(long, default_value = "1")]
    repeat: NonZeroUsize,
}

fn main() -> Result {
    #[cfg(feature = "cpu")]
    let (cli, matches) = {
        use clap::{CommandFactory, FromArgMatches};
        let matches = Cli::command().get_matches();
        (Cli::from_arg_matches(&matches)?, matches)
    };
    #[cfg(not(feature = "cpu"))]
    let cli = Cli::parse();

    match cli.command {
        #[cfg(feature = "build")]
        Command::Setup { check } => {
            zkdtvm_build::setup(check)?;
            println!("Guest toolchain ready");
            Ok(())
        }
        #[cfg(feature = "build")]
        Command::Build(mut args) => {
            // Only CLI list values need splitting. SDK callers supply individual arguments.
            for list in [&mut args.features, &mut args.rustflags] {
                *list = list
                    .iter()
                    .flat_map(|s| s.split_ascii_whitespace())
                    .map(str::to_owned)
                    .collect();
            }
            for (name, path) in zkdtvm_build::execute_build_program(&args, None)? {
                println!("{name}: {path}");
            }
            Ok(())
        }
        #[cfg(feature = "cpu")]
        Command::Key(args) => host::key(args),
        #[cfg(feature = "cpu")]
        Command::Execute(args) => host::execute(args, matches.subcommand().unwrap().1),
        #[cfg(feature = "cpu")]
        Command::Prove(args) => host::prove(args, matches.subcommand().unwrap().1),
        Command::Verify(args) => verify(args),
    }
}

fn verify(args: Verify) -> Result {
    let key = files::read_key(&args.key)?;
    let seal = files::read_proof(&args.seal)?;
    let verifier = Verifier::new()?;
    let started = Instant::now();
    let verified = verifier.verify_statement(&key, &seal)?;
    let first = started.elapsed();
    if let Some(public) = args.public {
        files::verify_public(&verified, File::open(public)?)?;
    }
    let count = args.repeat.get();
    let started = Instant::now();
    for _ in 1..count {
        verifier.verify_statement(&key, &seal)?;
    }
    let hot = (count > 1).then(|| started.elapsed().as_secs_f64() * 1000.0 / (count - 1) as f64);
    let first_ms = first.as_secs_f64() * 1000.0;
    if args.json {
        println!(
            "{}",
            serde_json::json!({
                "verified": true, "key": key.to_string(), "mode": verified.mode.name(),
                "exit_code": verified.exit_code, "first_ms": first_ms, "hot_mean_ms": hot,
                "samples": count,
            })
        );
    } else {
        println!("verified mode={} exit_code={}", verified.mode.name(), verified.exit_code);
        if let Some(hot_mean_ms) = hot {
            println!("first_ms={first_ms:.6} hot_mean_ms={hot_mean_ms:.6} samples={count}");
        }
    }
    Ok(())
}

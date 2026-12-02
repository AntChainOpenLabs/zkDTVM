use clap::Parser;
use fibonacci_host::{check_output, load_elf, stdin};
use zkdtvm::{CpuConfig, OutputHash, Prover, Verifier};

#[derive(Parser)]
struct Args {
    #[arg(long)]
    elf: Option<std::path::PathBuf>,
    #[arg(default_value_t = 100)]
    n: u32,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let elf = load_elf(args.elf.as_deref())?;
    let stdin = stdin(args.n);
    let run = zkdtvm::execute(&elf, stdin.clone())?;
    check_output(&run.public_output, args.n);
    println!("Interpreter executed {} instructions", run.cycles);
    let app = Prover::cpu(CpuConfig::default())?.prepare(&elf, OutputHash::Sha256)?;
    let receipt = app.prove(stdin)?;
    // Self-check only: a real verifier must use a SealKey derived independently
    // from the trusted ELF (`zkdtvm key` or `derive_seal_key`), never one taken from the prover.
    Verifier::new()?.verify_receipt(&app.seal_key(), &receipt)?;
    let (a, b) = check_output(receipt.public_bytes(), args.n);
    println!("Verified Seal: F({}) = {a}, next = {b} (mod 7919)", args.n);
    Ok(())
}

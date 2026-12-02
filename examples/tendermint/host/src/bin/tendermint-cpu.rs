use tendermint_types::{Checkpoint, UpdateOutput, POLICY};
use zkdtvm::{execute, Input, OutputHash, Prover, Verifier};

fn load_elf(path: Option<&std::path::Path>) -> std::io::Result<Vec<u8>> {
    let default = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../elf/tendermint.elf");
    let path = path.unwrap_or(&default);
    std::fs::read(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            return std::io::Error::new(error.kind(), format!(
                "missing {}; build it with `cd examples/tendermint/program && zkdtvm build --elf-name tendermint.elf --output-directory ../elf`",
                path.display()
            ));
        }
        error
    })
}

#[derive(clap::Parser)]
struct Args {
    #[arg(long)]
    elf: Option<std::path::PathBuf>,
}
const INPUT: &[u8] = include_bytes!("../../../fixtures/update.json");

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = <Args as clap::Parser>::parse();
    let elf = load_elf(args.elf.as_deref())?;
    let checkpoint: Checkpoint =
        serde_json::from_slice(include_bytes!("../../../fixtures/checkpoint.json"))?;
    let expected: UpdateOutput =
        serde_json::from_slice(include_bytes!("../../../fixtures/expected.json"))?;
    let mut input = Input::new();
    input.write_frame(INPUT);
    let execution = execute(&elf, input.clone())?;
    println!("Executed {} instructions", execution.cycles);
    let app = Prover::cpu(Default::default())?.prepare(&elf, OutputHash::Sha256)?;
    let receipt = app.prove(input)?;
    // Self-check only: a real verifier must use a SealKey derived independently
    // from the trusted ELF (`zkdtvm key` or `derive_seal_key`), never one taken from the prover.
    Verifier::new()?.verify_receipt(&app.seal_key(), &receipt)?;
    let output: UpdateOutput = bincode::deserialize(receipt.public_bytes())?;
    // These are application expectations, independent of the receipt's claims.
    assert_eq!(output.checkpoint, checkpoint);
    assert_eq!(output.policy, POLICY);
    assert_eq!(output, expected);
    println!(
        "Verified {}: height {} -> {}, target {}, time {}",
        output.checkpoint.chain_id,
        output.checkpoint.height,
        output.target_height,
        output.target_hash,
        output.verification_time
    );
    Ok(())
}

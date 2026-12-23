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
    assert_eq!(expected.checkpoint, checkpoint);
    assert_eq!(expected.policy, POLICY);
    let public = bincode::serialize(&expected)?;
    let mut input = Input::new();
    input.write_frame(INPUT);
    let execution = execute(&elf, input.clone())?;
    assert_eq!(execution.public_output, public);
    println!("Executed {} instructions", execution.cycles);
    let key = zkdtvm::derive_seal_key(&elf, OutputHash::Sha256)?;
    let app = Prover::cpu(Default::default())?.prepare(&elf, OutputHash::Sha256)?;
    drop(elf);
    assert_eq!(app.seal_key(), key);
    let receipt = app.prove(input)?;
    Verifier::new()?.verify_receipt(&key, &receipt)?;
    assert_eq!(receipt.public_bytes(), public);
    println!(
        "Verified {}: height {} -> {}, target {}, time {}",
        expected.checkpoint.chain_id,
        expected.checkpoint.height,
        expected.target_height,
        expected.target_hash,
        expected.verification_time
    );
    Ok(())
}

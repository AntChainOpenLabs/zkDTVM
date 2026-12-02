use batch_settlement_types::{node_message, BatchInput, BatchOutput, DOMAIN};
use num_bigint::BigUint;
use sha2::{Digest, Sha256};
use sha3::Keccak256;
use zkdtvm::Input;

pub fn load_elf(path: Option<&std::path::Path>) -> std::io::Result<Vec<u8>> {
    let default =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../elf/batch-settlement.elf");
    let path = path.unwrap_or(&default);
    std::fs::read(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            return std::io::Error::new(error.kind(), format!(
                "missing {}; build it with `cd examples/batch-settlement/program && zkdtvm build --elf-name batch-settlement.elf --output-directory ../elf`",
                path.display()
            ));
        }
        error
    })
}

/// Reads fixed JSON fixtures, checks the native oracle, and emits one typed stdin frame.
pub fn fixture() -> (Input, BatchOutput) {
    let input: BatchInput =
        serde_json::from_slice(include_bytes!("../../fixtures/orders.json")).unwrap();
    let expected: BatchOutput =
        serde_json::from_slice(include_bytes!("../../fixtures/expected.json")).unwrap();
    assert_eq!(native_answer(&input), expected);
    let mut stdin = Input::new();
    stdin.write(&input).expect("valid fixture input");
    (stdin, expected)
}

/// Native application oracle, independent of cryptographic proof verification.
/// The four price×quantity products fit the 32-byte LE total.
pub fn native_answer(input: &BatchInput) -> BatchOutput {
    let total: BigUint = input
        .orders
        .iter()
        .map(|order| BigUint::from(order.price) * BigUint::from(order.quantity))
        .sum();
    let mut total_bytes = [0; 32];
    let bytes = total.to_bytes_le();
    total_bytes[..bytes.len()].copy_from_slice(&bytes);
    let leaves: Vec<[u8; 32]> =
        input.orders.iter().map(|order| Sha256::digest(order.leaf_message()).into()).collect();
    let left = Sha256::digest(node_message(&leaves[0], &leaves[1])).into();
    let right = Sha256::digest(node_message(&leaves[2], &leaves[3])).into();
    let root = Sha256::digest(node_message(&left, &right)).into();
    let mut commitment = Keccak256::new();
    commitment.update(DOMAIN);
    commitment.update(input.batch_id);
    commitment.update(root);
    commitment.update(total_bytes);
    BatchOutput {
        batch_id: input.batch_id,
        root,
        total: total_bytes,
        settlement_commitment: commitment.finalize().into(),
    }
}

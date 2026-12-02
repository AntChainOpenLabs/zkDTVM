use serde::{Deserialize, Serialize};

/// Domain prefix of Keccak256(batch domain || id || root || total), shared by host and guest.
pub const DOMAIN: &[u8] = b"zkdtvm/batch-settlement/v1";

/// One order; price and quantity are unsigned application units, without a currency assumption.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Order {
    pub item_id: u64,
    pub price: u128,
    pub quantity: u64,
}

impl Order {
    /// SHA-256 leaf preimage: zero tag, LE u64 item ID, LE u128 price, LE u64 quantity.
    pub fn leaf_message(&self) -> [u8; 33] {
        let mut bytes = [0; 33];
        bytes[1..9].copy_from_slice(&self.item_id.to_le_bytes());
        bytes[9..25].copy_from_slice(&self.price.to_le_bytes());
        bytes[25..].copy_from_slice(&self.quantity.to_le_bytes());
        bytes
    }
}

/// SHA-256 node preimage: one tag followed by the left and right raw 32-byte digests.
pub fn node_message(left: &[u8; 32], right: &[u8; 32]) -> [u8; 65] {
    let mut bytes = [0; 65];
    bytes[0] = 1;
    bytes[1..33].copy_from_slice(left);
    bytes[33..].copy_from_slice(right);
    bytes
}

#[derive(Clone, Debug, Serialize, Deserialize)]
/// One typed guest input frame containing a batch ID and exactly four ordered leaves.
pub struct BatchInput {
    pub batch_id: [u8; 32],
    pub orders: [Order; 4],
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
/// Public result: batch identity, SHA-256 tree root, 32-byte LE total, and Keccak commitment.
pub struct BatchOutput {
    pub batch_id: [u8; 32],
    pub root: [u8; 32],
    pub total: [u8; 32],
    pub settlement_commitment: [u8; 32],
}

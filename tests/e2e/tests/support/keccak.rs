include!("../../../../crates/proof/prover/tests/support/keccak_oracle.rs");

fn keccak256(input: &[u8]) -> Vec<u8> {
    const RATE: usize = 136;
    let mut padded = input.to_vec();
    padded.push(1);
    padded.resize(padded.len().next_multiple_of(RATE), 0);
    *padded.last_mut().unwrap() |= 0x80;
    let mut state = [0u64; 25];
    for block in padded.chunks_exact(RATE) {
        for (lane, bytes) in state.iter_mut().zip(block.chunks_exact(8)) {
            *lane ^= u64::from_le_bytes(bytes.try_into().unwrap());
        }
        reference_keccak(&mut state);
    }
    state[..4].iter().flat_map(|lane| lane.to_le_bytes()).collect()
}

pub(super) fn expected_pair() -> Vec<u8> {
    let message: Vec<_> = (1..280).map(|i| i as u8).collect();
    [keccak256(&message[..15]), keccak256(&message)].concat()
}

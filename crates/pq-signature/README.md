# `pq-signature`

Post-quantum hash-based signature aggregation crate in the `zkDTVM` workspace, proving batches of
zk-oriented **XMSS-128** and **SLH-DSA-128s** signature variants into `< 300 KB` BLAKE3 WHIR
proofs verified independently on `whir-verify`.

> **Compatibility & Security Notice**
> - The signature schemes implemented here are **zk-oriented BLAKE3 / target-sum WOTS+C variants**
>   (`w = 4`, `WOTS_LEN = 71`, `WOTS_TARGET_STEPS = 73`, compact 16-byte `Adrs16`, and SLH-DSA
>   hypertree parameters `d = 6, h' = 11, a = 12, k = 14` with per-layer 4-byte grinding counters).
>   They are **not** wire-interoperable with RFC 8391 (XMSS) or NIST FIPS 205 (SLH-DSA).
> - Exact dynamic programming (`spec::wots`) verifies that the target-sum slice has cardinality
>   `log2|Omega(71, 4, 73)| = 128.21 >= 128.1 bits` (signer grinding `<= 14 bits`).
> - `PQ_SEAL` provides succinct computational soundness (`>= 128-bit` BLAKE3 WHIR security)
>   without zero-knowledge witness hiding.

## Overview

- **XMSS-128 variant**: configurable tree height `1..=24` (`DEFAULT_XMSS_HEIGHT = 16`), `111`
  BLAKE3 compressions per signature at `h = 16`.
- **SLH-DSA-128s variant**: stateless hypertree (`d = 6, h' = 11, h = 66, a = 12, k = 14`), `813`
  BLAKE3 compressions per signature.
- **Compact 16-byte `Adrs16`**: packed into the first 16 bytes of `blake3::keyed_hash`'s 32-byte
  key alongside `pk_seed`, preserving full compatibility with standard `blake3::keyed_hash`.
- **Two Batch Commitment Modes**:
  - `BatchMode::MultiMessage`: hashes `(pk_seed || pk_root || msg_digest)` (64 B) per leaf.
  - `BatchMode::CommonMessage(digest)`: hashes only `(pk_seed || pk_root)` (`block_len = 32`) per
    leaf while constraining every signature to verify `digest`, producing a static
    `validator_set_root` independent of the signed message.
- **Unified 32-byte `PqSealKey`**: binds all five terminal modes (`Direct`, `LeafSealSingle`,
  `LeafSealPair`, `LeafSealQuad`, `FoldSeal`) under one trusted verification key.
- **Pluggable Hash Front End**: `Blake3Hash` is the default proving backend; `KeccakShakeHash`
  provides reference SHAKE256 hashing and AIR emission (requiring an external Keccak permutation
  provider AIR to prove).

## Architecture

```text
  Signatures (XMSS-128 / SLH-DSA-128s)
         │
         ├── small batch ──────────────────────────────► DirectSeal ─────────┐
         │                                                                   │
         └── large batch ─► PqLeaf (1..=4) ────────────► LeafSeal{1,2,4} ────┼─► PQ_SEAL (< 300 KB)
                         ─► PqLeaf (>4) ─► LeafFold(<=8) ─► TreeFold(<=4) ──► FoldSeal ┘
                                                                             │
                                                                    verify_pq_seal()
                                                                 (independent whir-verify)
```

- Every business AIR chip is `<= 96` columns wide with degree `<= 1` lookup tuples and zero free
  identifier columns.
- `PqEngine` supports both CPU (`cpu_backend()`) and single-GPU CUDA proving
  (`--features cuda`, `prepare_cuda_single`), overlapping CPU witness generation with GPU leaf
  proving via a 1-deep prefetch pipeline.

## Quick Start

Run all commands from the `zkDTVM/` workspace root in `--release` mode.

### Run Examples (CPU)

```bash
# 1. XMSS-128 end-to-end aggregation (DirectSeal + recursive LeafSealPair)
cargo run --release -p pq-signature --example xmss_aggregation

# 2. Static validator set (BatchMode::CommonMessage) across multiple slots
cargo run --release -p pq-signature --example validator_attestation

# 3. Stateless SLH-DSA-128s variant keygen, sign, prove, and independent verify
cargo run --release -p pq-signature --example slh_dsa_batch
```

### Run Tests (CPU)

```bash
cargo test --release -p pq-signature
```

### Run Benchmarks (CPU or Single-GPU CUDA)

```bash
# CPU smoke check
cargo run --release -p pq-signature --bin pq-bench -- --scheme xmss --count 8 --mode direct

# Single-GPU CUDA full benchmark matrix
cargo run --release -p pq-signature --features cuda --bin pq-bench -- --scheme xmss --cuda --matrix
cargo run --release -p pq-signature --features cuda --bin pq-bench -- --scheme slh  --cuda --matrix
```

## License

Dual-licensed under `MIT OR Apache-2.0`, matching `zkDTVM`.

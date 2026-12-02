# Batch settlement commitment

The guest reads four orders, calculates their exact total, and commits a SHA-256 Merkle root and a Keccak-256 settlement digest. It uses `UINT256_MUL`, `SHA_EXTEND`, and `SHA_COMPRESS` directly. The patched SHA-3 library calls `KECCAK_PERMUTE`.

Build the guest from the repository root:

```sh
(cd examples/batch-settlement/program && zkdtvm build --elf-name batch-settlement.elf --output-directory ../elf)
```

Run a host route. Use `--elf <PATH>` to override the default ELF.

```sh
cargo run --release --locked -p batch-settlement-host --bin batch-cpu
cargo run --release --locked -p batch-settlement-host --features cuda --bin batch-gpu
cargo test --release --locked --manifest-path tests/e2e/Cargo.toml --test execution settlement
```

The proving binaries authenticate their receipts and compare the output with the native host computation and the independent fixture. The public output includes the batch ID, Merkle root, 32-byte little-endian total, and commitment. The [shared types](types/src/lib.rs) define the frame and message encoding. [Orders](fixtures/orders.json) · [Expected output](fixtures/expected.json)

[User guide](../../docs/user-guide.md)

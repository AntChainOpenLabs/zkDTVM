# Offline Tendermint light-client update

This example proves a deterministic light-client update from height 10 to 12, including a validator-set change. The guest uses Tendermint's `ProdVerifier::verify_update_header` and requires a successful verdict. The host checks the public output against the fixture after verifying the Seal receipt. [Checkpoint](fixtures/checkpoint.json) · [Update](fixtures/update.json) · [Expected output](fixtures/expected.json)

Build the guest from the repository root:

```sh
(cd examples/tendermint/program && zkdtvm build --elf-name tendermint.elf --output-directory ../elf)
```

Run the host. Use `--elf <PATH>` to override the default ELF.

```sh
cargo run --release --locked -p tendermint-host --bin tendermint-cpu
```

The public output binds the checkpoint, target height, block and application hashes, verification time, and policy. The application must choose a trusted checkpoint and check those fields against the request. This fixture uses a 1/3 trust threshold, a 14-day trusting period, and five seconds of clock drift. Its Ed25519 signature checks run in guest software.

The optional fixture generator writes a deterministic dataset to a separate directory.

```sh
cargo run --release --locked -p tendermint-host --features fixtures \
  --bin generate-tendermint-fixtures -- /tmp/tendermint-fixtures
```

[User guide](../../docs/user-guide.md)

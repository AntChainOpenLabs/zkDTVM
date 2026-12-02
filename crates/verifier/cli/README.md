# zkdtvm-verify

Minimal native command-line verifier for zkDTVM Seal proofs, built on [`zkdtvm-verifier`](../seal/README.md) with no prover dependencies.

```bash
cargo install --locked --path crates/verifier/cli
zkdtvm-verify [--repeat N] <KEY_OR_PATH> <SEAL_OR_RECEIPT> [PUBLIC_BYTES_PATH]
```

- `<KEY_OR_PATH>` accepts 64 hexadecimal digits, `0x`-prefixed hex, a `zkdt:<64-hex>` URI, or a file containing the raw 32 bytes or text key.
- `<SEAL_OR_RECEIPT>` is a bare `.seal` or a `.receipt`. Receipts always authenticate their embedded public output.
- `[PUBLIC_BYTES_PATH]` checks the expected public output bytes against the authenticated digest.
- `--repeat N` reruns verification and reports first and mean hot latency.

On success it prints the terminal mode and the guest exit code. Obtain the key from an independent trusted build of the guest ELF (`zkdtvm key --elf ...`). See the [User Guide](../../../docs/user-guide.md#zkdtvm-verify).

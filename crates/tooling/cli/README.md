# zkdtvm-cli

`zkdtvm` builds and executes guest ELFs, prepares Seal keys, proves execution, and verifies portable proofs.

```bash
cargo install --locked --path crates/tooling/cli
zkdtvm setup
zkdtvm setup --check
zkdtvm --help
zkdtvm key --elf /path/to/program.elf --uri
```

Default features are `build` (setup and build) and `cpu` (key, execute and prove). Key derivation with `--program` also needs `build`. Enable `cuda` for `prove --cuda`. Verification works without default features.

`execute --guest-debug` sends merged guest diagnostics to stderr and keeps the machine-readable report on stdout. Execution errors and digest mismatches leave `--public-out` untouched. For an independent check, supply expected bytes computed by the application to `verify --public`.

Run `zkdtvm build` from a guest package directory. Guest builds use the pinned Rust toolchain and Clang 14. [User guide](../../../docs/user-guide.md)

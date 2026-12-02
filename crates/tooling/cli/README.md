# zkdtvm-cli

`zkdtvm` builds and executes guest ELFs, prepares Seal keys, proves execution, and verifies portable proofs.

```bash
cargo install --locked --path crates/tooling/cli
zkdtvm setup --check
zkdtvm --help
zkdtvm key --elf /path/to/program.elf --uri
```

Run `zkdtvm build` from a guest package directory. Guest builds use the pinned Rust toolchain and Clang 14. [User guide](../../../docs/user-guide.md)

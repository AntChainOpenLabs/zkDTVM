# Contributing

Thank you for your interest in zkDTVM.

## Local Checks

Use the repository-pinned Rust toolchain (`rust-toolchain.toml`) and build, test, and run everything in `--release` mode. From the repository root:

```bash
./scripts/check.sh    # same as `cargo xtask check`
```

`check` runs `cargo fmt --check`, feature-matrix `cargo check` for the SDK, CUDA backend, and WebAssembly verifier, `clippy -D warnings` on the core crates, `seal-bake --verify` on the embedded Seal AIR catalog, `cargo doc` for the public crates, and the release unit tests of this workspace and its `whir-pcs` and `whir-verify` dependencies.

Guest-level suites (see [`tests/`](tests/README.md)) need the guest toolchain (`zkdtvm setup`), and proving on Linux x86-64 needs `rv2x86` (see the [User Guide](docs/user-guide.md)):

| Command | Purpose |
| --- | --- |
| `cargo xtask build-guests` | Build the end-to-end test guests |
| `cargo xtask bench` | Build or run the standalone subsystem benchmarks (see [Benchmarks](benches/README.md)) |
| `cargo xtask prove-suite <smoke\|precompiles\|full>` | Prove and verify a tier of end-to-end guest programs |
| `cargo xtask seal-modes` | Produce and verify one Seal in each terminal mode (`direct`, `single`, `pair`, `multi`) |
| `cargo xtask verify-wasm` | Verify those Seals with the WebAssembly verifier (tested with Node.js 24; run `seal-modes` first) |
| `cargo xtask soundness --model-dir <soundcalc>` | Re-export protocol parameters and rerun the soundness calculation (see [Security Analysis](docs/security.md#3-reproducing-the-calculation)) |
| `cargo xtask bake-catalog` | Regenerate the embedded Seal AIR catalog (`seal-air.deflate`) |
| `cargo xtask verify-catalog` | Verify that the committed `seal-air.deflate` matches the current Seal AIRs |

## Guidelines

- **Keep protocol layers aligned.** Any change touching the guest ABI, AIR constraints, witness generation, proof encoding, or verification must keep all affected layers in sync and verify generated proofs against an independently derived `SealKey`. Changes to chip inventories or Seal AIRs require `bake-catalog` and change every application's `SealKey`.
- **Keep verifier dependencies minimal.** `zkdtvm-verifier` (`crates/verifier/seal`) and `zkdtvm-verifier-wasm` must remain `no_std + alloc` with no prover, `p3-field`, or `serde` dependencies.
- **Preserve third-party notices.** Retain all upstream copyright headers and license files unchanged.
- **Documentation.** See [Architecture](docs/architecture.md) for crate ownership and [Security Analysis](docs/security.md) for proof-system parameters.

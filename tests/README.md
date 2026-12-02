# zkDTVM tests

From the repository root, run `cargo xtask test-unit` for the host unit suite
and `cargo xtask check` for workspace checks. Host unit tests require no
RISC-V guest toolchain.

The independent `guests` workspace contains test guest source. Build the
ELFs with `cargo xtask build-guests`. To reuse a build, point
`ZKDTVM_PREBUILT_ELF_DIR` at the output directory. It contains separate
`minimal` and `minimal-blake3` artifacts. The host `e2e` workspace builds
missing artifacts on demand when this variable is unset.

```bash
cargo test --release --locked --manifest-path tests/e2e/Cargo.toml --test execution --test cpu_seal
cargo test --release --locked --manifest-path tests/e2e/Cargo.toml --features internal-modes --test request_closure --test hint_keccak
cargo xtask seal-modes
cargo xtask verify-wasm
```

Linux x86-64 execution tests use `rv2x86`, GCC, and the trusted directory
named by `ZKDTVM_AOT_CACHE_DIR`. Install the pinned guest toolchain and Clang
before building the test ELFs. The WASM verification command was tested with Node.js 24.

For CUDA tests, expose one or two devices and set
`ZKDTVM_TEST_CUDA_DEVICES` to their process-local ordinals, for example
`0` or `0,1`.

```bash
cargo test --release --locked --manifest-path tests/e2e/Cargo.toml --features cuda --test cuda_seal
ZKDTVM_BUILD_CUDA_TESTS=ON cargo test --release --locked -p cuda-backend -p cuda-kernels --features cuda
```

Optional ignored integration tests:
- `cargo test --release --locked -p zkdtvm --features cpu --test cpu_modes -- --ignored` (writes artifacts to a temp directory unless `ZKDTVM_TEST_SDK_ARTIFACTS` is set).
- `ZKDTVM_TEST_AOT_ELF=/path/to/elf cargo test --release --locked -p aot --test window -- --ignored` (optional `ZKDTVM_TEST_AOT_INPUT`).

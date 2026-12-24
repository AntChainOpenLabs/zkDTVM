# zkDTVM tests

From the Cargo workspace root, run `cargo xtask test-unit` for the host unit suite
and `cargo xtask check` for workspace checks. Host unit tests require no
RISC-V guest toolchain.

The independent `guests` workspace contains test guest source. Build the
ELFs with `cargo xtask build-guests`. By default this writes to
`guest-elfs` under Cargo's target directory. To reuse a build, point
`ZKDTVM_PREBUILT_ELF_DIR` at the output directory. It contains separate
`minimal` and `minimal-blake3` artifacts. The host `e2e` workspace builds
missing artifacts on demand when this variable is unset.

Use a trusted build of all ten generic guests. The execution suite checks frames, precompiles, settlement and Tendermint. In particular, the ISA case tests SH and SB against nonzero neighboring bytes. The CPU Seal test exercises both public hashes.

At the Hart layer, `request_closure` checks physical request closure and requires `internal-modes`. The same command also runs `hint_keccak`, which can run without that feature. It proves hash guest case 2 and verifies the Hart proof against independently computed Keccak output.

```bash
export ZKDTVM_PREBUILT_ELF_DIR="${CARGO_TARGET_DIR:-$PWD/target}/guest-elfs"
cargo test --release --locked --manifest-path tests/e2e/Cargo.toml --test execution --test cpu_seal -- --test-threads=1
cargo test --release --locked --manifest-path tests/e2e/Cargo.toml --features internal-modes --test request_closure --test hint_keccak
elf="$ZKDTVM_PREBUILT_ELF_DIR/minimal"
RV64_TEST_ELF="$elf" cargo test --release --locked -p rv64 --test elf64 -- --ignored
unset ZKDTVM_TEST_AOT_INPUT
ZKDTVM_TEST_AOT_ELF="$elf" cargo test --release --locked -p aot --test rv64 --test window -- --include-ignored --test-threads=1
cargo xtask seal-modes
cargo xtask verify-wasm
```

For another ELF, `ZKDTVM_TEST_AOT_INPUT` is an ordered platform path list of frame files (colon-separated on Linux). Leave it unset for minimal. Native fixed-window tests on Linux x86-64 use `rv64tox86` and GCC to build the library and require BMI2 to load it. The four `seal-modes` cases use portable capture. `verify-wasm` checks the same bare Seals and the Direct Receipt. The bare Seal sample target is 285,000 bytes and the wire limit is 300,000 bytes. Neither applies to a Receipt or the WASM module.

Build the wrapped variant separately to test the linked `memcpy`, `memmove` and `memset` wrappers without replacing the ordinary guest.

```bash
wrapped=$(mktemp -d)
(cd tests/guests/io-and-windows && zkdtvm build -p io-and-windows --features zkdtvm-guest/memory-precompiles --output-directory "$wrapped")
ZKDTVM_TEST_WRAPPED_ELF="$wrapped/io-and-windows" cargo test --release --locked --manifest-path tests/e2e/Cargo.toml --test execution wrapped_memory_routes_linked_symbols -- --ignored --exact
```

Set `ZKDTVM_AOT_CACHE_DIR` to an absolute path to select a trusted cache for SDK proving.
Building the test ELFs requires the pinned guest toolchain and Clang 14. The WASM verification command was tested with Node.js 24.

## CUDA tests

Use `CUDA_VISIBLE_DEVICES` to select the GPUs visible to the process. Only `cuda_seal` reads `ZKDTVM_TEST_CUDA_DEVICES`, which lists ordinals within that set. The loop below assumes two visible GPUs. With one GPU, run only the `0` iteration.

The CUDA Seal test verifies minimal, hash case 3 against an independent Keccak calculation and case 4 against a fixed BLAKE2b vector.

```bash
for devices in 0 0,1; do
  ZKDTVM_TEST_CUDA_DEVICES="$devices" cargo test --release --locked --manifest-path tests/e2e/Cargo.toml --features cuda --test cuda_seal
done
cargo test --release --locked -p zkdtvm --features cuda --test blake2f_gpu_parity -- --include-ignored
```

The full library suite needs two visible GPUs for isolated resource and fault tests. Set `ZKDTVM_BUILD_CUDA_TESTS=ON` at build time to include the optional field kernels. Check for passing results from both `test_field::test_field_operation_entry` and `test_field::test_quintic_operation_entry`.

```bash
ZKDTVM_BUILD_CUDA_TESTS=ON cargo test --release --locked -p cuda-backend -p cuda-kernels --features cuda --lib -- --include-ignored --test-threads=1
```

## Optional integration tests

- `cargo test --release --locked -p zkdtvm --features cpu --test cpu_modes ordinary_cpu_ -- --ignored --test-threads=1`
  On Linux x86-64 the three ordinary SDK cases use native capture. Each starts `verify_saved` in a separate process after writing the key and receipt.
  Set `ZKDTVM_TEST_SDK_ARTIFACTS` to retain these files in a directory of your choice.

For Bridge, export `ZKDTVM_TEST_HOST_GIB` with a host memory budget in GiB that fits your machine. Each run saves artifacts and checks them in a separate process.

- `regional` and `partial` reload a regional proof. The replay command uses the `regional` directory.
- `single` reloads the complete proof and verifies it through Apex.
- `direct` and `fold` also reload and verify a Seal. The terminal modes are `Direct` and `Single`, respectively.

```bash
artifacts=$(mktemp -d)
for mode in fold single regional direct partial; do
  ZKDTVM_TEST_BRIDGE_ARTIFACTS="$artifacts" ZKDTVM_TEST_BRIDGE_MODE="$mode" cargo test --release --locked -p prover --test bridge_pipeline mixed_profile_artifacts -- --ignored --exact --show-output
done
ZKDTVM_TEST_BRIDGE_ARTIFACTS="$(find "$artifacts" -mindepth 1 -maxdepth 1 -name 'regional-*' -type d)" cargo test --release --locked -p prover --test bridge_pipeline replay_saved_region -- --ignored --exact
```

## RV64 address and witness checks

Run `cargo test --release --locked -p zkdtvm --features cpu --test cpu_modes high_pc_and_sparse_memory -- --ignored` on Linux x86-64 with `rv64tox86` installed. Repeat with `--features cuda` on a CUDA host. This case verifies in process. The guest executes at `0x90000000` and reads back a sparse cell at 4 GiB.

On the CUDA host, `cargo test --release --locked -p cuda-backend --features cuda cpu_columns_and_byte_counts -- --ignored` compares the 104- and 80-column layouts and their lookup multiplicities against host generation. On a two-device host, run the same command with the filter `foreign_program_counts` to check rejection of a count table owned by another device.

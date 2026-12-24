# Subsystem benchmarks

These benchmarks measure end-to-end proving through generation of the terminal
bare `Seal`. Each timed sample covers guest execution and window capture,
witness replay, RV64IM and precompile proving, BLAKE3 recursion, and terminal
Stacked WHIR and LogUp-GKR proving. Mean, median, and throughput cover this
complete path. Guest compilation, prover preparation, input generation, reference
execution, verification, and file writes take place outside the timed window.

| Workload | Measured subsystem | Throughput to Seal |
| --- | --- | --- |
| `fib_wrapping` | RV64IM register loop computing wrapping Fibonacci values | Million guest cycles per second |
| `ram_random_rmw` | Xorshift32 random read-modify-write operations on a 64 MiB guest array | Million guest cycles per second, including array initialization |
| `keccak256_64b` | Keccak-256 short-input precompile on chained 64-byte messages | perms/s |
| `keccak_perm_stream` | Keccak-256 stream precompile absorbing 136-byte blocks | perms/s |
| `secp256k1_recover` | secp256k1 public-key recovery precompile on deterministic signatures | sigs/s |

The streaming Keccak scale counts absorbed data blocks. Throughput counts
`scale + 1` permutations because finalization processes one empty padded block.
In `keccak256_64b`, hashing one 64-byte message takes one Keccak-f[1600]
permutation. In `secp256k1_recover`, each signature corresponds to one public-key recovery.
Precompile rates are displayed uniformly as `instances/s` by the runner.

## Run from the repository root

Follow the [User Guide](../docs/user-guide.md) for the host, CUDA, and Linux
x86-64 AOT prerequisites. Set up the pinned RV64IM toolchain with `zkdtvm setup`.

```sh
cargo xtask bench build-guests
cargo xtask bench run --suite smoke
cargo xtask bench run --suite paper
```

The smoke suite runs one warmup and one formal sample per workload. The paper
suite runs one warmup and five formal samples per scale across 12 scales.
`cargo xtask bench` runs the paper suite. CUDA defaults to one visible device
at ordinal 0. Use `--devices 0,1` to select two visible devices.

```sh
cargo xtask bench run --workload fib_wrapping --scales 50000000 --warmup 1 --repeat 2
cargo xtask bench run --suite smoke --workload fib_wrapping --cpu
RUSTFLAGS="-C target-cpu=native" cargo xtask bench run --suite paper --host-memory-gb 400
```

Use `--cpu` for small runs without CUDA. On hosts with ample memory,
`--host-memory-gb` sets the CUDA prover's host-memory budget in GiB. Set
`RUSTFLAGS="-C target-cpu=native"` to build the host for the machine running the
benchmark. The guest build helper selects RV64IM code-generation flags.

## Verification and outputs

The runner derives a trusted 32-byte `SealKey` from each ELF and compares it
with the prepared application's key. For each scale it checks interpreted
guest output against an independent host reference. Every bare Seal, including
warmups, is verified against that key and public output. Each receipt must
report successful execution and the same guest cycles, and each Seal must fit
within 300,000 bytes.

To check each sample in a separate verifier process, build the release verifier
and pass its path.

```sh
cargo build --release --locked -p zkdtvm-verify
cargo xtask bench run --suite smoke --verifier-bin "${CARGO_TARGET_DIR:-$PWD/target}/release/zkdtvm-verify"
```

The summary uses formal samples and reports the largest Seal size at each
scale. Throughput divides the cycle or instance count by the mean prove time.
Use `--csv <FILE>` for per-sample timings. The runner refuses to overwrite an
existing CSV. Use `--out-dir <DIR>` to save Seals, trusted keys, and public
outputs. Workloads and scales may share a parent, but the runner creates each
`<workload>/<scale>` directory exclusively and refuses to reuse it.

With `--out-dir` the runner rejects repeated workload and scale pairs or existing destinations before building or opening the CSV. Without archiving, repeated measurements are allowed.

If any selected ELF is missing from `target/bench-elfs`, the runner builds the selected set in one invocation. Explicit `build-guests` builds all five. The runner keeps
build and proving caches under `target/` by default. `CARGO_TARGET_DIR`
changes this root. Use `build-guests --output <DIR>` to export ELFs. With a
nonempty `ZKDTVM_BENCH_ELF_DIR`, every selected workload must have an ELF in
that directory. Missing or invalid files stop the run before any fallback or
rebuild. Rebuild the guests after changing their source or dependencies.

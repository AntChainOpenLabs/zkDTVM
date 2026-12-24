# zkDTVM User Guide

This manual covers platform requirements, installation, CLI, Rust SDK, Guest SDK, and WebAssembly verifier interfaces, plus two complete end-to-end walkthroughs:

1. [Hardware and System Requirements](#1-hardware-and-system-requirements)
2. [Installation and Build Setup](#2-installation-and-build-setup)
3. [CLI Reference (`zkdtvm` and `zkdtvm-verify`)](#3-cli-reference)
4. [Rust SDK, Guest SDK, and WebAssembly Verifier Reference](#4-rust-sdk-guest-sdk-and-webassembly-verifier-reference)
5. [Walkthrough 1: Build, Prove, and Verify a Custom Rust Guest](#5-walkthrough-1-build-prove-and-verify-a-custom-rust-guest)
6. [Walkthrough 2: Add a Custom Precompile](#6-walkthrough-2-add-a-custom-precompile)

---

## 1. Hardware and System Requirements

The loader takes little-endian RISC-V ELF64 `ET_EXEC` files. Guests use LP64 and run fixed-width RV64IM instructions on one hardware thread. A base `FENCE` with function code zero takes one step and has no visible effect under sequential execution. `FENCE.I` and compressed instructions are unsupported. The program dictionary admits up to 2²³ instructions in the low 4 GiB. Data addresses span `[32, 2^48)`. The ELF limit counts four-byte words rounded up per LOAD segment, including zero fill. The initial image also has a separate limit of 2²⁹ rows for eight-byte cells and gaps. See [RV64 boundaries](architecture.md#rv64-boundaries) for byte addresses and instruction indices.

Both the interpreter and the native runner allow up to 4,294,967,294 steps including HALT, leaving one clock value for the final boundary. A proof limits the step count, input site count, and each tracked relation count to 2,130,706,432 (the KoalaBear modulus minus one). Lookup budgets and available host or device memory may impose lower limits.

Ahead-of-time (AOT) window capture with `rv64tox86` and CUDA proving both target **Linux x86-64**. Other supported hosts use portable capture for CPU proving. Verification (`zkdtvm-verifier`, default `zkdtvm`, `zkdtvm-verify`, and `zkdtvm-verifier-wasm`) is portable across Linux, macOS, Windows, and browser/Node.js WebAssembly runtimes.

| Workload | Platform Minimum | Practical Capacity Guidance | Notes |
| --- | --- | --- | --- |
| **Verification only** (`zkdtvm-verify`, `no_std` crate, WASM) | Any 64-bit CPU or WebAssembly runtime | ~64 MiB RAM for typical small public outputs (WASM linear memory also holds proof + public bytes; receipt public cap is 1 GiB) | Zero prover dependencies; single-proof latency is typically tens of milliseconds. |
| **Guest compilation & interpreter execution** | Linux x86-64 (or macOS for portable `execute`), Clang 14 | 4–8 cores, 8–16 GiB RAM, 5 GiB free disk | Guest builds require Clang 14 even for pure-Rust guests. |
| **CPU proving** (`Prover::cpu`) | Linux x86-64 with `rv64tox86` + `gcc` (portable CPU windows on other supported hosts) | 16–32+ cores (AVX-512 helpful), 32–128 GiB RAM depending on guest cycle count | On shared hosts, set a budget with `CpuConfig::new(gib)?`. macOS detects total physical memory. |
| **CUDA GPU proving (1 GPU)** | Linux x86-64, NVIDIA GPU, CUDA Toolkit, `rv64tox86` | 32+ cores, 64–128 GiB host RAM for small/medium guests (192–256 GiB for heavy block-level or full benchmark workloads); tested on 1× RTX 5090 (32 GiB VRAM) | Use CUDA 12.8+ for Blackwell (`sm_120`). GPUs with less memory are untested. |
| **CUDA GPU proving (2 GPUs)** | Linux x86-64, 2× NVIDIA GPUs, CUDA Toolkit, `rv64tox86` | 64+ cores (NUMA-local to GPUs), 192–256 GiB host RAM; tested on 2× RTX 5090 | Cooperative single-request proving across two GPUs; no peer-to-peer link required. |

> [!NOTE]
> Always build and run provers, examples, and tests with **`--release`** (or `--profile wasm-release` for WebAssembly). Debug builds are orders of magnitude slower and are not supported for proving.

### Software Prerequisites

- **Host Rust toolchain (`stable`, `1.94.0`)**: Pinned automatically by [`rust-toolchain.toml`](../rust-toolchain.toml) (`llvm-tools`, `rustfmt`, `clippy`, and target `wasm32-unknown-unknown`). Host applications do not need nightly Rust.
- **Guest Rust toolchain (`nightly-2026-06-30`, isolated inside `zkdtvm-build`)**: The build helper uses the bundled `riscv64im-antchain-zkvm-elf` target specification. Run `zkdtvm setup` to prepare the separate guest toolchain.
- **Clang 14 (`clang-14`, `libclang`)**: Required for all guest builds (including pure-Rust guests). If `clang` on `PATH` is not major version 14, export `ZKDTVM_GUEST_CLANG=/usr/bin/clang-14`.
- **Native build tools (AOT / CUDA)**: GCC/G++, `make`, and CMake 3.28+ (for building `rv64tox86`; CMake 3.24+ for CUDA kernels).
- **CUDA Toolkit (optional, `--features cuda`)**: Compatible NVIDIA driver and CUDA Toolkit (`CUDA_HOME` set; 12.8+ for Blackwell / RTX 5090).

---

## 2. Installation and Build Setup

### Install the CLI and Provision Guest Tools

Run the installation commands from the repository root.

```bash
# Point to Clang 14 if `clang --version` is not 14.x
export ZKDTVM_GUEST_CLANG=/usr/bin/clang-14

# Main CLI (guest build, key derivation, execution, CPU proving, verification)
cargo install --locked --path crates/tooling/cli

# Or build with CUDA support (set CUDA_HOME before building)
# cargo install --locked --path crates/tooling/cli --features cuda

# Install missing guest Rust components and check for Clang 14
zkdtvm setup
zkdtvm setup --check
```

### Standalone Native Verifier & WebAssembly Verifier

```bash
# Minimal native verifier binary (zero prover dependencies)
cargo install --locked --path crates/verifier/cli
zkdtvm-verify --version

# Zero-import no_std WebAssembly verifier
cargo build --profile wasm-release --locked --target wasm32-unknown-unknown -p zkdtvm-verifier-wasm
# Artifact: ${CARGO_TARGET_DIR:-$PWD/target}/wasm32-unknown-unknown/wasm-release/zkdtvm_verifier_wasm.wasm
```

### Linux x86-64 AOT Translator (`rv64tox86`)

On **Linux x86-64**, `Prover::cpu` and `Prover::cuda` select AOT. Both need `rv64tox86` and `gcc` on `PATH` to prepare native window libraries. Loading a native window library requires BMI2. Preparing a prover fails if the CPU lacks it. Building the tools and library does not require BMI2. `zkdtvm execute`, `zkdtvm key` and independent verification need neither BMI2 nor the translator. Build and install the bundled translator with CMake 3.28+ and a C++17 compiler.

```bash
cmake -S crates/runtime/aot/native -B build/rv64tox86 -DCMAKE_BUILD_TYPE=Release
cmake --build build/rv64tox86 --parallel
export PATH="$PWD/build/rv64tox86:$PATH"
```

The native runner uses an absolute `ZKDTVM_AOT_CACHE_DIR`. An empty or relative override is an error. With no override it selects `$XDG_CACHE_HOME/zkdtvm-aot` or `$HOME/.cache/zkdtvm-aot` from absolute base paths. Missing tools or a failed native build stop preparation. Cache hits still require the trusted `rv64tox86` and `gcc` executables because the key includes their paths and contents.

Build in a private directory. Publish complete artifacts to a read-only runtime directory with protected parents and matching toolchain paths. A read-only deployment must already contain the required entries. See [deployment permissions](../SECURITY.md).

### CUDA Environment Setup

```bash
export CUDA_HOME=/usr/local/cuda
export CUDA_ARCH=120    # 120 for RTX 5090 (Blackwell), 89 for RTX 4090 (Ada); omit to auto-detect ("native")
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# Optional persistent disk cache for NVRTC-compiled gate cubins:
export ZKDTVM_CUDA_CACHE_DIR="$HOME/.cache/zkdtvm-cuda-gates"
```

When sharing a multi-GPU host, bind visible devices with `CUDA_VISIBLE_DEVICES`; `GpuConfig.devices` uses 0-based ordinals into the visible devices. On multi-socket NUMA servers, bind the prover process to the NUMA node physically attached to the selected GPUs (for example via `numactl --cpunodebind=<node> --membind=<node>`) and leave Rayon's thread pool at its default for that CPU affinity mask (do not set `RAYON_NUM_THREADS`).

### Environment Variables

| Variable | Purpose |
| --- | --- |
| `ZKDTVM_GUEST_CLANG` | Path to the Clang 14 executable used for guest builds. |
| `ZKDTVM_BUILD_CACHE_DIR` | Select the private rustc wrapper cache only. |
| `ZKDTVM_PREBUILT_ELF_DIR` | Development shortcut for named ELF files. For release acceptance, verify the complete guest set against a trusted manifest before setting this variable. |
| `ZKDTVM_AOT_CACHE_DIR` | Absolute trusted directory for native AOT libraries. |
| `ZKDTVM_WITNESS_TIMING` | Enable transfer timing when the `zkdtvm::diagnostics` debug target is active. |
| `ZKDTVM_PREFETCH_EXTRA_SLOT` | Set to `1` to reserve an extra manifest slot for a single GPU. |
| `CUDA_HOME` and `CUDA_ARCH` | CUDA toolkit location and architecture for native kernel builds. |
| `ZKDTVM_CUDA_CACHE_DIR` | Optional persistent cache for NVRTC-compiled kernels. |

---

## 3. CLI Reference

### `zkdtvm`

| Subcommand | Feature Gate | Purpose | Key Options |
| --- | --- | --- | --- |
| `zkdtvm setup` | `build` *(default)* | Install missing guest Rust components and check for Clang 14 | `--check` |
| `zkdtvm build` | `build` *(default)* | Build guest crate(s) in release mode for `riscv64im-antchain-zkvm-elf` (`--locked`) | `-p/--packages`, `--binaries` (alias `--bin`), `--features`, `--no-default-features`, `--rustflags`, `--ignore-rust-version`, `--output-directory` (alias `--out-dir`), `--elf-name`, `--warning-level <all\|minimal>` |
| `zkdtvm key` | `cpu` *(default)*; `--program` also needs `build` | Derive the deterministic 32-byte `SealKey` without compiling AOT (`--program` builds the package first) | `--elf <PATH>` or `--program <PKG>`, `--output-hash <sha256\|blake3>` (default `sha256`), `--uri` (`zkdt:<64-hex>`) |
| `zkdtvm execute` | `cpu` *(default)* | Dry-run an ELF in the RV64 interpreter and print `cycles`, `exit_code`, and `public_digest` | `--elf <PATH>`, repeatable `--u32 <WORD>` / `--frame <PATH>`, `--output-hash`, `--guest-debug`, `--public-out <PATH>` |
| `zkdtvm prove` | `cpu` *(default)*; `--cuda` needs `cuda` | Prepare, prove, locally self-check, and write a bare `.seal` (and optional `.receipt` / public bytes) | Required: `--elf <PATH>`, `-o/--output <SEAL>`; optional: repeatable `--u32` / `--frame`, `--output-hash`, `--cpu` (default) or `--cuda`, `--receipt <PATH>`, `--public-out <PATH>`, `--max-cycles <N>`, `--max-elf-words <N>` |
| `zkdtvm verify` | *(always enabled)* | Independently verify a bare `.seal` or `.receipt` against a trusted `SealKey` | `--key <KEY_OR_PATH>`, `--seal <PATH>`, `--public <PATH>`, `--json`, `--repeat <N>` |

Notes:
- `execute --guest-debug` forwards merged diagnostics and available panic text to stderr. The CLI keeps the report on stdout. The SDK reports the digest committed by the guest. The CLI hashes all public bytes with the selected algorithm and writes `--public-out` only after execution and that comparison succeed. A dry run has no extra configurable prover budget. Machine and external limits apply. Isolate untrusted inputs.
- **Frame ordering**: `--u32 <WORD>` (4-byte little-endian frame) and `--frame <PATH>` (alias `--input`, raw bytes) may be repeated and interleaved; frames arrive at the guest in exact command-line order.
- **Bare Seal vs. Receipt**: A bare `.seal` (`DT_SEAL\0`, sample target `285,000 B`, wire limit `300,000 B`, both for the bare Seal only) carries only the cryptographic proof—pass `--public` when checking application output bytes. A `.receipt` (`DT_RCPT\0`) bundles the bare Seal, raw public output bytes, and prover-reported `cycles` (operational metadata only, not proved in-circuit).
- **Reproducible guest builds**: `zkdtvm build` enforces `--locked` and six fixed production codegen flags (`embed-bitcode=yes`, `codegen-units=1`, `lto=fat`, inline threshold, and pre/post-RA scheduling directions) that cannot be overridden via `--rustflags`.

### `zkdtvm-verify`

```text
zkdtvm-verify [--repeat N] <KEY_OR_PATH> <SEAL_OR_RECEIPT> [PUBLIC_BYTES_PATH]
```

`<KEY_OR_PATH>` accepts a 64-char hex string, `0x`-prefixed hex, `zkdt:<64-hex>` URI, or a file containing raw 32 bytes or text key material.

---

## 4. Rust SDK, Guest SDK, and WebAssembly Verifier Reference

### 4.1 Host SDK (`zkdtvm`)

The host SDK (`crates/sdk`) is **100% synchronous** (no async runtime) and uses `#![forbid(unsafe_code)]`. It defaults to `#![no_std] + alloc` verification:

| Feature | Default | Capabilities Enabled |
| --- | :---: | --- |
| *(none)* | Yes | `no_std + alloc` Seal verification (`Verifier`, `SealKey`, `Receipt`, `VerifiedSeal`, `OutputHash`, `SealMode`, `VerifyError`, `Input`, `include_elf!`). |
| `std` | No | `verify_seal`, `verify_receipt`, `ProveError`, `ProverError`, and `OnceLock`-cached AIR catalog initialization. |
| `codec` | No | `Input::write<T: Serialize>(&value)` via `bincode` (implies `std`). |
| `cpu` | No | `execute`, `derive_seal_key`, `CpuConfig`, `Prover::cpu`, `App`, `ExecutionReport` (implies `std`). |
| `cuda` | No | `GpuConfig` and `Prover::cuda` supporting 1 or 2 distinct local NVIDIA GPUs (implies `cpu`). |

Automatic detection rounds down to whole GiB. Linux starts from `MemAvailable` and takes the minimum remaining capacity across readable cgroup v2 limits for the process and its ancestors. On macOS, `hw.memsize` reports total physical memory regardless of current usage. Inspect the result with `CpuConfig::default().try_memory_gb()?`. Successful detection cannot guarantee allocation. The compatibility method `memory_gb()` returns zero on detection failure.

On busy or shared machines, choose the GiB you can dedicate to proving and use `Prover::cpu(CpuConfig::new(gib)?)?` or `GpuConfig::with_host_memory_gb`. The CLI uses automatic detection and has no host budget flag. Workers also validate their resource requirements at startup. Proving limits can be tighter than the execution limits above. Receipt cycles are operational metadata.

The SDK reports decoded opcodes. ADD includes ADDI, LUI and base FENCE. The prover uses an 80-column layout for dense power-of-two runs and a 104-column layout with explicit lifecycle fields for general runs.

```rust
use zkdtvm::{CpuConfig, Input, OutputHash, Prover, SealKey, Verifier};

// CPU prover with host memory budget (GiB) and untrusted-input guards:
let cpu_cfg = CpuConfig::new(64)?
    .with_max_elf_words(16 * 1024 * 1024)
    .with_cycle_limit(50_000_000)
    .with_io_limits(4 << 20, 32 << 20);
let prover = Prover::cpu(cpu_cfg)?;

// Or CUDA prover on 1 GPU (`vec![0]`) or 2 distinct GPUs (`vec![0, 1]`):
#[cfg(feature = "cuda")]
let prover = Prover::cuda(
    zkdtvm::GpuConfig::new(vec![0, 1])
        .with_host_memory_gb(128)
        .with_max_elf_words(16 * 1024 * 1024)
        .with_cycle_limit(50_000_000)
        .with_io_limits(4 << 20, 32 << 20),
)?;

// Load a key derived independently from the trusted build:
let trusted_key: SealKey = trusted_key_text.parse()?;

// Prepare once per ELF, then prove any number of inputs:
let app = prover.prepare(elf_bytes, OutputHash::Sha256)?;
assert_eq!(app.seal_key(), trusted_key);

let mut input = Input::new();
input.write_u32(42);
let receipt = app.prove(input)?;

// Always verify explicitly before trusting any output:
let verifier = Verifier::new()?;
verifier.verify_receipt(&trusted_key, &receipt)?;
assert_eq!(receipt.public_bytes(), expected_public);
```

For a saved Receipt, `verifier.verify_receipt_bytes(&trusted_key, &bytes)?` returns the verified Seal metadata and a public-output slice borrowed from `bytes`. Compare that slice with the expected output. For a bare Seal, use `verifier.verify_seal(&trusted_key, &bytes, Some(expected_public))?`.

### 4.2 Guest SDK (`zkdtvm-guest`) and Accelerated Crypto Patches

| Feature | Purpose |
| --- | --- |
| `libm` *(default)* | Software floating-point math symbols for `riscv64im`. |
| `embedded` | TLSF heap allocator (`embedded-alloc`) with deallocation plus a 1 GiB reserved input region so `HINT_READ` always allocates fresh uninitialized memory. Recommended for non-trivial guests. |
| `codec` | Typed `io::read::<T>()` and `io::commit(&value)` via `bincode`. |
| `blake3` | Hash committed public output with BLAKE3 instead of SHA-256 (must match host `OutputHash::Blake3`). |
| `memory-precompiles` | Wraps `memcpy`/`memmove`/`memset` via `--wrap` to route copies ≥ 32 B with different source and destination offsets modulo four and fills ≥ 64 B with a zero fill byte to memory-stream precompiles. |

The macro exports a C ABI `main`. A raw `DEBUG_WRITE` must contain complete UTF-8. Send each cycle command in one call. Standard I/O assembles split characters separately per stream before merging diagnostics. Flush stdout explicitly before exit for buffered text. Panic text depends on the runtime. See the [Guest SDK](../crates/guest/zkvm/README.md) for the direct syscall and wrapper contracts.
- **Entrypoint & I/O**: `zkdtvm_guest::entrypoint!(main)` initializes the allocator and public-output hasher, calls `main()`, and exits via `syscall_halt(0)`. Use `io::{read, read_slice, read_vec, commit, commit_slice, hint_oracle}`.
- **Direct precompile syscalls (`zkdtvm_guest::syscalls`)**:
  - **Hashing**: `SHA_EXTEND`, `SHA_COMPRESS`, `KECCAK_PERMUTE`, and `KECCAK256_{SHORT,INIT,MID,FINAL}` sponge calls. `syscall_blake2b_rounds` takes 1–65,530 rounds and an aligned `[u64; 32]` buffer with 16 state words followed by 16 message words. This is BLAKE2F compression. It updates the state in place. The caller handles message padding and finalization independently of proof hashing and public output.
  - **256-bit & wide integers**: `UINT256_MUL`, `U256XU2048_MUL`, `UINT256_{MUL_LO,ADD,REVERSE_SUB,DIVREM,ADDMOD,SWAP,LT,GT,SLT,SGT,EQ,IS_ZERO}`, `UINT256_{SHL,SHR,SAR,SHL_IMM,SHR_IMM}`.
  - **Elliptic curves & tower fields**: Short-Weierstrass point add/double on **BN254**, **BLS12-381**, **secp256k1**, and **secp256r1**, plus BN254/BLS12-381 $\mathbb{F}_p$ and $\mathbb{F}_{p^2}$ arithmetic (`bls12381::decompress_pubkey` verifies decompression in-guest via `HINT_ORACLE`).
  - **Memory & bytecode streams**: `MEMCPY_STREAM_IMM`, `MEMSET_ZERO`, `REVERSE_COPY32`, `JUMPDEST_SCAN`.
  - **Aligned integer slots**: `syscall_store_u32_zext256`, `syscall_uint256_divrem_project`, and `syscall_reverse_to_slot` use 32-byte-aligned `Aligned256Slot` storage. Projected division requires separate slots and a nonzero divisor. Short reversal accepts 1–31 bytes. Use `syscall_reverse_copy32` for a 32-byte source.
  - **Ethereum signature recovery**: `syscall_secp256k1_recover` takes 8-byte-aligned pointers to a 96-byte input and a 72-byte output structure. The 96 readable input bytes and first 68 writable output bytes must be disjoint. The digest and output coordinates are big-endian, and the signature scalars are little-endian.
  - **RLP branches**: `syscall_rlp_branch_scan_u16` and `syscall_rlp_branch_scan_u32` scan a bounded RLP list payload containing 16 empty strings or 32-byte hash strings followed by an empty value. A match writes 18 offsets relative to the outer RLP node into a 2- or 4-byte-aligned array disjoint from the stack descriptor. On `false`, use the ordinary RLP parser and disregard the offsets.
- **Patched ecosystem crates**. Add `[patch.crates-io]` to the **guest workspace root** to route supported operations through zkDTVM precompiles. Patches in the host workspace do not propagate to an excluded guest workspace. Match the upstream version family for each patch you use (`sha3` 0.10, `substrate-bn` 0.6, `k256` 0.13, `p256` 0.13, or `ecdsa` 0.16). The [guest example below](#step-2-write-the-guest-guest) pins `sha3` 0.10.8 to the RV64-compatible tag from [zkDTVM-patches](https://github.com/AntChainOpenLabs/zkDTVM-patches). Check the guest lockfile for the resolved Git commit.
- **Randomness caveat**: Guest `getrandom` uses a deterministic public seed (`0x123456789abcdef0`) and provides **no cryptographic entropy**.

### 4.3 Portable `no_std` and WebAssembly Verifier (`zkdtvm-verifier-wasm`)

In `no_std + alloc` Rust environments, depend directly on `zkdtvm-verifier` (`default-features = false, features = ["catalog"]`).

The `wasm-release` build of `zkdtvm_verifier_wasm.wasm` with Rust 1.94.0 is **under 200 KB** (`~183 KB`, where `1 KB = 1,000 B`). It has **zero external imports** and exports `memory` plus four functions:

| Export | Signature | Contract |
| --- | --- | --- |
| `seal_input` | `(proof_len: u32, public_len: u32) -> u32` | Reserves `32 + proof_len + public_len` contiguous bytes in linear memory for `seal_key[32] \|\| proof \|\| public_bytes`. Returns offset, or `0` on failure. |
| `seal_verify` | `(check_public: u32) -> u32` | Pass `1` to authenticate supplied `public_bytes` (including empty slice), or `0` when no external public bytes are supplied (`public_len == 0`). Receipt inputs always authenticate embedded public bytes. Returns `1` on acceptance, `0` on rejection. |
| `seal_result` | `() -> u32` | Pointer to a 70-byte record on acceptance (valid until next `seal_input`/`seal_verify`): `[0]` mode (`0`=Direct, `1`=Single, `2`=Pair, `3`=Multi), `[1]` output hash (`0`=SHA-256, `1`=BLAKE3), `[2..6]` LE `u32` exit code (`0`), `[6..38]` output digest (32 B), `[38..70]` ELF SHA-256 (32 B). |
| `seal_last_error` | `() -> u32` | `0`=success, `1`=invalid input/OOM, `2`=SealKey mismatch, `3`=public output mismatch, `4`=invalid receipt, `5`=invalid AIR catalog, `6`=invalid proof, `7`=nonzero guest exit code. |

Minimal browser or Node.js usage (tested with Node.js 24), given `wasmBytes: Uint8Array | ArrayBuffer`, `key32: Uint8Array` of length 32, `proofBytes: Uint8Array`, and `publicBytes: Uint8Array`:

```js
const { instance } = await WebAssembly.instantiate(wasmBytes, {});
const { memory, seal_input, seal_verify, seal_result, seal_last_error } = instance.exports;

const ptr = seal_input(proofBytes.length, publicBytes.length);
if (ptr === 0) throw new Error(`seal_input failed: code ${seal_last_error()}`);

const mem = new Uint8Array(memory.buffer, ptr, 32 + proofBytes.length + publicBytes.length);
mem.set(key32, 0);
mem.set(proofBytes, 32);
mem.set(publicBytes, 32 + proofBytes.length);

if (seal_verify(1) !== 1) {
  throw new Error(`verification rejected: code ${seal_last_error()}`);
}
const rec = new DataView(memory.buffer, seal_result(), 70);
const mode = rec.getUint8(0);
const exitCode = rec.getUint32(2, true);
```

---

## 5. Walkthrough 1: Build, Prove, and Verify a Custom Rust Guest

The `invoice-proof/` guest reads `(unit_price, quantity): (u32, u32)`, multiplies the two values with `syscall_uint256_mulmod`, and hashes the total with the patched `sha3::Keccak256` implementation (`KECCAK_PERMUTE`). You will build the RV64IM ELF, derive its trusted `SealKey`, prove execution on CPU or CUDA, and verify the bare `.seal` against **independently computed** public output.

### Step 1: Project Layout

Use the same trusted RV64 checkout named `zkDTVM/` for the host SDK and the guest SDK. Install both [command-line tools](#2-installation-and-build-setup) first. Start in the checkout's parent directory and create `invoice-proof/` alongside it. Its guest targets `riscv64im-antchain-zkvm-elf` in a separate Cargo workspace.

```text
invoice-proof/
├── Cargo.toml             # Host package
├── rust-toolchain.toml    # Pins host Rust 1.94.0
├── src/main.rs            # Synchronous host prover + verifier
├── elf/                   # Built guest ELF output
└── guest/
    ├── Cargo.toml         # Independent guest [workspace] + crypto patches
    └── src/main.rs        # RV64IM guest program
```

Create the directories and `invoice-proof/rust-toolchain.toml`:

```bash
mkdir -p invoice-proof/src invoice-proof/guest/src invoice-proof/elf
cat > invoice-proof/rust-toolchain.toml << 'EOF'
[toolchain]
channel = "1.94.0"
EOF
```

### Step 2: Write the Guest (`guest/`)

Create `invoice-proof/guest/Cargo.toml`:

```toml
[package]
name = "invoice-guest"
version = "0.1.0"
edition = "2021"

[workspace]

[dependencies]
zkdtvm-guest = { path = "../../zkDTVM/crates/guest/zkvm", default-features = false, features = ["libm", "codec", "embedded"] }
sha3 = { version = "=0.10.8", default-features = false }

[patch.crates-io]
sha3 = { git = "https://github.com/AntChainOpenLabs/zkDTVM-patches", tag = "patch-sha3-0.10.8-zkdtvm-1.1.0-alpha" }
```

Create `invoice-proof/guest/src/main.rs`:

```rust
#![no_main]

use sha3::{Digest, Keccak256};
use zkdtvm_guest::syscalls::syscall_uint256_mulmod;

zkdtvm_guest::entrypoint!(main);

pub fn main() {
    let (unit_price, quantity) = zkdtvm_guest::io::read::<(u32, u32)>();

    // Direct precompile syscall: rhs = multiplier[0..8] || modulus[8..16] (LE words).
    // A zero modulus keeps the low 256 bits of the product.
    let mut amount = [0u32; 8];
    amount[0] = unit_price;
    let mut rhs = [0u32; 16];
    rhs[0] = quantity;
    unsafe { syscall_uint256_mulmod(&mut amount, &rhs) };
    let total = u64::from(amount[0]) | (u64::from(amount[1]) << 32);

    // Patched sha3 routes Keccak-f[1600] through KECCAK_PERMUTE automatically.
    let commitment: [u8; 32] = Keccak256::digest(total.to_le_bytes()).into();
    zkdtvm_guest::io::commit(&(total, commitment));
}
```

### Step 3: Build the ELF and Derive the Trusted `SealKey`

Run from the parent directory containing `invoice-proof/`:

```bash
(
  cd invoice-proof/guest
  cargo generate-lockfile
  zkdtvm build --elf-name invoice.elf --output-directory ../elf
  zkdtvm key --elf ../elf/invoice.elf --output-hash sha256 --uri > ../elf/invoice.key
)
```

Keep the Cargo target, exported sidecars and runtime outputs outside the guest package. The [build helper](../crates/tooling/build/README.md) watches the selected local dependency graph. Declare additional data files in the host build script. Keep `guest/Cargo.lock` committed alongside your guest source (`zkdtvm build` enforces `--locked`). Distribute `elf/invoice.key` through a trusted channel. *(Alternatively, automate ELF building inside a host `build.rs` via `zkdtvm_build::build_program("./guest")` and embed with `zkdtvm::include_elf!("invoice-guest")`; for prebuilt mode, copy the authenticated `invoice.elf` to `$ZKDTVM_PREBUILT_ELF_DIR/invoice-guest` so the name matches the Cargo binary.)*

### Step 4: Write the Host Prover and Verifier

Create `invoice-proof/Cargo.toml`:

```toml
[package]
name = "invoice-host"
version = "0.1.0"
edition = "2021"

[workspace]
exclude = ["guest"]

[dependencies]
zkdtvm = { path = "../zkDTVM/crates/sdk", default-features = false, features = ["cpu", "codec"] }
bincode = "1.3.3"
sha3 = "=0.10.8"

[features]
cuda = ["zkdtvm/cuda"]
```

Create `invoice-proof/src/main.rs`:

```rust
use sha3::{Digest, Keccak256};
use zkdtvm::{CpuConfig, Input, OutputHash, Prover, Receipt, Verifier, derive_seal_key, execute};

const ELF: &[u8] = include_bytes!("../elf/invoice.elf");

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (price, qty) = (7u32, 6u32);
    let mut input = Input::new();
    input.write(&(price, qty))?;

    // Compute the expected public output independently on the host.
    let expected_total = u64::from(price) * u64::from(qty);
    let expected_commitment: [u8; 32] = Keccak256::digest(expected_total.to_le_bytes()).into();
    let expected_public = bincode::serialize(&(expected_total, expected_commitment))?;
    std::fs::write("expected.public", &expected_public)?;

    // 1. Optional fast dry-run without proving.
    let dry_run = execute(ELF, input.clone())?;
    println!("Dry-run finished in {} cycles (exit={})", dry_run.cycles, dry_run.exit_code);

    // 2. Derive the trusted 32-byte SealKey independently.
    let trusted_key = derive_seal_key(ELF, OutputHash::Sha256)?;

    // 3. Prepare and prove (CPU by default, or CUDA with `--features cuda`).
    #[cfg(not(feature = "cuda"))]
    let prover = Prover::cpu(CpuConfig::new(64)?)?;
    #[cfg(feature = "cuda")]
    let prover = Prover::cuda(zkdtvm::GpuConfig::default())?;

    let app = prover.prepare(ELF, OutputHash::Sha256)?;
    assert_eq!(app.seal_key(), trusted_key);
    let receipt = app.prove(input)?;

    // 4. Persist bare Seal and Receipt for offline verification.
    std::fs::write("invoice.receipt", receipt.to_bytes())?;
    std::fs::write("invoice.seal", receipt.seal_bytes())?;

    // 5. Authenticate explicitly against the trusted key and independent expected bytes.
    let loaded = Receipt::from_bytes(&std::fs::read("invoice.receipt")?)?;
    let verified = Verifier::new()?.verify_receipt(&trusted_key, &loaded)?;
    assert_eq!(loaded.public_bytes(), expected_public.as_slice());

    println!(
        "Verified mode={} total={expected_total} seal_bytes={}",
        verified.mode.name(),
        loaded.seal_bytes().len()
    );
    Ok(())
}
```

### Step 5: Run, Prove, and Verify Independently

```bash
(
  cd invoice-proof
  cargo generate-lockfile

  # Prove on CPU (requires rv64tox86 + gcc on PATH on Linux x86-64):
  cargo run --release --locked

  # Or prove on CUDA GPU (requires CUDA_HOME + rv64tox86 on PATH):
  # cargo run --release --locked --features cuda

  # Independently verify in a separate process using the trusted key and host-computed expected output:
  zkdtvm verify --key elf/invoice.key --seal invoice.seal --public expected.public
  zkdtvm-verify elf/invoice.key invoice.seal expected.public
)
```

---

## 6. Walkthrough 2: Add a Custom Precompile

Before writing a new AIR chip, decide whether your operation actually needs one:

- **Option A — Host Witness Oracle (`HINT_ORACLE`)**: If computing the result is expensive (e.g., modular inversion, square roots, curve decompression) while *checking* it algebraically with existing field/integer precompiles is cheap, add an `OracleId` in `crates/foundation/abi/src/oracle.rs` and `crates/foundation/curves/src/oracle.rs` and verify the untrusted witness inside the guest. This adds **zero new AIR tables**.
- **Option B — Dedicated Hart Precompile Chip**. If checking the operation in plain RV64IM still dominates the cycle count, use the two-argument numerical ECALL path. Zero-extend the selector (`0x00_00_01_XX`) into `t0` and the arguments in `a0` and `a1`. If the memory layout matches an existing family, consider extending that family first.

### Shared call interface

The guest and host derive syscall numbers from `abi::for_each_syscall!`. Dispatch checks the entire register. Bits 9–15 and 32–63 must be zero. Leave the immediate and reserved arguments zero unless the operation defines them.
The native runner returns to the same RV64 service dispatcher as portable capture.
For a numerical call the CPU preserves `t0` and sends an `EffectTuple::rv64`
on `Relation::NumericCall`. Its 15 fields are two step limbs, the operation,
and four 16-bit limbs each for `a0`, `a1` and the returned selector. The
receiver binds these fields to the arguments it uses, including any immediate.

### Source checklist

Suppose we add an in-place precompile `XOR_WORD_PAIR` (`0x0000_014F`) computing `*dst ^= *src` on 4-byte-aligned words at `dst` (`a0`) and `src` (`a1`). The pointers may alias.

#### 1. `crates/foundation/abi` — Assign the Syscall Selector
In `crates/foundation/abi/src/syscalls.rs`, add an unused `0x00_00_01_XX` entry to `for_each_syscall!`. Reserved selector numbers must not be reused.

```rust
XOR_WORD_PAIR = 0x00_00_01_4F;
```

*(Only touch `decode_syscall` if the upper 16 bits encode an immediate.)*

#### 2. `crates/foundation/protocol` — Register `HartChip`
In `crates/foundation/protocol/src/chip.rs`, add a variant to `pub enum HartChip` and its canonical name arm in `HartChip::name()`:

```rust
// enum HartChip
XorWordPair,
// HartChip::name
Self::XorWordPair => "XorWordPair",
```

Standard precompiles reuse the existing `Relation::NumericCall`, `Relation::RamEffect`, and `InteractionKind::Byte` buses—no changes in `protocol/src/interaction.rs` are needed unless you add a separate helper table.

#### 3. `crates/guest/zkvm` — Expose the Guest `ecall` Wrapper
Add `crates/guest/zkvm/src/syscalls/xor_word_pair.rs` and re-export it in `crates/guest/zkvm/src/syscalls/mod.rs`:

```rust
/// XOR a source word into the destination word.
///
/// # Safety
/// Both pointers must be four-byte aligned and readable for one initialized word.
/// The destination must also be writable. The pointers may be identical.
#[allow(unused_variables)]
#[no_mangle]
pub unsafe extern "C" fn syscall_xor_word_pair(dst: *mut u32, src: *const u32) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        core::arch::asm!(
            "ecall",
            in("t0") crate::syscalls::XOR_WORD_PAIR as usize,
            in("a0") dst,
            in("a1") src,
        );
    }
    #[cfg(not(target_os = "zkvm"))]
    unreachable!("zkDTVM precompile syscalls only execute on the zkvm target");
}
```

#### 4. Execute and replay the RV64 call

In `crates/runtime/rv64-vm/src/rv64.rs`, extend `Services::execute`.
Check alignment and the entire four-byte span of each address in
`[32, 2^48)` before accessing memory. Each address selects the lower
or upper half of an eight-byte RAM cell. Snapshot both operands before
writing. Preserve the other half of the destination cell. Test identical
pointers and pointers to opposite halves of one cell.

Mirror the snapshot order in `rv64/events.rs`. Emit the source read before
the destination update, with distinct sites. In the prover, route and
decode this call in `window/precompiles.rs` and include its storage in the
request budget. The captured event and the replayed RAM effects must agree
on the aligned address, step, site, previous value and resulting value.

#### 5. Define the constraints and witness

Define the row layout, constraints and writer under
`crates/proof/rv64-air/src/numeric/`. Register the operation in
`crates/proof/rv64-air/src/numeric.rs` and its call representation in
`crates/proof/prover/src/packing/calls.rs`. Bind the full numerical call tuple.
For each pointer, constrain the half selector and its relation to the aligned
cell address. Bind both cells to the RAM effects from step 4. For each byte
of the selected words, request the XOR lookup on the two inputs and result.
Constrain the packed output and the unchanged half of the destination.
Padding rows contribute no calls, RAM operations or byte lookups.

Generate the same limbs, selectors and byte counts in the writer. Test the
writer against the compiled constraints, including a modified output and
a changed neighboring half. Exercise the host trace path and any device
expansion path separately.

#### 6. Register the proof profile

Update `crates/proof/prover-core/src/schema/manifest/profile.rs`, including
the counts and profile lists. Keep `Profile::NUMERIC` in the same order as
`Kind::ALL`. Check the packing geometry, tail eligibility, lookup budgets
and recursive verification for the new profile.

### Key Binding, `seal-bake`, End-to-End Verification, and Optional CUDA Acceleration

- **Re-bake `seal-air.deflate` and rebuild verifiers**: Adding or removing a `Profile` changes the physical manifest header layout and every application's `SealKey`. Update the affected manifest and AIR versions, including `RECURSION_AIR_REGISTRY_VERSION` in `crates/foundation/protocol/src/revision.rs`. Rebuild the catalog and verifiers, then derive fresh application keys.
  ```bash
  cargo run --release --locked -p seal-bake -- crates/verifier/seal/seal-air.deflate
  cargo build --release --locked -p zkdtvm-cli
  cargo build --release --locked -p zkdtvm-verify
  ```
- **Test end-to-end with a minimal guest**. In the modified checkout, create `xor-guest/Cargo.toml`:
  ```toml
  [package]
  name = "xor-guest"
  version = "0.1.0"
  edition = "2021"

  [workspace]

  [dependencies]
  zkdtvm-guest = { path = "../crates/guest/zkvm", features = ["embedded"] }
  ```
  Create `xor-guest/src/main.rs`. The independently computed XOR of `0x1234_5678` and `0x00ff_00ff` is `0x12cb_5687`, encoded as `87 56 cb 12`.
  ```rust
  #![no_main]
  use zkdtvm_guest::syscalls::syscall_xor_word_pair;
  zkdtvm_guest::entrypoint!(main);

  pub fn main() {
      let mut lhs: u32 = 0x1234_5678;
      let rhs: u32 = 0x00ff_00ff;
      unsafe { syscall_xor_word_pair(&mut lhs, &rhs) };
      zkdtvm_guest::io::commit_slice(&lhs.to_le_bytes());
  }
  ```
  Build the ELF, derive its trusted `SealKey`, prove on CPU, and verify the bare `.seal` against independently written expected output bytes:
  ```bash
  out=$(mktemp -d)
  tools="${CARGO_TARGET_DIR:-$PWD/target}/release"
  tools=$(cd "$tools" && pwd)
  (cd xor-guest && cargo generate-lockfile && "$tools/zkdtvm" build --output-directory "$out")
  "$tools/zkdtvm" key --elf "$out/xor-guest" --uri > "$out/xor.key"
  "$tools/zkdtvm" prove --cpu --elf "$out/xor-guest" -o "$out/xor.seal"
  printf '\x87\x56\xcb\x12' > "$out/expected.public"
  "$tools/zkdtvm-verify" "$out/xor.key" "$out/xor.seal" "$out/expected.public"
  ```
- **Optional CUDA witness kernel**. Keep the Rust and CUDA record layouts in sync. Compare the expanded rows and byte counts against the host writer and verify the resulting seal with a key derived independently from the guest ELF.

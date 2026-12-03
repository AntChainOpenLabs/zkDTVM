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

Proving with `rv2x86` ahead-of-time (AOT) window capture and CUDA acceleration targets **Linux x86-64**. Verification (`zkdtvm-verifier`, default `zkdtvm`, `zkdtvm-verify`, and `zkdtvm-verifier-wasm`) is portable across Linux, macOS, Windows, and browser/Node.js WebAssembly runtimes.

| Workload | Platform Minimum | Practical Capacity Guidance | Notes |
| --- | --- | --- | --- |
| **Verification only** (`zkdtvm-verify`, `no_std` crate, WASM) | Any 64-bit CPU or WebAssembly runtime | ~64 MiB RAM for typical small public outputs (WASM linear memory also holds proof + public bytes; receipt public cap is 1 GiB) | Zero prover dependencies; single-proof latency is typically tens of milliseconds. |
| **Guest compilation & interpreter execution** | Linux x86-64 (or macOS for portable `execute`), Clang 14 | 4–8 cores, 8–16 GiB RAM, 5 GiB free disk | Guest builds require Clang 14 even for pure-Rust guests. |
| **CPU proving** (`Prover::cpu`) | Linux x86-64 with `rv2x86` + `gcc` (or portable non-x86-64 host) | 16–32+ cores (AVX-512 helpful), 32–128 GiB RAM depending on guest cycle count | Configure host proving budget with `CpuConfig::new(gb)`. |
| **CUDA GPU proving (1 GPU)** | Linux x86-64, NVIDIA GPU, CUDA Toolkit, `rv2x86` | 32+ cores, 64–128 GiB host RAM for small/medium guests (192–256 GiB for heavy block-level or full benchmark workloads); tested on 1× RTX 5090 (32 GiB VRAM) | Use CUDA 12.8+ for Blackwell (`sm_120`). GPUs with less memory are untested. |
| **CUDA GPU proving (2 GPUs)** | Linux x86-64, 2× NVIDIA GPUs, CUDA Toolkit, `rv2x86` | 64+ cores (NUMA-local to GPUs), 192–256 GiB host RAM; tested on 2× RTX 5090 | Cooperative single-request proving across two GPUs; no peer-to-peer link required. |

> [!NOTE]
> Always build and run provers, examples, and tests with **`--release`** (or `--profile wasm-release` for WebAssembly). Debug builds are orders of magnitude slower and are not supported for proving.

### Software Prerequisites

- **Host Rust toolchain (`stable`, `1.94.0`)**: Pinned automatically by [`rust-toolchain.toml`](../rust-toolchain.toml) (`llvm-tools`, `rustfmt`, `clippy`, and target `wasm32-unknown-unknown`). Host applications do not need nightly Rust.
- **Guest Rust toolchain (`nightly-2026-06-30`, isolated inside `zkdtvm-build`)**: Provisions `rust-src`, `llvm-tools`, and `riscv32im-risc0-zkvm-elf` via `zkdtvm setup` without changing the host toolchain.
- **Clang 14 (`clang-14`, `libclang`)**: Required for all guest builds (including pure-Rust guests). If `clang` on `PATH` is not major version 14, export `ZKDTVM_GUEST_CLANG=/usr/bin/clang-14`.
- **Native build tools (AOT / CUDA)**: GCC/G++, `make`, and CMake 3.28+ (for building `rv2x86`; CMake 3.24+ for CUDA kernels).
- **CUDA Toolkit (optional, `--features cuda`)**: Compatible NVIDIA driver and CUDA Toolkit (`CUDA_HOME` set; 12.8+ for Blackwell / RTX 5090).

---

## 2. Installation and Build Setup

### Docker for local proving

Build the Linux x86-64 image from the repository root. The default CUDA architecture targets the RTX 5090. For a different GPU, pass its compute capability, for example `--build-arg CUDA_ARCH=89` for an RTX 4090.

```sh
docker build --platform linux/amd64 -t zkdtvm-prover .
```

The image runs the zkDTVM CLI on a guest ELF you supply. Build the [Fibonacci guest](../examples/fibonacci/README.md), then prepare the verifier's inputs from the repository root using the host CLI and Python 3.

```sh
cd examples/fibonacci/elf
zkdtvm key --elf fibonacci.elf --uri > fibonacci.key
python3 ../expected.py 100 > expected.bin
```

The key identifies the trusted guest ELF. For input `100`, the script independently computes the 12 public bytes the guest should emit. From the same directory, run the prover with a compatible NVIDIA driver and the NVIDIA Container Toolkit.

```sh
docker run --rm --gpus device=0 -v "$PWD:/work" zkdtvm-prover \
    prove --cuda --elf fibonacci.elf --u32 100 -o fibonacci.seal
```

The prover writes `fibonacci.seal` to the mounted directory. With the Seal, trusted key, and expected public bytes in the current directory, verification can run on a CPU-only host.

```sh
docker run --rm -v "$PWD:/work:ro" --entrypoint zkdtvm-verify zkdtvm-prover \
    fibonacci.key fibonacci.seal expected.bin
```

### Install the CLI and Provision Guest Tools

From the `zkDTVM/` repository root:

```bash
# Point to Clang 14 if `clang --version` is not 14.x
export ZKDTVM_GUEST_CLANG=/usr/bin/clang-14

# Main CLI (guest build, key derivation, execution, CPU proving, verification)
cargo install --locked --path crates/tooling/cli

# Or include CUDA GPU proving support (requires CUDA_HOME and rv2x86 on PATH)
cargo install --locked --path crates/tooling/cli --features cuda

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
# Artifact: target/wasm32-unknown-unknown/wasm-release/zkdtvm_verifier_wasm.wasm
```

### Linux x86-64 AOT Translator (`rv2x86`)

On **Linux x86-64**, both `Prover::cpu` and `Prover::cuda` prepare ahead-of-time window libraries via `rv2x86` and `gcc` on `PATH`. (`zkdtvm execute`, `zkdtvm key`, `zkdtvm verify`, and non-Linux-x86-64 hosts do not require `rv2x86`.) Build and install it once from the bundled native source (CMake 3.28+, C++17):

```bash
cmake -S crates/runtime/aot/native -B build/rv2x86 -DCMAKE_BUILD_TYPE=Release
cmake --build build/rv2x86 --parallel
cmake --install build/rv2x86
```

Compiled `.so` artifacts are cached under `$XDG_CACHE_HOME/zkdtvm-aot` (or `~/.cache/zkdtvm-aot`). Override the cache directory explicitly with `ZKDTVM_AOT_CACHE_DIR=/path/to/trusted-aot-cache`. See [SECURITY.md](../SECURITY.md) for deployment permissions on native `.so` directories.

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
| `ZKDTVM_BUILD_CACHE_DIR` | Override the guest build cache directory. |
| `ZKDTVM_PREBUILT_ELF_DIR` | Directory of named ELF files for host build helpers that consume prebuilt guests. |
| `ZKDTVM_AOT_CACHE_DIR` | Trusted directory for native AOT libraries. |
| `CUDA_HOME` and `CUDA_ARCH` | CUDA toolkit location and architecture for native kernel builds. |
| `ZKDTVM_CUDA_CACHE_DIR` | Optional persistent cache for NVRTC-compiled kernels. |

---

## 3. CLI Reference

### `zkdtvm`

| Subcommand | Feature Gate | Purpose | Key Options |
| --- | --- | --- | --- |
| `zkdtvm setup` | `build` *(default)* | Install missing guest Rust components and check for Clang 14 | `--check` |
| `zkdtvm build` | `build` *(default)* | Build guest crate(s) in release mode for `riscv32im-risc0-zkvm-elf` (`--locked`) | `-p/--packages`, `--binaries` (alias `--bin`), `--features`, `--no-default-features`, `--rustflags`, `--ignore-rust-version`, `--output-directory` (alias `--out-dir`), `--elf-name`, `--warning-level <all\|minimal>` |
| `zkdtvm key` | `cpu` *(default)*; `--program` also needs `build` | Derive the deterministic 32-byte `SealKey` without compiling AOT (`--program` builds the package first) | `--elf <PATH>` or `--program <PKG>`, `--output-hash <sha256\|blake3>` (default `sha256`), `--uri` (`zkdt:<64-hex>`) |
| `zkdtvm execute` | `cpu` *(default)* | Dry-run an ELF in the RV32 interpreter and print `cycles`, `exit_code`, and `public_digest` | `--elf <PATH>`, repeatable `--u32 <WORD>` / `--frame <PATH>`, `--output-hash`, `--public-out <PATH>` |
| `zkdtvm prove` | `cpu` *(default)*; `--cuda` needs `cuda` | Prepare, prove, locally self-check, and write a bare `.seal` (and optional `.receipt` / public bytes) | Required: `--elf <PATH>`, `-o/--output <SEAL>`; optional: repeatable `--u32` / `--frame`, `--output-hash`, `--cpu` (default) or `--cuda`, `--receipt <PATH>`, `--public-out <PATH>`, `--max-cycles <N>`, `--max-elf-words <N>` |
| `zkdtvm verify` | *(always enabled)* | Independently verify a bare `.seal` or `.receipt` against a trusted `SealKey` | `--key <KEY_OR_PATH>`, `--seal <PATH>`, `--public <PATH>`, `--json`, `--repeat <N>` |

Notes:
- **Frame ordering**: `--u32 <WORD>` (4-byte little-endian frame) and `--frame <PATH>` (alias `--input`, raw bytes) may be repeated and interleaved; frames arrive at the guest in exact command-line order.
- **Bare Seal vs. Receipt**: A bare `.seal` (`DT_SEAL\0`, hard limit `300,000 B`) carries only the cryptographic proof—pass `--public` when checking application output bytes. A `.receipt` (`DT_RCPT\0`) bundles the bare Seal, raw public output bytes, and prover-reported `cycles` (operational metadata only, not proved in-circuit).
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

Key SDK usage patterns:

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
verifier.verify_seal(&trusted_key, receipt.seal_bytes(), Some(expected_public))?;
```

### 4.2 Guest SDK (`zkdtvm-guest`) and Accelerated Crypto Patches

| Feature | Purpose |
| --- | --- |
| `libm` *(default)* | Software floating-point math symbols for `riscv32im`. |
| `embedded` | TLSF heap allocator (`embedded-alloc`) with deallocation plus a 1 GiB reserved input region so `HINT_READ` always allocates fresh uninitialized memory. Recommended for non-trivial guests. |
| `codec` | Typed `io::read::<T>()` and `io::commit(&value)` via `bincode`. |
| `blake3` | Hash committed public output with BLAKE3 instead of SHA-256 (must match host `OutputHash::Blake3`). |
| `memory-precompiles` | Wraps `memcpy`/`memmove`/`memset` via `--wrap` to route eligible unaligned copies (≥ 32 B) and zero-fills (≥ 64 B) to memory-stream precompiles. |

Core guest primitives and built-in precompiles:
- **Entrypoint & I/O**: `zkdtvm_guest::entrypoint!(main)` initializes the allocator and public-output hasher, calls `main()`, and exits via `syscall_halt(0)`. Use `io::{read, read_slice, read_vec, commit, commit_slice, hint_oracle}`.
- **Direct precompile syscalls (`zkdtvm_guest::syscalls`)**:
  - **Hashing**: `SHA_EXTEND`, `SHA_COMPRESS`, `KECCAK_PERMUTE`, and `KECCAK256_{SHORT,INIT,MID,FINAL}` sponge calls.
  - **256-bit & wide integers**: `UINT256_MUL`, `U256XU2048_MUL`, `UINT256_{MUL_LO,ADD,REVERSE_SUB,DIVREM,ADDMOD,SWAP,LT,GT,SLT,SGT,EQ,IS_ZERO}`, `UINT256_{SHL,SHR,SAR,SHL_IMM,SHR_IMM}`.
  - **Elliptic curves & tower fields**: Short-Weierstrass point add/double on **BN254**, **BLS12-381**, **secp256k1**, and **secp256r1**, plus BN254/BLS12-381 $\mathbb{F}_p$ and $\mathbb{F}_{p^2}$ arithmetic (`bls12381::decompress_pubkey` verifies decompression in-guest via `HINT_ORACLE`).
  - **Memory & bytecode streams**: `MEMCPY_STREAM_IMM`, `MEMSET_ZERO`, `REVERSE_COPY32`, `JUMPDEST_SCAN`.
  - **Aligned integer slots**: `syscall_store_u32_zext256`, `syscall_uint256_divrem_project`, and `syscall_reverse_to_slot` use 32-byte-aligned `Aligned256Slot` storage. Projected division requires separate slots and a nonzero divisor. Short reversal accepts 1–31 bytes. Use `syscall_reverse_copy32` for a 32-byte source.
  - **Ethereum signature recovery**: `syscall_secp256k1_recover` takes 8-byte-aligned pointers to a 96-byte input and a 72-byte output structure. The 96 readable input bytes and first 68 writable output bytes must be disjoint. The digest and output coordinates are big-endian, and the signature scalars are little-endian.
  - **RLP branches**: `syscall_rlp_branch_scan_u16` and `syscall_rlp_branch_scan_u32` scan a bounded RLP list payload containing 16 empty strings or 32-byte hash strings followed by an empty value. A match writes 18 offsets relative to the outer RLP node into a 2- or 4-byte-aligned array disjoint from the stack descriptor. On `false`, use the ordinary RLP parser and disregard the offsets.
- **Patched ecosystem crates**: Select the matching package tags in the guest workspace root. See the [zkDTVM patch catalog](https://github.com/AntChainOpenLabs/zkDTVM-patches/tree/v1.0.0-alpha) for the supported versions and Cargo declarations.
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

This walkthrough builds a standalone application `invoice-proof/` whose guest reads `(unit_price, quantity): (u32, u32)`, multiplies them via `syscall_uint256_mulmod`, hashes the total using the patched `sha3::Keccak256` crate (`KECCAK_PERMUTE`), builds the RV32IM ELF, derives its trusted `SealKey`, proves execution on CPU or CUDA, and verifies the resulting bare `.seal` against an **independently computed** expected public output.

### Step 1: Project Layout

Create `invoice-proof/` alongside your `zkDTVM/` checkout. Its guest targets `riscv32im-risc0-zkvm-elf` in a separate Cargo workspace:

```text
invoice-proof/
├── Cargo.toml             # Host package
├── rust-toolchain.toml    # Pins host Rust 1.94.0
├── src/main.rs            # Synchronous host prover + verifier
├── elf/                   # Built guest ELF output
└── guest/
    ├── Cargo.toml         # Independent guest [workspace] + crypto patches
    └── src/main.rs        # RV32IM guest program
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
sha3 = { git = "https://github.com/AntChainOpenLabs/zkDTVM-patches", tag = "patch-sha3-0.10.8-zkdtvm-1.0.0-alpha" }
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

Keep `guest/Cargo.lock` committed alongside your guest source (`zkdtvm build` enforces `--locked`). Distribute `elf/invoice.key` through a trusted channel. *(Alternatively, automate ELF building inside a host `build.rs` via `zkdtvm_build::build_program("./guest")` and embed with `zkdtvm::include_elf!("invoice-guest")`; CI environments without the guest toolchain can pass `ZKDTVM_PREBUILT_ELF_DIR`.)*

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
    let prover = Prover::cpu(CpuConfig::default())?;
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

  # Prove on CPU (requires rv2x86 + gcc on PATH on Linux x86-64):
  cargo run --release --locked

  # Or prove on CUDA GPU (requires CUDA_HOME + rv2x86 on PATH):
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
- **Option B — Dedicated Hart Precompile Chip**: If checking the operation in plain RV32IM still dominates cycle count, use zkDTVM's generic two-argument numerical ECALL path (`t0 = 0x00_00_01_XX`, `a0`, `a1`). (If your operation matches an existing family's memory layout such as `Fixed256`, extending that family is even shorter than adding a standalone chip.)

### What Needs Zero Edits

For any standard two-argument precompile with `ecall_b1 = 1` (`0x00_00_01_XX`, preserving `t0`):
- **`cpu::Air` (`crates/proof/rv32-air/src/cpu.rs`)**: Automatically preserves `t0` and sends `[step_lo, step_hi, code_lo, code_hi, a0_lo, a0_hi, a1_lo, a1_hi, res_lo, res_hi]` on `Relation::NumericCall` (where `res_lo, res_hi` equal `code_lo, code_hi` when `t0` is preserved).
- **`rv32::syscalls::SyscallCode` (`crates/runtime/rv32`)**: Auto-generated from `abi::for_each_syscall!`.
- **`rv2x86` AOT (`crates/runtime/aot`)**: Every `ECALL` yields cleanly back to the shared host syscall dispatcher.
- **`recursion` & `prover` scheduling**: Driven dynamically from `Profile::ALL` / `Profile::NUMERIC`.
- **CUDA proving**: Host-built `HostTrace` matrices upload automatically and NVRTC JIT-compiles the GPU constraint-evaluation kernel from the AIR's symbolic program—**zero CUDA edits required** for initial CPU + GPU support.

### Minimal 6-Crate Source Checklist

Suppose we add an in-place precompile `XOR_WORD_PAIR` (`0x0000_014E`) computing `*dst ^= *src` on 4-byte-aligned words at `dst` (`a0`) and `src` (`a1`). The pointers may alias.

#### 1. `crates/foundation/abi` — Assign the Syscall Selector
In `crates/foundation/abi/src/syscalls.rs`, add an unused `0x00_00_01_XX` entry to `for_each_syscall!`. Reserved selector numbers must not be reused.

```rust
XOR_WORD_PAIR = 0x00_00_01_4E;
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
            in("t0") crate::syscalls::XOR_WORD_PAIR,
            in("a0") dst,
            in("a1") src,
        );
    }
    #[cfg(not(target_os = "zkvm"))]
    unreachable!("zkDTVM precompile syscalls only execute on the zkvm target");
}
```

#### 4. `crates/runtime/rv32-vm` — Implement Execution Semantics & Witness Capture
Add a handler under `crates/runtime/rv32-vm/src/syscalls/` and wire `SyscallCode::XOR_WORD_PAIR` in `dispatch_guest_call` (`crates/runtime/rv32-vm/src/syscalls/mod.rs`). Follow the standard in-place numerical contract (`crates/runtime/rv32-vm/src/syscalls/precompiles/uint256.rs`): validate both 4-byte-aligned addresses via `check_word_span` (which enforces `rv32::semantics::is_valid_word_address`: `addr % 4 == 0 && addr > 31 && addr < KOALABEAR_PRIME`, i.e., `32..=0x7f00_0000`, inclusive of `0x7f00_0000`), read `dst`'s prior word with `read_word_untraced`, read `src` at phase 0 (`mr`), and write `dst` at phase 1 (`mw`). Because `SortedRam` orders phase-0 reads strictly before phase-1 writes within the same `step`, `a0 == a1` aliasing is sound in both the runtime and the AIR without extra runtime restrictions:

```rust
use super::GuestCallContext;
use crate::{memory::check_word_span, RunError};

pub(super) fn execute<C: GuestCallContext>(
    ctx: &mut C,
    a0: u32,
    a1: u32,
) -> Result<Option<u32>, RunError> {
    check_word_span(a0, 1)?;
    check_word_span(a1, 1)?;
    let lhs = ctx.read_word_untraced(a0);
    let rhs = ctx.mr(a1);
    let out = lhs ^ rhs;
    ctx.mw(a0, out);
    // Order matches CallRef::in_place(1): [before, rhs, after].
    ctx.record_words(&[&[lhs, rhs, out]]);
    Ok(None) // Preserve t0
}
```

Both `FastInterpreter` and `WindowGuest` (including AOT edge exits from `rv2x86`) route through `dispatch_guest_call` automatically.

#### 5. `crates/proof/rv32-air` — Define the AIR and Register `numeric::Kind`
1. **Define the inner AIR** under `crates/proof/rv32-air/src/precompiles/xor_word_pair.rs`, using `Uint256MulAir` in `precompiles/uint256/mod.rs` as the interface reference.
   - Define a `#[repr(C)]`, `#[derive(AlignedBorrow)]` row with `is_real: T`, `step_lo: T`, `step_hi: T`, `x_memory: HalfWriteSlot<T>`, `y_memory: ReadWord<T>`, and `out_bytes: [T; 4]` in that order. Set the inner `BaseAir` width to `size_of::<XorWordPairCols<u8>>()` and return a zero padding row of that width.
   - Implement the inner `precompute_lc`, `lookup`, `eval`, `projection_columns`, and `required_max_beta_power` hooks used by `numeric::Kernel::build`. The outer `NativeAir::build` implementation constrains `is_real` to be Boolean, binds the pointer limbs and inner call tuple, and receives `(step, code, a0, a1, code)` on `Relation::NumericCall`. `Record::from_chunks` appends the pointer limbs after the inner row. For these two word-zero sites, the appended columns are `[a0_lo, a0_hi, a1_lo, a1_hi]`.
   - In `precompute_lc`, clone `[x, y, ..]` from `RamBindings::arguments`. Bind the phase-0 read with `ram.bind(b, y.clone(), &row.y_memory.access, &row.y_memory.access)`, then bind the phase-1 write with `ram.bind_half(b, x.clone(), &row.x_memory)`. This order matches the `Site` list below. Append `[step_lo, step_hi, syscall_id, x, y]` to `ram.call`. Encode `SyscallCode::XOR_WORD_PAIR.syscall_id()` with `AB::F::from_canonical_u32`. The wrapper adds the send flag.
   - Retain four `InteractionKind::Byte` lookup denominators after the RAM bindings. The key for byte `i` is `[ByteOpcode::XOR, out_bytes[i], 0, x_memory.prev[i], y_memory.access[i]]`. Use `lookup_denominator` and `retain_precomputed` as in `precompiles/direct/keccak.rs`. In `lookup`, consume the read and write RAM slots in that order with `ram_lookup`, passing the wrapper's `check_before` argument. After the write's `ram_lookup`, consume the two half-word range checks retained by `bind_half`. Consume the four XOR slots next. Use `is_real` as the multiplicity for all these slots.
   - Project `is_real`, the two `x_memory.after` limbs, and the four `out_bytes` columns, in the order consumed by `eval`. With `is_real` as the gate, constrain each limb to `out_bytes[2 * i] + 256 * out_bytes[2 * i + 1]`. The XOR table checks the input and output bytes, and the RAM binding uses those same input bytes and packed output limbs.
   - Implement `populate_call(row, values: InPlace<'_>, bytes) -> Result<(), &'static str>`. Set `is_real` to one, fill `x_memory.prev` from `values.before[0]`, fill `y_memory.access` from `values.rhs[0]`, and split `values.after[0]` into both `x_memory.after` limbs and `out_bytes`. Record the write's two `add_u16_range_check` events and the four XOR events as `ByteLookupEvent::new(ByteOpcode::XOR, u16::from(out), 0, lhs, rhs)`, then return `Ok(())`. `Record::from_chunks` fills the step columns and records the standard RAM before-byte and pointer checks.
2. **Register in `crates/proof/rv32-air/src/numeric.rs`**. Add `Kind::XorWordPair` and update the following sites.
   - **Fixed-length inventory array**: increment `Kind::ALL` from `[Self; 35]` to `[Self; 36]` and append `Self::XorWordPair`;
   - **Exhaustive compiler-checked match arms**: `Kind::name`, `Kind::hart_chip`, `Kind::code_hi`;
   - **Five wildcard (`_ => ...`) dispatch points** (not caught by the compiler—missing any one silently skips or panics at runtime):
     1. `Kind::of_event_code` (`SyscallCode::XOR_WORD_PAIR => Self::XorWordPair`).
     2. `numerical_air!` binds `XorWordPairAir` for dispatch from `Kernel`.
     3. `Kind::operands` selects a one-word destination with `Self::XorWordPair => 1`; the function returns `call.in_place(before)`.
     4. In the `Kind::layout` arm, call `append(1, 1, 0, false)` and then `append(1, 0, 0, true)`. This registers `Site { pointer: 1, word: 0, write_kind: WriteKind::Read }` followed by `Site { pointer: 0, word: 0, write_kind: WriteKind::SubWrite }`. Let the default evaluator order `[0, 1]` apply.
     5. `Kind::populate` invokes `XorWordPairAir::populate_call(row, values, bytes)?`.
   - The standard path uses this layout for `Event::for_each_memory_effect` and `Record::from_chunks`. The same `Kind` supplies the identity and width to `NumericAir`.

#### 6. `crates/proof/prover-core` — Register `Profile`
In `crates/proof/prover-core/src/schema/manifest/profile.rs`, increment `LOGICAL_COUNT`, add `Profile::XorWordPair`, and increment `Profile::NUMERIC` from `[Self; 35]` to `[Self; 36]`, appending the new variant **at the exact same positional index as `Kind::ALL`**. Numeric profiles in `Profile::TAIL` coalesce up to $2^{18}$; `Profile::optional_tail` caps coalescing at $2^{16}$ and prevents the profile from starting a standalone `TailBundle`.

### Key Binding, `seal-bake`, End-to-End Verification, and Optional CUDA Acceleration

- **Re-bake `seal-air.deflate` and rebuild verifiers**: Adding or removing a `Profile` changes the physical manifest header layout and every application's `SealKey`. Bump `prover_core::schema::manifest::physical::VERSION`, re-bake the embedded verifier catalog, and rebuild the CLI and standalone verifier:
  ```bash
  cargo run --release --locked -p seal-bake -- crates/verifier/seal/seal-air.deflate
  cargo build --release --locked -p zkdtvm-cli -p zkdtvm-verify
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
  (cd xor-guest && cargo generate-lockfile && ../target/release/zkdtvm build --output-directory elf)
  ./target/release/zkdtvm key --elf xor-guest/elf/xor-guest --uri > xor-guest/xor.key
  ./target/release/zkdtvm prove --cpu --elf xor-guest/elf/xor-guest -o xor-guest/xor.seal
  printf '\x87\x56\xcb\x12' > xor-guest/expected.public
  ./target/release/zkdtvm-verify xor-guest/xor.key xor-guest/xor.seal xor-guest/expected.public
  ```
- **Optional CUDA witness kernel**: Only needed if profiling shows host trace population for the new precompile is a hot-path bottleneck. Define a `#[repr(C)]` record in `crates/runtime/rv32`, add a device expansion kernel in `crates/cuda/kernels/cuda/cpu_witness.cu` (verifying `cuobjdump --dump-resource-usage` shows `LOCAL = 0`), wire `cuda-kernels` + `cuda-backend`, and dispatch in `crates/proof/prover/src/numeric.rs`.

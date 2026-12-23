# zkDTVM

zkDTVM is an open-source, general-purpose RISC-V verifiable virtual machine (zkVM) developed by [AntChain OpenLabs](https://openlabs-intl.antdigital.com/home). This unreleased revision proves the execution of `RV64IM` programs using only standard hashing. It produces compact proofs for real-time workloads, including Ethereum block proving, light clients, cross-chain verification, and verifiable off-chain computation.

[OpenLabs Website](https://openlabs-intl.antdigital.com/home) · [GitHub](https://github.com/AntChainOpenLabs) · [X](https://x.com/AntChainOpenLab)

The [technical whitepaper (PDF)](paper/zkDTVM-whitepaper.pdf) describes zkDTVM **1.0.0-alpha (RV32IM)**. In a sample of 10,000 Ethereum mainnet blocks, the 99th-percentile proving time for a single block was 8.26 seconds on one GeForce RTX 5090.

---

The public [`v1.0.0-alpha` release](https://github.com/AntChainOpenLabs/zkDTVM/tree/v1.0.0-alpha) targets RV32IM. The unreleased RV64 workspace still uses the alpha package versions.

Each proof is a compact, self-contained **Seal** that anyone can check against a single trusted 32-byte **`SealKey`** using the Rust SDK, a standalone command-line verifier, or a dependency-free WebAssembly module.

## Highlights

- **Standard hashing.** The PCS commitments, Fiat–Shamir transcripts, and their recursive verification use BLAKE3-256 throughout `Hart → Bridge → Fold → Apex → Seal`. This proof stack uses no Poseidon. Guest precompiles include Keccak-256, SHA-256 and the BLAKE2F compression primitive (`syscall_blake2b_rounds`). Public output uses SHA-256 by default or BLAKE3 when selected.
- **128-bit security target.** Protocol parameters are exported directly from the prover and evaluated with Ethereum's [soundcalc](https://github.com/ethereum/soundcalc). See the [Security Analysis](docs/security.md).
- **Small final proofs.** Every terminal mode uses the same bare Seal format with a ≤ 300,000 B decimal wire limit, without a trusted setup or SNARK wrapper.
- **One key per program.** Verifiers pin one 32-byte SealKey for each guest ELF and output-hash choice, using the shared Seal AIR catalog embedded in the verifier binary.
- **Portable verification.** The verifier is `no_std + alloc` and depends on no prover code. It ships as a Rust library, a native binary, and a zero-import WebAssembly module.
- **CPU or 1–2 GPUs.** Proving runs on multi-core CPUs or on one or two NVIDIA CUDA GPUs on Linux x86-64.

| Property | Reference Value |
| --- | --- |
| Guest ISA & ABI | `RV64IM`, ELF64, LP64. The guest ABI provides 61 syscalls (7 core and 54 precompiles) and 10 host witness oracles. |
| Field & proof hashing | KoalaBear ($p = 2^{31} - 2^{24} + 1$) / $\mathbb{F}_{p^5}$, with BLAKE3-256 PCS and transcripts |
| Soundness model | **128-bit** classical target. See the [reproducible estimates and assumptions](docs/security.md). |
| Bare `.seal` size | **≤ 300,000 B** wire limit across all four modes. The Ethereum target is **≤ 285,000 B**. |
| Trusted key size | **32 bytes** (`SealKey`, one key per guest ELF and output hash) |
| WebAssembly verifier | **Under 200 KB** (`~183 KB` `wasm-release` build), zero external imports |
| GPU proving | 1 or 2 NVIDIA CUDA GPUs on Linux x86-64 (tested on RTX 5090; no P2P link required) |

`cargo xtask seal-modes` produces and verifies a bare Seal for each terminal mode (`Direct`, `Single`, `Pair`, and `Multi`) on a small SDK test guest. Proof sizes vary with the active tables and build revision. A receipt also carries public output and unauthenticated cycle metadata.

## How It Works

zkDTVM uses the KoalaBear prime field ($p = 2^{31} - 2^{24} + 1$), its degree-5 extension, multilinear sumcheck, and WHIR polynomial commitments. **Hart** replays execution windows in parallel and packs rows by chip family. It checks registers with Twist, mutable RAM with an address-sorted trace, and program code with a static lookup table.

**Bridge** verifies Hart proofs in fixed recursion circuits and produces regional certificates. **Fold** and **Apex** merge certificates as needed. These inner stages use Compact WHIR to keep openings small and fold LogUp accumulation into the main sumcheck. The terminal **Seal** uses Stacked WHIR with LogUp-GKR to reduce the transmitted proof size.

The topology planner chooses the region layout, recursion tree, and terminal mode under memory and proof-size limits. It can emit `Direct`, `Single`, `Pair`, or `Multi` Seals.

See [Architecture](docs/architecture.md) for the full pipeline, key derivation, and proof format.

## Quick Start

Start in a trusted RV64 source checkout. Use the same revision for the CLI, guest and SDK. If cloning from GitHub, set `RV64_REF` to the published RV64 branch or tag you trust. The `v1.0.0-alpha` tag targets RV32IM.

```bash
git clone --branch "${RV64_REF:?select a published RV64 ref}" https://github.com/AntChainOpenLabs/zkDTVM.git
cd zkDTVM
```

Install [the host prerequisites](docs/user-guide.md#software-prerequisites), including Rust via rustup, Clang 14, libclang and Python 3. The repository pins Rust 1.94.0. Run these commands from its root with Cargo's bin directory on `PATH`.

```bash
cargo install --locked --path crates/tooling/cli
# Set ZKDTVM_GUEST_CLANG to the Clang 14 executable if clang selects another version.
zkdtvm setup
zkdtvm setup --check
```

Build the Fibonacci guest. Use the [independent Python calculation](examples/fibonacci/expected.py) to check the interpreter output for input 100.

```bash
(cd examples/fibonacci/program && zkdtvm build --elf-name fibonacci.elf --output-directory ../elf)
out=examples/fibonacci/elf
python3 examples/fibonacci/expected.py 100 > "$out/expected.bin"
zkdtvm execute --elf "$out/fibonacci.elf" --u32 100 --public-out "$out/executed.bin"
cmp "$out/expected.bin" "$out/executed.bin"
zkdtvm key --elf "$out/fibonacci.elf" --uri > "$out/guest.key"
```

On **Linux x86-64**, both CPU and CUDA proving require BMI2, GCC and the [native translator](docs/user-guide.md#linux-x86-64-aot-translator-rv64tox86). Build it once with CMake 3.28+ and a C++17 compiler. Guest builds, interpretation, key derivation and verification can run without it.

```bash
cmake -S crates/runtime/aot/native -B build/aot -DCMAKE_BUILD_TYPE=Release
cmake --build build/aot --parallel
export PATH="$PWD/build/aot:$PATH"
```

Prove on CPU and verify the Seal against the trusted key and expected bytes. These commands use SHA-256 for public output. For GPU proving, install the CLI with `--features cuda` and replace `--cpu` with `--cuda`.

```bash
zkdtvm prove --cpu --elf "$out/fibonacci.elf" --u32 100 -o "$out/guest.seal" --public-out "$out/guest.public"
cmp "$out/expected.bin" "$out/guest.public"
zkdtvm verify --key "$out/guest.key" --seal "$out/guest.seal" --public "$out/expected.bin"
```

The CPU example reuses the same ELF.

```bash
cargo run --release --locked -p fibonacci-host --bin fibonacci-cpu -- 100
```

Always derive or obtain `guest.key` from an independent trusted build. Never trust key material carried alongside an unverified proof.

## Examples

The [examples](examples/README.md) include documented inputs and instructions for building each guest ELF before running its host.

| Example | What it demonstrates | Command |
| --- | --- | --- |
| [Fibonacci](examples/fibonacci/README.md) | One guest ELF across interpreter execution, CPU proving, AOT execution, and CUDA proving | `cargo run --release --locked -p fibonacci-host --bin fibonacci-cpu -- 100` |
| [Batch settlement](examples/batch-settlement/README.md) | Order-batch commitment using `UINT256_MUL`, `SHA_EXTEND`, and `SHA_COMPRESS` syscalls and a patched `sha3::Keccak256` | `cargo run --release --locked -p batch-settlement-host --bin batch-cpu` |
| [Tendermint](examples/tendermint/README.md) | Offline Tendermint `0.40.4` light-client update with a validator-set change, bound to a checkpoint and policy | `cargo run --release --locked -p tendermint-host --bin tendermint-cpu` |
| [SDK workflows](examples/sdk-workflows/README.md) | CUDA proving of a caller-supplied ELF, receipt persistence, and offline verification | `cargo run --release --locked -p sdk-workflows --bin verify_receipt -- <seal.key> <proof.receipt>` |

## Documentation

| Document | Contents |
| --- | --- |
| [User Guide](docs/user-guide.md) | Requirements, installation, CLI, Rust SDK, guest SDK, WebAssembly verifier, and walkthroughs |
| [Architecture](docs/architecture.md) | Proving pipeline, recursion stages and terminal modes, keys and proof format, crate layout |
| [Security Analysis](docs/security.md) | Protocol parameters, soundness bounds, and reproduction steps |
| [Security Policy](SECURITY.md) | Verification trust contract, deployment hardening, and vulnerability reporting |
| [Contributing](CONTRIBUTING.md) | Local checks and contribution guidelines |
| [Benchmarks](benches/README.md) | Standalone subsystem benchmarks measuring end-to-end proving through terminal `Seal` generation |
| [Changelog](CHANGELOG.md) | Release notes |

## Security and Status

zkDTVM is in alpha and provides succinct verifiable execution without witness hiding. Its soundness model targets 128-bit classical security across all proof stages; parameters and results are documented in the [Security Analysis](docs/security.md).

> [!WARNING]
> zkDTVM's circuits, prover, and verifiers have not undergone a formal third-party security audit. It is intended for research and evaluation; **do not use zkDTVM in production**.

## RV64 compatibility

Execution and proving require little-endian RV64IM executables. Rebuild guests with the bundled `riscv64im-antchain-zkvm-elf` target and derive a fresh trusted `SealKey` for each ELF and output hash. See [address and proof boundaries](docs/architecture.md#rv64-boundaries).

## Release guest identity

Package the committed sources from a trusted checkout. The script prints the Git tree ID of the files selected for distribution. Keep this ID with the trusted release manifest. The archive includes lockfiles and license notices. Cargo fetches [WHIR](https://github.com/AntChainOpenLabs/whir-pcs) and [guest patches](https://github.com/AntChainOpenLabs/zkDTVM-patches) at the Git commits recorded in the corresponding lockfiles.

```bash
OUT=$(mktemp -d)
RELEASE_TREE=$(bash scripts/release-source.sh "$OUT/zkdtvm.tar")
mkdir "$OUT/source"
tar xf "$OUT/zkdtvm.tar" -C "$OUT/source"
cd "$OUT/source"
cargo build --release --locked -p zkdtvm-cli
export PATH="$PWD/target/release:$PATH"
zkdtvm setup
```

Use Python 3.11+ or Python 3.10 with `tomli` or `toml`. The build creates ten guest ELFs with their build records and a separate manifest. Keep the output paths unused. For the proof checks below, prepare the [native translator](docs/user-guide.md#linux-x86-64-aot-translator-rv64tox86) on Linux x86-64 and install Node.js 24.

```bash
python3 scripts/release-guests.py build "$OUT/guests" "$OUT/release.json" --tree "$RELEASE_TREE"
python3 scripts/release-guests.py verify "$OUT/guests" "$OUT/release.json" --tree "$RELEASE_TREE"
export ZKDTVM_PREBUILT_ELF_DIR="$OUT/guests"
cargo xtask seal-modes
cargo xtask verify-wasm
```

To build the CUDA execution and proving image, run `docker build .` from the extracted source root. Build guest ELFs with the host tools before running the image.

Keep the manifest in a trusted channel independent of the guest binaries. Verification checks the operator-supplied tree ID, guest ABI, lockfiles, target, toolchains, build flags, and Seal AIR catalog against the manifest. For each guest it also checks the full ELF digest, output hash, and independently derived `SealKey`. The development prebuilt loader checks only the file name and ELF magic.

The manual release workflow runs on a protected ref with trusted Linux x86-64 runners in the release environment. The `large-memory` runner needs enough host memory for recursive proving, Clang 14, Node.js, and the host build tools. The `dual-cuda` runner needs two available GPUs and the CUDA toolkit. Both jobs must pass before release. Pull requests run on hosted runners.

## Future Work

### Keccak Across the Proof Stack

The proof stack currently uses BLAKE3-256. Following the Ethereum Foundation's [recommendation on Keccak](https://blog.ethereum.org/2026/11/24/pqai-1), we plan to move commitments, transcripts and in-circuit hashing to Keccak.

### Formal Verification and Audit

Today, zkDTVM's correctness rests on tests, end-to-end proof verification, and the `soundcalc` model. None of these proves that the constraints themselves are right. We plan to:

- formally verify in Lean that each execution chip constrains exactly the RISC-V semantics it claims, against a formal ISA model, so that only correct executions can be proved and every correct execution can be;
- formally verify the recursion circuits and the standalone verifier against the protocol specification, including the lookup and modular-wraparound bounds;
- commission an independent third-party audit of the circuits, prover, verifiers, and security analysis.

Together, these are the prerequisites for recommending zkDTVM for production use.

### Zero Knowledge

zkDTVM currently targets succinct verifiable computation: a Seal proves that a program ran correctly, but it is not designed to hide the program's private inputs or intermediate state. We plan to add witness hiding so that zkDTVM can also serve privacy-preserving applications.

## Acknowledgments

- **[Plonky3](https://github.com/Plonky3/Plonky3)**: foundational finite-field and polynomial IOP toolkit; the KoalaBear field implementation used by zkDTVM is adapted from it.
- **[RISC Zero](https://github.com/risc0/risc0)**: pioneered the Rust-to-RISC-V zkVM target and guest runtime model, with adapted guest components used in zkDTVM.
- **[Valida](https://github.com/valida-xyz/valida)**: inspiration for the cross-table lookup interface and column-layout pattern, including the adapted `AlignedBorrow` derive macro.
- **[SP1](https://github.com/succinctlabs/sp1)**: inspiration for parts of the RISC-V and precompile chip designs, with adapted guest interface and precompile conventions.
- **[soundcalc](https://github.com/ethereum/soundcalc)**: the Ethereum Foundation's soundness calculator used for zkDTVM's security analysis.

Adapted third-party code keeps its original copyright and license notices in the corresponding source files.

## License

Unless otherwise noted, zkDTVM is dual-licensed under either [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option. Third-party code keeps its original copyright notices and license terms.

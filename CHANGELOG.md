# Changelog

## 1.1.0-alpha — 2026-12-24

### Migrating from 1.0.0-alpha

- Guest execution and proving now target **RV64IM** with the LP64 ABI. Rebuild RV32 guests as little-endian ELF64 executables using the bundled `riscv64im-antchain-zkvm-elf` target. Review any assumptions about pointer and `usize` widths.
- Build the guest, CLI and SDK from the same tag. Derive a fresh trusted `SealKey` for each rebuilt ELF and output hash, and update the keys pinned by verifiers. See the [Quick Start](README.md#quick-start).
- On Linux x86-64, replace `rv2x86` with [`rv64tox86`](docs/user-guide.md#linux-x86-64-aot-translator-rv64tox86) for ahead-of-time execution.

### Execution and proving

- Add BLAKE2F compression through `syscall_blake2b_rounds` with CPU and CUDA proving support.
- Route Keccak permutations through the RV64 precompile with the updated `sha3` 0.10.8 guest patch.
- Adapt CUDA proving to available host memory and device workspace capacity.

### Builds and verification

- Add [release scripts](README.md#release-guest-identity) to archive the source tree and verify ten guest builds against a separately retained manifest.
- Select memory wrappers from the guest being built, so another workspace member can enable `memory-precompiles` without breaking the selected guest's link.
- Accept space- or comma-separated feature and Rust flag lists in the CLI. Make `--warning-level minimal` suppress compiler warnings while preserving errors.
- Accept key filenames beginning with `0x` or `zkdt:` in both verification tools. Complete key literals still take precedence over filenames.
- Build the standalone verifier separately from the prover and honor external `CARGO_TARGET_DIR` paths in release and test instructions.
- Raise the Tendermint guest's minimum `time` version to 0.3.47 and lock it to 0.3.55.

## 1.0.0-alpha

Initial public release.

- `RV32IM` verifiable virtual machine (`1.0.0-alpha`: succinct verifiable execution without witness hiding; not yet audited by a third party) over KoalaBear with degree-5 extension challenges. The `Hart → Bridge → Fold → Apex → Seal` PCS commitments, Fiat–Shamir transcripts, and recursive verification use BLAKE3-256 without Poseidon. Guests have Keccak-256 and SHA-256 precompiles. Public output uses `OutputHash::Sha256` by default and supports `OutputHash::Blake3`.
- Chip-family streaming proving (`Hart`) with asymmetric recursion (`Bridge → [Fold* → Apex] → Seal`): Compact WHIR in inner stages, Stacked WHIR with LogUp-GKR in the terminal Seal.
- Four automatically selected terminal modes (`Direct`, `Single`, `Pair`, `Multi`) with a 300,000 B bare Seal wire limit and an Ethereum target of at most 285,000 B. The SDK provides a small-guest regression for all four modes.
- A single 32-byte `SealKey` per guest program, binding the ELF, the output hash, and all terminal modes.
- `no_std + alloc` Seal verifier with an embedded AIR catalog, a standalone native verifier (`zkdtvm-verify`), and a zero-import WebAssembly verifier.
- Rust SDK (`zkdtvm`) with CPU and 1–2 GPU CUDA proving, receipts, and key derivation.
- `zkdtvm` CLI for guest toolchain setup, deterministic guest builds, key derivation, execution, proving, and verification.
- Guest SDK (`zkdtvm-guest`) with the Guest ABI, 60 syscalls (7 core and 53 precompiles), and 10 host witness oracles.
- `rv2x86` ahead-of-time execution on Linux x86-64.
- Exported protocol parameters and a reproducible `soundcalc` soundness calculation.

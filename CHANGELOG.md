# Changelog

## Unreleased

- Move guest execution and proving to RV64IM/LP64 and use `rv64tox86` for ahead-of-time execution on Linux x86-64.
- Add a BLAKE2F compression precompile for RV64 Guests with CPU and CUDA proving paths.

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

# zkdtvm

The zkDTVM Rust SDK: verify Seal proofs anywhere, and optionally execute and prove RV32IM guest programs on CPU or CUDA GPUs.

The SDK is synchronous and `#![forbid(unsafe_code)]`. With default features it is `no_std + alloc` and only verifies proofs.

| Feature | Adds |
| --- | --- |
| *(default)* | `Verifier`, `SealKey`, `Receipt`, `VerifiedSeal`, `OutputHash`, `SealMode`, `VerifyError`, `Input`, `include_elf!` |
| `std` | `verify_seal`, `verify_receipt`, `ProveError`, `ProverError`, and a cached AIR catalog |
| `codec` | `Input::write<T: Serialize>` via `bincode` (implies `std`) |
| `cpu` | `execute`, `derive_seal_key`, `CpuConfig`, `Prover::cpu`, `App`, `ExecutionReport` (implies `std`) |
| `cuda` | `GpuConfig` and `Prover::cuda` for 1 or 2 local NVIDIA GPUs (implies `cpu`) |

## Verify a Seal

```rust,ignore
use zkdtvm::{SealKey, Verifier};

let key: SealKey = trusted_key_text.parse()?; // `zkdt:<64-hex>`, `0x<64-hex>`, or 64 hex digits
let verified = Verifier::new()?.verify_seal(&key, seal_bytes, Some(expected_public))?;
assert_eq!(verified.exit_code, 0);
```

## Prove

```rust,ignore
use zkdtvm::{derive_seal_key, CpuConfig, Input, OutputHash, Prover, Verifier};

let trusted_key = derive_seal_key(elf, OutputHash::Sha256)?;
let app = Prover::cpu(CpuConfig::default())?.prepare(elf, OutputHash::Sha256)?;

let mut input = Input::new();
input.write_u32(42);
let receipt = app.prove(input)?;
Verifier::new()?.verify_receipt(&trusted_key, &receipt)?;
```

Proving on Linux x86-64 requires the `rv2x86` translator. Always obtain the `SealKey` from an independent trusted build of the ELF. See the [User Guide](../../docs/user-guide.md) and the [Security Policy](../../SECURITY.md).

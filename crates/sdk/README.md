# zkdtvm

The zkDTVM Rust SDK verifies Seal proofs. Optional features enable RV64IM guest execution and proving on CPUs or CUDA GPUs.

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

For an encoded Receipt, `Verifier::new()?.verify_receipt_bytes(&key, receipt_bytes)?` returns `(verified, public)`. The public bytes borrow the input buffer. Compare them with the expected application output before using them.

## Prove with `cpu`

```rust,ignore
use zkdtvm::{derive_seal_key, CpuConfig, Input, OutputHash, Prover, Verifier};

let trusted_key = derive_seal_key(elf, OutputHash::Sha256)?;
let app = Prover::cpu(CpuConfig::new(64)?)?.prepare(elf, OutputHash::Sha256)?;

let mut input = Input::new();
input.write_u32(42);
let receipt = app.prove(input)?;
Verifier::new()?.verify_receipt(&trusted_key, &receipt)?;
assert_eq!(receipt.public_bytes(), expected_public);
```

On Linux x86-64, the SDK uses `rv64tox86` and `gcc` to prepare guests for CPU and GPU proving. Loading native libraries requires BMI2. The default budget rounds down to GiB. Linux uses `MemAvailable` capped by readable cgroup v2 headroom for the process and its ancestors. macOS uses total physical memory (`hw.memsize`) regardless of current usage. `CpuConfig::default().try_memory_gb()?` reports the detected budget without guaranteeing allocation. `memory_gb()` returns zero if detection fails. On busy or shared hosts, use `Prover::cpu(CpuConfig::new(gib)?)?` with the GiB available for proving. The CLI uses automatic detection.

`execute` reports the actual guest commitment and takes no extra prover budget. Check expected bytes independently. Always obtain the `SealKey` from an independent trusted build of the ELF. See the [User Guide](../../docs/user-guide.md) and the [Security Policy](../../SECURITY.md).

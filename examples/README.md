# Examples

Run the host commands from the repository root.

| Example | What it demonstrates |
| --- | --- |
| [Fibonacci](fibonacci/README.md) | Interpreter and AOT execution, CPU and CUDA Seal proving, and receipt verification |
| [Batch settlement](batch-settlement/README.md) | Wide arithmetic, SHA-256 and Keccak precompiles, and confirmation against an independent host result |
| [Tendermint](tendermint/README.md) | Proving an offline light-client update against a supplied checkpoint |
| [SDK workflows](sdk-workflows/README.md) | Proving a caller-supplied ELF and verifying saved artifacts against a trusted Seal key |

For Fibonacci, batch settlement, and Tendermint, build the guest as described in its README. Their hosts use the ELF in the example's `elf/` directory by default and accept `--elf <PATH>`. In the SDK workflows, `local_gpu` takes the ELF, input, and receipt paths as positional arguments. `verify_receipt` takes the trusted key and receipt paths.

Linux x86-64 proof preparation uses `rv64tox86` and GCC. The CUDA examples also require a compatible NVIDIA GPU and CUDA toolkit. [User guide](../docs/user-guide.md) · [Translator build instructions](../crates/runtime/aot/README.md#build-and-install)

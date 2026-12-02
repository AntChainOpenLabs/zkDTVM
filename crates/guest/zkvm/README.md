# zkdtvm-guest

RV32IM guest entrypoint, allocator, host I/O, `HINT_ORACLE` client, and cryptographic precompile bindings for zkDTVM guest programs.

## Usage

Define a guest entrypoint with `zkdtvm_guest::entrypoint!(main)`, read inputs via `zkdtvm_guest::io::read_vec` / `read`, and commit public outputs via `zkdtvm_guest::io::commit_slice` / `commit`.

Build guest ELFs with [`zkdtvm-build`](../../tooling/build/README.md) or `zkdtvm build`. See the repository [User Guide](../../../docs/user-guide.md) for details.

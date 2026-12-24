# zkdtvm-guest

RV64IM guest entrypoint, allocator, host I/O, `HINT_ORACLE` client, and cryptographic precompile bindings for zkDTVM guest programs.

## Usage

Define a guest entrypoint with `zkdtvm_guest::entrypoint!(main)`. Use `zkdtvm_guest::io::read_vec` and `zkdtvm_guest::io::commit_slice` for raw bytes. Enable the `codec` feature on `zkdtvm-guest` to use the typed `io::read` and `io::commit` functions.

The macro exports a C ABI `main`. ECALL validates all 64 bits of `t0`. Zero-extend the u32 selector, keep bits 9–15 clear and use an immediate in bits 16–31 only where defined. Pass zero in reserved argument slots. `syscall_blake2b_rounds` performs BLAKE2F compression. Callers handle message framing and finalization.

Each raw `DEBUG_WRITE` must carry valid UTF-8. Send each cycle command such as `cycle-tracker-start: work` in a single call. The standard I/O adapter assembles split characters separately for stdout and stderr before merging diagnostics. It replaces invalid sequences and unfinished characters at exit with U+FFFD. Flush buffered stdout explicitly before returning, especially after `print!`. A panic can forward only the text supplied by the runtime. Diagnostics never commit public bytes.

With `memory-precompiles`, the linker wrappers accelerate copies of at least 32 bytes when the two addresses differ modulo four. They accelerate fills of at least 64 bytes when the fill byte is zero. Other calls use the ordinary routines. Direct ECALLs follow their own length and memory contracts.

Build guest ELFs with [`zkdtvm-build`](../../tooling/build/README.md) or `zkdtvm build`. See the repository [User Guide](../../../docs/user-guide.md) for details.

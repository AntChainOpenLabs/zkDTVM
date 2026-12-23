use anyhow::Result;
use aot::runner::rv64::Program;
use batch_settlement_host::fixture;
use rv64::execution::{RunOutcome, RunRequest};
use rv64_vm::{syscalls::SyscallCode, ExecutionConfig};
use tendermint_types::{UpdateInput, UpdateOutput};
use zkdtvm::{execute, ExecutionReport, Input, OutputHash};
use zkdtvm_e2e::{guest_image, Guest, EXPECTED_BLAKE2B_ABC};

#[path = "support/keccak.rs"]
mod keccak;
use keccak::reference_keccak;

#[derive(Clone, Copy)]
enum Observe {
    Boundaries,
    Memory { wrapped: bool },
    Permutations(u32),
}

struct Execution {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    cache: tempfile::TempDir,
}

impl Execution {
    fn new() -> Result<Self> {
        Ok(Self {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            cache: tempfile::tempdir()?,
        })
    }

    fn execute_windows(&self, elf: &[u8], input: Input, observe: Observe) -> Result<RunOutcome> {
        const LOG_CAPACITY: usize = 12;

        let (image, cells) = guest_image(elf)?;
        let run = |runner: Program, portable: bool| -> Result<RunOutcome> {
            let request = RunRequest { input: input.clone().into_frames(), ..Default::default() };
            let mut end = None;
            let mut windows = 0;
            let mut memory = Vec::new();
            let mut permutations = Vec::new();
            let (outcome, _) = runner
                .execute(request, ExecutionConfig::default(), |window| {
                    if let Some(previous) = end {
                        assert_eq!(previous, window.start);
                    } else {
                        assert_eq!(window.start.step, 1);
                    }
                    assert!(window.end.step > window.start.step);
                    end = Some(window.end);
                    windows += 1;
                    if !matches!(observe, Observe::Boundaries) {
                        for call in window.calls.headers {
                            let (code, imm) = SyscallCode::decode(call.selector.into()).unwrap();
                            match (observe, code) {
                                (Observe::Memory { .. }, SyscallCode::MEMCPY_STREAM_IMM) => {
                                    memory.push((
                                        call.args[0],
                                        Some(call.args[1]),
                                        u64::from(imm) + 1,
                                    ));
                                }
                                (Observe::Memory { .. }, SyscallCode::MEMSET_ZERO) => {
                                    memory.push((call.args[0], None, call.args[1]));
                                }
                                (Observe::Permutations(_), SyscallCode::KECCAK_PERMUTE) => {
                                    permutations.push(windows)
                                }
                                _ => {}
                            }
                        }
                    }
                    Ok(())
                })
                .map_err(anyhow::Error::msg)?;
            assert_eq!(u64::from(end.unwrap().step - 1), outcome.cycles);
            match observe {
                Observe::Memory { wrapped } => {
                    // The direct seven-byte copy and two-byte fill precede the linked calls.
                    assert!(memory.windows(2).any(|pair| {
                        let (dst, Some(_), 7) = pair[0] else { return false };
                        pair[1] == (dst + 3, None, 2)
                    }));
                    let found = memory.windows(5).any(|calls| {
                        let (d, Some(s), 256) = calls[0] else { return false };
                        d == s + 277
                            && calls[1..]
                                == [
                                    (d + 256, Some(s + 256), 17),
                                    (d + 18, Some(d + 17), 256),
                                    (d + 1, Some(d), 17),
                                    (d + 1, None, 256),
                                ]
                    });
                    assert_eq!(found, wrapped, "{memory:?}");
                }
                Observe::Permutations(n) => {
                    assert_eq!(permutations.len(), n as usize);
                    if portable {
                        assert!(windows >= 2);
                        if n == 65 {
                            assert_ne!(permutations[31], permutations[32]);
                        }
                    }
                }
                Observe::Boundaries => {}
            }
            Ok(outcome)
        };
        // Small windows also exercise handoffs in short guests.
        let portable = run(Program::portable(image.clone(), cells.clone(), LOG_CAPACITY), true)?;
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let runner =
                Program::prepare(image, OutputHash::Sha256.digest(elf), &cells, self.cache.path())
                    .map_err(anyhow::Error::msg)?;
            assert_eq!(run(runner, false)?, portable);
        }
        Ok(portable)
    }

    fn execute_case(&self, guest: Guest, input: Input, expected: &[u8]) -> Result<ExecutionReport> {
        let hash = match guest {
            Guest::MinimalBlake3 => OutputHash::Blake3,
            _ => OutputHash::Sha256,
        };
        self.execute_elf(guest.elf()?, input, expected, hash, Observe::Boundaries)
    }

    fn execute_elf(
        &self,
        elf: &[u8],
        input: Input,
        expected: &[u8],
        hash: OutputHash,
        observe: Observe,
    ) -> Result<ExecutionReport> {
        let report = execute(elf, input.clone())?;
        assert_eq!(report.exit_code, 0);
        assert!(report.cycles > 0);
        assert_eq!(report.public_output, expected);
        let outcome = self.execute_windows(elf, input, observe)?;
        assert_eq!(outcome.status.exit_code, report.exit_code);
        assert_eq!(outcome.cycles, report.cycles);
        assert_eq!(outcome.public_output, expected);
        let digest = hash.digest(expected);
        assert_eq!(report.committed_digest, digest);
        assert_eq!(outcome.committed_digest_bytes(), digest);
        Ok(report)
    }
}

fn word(value: u32) -> Input {
    Input::from_frames(vec![value.to_le_bytes().to_vec()])
}

#[test]
fn ordinary_guest_execution_and_precompiles() -> Result<()> {
    let run = Execution::new()?;
    let public = [55u32.to_le_bytes(), 89u32.to_le_bytes()].concat();
    run.execute_case(Guest::Minimal, Input::new(), &public)?;
    run.execute_case(Guest::MinimalBlake3, Input::new(), &public)?;
    run.execute_case(Guest::Rv64imIsa, word(0), &[])?;
    assert!(execute(Guest::Rv64imIsa.elf()?, word(1)).is_err());
    run.execute_case(Guest::Hash, word(0), &[])?;
    let keccak = run.execute_case(Guest::Hash, word(1), &[])?;
    assert_eq!(keccak.profile.syscall_counts[SyscallCode::KECCAK_PERMUTE], 2);
    let expected = keccak::expected_pair();
    run.execute_case(Guest::Hash, word(3), &expected)?;
    let blake2f = run.execute_case(Guest::Hash, word(4), &EXPECTED_BLAKE2B_ABC)?;
    assert_eq!(blake2f.profile.syscall_counts[SyscallCode::BLAKE2B_ROUNDS], 3);
    let bigint = run.execute_case(Guest::Bigint, word(7), &[])?;
    for code in [
        SyscallCode::UINT256_MUL,
        SyscallCode::U256XU2048_MUL,
        SyscallCode::UINT256_DIVREM,
        SyscallCode::STORE_U32_ZEXT256,
    ] {
        assert!(bigint.profile.syscall_counts[code] > 0);
    }
    let (compressed_bls, expected_bls) = zkdtvm_e2e::bls12381_decompress_fixture();
    let mut curves_input = word(63);
    curves_input.write_frame(compressed_bls);
    let curves = run.execute_case(Guest::Curves, curves_input, &expected_bls)?;
    assert!(curves.profile.syscall_counts[SyscallCode::SECP256K1_RECOVER] > 0);
    let patched = run.execute_case(Guest::PatchedCrates, Input::new(), &1u32.to_le_bytes())?;
    for code in [
        SyscallCode::KECCAK_PERMUTE,
        SyscallCode::BN254_FP_MUL,
        SyscallCode::SECP256K1_ADD,
        SyscallCode::SECP256R1_ADD,
    ] {
        assert!(patched.profile.syscall_counts[code] > 0, "missing {code:?}");
    }
    Ok(())
}

impl Execution {
    fn check_memory(&self, elf: &[u8], wrapped: bool) -> Result<()> {
        let bitmap = [2u32.to_le_bytes(), 12u32.to_le_bytes()].concat();
        let stream = [0xcc, 0, 0x62, 0x5b, 0, 0, 0x5b, 0x5b, 0xcc, 0xcc, 0xcc, 0xcc];
        let expected = [bitmap.as_slice(), &stream].concat();
        let memory = self.execute_elf(
            elf,
            word(3),
            &expected,
            OutputHash::Sha256,
            Observe::Memory { wrapped },
        )?;
        let counts = &memory.profile.syscall_counts;
        assert!(counts[SyscallCode::RLP_BRANCH_SCAN] > 0);
        assert!(counts[SyscallCode::REVERSE_COPY32] > 0);
        Ok(())
    }
}

#[test]
#[ignore = "requires ZKDTVM_TEST_WRAPPED_ELF built with memory-precompiles"]
fn wrapped_memory_routes_linked_symbols() -> Result<()> {
    let run = Execution::new()?;
    let wrapped = std::fs::read(
        std::env::var_os("ZKDTVM_TEST_WRAPPED_ELF").expect("missing ZKDTVM_TEST_WRAPPED_ELF"),
    )?;
    run.check_memory(Guest::IoAndWindows.elf()?, false)?;
    run.check_memory(&wrapped, true)
}

#[test]
fn frames_and_successive_windows_match_the_reference_output() -> Result<()> {
    let run = Execution::new()?;
    let public = bincode::serialize(&(7u32, 11u64, vec![1u8, 2, 3]))?;
    let mut input = word(0);
    input.write_frame(vec![]).write_frame(public.clone());
    run.execute_case(Guest::IoAndWindows, input, &public)?;
    run.check_memory(Guest::IoAndWindows.elf()?, false)?;
    run.execute_case(Guest::IoAndWindows, word(4), b"ok")?;

    let seed = 17u32;
    for (case, keccak_calls) in [(1, 1), (2, 65)] {
        let mut input = word(case);
        input.write_u32(seed);
        let mut state = [0u64; 25];
        state[0] = u64::from(seed) * 2;
        state[6] = 6;
        for call in 0..keccak_calls {
            if case == 2 {
                state[0] ^= u64::from(seed + call + 1);
            }
            reference_keccak(&mut state);
        }
        let expected = state
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .chain(seed.to_le_bytes())
            .collect::<Vec<_>>();
        let report = run.execute_elf(
            Guest::IoAndWindows.elf()?,
            input,
            &expected,
            OutputHash::Sha256,
            Observe::Permutations(keccak_calls),
        )?;
        assert_eq!(
            report.profile.syscall_counts[SyscallCode::KECCAK_PERMUTE],
            u64::from(keccak_calls)
        );
    }
    Ok(())
}

#[test]
fn settlement_executes_all_four_syscalls() -> Result<()> {
    let run = Execution::new()?;
    let (stdin, expected) = fixture();
    let output =
        run.execute_case(Guest::BatchSettlement, stdin, &bincode::serialize(&expected)?)?;
    for code in [
        SyscallCode::UINT256_MUL,
        SyscallCode::SHA_EXTEND,
        SyscallCode::SHA_COMPRESS,
        SyscallCode::KECCAK_PERMUTE,
    ] {
        assert!(output.profile.syscall_counts[code] > 0, "missing {code:?}");
    }
    Ok(())
}

#[test]
fn tendermint_accepts_update_and_rejects_mismatches() -> Result<()> {
    let run = Execution::new()?;
    let elf = Guest::Tendermint.elf()?;
    let fixture = include_bytes!("../../../examples/tendermint/fixtures/update.json");
    let expected: UpdateOutput = serde_json::from_slice(include_bytes!(
        "../../../examples/tendermint/fixtures/expected.json"
    ))?;
    let original: UpdateInput = serde_json::from_slice(fixture)?;
    let input = Input::from_frames(vec![fixture.to_vec()]);
    run.execute_case(Guest::Tendermint, input, &bincode::serialize(&expected)?)?;
    for mutation in 0..3 {
        let mut input = original.clone();
        match mutation {
            0 => input.target.header.app_hash = vec![0xff; 32].try_into().unwrap(),
            1 => input.trusted_next_validators = input.validators.clone(),
            _ => input.checkpoint.height += 1,
        }
        let frames = Input::from_frames(vec![serde_json::to_vec(&input)?]);
        assert!(execute(elf, frames).is_err(), "mutation {mutation} accepted");
    }
    Ok(())
}

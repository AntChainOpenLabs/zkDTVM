use anyhow::{anyhow, Result};
use batch_settlement_host::fixture;
use batch_settlement_types::BatchOutput;
use rv32::execution::RunRequest;
use rv32_vm::{syscalls::SyscallCode, ExecutionConfig, FastInterpreter, Image};
use tendermint_types::{UpdateInput, UpdateOutput};
use zkdtvm::{execute, Input};
use zkdtvm_e2e::Guest;

#[path = "../../../crates/proof/prover/tests/support/keccak_oracle.rs"]
mod keccak_oracle;
use keccak_oracle::reference_keccak;

fn execute_case(guest: Guest, input: Input, expected: &[u8]) -> Result<zkdtvm::ExecutionReport> {
    let elf = guest.elf()?;
    let report = execute(elf, input.clone())?;
    assert_eq!(report.exit_code, 0);
    assert!(report.cycles > 0);
    assert_eq!(report.public_output, expected);
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        let runner = aot::runner::WindowRunner::from_elf(elf).map_err(|error| anyhow!(error))?;
        let request =
            rv32::execution::RunRequest { input: input.into_frames(), ..Default::default() };
        let output = runner
            .run(request, rv32_vm::ExecutionConfig::default())
            .map_err(|error| anyhow!(error))?;
        assert_eq!(output.status.exit_code, report.exit_code);
        assert_eq!(output.cycles, report.cycles);
        assert_eq!(output.public_output, expected);
    }
    Ok(report)
}

fn word(value: u32) -> Input {
    Input::from_frames(vec![value.to_le_bytes().to_vec()])
}

fn keccak256(input: &[u8]) -> Vec<u8> {
    const RATE: usize = 136;
    let mut padded = input.to_vec();
    padded.push(1);
    padded.resize(padded.len().next_multiple_of(RATE), 0);
    *padded.last_mut().unwrap() |= 0x80;
    let mut state = [0u64; 25];
    for block in padded.chunks_exact(RATE) {
        for (lane, bytes) in state.iter_mut().zip(block.chunks_exact(8)) {
            *lane ^= u64::from_le_bytes(bytes.try_into().unwrap());
        }
        reference_keccak(&mut state);
    }
    state[..4].iter().flat_map(|lane| lane.to_le_bytes()).collect()
}

#[test]
fn ordinary_guest_execution_and_precompiles() -> Result<()> {
    let public = [55u32.to_le_bytes(), 89u32.to_le_bytes()].concat();
    execute_case(Guest::Minimal, Input::new(), &public)?;
    execute_case(Guest::Rv32imIsa, word(0), &[])?;
    assert!(execute(Guest::Rv32imIsa.elf()?, word(1)).is_err());
    execute_case(Guest::Hash, word(0), &[])?;
    let keccak = execute_case(Guest::Hash, word(1), &[])?;
    assert_eq!(keccak.profile.syscall_counts[rv32::syscalls::SyscallCode::KECCAK_PERMUTE], 2);
    let message: Vec<_> = (1..280).map(|i| i as u8).collect();
    let expected = [keccak256(&message[..15]), keccak256(&message)].concat();
    execute_case(Guest::Hash, word(3), &expected)?;
    let bigint = execute_case(Guest::Bigint, word(7), &[])?;
    for code in [
        rv32::syscalls::SyscallCode::UINT256_MUL,
        rv32::syscalls::SyscallCode::U256XU2048_MUL,
        rv32::syscalls::SyscallCode::UINT256_DIVREM,
        rv32::syscalls::SyscallCode::STORE_U32_ZEXT256,
    ] {
        assert!(bigint.profile.syscall_counts[code] > 0);
    }
    let (compressed_bls, expected_bls) = zkdtvm_e2e::bls12381_decompress_fixture();
    let mut curves_input = word(63);
    curves_input.write_frame(compressed_bls);
    let curves = execute_case(Guest::Curves, curves_input, &expected_bls)?;
    assert!(curves.profile.syscall_counts[rv32::syscalls::SyscallCode::SECP256K1_RECOVER] > 0);
    execute_case(Guest::PatchedCrates, Input::new(), &1u32.to_le_bytes())?;
    Ok(())
}

#[test]
fn frames_and_successive_windows_match_the_reference_output() -> Result<()> {
    let public = bincode::serialize(&(7u32, 11u64, vec![1u8, 2, 3]))?;
    let mut input = word(0);
    input.write_frame(vec![]).write_frame(public.clone());
    execute_case(Guest::IoAndWindows, input, &public)?;
    let bitmap = [2u32.to_le_bytes(), 12u32.to_le_bytes()].concat();
    let stream = [0xcc, 0, 0x62, 0x5b, 0, 0, 0x5b, 0x5b, 0xcc, 0xcc, 0xcc, 0xcc];
    let memory =
        execute_case(Guest::IoAndWindows, word(3), &[bitmap.as_slice(), &stream].concat())?;
    assert!(memory.profile.syscall_counts[SyscallCode::RLP_BRANCH_SCAN] > 0);
    assert!(memory.profile.syscall_counts[SyscallCode::REVERSE_COPY32] > 0);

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
        let report = execute_case(Guest::IoAndWindows, input, &expected)?;
        assert_eq!(
            report.profile.syscall_counts[rv32::syscalls::SyscallCode::KECCAK_PERMUTE],
            u64::from(keccak_calls)
        );
    }
    Ok(())
}

#[test]
fn settlement_executes_all_four_syscalls() {
    let elf = Guest::BatchSettlement.elf().unwrap();
    let (stdin, expected) = fixture();
    let request = RunRequest { input: stdin.into_frames(), policy: Default::default() };
    let session = FastInterpreter::new(
        Image::from_elf_bytes(elf).unwrap(),
        request,
        ExecutionConfig::default(),
    );
    let (output, report) = session.run().unwrap();
    assert_eq!(bincode::deserialize::<BatchOutput>(&output.public_output).unwrap(), expected);
    for code in [
        SyscallCode::UINT256_MUL,
        SyscallCode::SHA_EXTEND,
        SyscallCode::SHA_COMPRESS,
        SyscallCode::KECCAK_PERMUTE,
    ] {
        assert!(report.syscall_counts[code] > 0, "missing {code:?}");
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[test]
fn settlement_matches_fixed_window() {
    use aot::runner::WindowRunner;

    let elf = Guest::BatchSettlement.elf().unwrap();
    let (stdin, expected) = fixture();
    let simulated = zkdtvm::execute(elf, stdin.clone()).unwrap();
    let run = WindowRunner::from_elf(elf)
        .unwrap()
        .run(
            RunRequest { input: stdin.into_frames(), policy: Default::default() },
            ExecutionConfig::default(),
        )
        .unwrap();
    assert_eq!(run.public_output, simulated.public_output);
    assert_eq!(run.cycles, simulated.cycles);
    assert_eq!(bincode::deserialize::<BatchOutput>(&run.public_output).unwrap(), expected);
}

#[test]
fn tendermint_accepts_update_and_rejects_mismatches() -> Result<()> {
    let elf = Guest::Tendermint.elf()?;
    let fixture = include_bytes!("../../../examples/tendermint/fixtures/update.json");
    let expected: UpdateOutput = serde_json::from_slice(include_bytes!(
        "../../../examples/tendermint/fixtures/expected.json"
    ))?;
    let original: UpdateInput = serde_json::from_slice(fixture)?;
    let input = Input::from_frames(vec![fixture.to_vec()]);
    execute_case(Guest::Tendermint, input, &bincode::serialize(&expected)?)?;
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

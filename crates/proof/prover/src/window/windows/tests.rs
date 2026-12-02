//! Exercise the actual portable capture, precompile projection and RAM replay.

use std::sync::Arc;

use super::{
    replay_windows, CpuStepRecord, MaybeUninit, ProjectedCall, RamEffectRecord, WindowBoundary,
};
use rv32::{
    execution::{RunOutcome, RunRequest, RunStatus},
    native_record::WriteKind,
};
use rv32_vm::{syscalls::SyscallCode, ExecutionConfig, FastInterpreter, Image};
use sha2::{Digest, Sha256};

#[path = "../../../tests/support/keccak_oracle.rs"]
mod keccak_oracle;
use keccak_oracle::reference_keccak;

struct ReplayedWindow {
    end: WindowBoundary,
    cpu: Vec<CpuStepRecord>,
    calls: Vec<ProjectedCall>,
    words: Vec<u32>,
    ram: Vec<(u32, RamEffectRecord)>,
}

impl ReplayedWindow {
    fn first_effect(&self, address: u32) -> Option<RamEffectRecord> {
        self.ram.iter().find_map(|&(a, effect)| (a == address).then_some(effect))
    }

    fn last_effect(&self, address: u32) -> Option<RamEffectRecord> {
        self.ram.iter().rev().find_map(|&(a, effect)| (a == address).then_some(effect))
    }
}

fn replay_fixture(
    image: Image,
    request: RunRequest,
    log: usize,
) -> (RunOutcome, Vec<ReplayedWindow>) {
    let rom = crate::window::Program::from_image(&image);
    let runner = aot::runner::WindowRunner::portable(Arc::new(image), log);
    let mut windows = Vec::new();
    let (outcome, _) = runner
        .capture::<rv32_vm::WitnessCapture, _>(request, ExecutionConfig::default(), |window| {
            let end = window.end;
            let mut cpu = vec![MaybeUninit::uninit(); window.counts.cpu_rows as usize];
            let (effects, ram) =
                replay_windows(vec![window], &mut cpu, &rom.rom_records, rom.pc_base, &None)?;
            let ram = ram
                .buckets
                .into_iter()
                .enumerate()
                .flat_map(|(bucket, records)| {
                    records.into_iter().map(move |record| (record.address(bucket), record))
                })
                .collect();
            // Successful Replay::write initialized every reserved CPU record.
            let cpu = cpu.into_iter().map(|row| unsafe { row.assume_init() }).collect();
            let super::Calls { headers: calls, words, .. } =
                effects.calls.into_iter().next().unwrap();
            windows.push(ReplayedWindow { end, cpu, calls, words, ram });
            Ok(())
        })
        .unwrap();
    (outcome, windows)
}

#[test]
fn bounded_replay_preserves_hint_imports_and_cross_window_predecessors() {
    use rv32_vm::{Inst, Opcode};
    let add = |register, value| Inst::new(Opcode::ADD, register, 0, value, false, true);
    let ecall = || Inst::new(Opcode::ECALL, 5, 10, 11, false, false);
    let mut operations = Vec::new();
    let call = |ops: &mut Vec<_>, code: SyscallCode, a, b| {
        ops.extend([add(5, code as u32), add(10, a), add(11, b), ecall()])
    };
    call(&mut operations, SyscallCode::HINT_LEN, 0, 0);
    call(&mut operations, SyscallCode::HINT_LEN, 0, 0);
    call(&mut operations, SyscallCode::HINT_READ, 0x200, 0);
    call(&mut operations, SyscallCode::HINT_LEN, 0, 0);
    call(&mut operations, SyscallCode::HINT_LEN, 0, 0);
    call(&mut operations, SyscallCode::HINT_READ, 0x200, 5);
    operations.extend([
        add(10, 0x200),
        Inst::new(Opcode::LW, 7, 10, 0, false, true),
        add(10, 0x300),
        add(20, 99),
        Inst::new(Opcode::SW, 20, 10, 0, false, true),
    ]);
    operations.extend((0..60).map(|_| Inst::new(Opcode::ADD, 9, 9, 1, false, true)));
    call(&mut operations, SyscallCode::HINT_READ, 0x400, 3);
    operations.push(Inst::new(Opcode::LW, 8, 10, 0, false, true));
    operations.push(Inst::new(Opcode::LW, 9, 0, 0x300, false, true));
    operations.extend((0..60).map(|_| Inst::new(Opcode::ADD, 9, 9, 1, false, true)));
    operations.push(Inst::new(Opcode::LW, 8, 10, 0, false, true));
    operations.push(Inst::new(Opcode::LW, 9, 0, 0x300, false, true));
    call(&mut operations, SyscallCode::HINT_LEN, 0, 0);
    call(&mut operations, SyscallCode::HINT_LEN, 0, 0);
    call(&mut operations, SyscallCode::COMMIT, 0, 1);
    call(&mut operations, SyscallCode::COMMIT, 0, 2);
    call(&mut operations, SyscallCode::HALT, 0, 0);
    let base = 0x0020_1000;
    let image = Arc::new(Image::new(operations, base, base));
    let runner = aot::runner::WindowRunner::portable(image, 7);
    let request = RunRequest {
        input: vec![vec![], vec![1, 2, 3, 4, 5], vec![8, 9, 10]],
        ..Default::default()
    };
    let mut windows = Vec::new();
    let (outcome, _) = runner
        .capture::<rv32_vm::SnapshotCapture, _>(request, ExecutionConfig::default(), |window| {
            windows.push(window);
            Ok(())
        })
        .unwrap();
    assert_eq!(outcome.status, RunStatus { exit_code: 0 });
    assert_eq!(outcome.committed_digest, [2, 0, 0, 0, 0, 0, 0, 0]);
    assert_eq!(windows[0].start.step, 1);
    assert!(windows.len() >= 3);
    for pair in windows.windows(2) {
        assert_eq!(pair[0].end.step, pair[1].start.step);
        assert_eq!(pair[0].end.registers, pair[1].start.registers);
    }
    let calls = windows.iter().flat_map(|window| {
        assert!(window.end.step - window.start.step <= 64);
        window.calls.iter().inspect(move |call| {
            assert!((window.start.step..window.end.step).contains(&call.header.guest_step));
        })
    });
    let lengths = calls
        .clone()
        .filter(|call| call.header.code == SyscallCode::HINT_LEN)
        .map(|call| call.header.returned)
        .collect::<Vec<_>>();
    assert_eq!(lengths, [0, 0, 5, 5, u32::MAX, u32::MAX]);
    let imports = calls
        .filter_map(|call| call.import.as_ref())
        .map(|import| (import.pointer, import.bytes.to_vec()))
        .collect::<Vec<_>>();
    assert_eq!(imports, [(0x200, vec![]), (0x200, vec![1, 2, 3, 4, 5]), (0x400, vec![8, 9, 10])]);
    assert_eq!(windows.iter().filter(|window| window.old_words.contains(&99)).count(), 2);
}

const REPLAY_LOG: usize = 10;

fn keccak_image(calls: u32, digest: &[u32; 8]) -> Image {
    use rv32_vm::{Inst, Opcode};

    const WINDOW: usize = 1 << (REPLAY_LOG - 1);
    const STATE: u32 = 0x4000;
    const REMOTE: u32 = 0x5000;
    const HINT: u32 = 0x6000;
    let add = |register, value| Inst::new(Opcode::ADD, register, 0, value, false, true);
    let call = |ops: &mut Vec<_>, code: SyscallCode, a, b| {
        ops.extend([
            add(5, code as u32),
            add(10, a),
            add(11, b),
            Inst::new(Opcode::ECALL, 5, 10, 11, false, false),
        ]);
    };
    let read = |register, address| Inst::new(Opcode::LW, register, 0, address, false, true);
    let write = |register, address| Inst::new(Opcode::SW, register, 0, address, false, true);
    let mut ops = Vec::new();
    call(&mut ops, SyscallCode::HINT_READ, HINT, 4);
    ops.extend([
        read(6, HINT),
        write(6, STATE),
        write(6, REMOTE),
        Inst::new(Opcode::SB, 6, 0, REMOTE, false, true),
    ]);
    for word in 1..50 {
        ops.push(add(7, if word == 12 { 3 } else { 0 }));
        ops.push(write(7, STATE + 4 * word));
    }
    call(&mut ops, SyscallCode::BLS12381_FP2_ADD, STATE, STATE);
    let padding = add(0, 0);
    if calls == 1 {
        assert!(ops.len() < WINDOW);
        ops.resize(WINDOW, padding);
    }
    for index in 0..calls {
        if index == 32 {
            assert!(ops.len() < WINDOW);
            ops.resize(WINDOW, padding);
        }
        if calls > 1 {
            ops.extend([
                read(7, STATE),
                Inst::new(Opcode::ADD, 8, 6, index + 1, false, true),
                Inst::new(Opcode::XOR, 7, 7, 8, false, false),
                write(7, STATE),
            ]);
        }
        call(&mut ops, SyscallCode::KECCAK_PERMUTE, STATE, 0);
    }
    assert!(ops.len() < 2 * WINDOW);
    ops.resize(2 * WINDOW, padding);
    ops.extend((0..50).map(|word| read(7, STATE + 4 * word)));
    ops.push(read(7, REMOTE));
    call(&mut ops, SyscallCode::PUBLIC_WRITE, STATE, 200);
    call(&mut ops, SyscallCode::PUBLIC_WRITE, REMOTE, 4);
    for (index, &word) in digest.iter().enumerate() {
        call(&mut ops, SyscallCode::COMMIT, index as u32, word);
    }
    call(&mut ops, SyscallCode::HALT, 0, 0);
    Image::new(ops, 0x0020_1000, 0x0020_1000)
}

fn digest_words(bytes: &[u8]) -> [u32; 8] {
    let digest = Sha256::digest(bytes);
    std::array::from_fn(|i| u32::from_le_bytes(digest[4 * i..4 * i + 4].try_into().unwrap()))
}

#[test]
fn halting_image_links_adjacent_and_remote_window_ram_effects() {
    let seed = 17u32;
    let input = || RunRequest { input: vec![seed.to_le_bytes().to_vec()], ..RunRequest::default() };
    let mut expected_state = [0u64; 25];
    expected_state[0] = 2 * u64::from(seed);
    expected_state[6] = 6;
    reference_keccak(&mut expected_state);
    let expected = expected_state
        .iter()
        .flat_map(|w| w.to_le_bytes())
        .chain(seed.to_le_bytes())
        .collect::<Vec<_>>();
    let expected_digest = digest_words(&expected);
    let image = keccak_image(1, &expected_digest);
    let (outcome, _) =
        FastInterpreter::new(image.clone(), input(), ExecutionConfig::default()).run().unwrap();
    assert_eq!(outcome.status, RunStatus { exit_code: 0 });
    assert_eq!(outcome.public_output, expected);
    assert_eq!(outcome.committed_digest, expected_digest);

    let image_words = image.memory_image.clone();
    let (replayed, windows) = replay_fixture(image, input(), REPLAY_LOG);
    assert_eq!(replayed.public_output, expected);
    assert_eq!(replayed.committed_digest, expected_digest);
    let [first, middle, last] = windows.as_slice() else { panic!("three replay windows") };
    let mut step = 1;
    for window in &windows {
        step += window.cpu.iter().filter(|row| row.advances_step()).count() as u32;
        assert_eq!(window.end.step, step);
    }
    let fp2 =
        first.calls.iter().find(|call| call.header.code == SyscallCode::BLS12381_FP2_ADD).unwrap();
    assert_eq!(fp2.header.arg0, fp2.header.arg1);
    let keccak =
        middle.calls.iter().find(|call| call.header.code == SyscallCode::KECCAK_PERMUTE).unwrap();
    let address = keccak.header.arg0;
    assert_eq!(fp2.header.arg0, address);
    let event = keccak.precompile(&middle.words).unwrap();
    let expected_after = rv32_vm::syscalls::sponge::state_words(&expected_state);
    assert_eq!(&event.words[50..], &expected_after);
    for i in 0..50 {
        let address = address + 4 * i as u32;
        let before = first.last_effect(address).unwrap();
        let during = middle.first_effect(address).unwrap();
        let after = last.first_effect(address).unwrap();
        assert_eq!(before.after(), during.before());
        assert_eq!(middle.last_effect(address).unwrap().after(), after.before());
    }

    let mut last_write = std::collections::BTreeMap::new();
    first
        .ram
        .iter()
        .find_map(|&(address, effect)| {
            if effect.write_kind() == WriteKind::Read {
                return None;
            }
            let previous = last_write.insert(address, effect);
            if effect.before() != seed
                || effect.after() != seed
                || !previous.is_some_and(|old: RamEffectRecord| old.after() == seed)
            {
                return None;
            }
            let read = last.first_effect(address)?;
            (middle.first_effect(address).is_none()
                && read.write_kind() == WriteKind::Read
                && read.before() == seed
                && effect.step() < read.step())
            .then_some(address)
        })
        .expect("same-value RAM rewrite observed after a remote window");
    assert!(first.calls.iter().filter_map(|call| call.import.as_ref()).any(|import| {
        !image_words.contains_key(&import.pointer)
            && first.first_effect(import.pointer).is_some_and(|record| {
                record.write_kind() == WriteKind::Read && record.before() == seed
            })
    }));
    assert_eq!(last.calls.last().unwrap().header.code, SyscallCode::HALT);
}

#[test]
fn multi_call_fixture_has_three_windows_and_independent_output() {
    let seed = 17u32;
    let mut state = [0u64; 25];
    state[0] = 2 * u64::from(seed);
    state[6] = 6;
    let mut states = Vec::new();
    for call in 0..65u32 {
        state[0] ^= u64::from(seed.wrapping_add(call + 1));
        let before = state;
        reference_keccak(&mut state);
        states.push((before, state));
    }
    let expected =
        state.iter().flat_map(|w| w.to_le_bytes()).chain(seed.to_le_bytes()).collect::<Vec<_>>();
    let image = keccak_image(65, &digest_words(&expected));
    let request = RunRequest { input: vec![seed.to_le_bytes().to_vec()], ..Default::default() };
    let (outcome, windows) = replay_fixture(image, request, REPLAY_LOG);
    assert_eq!(outcome.status, RunStatus { exit_code: 0 });
    assert_eq!(outcome.public_output, expected);
    let counts = windows
        .iter()
        .map(|window| {
            window
                .calls
                .iter()
                .filter(|call| call.header.code == SyscallCode::KECCAK_PERMUTE)
                .count()
        })
        .collect::<Vec<_>>();
    assert_eq!(counts, vec![32, 33, 0]);
    let events = windows.iter().flat_map(|window| {
        window
            .calls
            .iter()
            .filter(|call| call.header.code == SyscallCode::KECCAK_PERMUTE)
            .map(|call| call.precompile(&window.words).unwrap())
    });
    for (call, (before, after)) in events.zip(states) {
        assert_eq!(&call.words[..50], &rv32_vm::syscalls::sponge::state_words(&before));
        assert_eq!(&call.words[50..], &rv32_vm::syscalls::sponge::state_words(&after));
    }
}

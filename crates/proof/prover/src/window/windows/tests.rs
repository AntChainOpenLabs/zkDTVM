//! Exercise the actual portable capture, precompile projection and RAM replay.

use std::sync::Arc;

use super::{wide::replay_windows, MaybeUninit, WindowBoundary};
use aot::runner::rv64::Program;
use rv64::{
    execution::{RunOutcome, RunRequest, RunStatus},
    witness::RamRecord,
};
use rv64_vm::{rv64::Calls, syscalls::SyscallCode, ExecutionConfig, Image};
use sha2::{Digest, Sha256};

#[path = "../../../tests/support/keccak_oracle.rs"]
mod keccak_oracle;
use keccak_oracle::reference_keccak;

struct ReplayedWindow {
    end: WindowBoundary,
    calls: Calls,
    ram: Vec<RamRecord>,
}

impl ReplayedWindow {
    fn permutations(&self) -> impl Iterator<Item = &[u64]> {
        let mut start = 0;
        self.calls.headers.iter().filter_map(move |header| {
            let cells = &self.calls.cells[start..header.end];
            start = header.end;
            (header.selector == SyscallCode::KECCAK_PERMUTE as u32).then_some(cells)
        })
    }
}

fn replay_fixture(
    image: Image,
    request: RunRequest,
    log: usize,
) -> (RunOutcome, Vec<ReplayedWindow>) {
    let image = Arc::new(image);
    let runner = Program::portable(image.clone(), Arc::from([]), log);
    let mut windows = Vec::new();
    let (outcome, _) = runner
        .execute(request, ExecutionConfig::default(), |window| {
            let end = window.end;
            let start = window.start;
            let mut cpu = vec![MaybeUninit::uninit(); window.counts.cpu_rows as usize];
            let (effects, ram) = replay_windows(vec![window], &mut cpu, &image, &None)?;
            // These fixtures execute only single-row instructions.
            assert_eq!(end.step - start.step, cpu.len() as u32);
            let ram = ram.buckets.into_iter().flatten().collect();
            let calls = effects.calls.into_iter().next().unwrap().captured;
            windows.push(ReplayedWindow { end, calls, ram });
            Ok(())
        })
        .unwrap();
    (outcome, windows)
}

#[test]
fn bounded_replay_preserves_hint_imports_and_cross_window_predecessors() {
    use rv64_vm::{Inst, Opcode};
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
    let runner = Program::portable(image.clone(), Arc::from([]), 7);
    let request = RunRequest {
        input: vec![vec![], vec![1, 2, 3, 4, 5], vec![8, 9, 10]],
        ..Default::default()
    };
    let mut windows = Vec::new();
    let (outcome, _) = runner
        .execute(request, ExecutionConfig::default(), |window| {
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
    let lengths: Vec<_> =
        windows.iter().flat_map(|w| w.calls.hint_lengths.iter().copied()).collect();
    assert_eq!(lengths, [0, 0, 5, 5, u64::MAX, u64::MAX]);
    let mut imports = Vec::new();
    for window in &windows {
        assert!(window.end.step - window.start.step <= 64);
        let mut frames = window.calls.imports.iter();
        for header in &window.calls.headers {
            assert!((window.start.step..window.end.step).contains(&header.step));
            if header.selector == SyscallCode::HINT_READ as u32 {
                imports.push((header.args[0], frames.next().unwrap().clone()));
            }
        }
        assert!(frames.next().is_none());
    }
    assert_eq!(imports, [(0x200, vec![]), (0x200, vec![1, 2, 3, 4, 5]), (0x400, vec![8, 9, 10])]);
    assert_eq!(windows.iter().filter(|window| window.old_words.contains(&99)).count(), 2);
    let mut cpu = vec![MaybeUninit::uninit(); outcome.cycles as usize];
    let (_, ram) = replay_windows(windows, &mut cpu, &image, &None).unwrap();
    let records: Vec<_> = ram.buckets.into_iter().flatten().collect();
    assert_eq!(records.iter().filter(|r| r.kind() == 3).count(), 2);
    assert!(records.iter().filter(|r| r.address() == 0x300).all(|r| r.after() == 99));
}

const REPLAY_LOG: usize = 10;

fn keccak_image(calls: u32, digest: &[u32; 8]) -> Image {
    use rv64_vm::{Inst, Opcode};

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
        rv64_vm::rv64::run(image.clone(), vec![], input(), ExecutionConfig::default()).unwrap();
    assert_eq!(outcome.status, RunStatus { exit_code: 0 });
    assert_eq!(outcome.public_output, expected);
    assert_eq!(outcome.committed_digest, expected_digest);

    let (replayed, windows) = replay_fixture(image, input(), REPLAY_LOG);
    assert_eq!(replayed.public_output, expected);
    assert_eq!(replayed.committed_digest, expected_digest);
    let [first, middle, last] = windows.as_slice() else { panic!("three replay windows") };
    assert_eq!([first.end.step, middle.end.step], [513, 1025]);
    assert_eq!(u64::from(last.end.step), replayed.cycles + 1);
    let fp2 = first
        .calls
        .headers
        .iter()
        .find(|header| header.selector == SyscallCode::BLS12381_FP2_ADD as u32)
        .unwrap();
    assert_eq!(fp2.args, [0x4000, 0x4000]);
    let cells = middle.permutations().next().unwrap();
    assert_eq!(&cells[25..], &expected_state);
    for i in 0..25 {
        let address = 0x4000 + i as u64 * 8;
        let before = first.ram.iter().rev().find(|r| r.address() == address).unwrap();
        let mut during = middle.ram.iter().filter(|r| r.address() == address);
        let after = last.ram.iter().find(|r| r.address() == address).unwrap();
        assert_eq!(before.after(), cells[i]);
        // One SubWrite consumes the snapshot and publishes the permuted cell.
        let update = during.next().unwrap();
        assert_eq!((update.kind(), update.after()), (1, after.after()));
        assert!(during.next().is_none());
        assert_eq!(after.after(), expected_state[i]);
    }
    let writes: Vec<_> = first.ram.iter().filter(|r| r.address() == 0x5000).collect();
    assert_eq!(writes.len(), 2);
    assert!(writes.iter().all(|r| r.after() == u64::from(seed)));
    assert!(middle.ram.iter().all(|r| r.address() != 0x5000));
    let remote = last.ram.iter().find(|r| r.address() == 0x5000).unwrap();
    assert_eq!((remote.kind(), remote.after()), (0, u64::from(seed)));
    assert!(writes[1].step < remote.step);
    assert!(first
        .ram
        .iter()
        .any(|r| r.kind() == 3 && r.address() == 0x6000 && r.after() == u64::from(seed)));
    assert_eq!(last.calls.headers.last().unwrap().selector, SyscallCode::HALT as u32);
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
    assert_eq!(windows.iter().map(|w| w.permutations().count()).collect::<Vec<_>>(), [32, 33, 0]);
    for (call, (before, after)) in windows.iter().flat_map(ReplayedWindow::permutations).zip(states)
    {
        assert_eq!(&call[..25], &before);
        assert_eq!(&call[25..], &after);
    }
}

#[test]
fn storage_is_returned_on_rejection_and_cancellation() {
    use prover_core::engine::working_set::{Payload, WorkingSet};
    use rv64_vm::rv64::{CaptureStorage, Memory, PortableRam};
    let budget = WorkingSet::new(1 << 20);
    let reserve = || {
        let mut payload = Payload::new(Some(budget.clone()));
        CaptureStorage::new(move |size| payload.ensure(size))
    };
    let mut ram = PortableRam::with_storage(&[], reserve()).unwrap();
    assert_eq!(ram.read(1 << 40).unwrap(), 0);
    let mut other = PortableRam::with_storage(&[], reserve()).unwrap();
    assert!(other.write(1 << 41, 1).is_err());
    drop(ram);
    assert_eq!(budget.snapshot().0, 0);
    let image = keccak_image(1, &[0; 8]);
    let runner = Program::portable(Arc::new(image), Arc::from([]), 7);
    let input = || RunRequest { input: vec![17u32.to_le_bytes().to_vec()], ..Default::default() };
    let err = runner
        .execute_with_storage(input(), ExecutionConfig::default(), reserve, |_| {
            panic!("insufficient credit must stop capture")
        })
        .unwrap_err();
    assert!(err.contains("capture storage"), "{err}");
    assert_eq!(budget.snapshot().0, 0);
    let budget = WorkingSet::new(8 << 20);
    let reserve = || {
        let mut payload = Payload::new(Some(budget.clone()));
        CaptureStorage::new(move |size| payload.ensure(size))
    };
    let err = runner
        .execute_with_storage(input(), ExecutionConfig::default(), reserve, |_| {
            Err("cancelled".into())
        })
        .unwrap_err();
    assert_eq!(err, "cancelled");
    assert_eq!(budget.snapshot().0, 0);
    let (run, _) = runner
        .execute_with_storage(input(), ExecutionConfig::default(), reserve, |_| Ok(()))
        .unwrap();
    assert!(!run.outcome.public_output.is_empty());
    assert_eq!(budget.snapshot().0, 1 << 20);
    drop(run);
    assert_eq!(budget.snapshot().0, 0);
}

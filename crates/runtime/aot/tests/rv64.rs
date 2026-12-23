use ::rv64::{
    execution::RunRequest, native_record::WriteKind, syscalls::SyscallCode, Image, Inst, Opcode::*,
};
use aot::{
    runner::rv64::Program,
    window::{rv64 as replay, *},
};
use rv64_vm::ExecutionConfig;
use std::{mem::MaybeUninit, sync::Arc};

const PC: u32 = 0x201000;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod native {
    use super::*;
    use ::rv64::{semantics::alu, RunError};
    use aot::{compile, CompiledProgram, ExecutorExitCode};

    #[test]
    #[ignore = "requires rv64tox86"]
    fn normalized_left_immediates() {
        use ::rv64::{Opcode, Operands};
        let dir = tempfile::tempdir().unwrap();
        let input = dir.path().join("input.rv64");
        for op in (0..=u8::MAX).filter_map(Opcode::from_u8) {
            let binary =
                matches!(Inst::new(op, 1, 0, 0, false, false).operands, Operands::Binary { .. });
            let mut bytes = b"DTRV2X86".to_vec();
            for word in [aot::AOT_ABI_VERSION, PC, 1] {
                bytes.extend(word.to_le_bytes());
            }
            bytes.extend([op as u8, 1, 3, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
            std::fs::write(&input, bytes).unwrap();
            let result = std::process::Command::new("rv64tox86")
                .arg("-i")
                .arg(&input)
                .args(["-b", "32:4294967296"])
                .output()
                .unwrap();
            assert_eq!(result.status.success(), !binary, "{op:?}: {result:?}");
        }

        let image = Image::new(
            vec![
                Inst::new(ADD, 1, 0, 2, false, true),
                Inst::new(ADD, 10, 7, 1, true, false),
                Inst::new(ADD, 10, 10, (-9i32) as u32, false, true),
                Inst::new(ECALL, 5, 10, 11, false, false),
            ],
            PC,
            PC,
        );
        let cache = tempfile::tempdir().unwrap();
        let error = compile(&image, [19; 32], cache.path()).unwrap_err();
        assert!(error.to_string().contains("unsupported binary left immediate"), "{error}");
        assert_eq!(cache.path().read_dir().unwrap().count(), 0);
        let (expected, _) = rv64_vm::rv64::run(
            image.clone(),
            vec![],
            RunRequest::default(),
            ExecutionConfig::default(),
        )
        .unwrap();
        assert_eq!(expected.status.exit_code, 0);
        let portable = Program::portable(Arc::new(image), Arc::from([]), 2);
        assert_eq!(
            portable
                .execute(RunRequest::default(), ExecutionConfig::default(), |_| Ok(()))
                .unwrap()
                .0,
            expected
        );
    }

    fn compile_fixture(mut instructions: Vec<Inst>) -> CompiledProgram {
        instructions.push(Inst::new(ECALL, 5, 10, 11, false, false));
        let dir = tempfile::tempdir().unwrap();
        let image = Image::new(instructions, PC, PC);
        let path = compile(&image, [0; 32], dir.path()).unwrap();
        assert!(path.is_absolute());
        CompiledProgram::open(&path).unwrap()
    }

    #[test]
    #[ignore = "requires gcc"]
    fn reject_incompatible_window_library() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("entry.c");
        let lib = dir.path().join("entry.so");
        std::fs::write(&src, "void executor_window_entry(void) {}").unwrap();
        assert!(std::process::Command::new("gcc")
            .args(["-shared", "-fPIC", "-o"])
            .arg(&lib)
            .arg(src)
            .status()
            .unwrap()
            .success());
        assert!(matches!(
            CompiledProgram::open(&lib),
            Err(aot::LoadProgramError::Symbol { symbol: aot::EXECUTOR_ENTRY_LABEL, .. })
        ));
    }

    #[test]
    #[ignore = "requires rv64tox86 and gcc"]
    fn native_pc_boundaries() {
        let base = 0xffff_fff0;
        let image = Image::new(
            vec![
                Inst::new(AUIPC, 1, 4096, 4096, true, true),
                Inst::new(JAL, 2, 8, 0, true, true),
                Inst::new(ECALL, 5, 10, 11, false, false),
                Inst::new(JALR, 3, 6, 0, false, true),
            ],
            base,
            base,
        );
        let dir = tempfile::tempdir().unwrap();
        let path = compile(&image, [7; 32], dir.path()).unwrap();
        let program = CompiledProgram::open(&path).unwrap();
        for (pc, target, exit) in [
            (u64::from(base), 0xffff_fff9, ExecutorExitCode::SUCCESS),
            (u64::from(base), 0x1_ffff_fff8, ExecutorExitCode::INVALID_PC_NEXT),
            (u64::from(base), 0xffff_fffa, ExecutorExitCode::INVALID_PC_NEXT),
            (0x1_ffff_fff0, 0xffff_fff8, ExecutorExitCode::INVALID_WINDOW_ENTRY),
        ] {
            let mut state = ExecutorWindow { pc, steps_left: 8, ..Default::default() };
            state.registers[6] = target;
            // The program has no memory accesses or external ALU operations.
            assert_eq!(unsafe { program.execute(&mut state) }, exit);
            if exit == ExecutorExitCode::SUCCESS {
                assert_eq!(state.pc, 0xffff_fff8);
                assert_eq!(&state.registers[1..4], &[0x1_0000_0ff0, 0xffff_fff8, 1 << 32]);
            }
        }
    }

    #[test]
    #[ignore = "requires rv64tox86 and gcc"]
    fn native_arithmetic() {
        let ops = [
            ADD, SUB, XOR, OR, AND, SLL, SRL, SRA, SLT, SLTU, MUL, MULH, MULHU, MULHSU, DIV, DIVU,
            REM, REMU, ADDW, SUBW, SLLW, SRLW, SRAW, MULW, DIVW, DIVUW, REMW, REMUW,
        ];
        let mut instructions = ops
            .iter()
            .enumerate()
            .map(|(i, &op)| Inst::new(op, i as u8 + 3, 1, 2, false, false))
            .collect::<Vec<_>>();
        instructions.push(Inst::new(ADDW, 31, 1, 0, false, true));
        let program = compile_fixture(instructions);
        let values =
            [0, 1, 31, 32, 63, 64, u64::MAX, 1 << 63, 1 << 32, 0x8000_0000, 0x1234_abcd_8123_0123];
        for left in values {
            for right in values {
                let mut state =
                    ExecutorWindow { pc: u64::from(PC), steps_left: 64, ..Default::default() };
                state.registers[1] = left;
                state.registers[2] = right;
                // No memory operations and recording disabled.
                assert_eq!(unsafe { program.execute(&mut state) }, ExecutorExitCode::SUCCESS);
                assert_eq!(state.stop, STOP_CALL);
                assert_eq!(state.steps_left, 35);
                for (i, &op) in ops.iter().enumerate() {
                    assert_eq!(state.registers[i + 3], alu(op, left, right), "{op} {left} {right}");
                }
                assert_eq!(state.registers[31], left as i32 as u64);
            }
        }
    }

    #[test]
    #[ignore = "requires rv64tox86 and gcc"]
    fn native_memory() {
        let program = compile_fixture(vec![
            Inst::new(SD, 2, 1, 0, false, true),
            Inst::new(LD, 0, 1, 0, false, true),
            Inst::new(SW, 3, 1, 4, false, true),
            Inst::new(LW, 4, 1, 4, false, true),
            Inst::new(LWU, 5, 1, 4, false, true),
            Inst::new(LD, 1, 1, 0, false, true),
        ]);
        let mut protection = vec![0u64; (64 << 20) / 8 + 1];
        for tracked in [false, true] {
            for address in [32, 0x1_0000_0020] {
                let mut memory = [0u64; 8];
                let mut saved = [0u64; 16];
                let mut buckets = [0u32; 128];
                let mut state = ExecutorWindow {
                    pc: u64::from(PC),
                    steps_left: 16,
                    memory_offset: memory.as_mut_ptr(),
                    old_words: saved.as_mut_ptr(),
                    bucket_counts: buckets.as_mut_ptr(),
                    ..Default::default()
                };
                if tracked {
                    state.protection = protection.as_mut_ptr();
                }
                state.registers[1] = address;
                state.registers[2] = 0x1234_5678_1122_3344;
                state.registers[3] = 0x8000_0000;
                // Every low address is in the fixture. High addresses must pause before access.
                assert_eq!(unsafe { program.execute(&mut state) }, ExecutorExitCode::SUCCESS);
                if address > u32::MAX as u64 {
                    assert_eq!(
                        (state.pc, state.stop, state.steps_left),
                        (u64::from(PC), STOP_HIGH_ADDRESS, 16)
                    );
                    assert_eq!(memory[4], 0);
                    assert_eq!(buckets[0], 0);
                    continue;
                }
                assert_eq!(state.registers[0], 0);
                assert_eq!(state.registers[1], 0x8000_0000_1122_3344);
                assert_eq!(state.registers[4], 0xffff_ffff_8000_0000);
                assert_eq!(state.registers[5], 0x8000_0000);
                assert_eq!(state.steps_left, 10);
                assert_eq!(buckets[0], if tracked { 6 } else { 0 });
                if tracked {
                    assert_eq!(&saved[..2], &[state.registers[2]; 2]);
                    assert_eq!(&saved[2..5], &[memory[4]; 3]);
                    assert_eq!(state.old_words, saved.as_mut_ptr().wrapping_add(5));
                }
            }
        }
    }

    #[test]
    #[ignore = "requires rv64tox86 and gcc"]
    fn high_exit_restores_only_unexecuted_steps() {
        let program = compile_fixture(vec![
            Inst::new(ADD, 1, 1, 8, false, true),
            Inst::new(LD, 1, 1, 0, false, true),
            Inst::new(ADDW, 2, 1, 1, false, true),
        ]);
        let mut state = ExecutorWindow { pc: u64::from(PC), steps_left: 4, ..Default::default() };
        state.registers[1] = 1 << 32;
        assert_eq!(unsafe { program.execute(&mut state) }, ExecutorExitCode::SUCCESS);
        assert_eq!(
            (state.pc, state.stop, state.steps_left),
            (u64::from(PC) + 4, STOP_HIGH_ADDRESS, 3)
        );
        assert_eq!(state.registers[1], (1 << 32) + 8);
    }

    #[test]
    #[ignore = "requires rv64tox86 and gcc"]
    fn capture_and_recycle() {
        let call = Inst::new(ECALL, 5, 10, 11, false, false);
        let ops = vec![
            Inst::new(ADD, 5, 0, SyscallCode::HINT_LEN as u32, false, true),
            call,
            Inst::new(ADD, 1, 0, 1, false, true),
            Inst::new(SLL, 1, 1, 32, false, true),
            Inst::new(LD, 2, 1, 32, false, true),
            Inst::new(SD, 2, 0, 64, false, true),
            Inst::new(LD, 3, 0, 64, false, true),
            Inst::new(ADD, 5, 0, 0, false, true),
            call,
        ];
        let dir = tempfile::tempdir().unwrap();
        let program = Program::prepare(
            Arc::new(Image::new(ops, PC, PC)),
            [0; 32],
            &[(32, 0), ((1 << 32) + 32, 0x1122_3344_5566_7788)],
            dir.path(),
        )
        .unwrap();
        for _ in 0..2 {
            let (cycles, _) = program
                .capture::<()>(
                    None,
                    |step, regs, ram, _| {
                        if step == 2 {
                            let frame = [7; 303];
                            regs[5] = frame.len() as u64;
                            ram.import(36, &[]).unwrap();
                            assert!(ram.import(36, &[1]).is_err());
                            assert!(ram.import(32, &[1]).is_err());
                            ram.import(128, &frame).unwrap();
                            assert!(ram.import(128, &frame).is_err());
                            ram.import((1 << 32) - 8, &[8; 9]).unwrap();
                            assert_eq!(ram.read(1 << 32).unwrap(), 8);
                            assert_eq!(ram.read(64).unwrap(), 0);
                            Ok(false)
                        } else {
                            assert_eq!(regs[2], 0x1122_3344_5566_7788);
                            assert_eq!(regs[3], regs[2]);
                            Ok(true)
                        }
                    },
                    |window| {
                        assert_eq!(window.counts.cpu_rows, 9);
                        assert_eq!(window.counts.ram.iter().sum::<u32>(), 3);
                        assert_eq!(&*window.old_words, &[0x1122_3344_5566_7788; 2]);
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(cycles, 9);
        }
    }

    #[test]
    #[ignore = "requires rv64tox86 and gcc"]
    fn overlapping_capture_requires_another_mapping() {
        use rv64_vm::rv64::CaptureStorage;
        let dir = tempfile::tempdir().unwrap();
        let program = Program::prepare(fixture(), [0; 32], &MEMORY, dir.path()).unwrap();
        let mut rejected = false;
        program
            .execute(request(), ExecutionConfig::default(), |_| {
                let nested = program.execute_with_storage(
                    request(),
                    ExecutionConfig::default(),
                    || {
                        CaptureStorage::new(|bytes| {
                            if bytes >= 1usize << 32 {
                                Err("second mapping".into())
                            } else {
                                Ok(())
                            }
                        })
                    },
                    |_| panic!("unbudgeted capture"),
                );
                assert!(nested.unwrap_err().contains(&RunError::CaptureLimit.to_string()));
                rejected = true;
                Ok(())
            })
            .unwrap();
        assert!(rejected);
        check_replay(&program, &[19]);
    }

    #[test]
    #[ignore = "requires rv64tox86 and gcc"]
    fn replay_native_window() {
        let dir = tempfile::tempdir().unwrap();
        let program = Program::prepare(fixture(), [0; 32], &MEMORY, dir.path()).unwrap();
        check_replay(&program, &[19]);
    }
}

#[test]
fn replay_portable_windows() {
    let program = Program::portable(fixture(), Arc::from(MEMORY), 18);
    check_replay(&program, &[19]);
    let small = Program::portable(fixture(), Arc::from(MEMORY), 4);
    check_replay(&small, &[8, 8, 3]);
    let mut request = request();
    request.policy.max_cycles = Some(18);
    let mut windows = 0;
    assert!(small
        .execute(request, ExecutionConfig::default(), |_| {
            windows += 1;
            Ok(())
        })
        .is_err());
    assert_eq!(windows, 2);
    check_replay(&small, &[8, 8, 3]);
}

#[test]
fn portable_counts_both_rows_of_a_wide_multiply() {
    let set = |rd, value| Inst::new(ADD, rd, 0, value, false, true);
    let call = Inst::new(ECALL, 5, 10, 11, false, false);
    let image = Image::new(
        vec![
            set(10, 32),
            set(11, 64),
            set(12, 320),
            set(13, 576),
            set(5, SyscallCode::U256XU2048_MUL as u32),
            call,
            set(10, 0),
            set(5, 0),
            call,
        ],
        PC,
        PC,
    );
    let program = Program::portable(Arc::new(image), Arc::from([(32, 7), (64, 6)]), 2);
    let mut rows = Vec::new();
    let (outcome, _) = program
        .execute(RunRequest::default(), ExecutionConfig::default(), |window| {
            rows.push(window.counts.cpu_rows);
            if window.start.step == 5 {
                assert_eq!(window.calls.outputs[0], 42);
                assert_eq!(window.calls.extra, [[320, 576]]);
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(outcome.cycles, 9);
    assert_eq!(rows, [2, 2, 3, 2, 1]);
}

#[test]
fn portable_requires_valid_initial_cells() {
    for cells in
        [[(32, 0), (32, 1)], [(40, 0), (32, 0)], [(32, 0), (36, 0)], [(32, 0), (1 << 48, 0)]]
    {
        let program = Program::portable(fixture(), Arc::from(cells), 4);
        let error = program.execute(request(), ExecutionConfig::default(), |_| Ok(())).unwrap_err();
        assert_eq!(error, "invalid ordered RV64 image");
    }
}

const HIGH: u64 = (1 << 32) + 32;
const DATA: u64 = 0x1122_3344_5566_7788;
const MEMORY: [(u64, u64); 2] = [(32, 0), (HIGH, DATA)];

fn fixture() -> Arc<Image> {
    let call = Inst::new(ECALL, 5, 10, 11, false, false);
    let mut ops = vec![
        Inst::new(ADD, 5, 0, SyscallCode::HINT_LEN as u32, false, true),
        call,
        Inst::new(ADD, 1, 0, 1, false, true),
        Inst::new(SLL, 1, 1, 32, false, true),
        Inst::new(LD, 2, 1, 32, false, true),
        Inst::new(SD, 2, 0, 64, false, true),
        Inst::new(SW, 5, 0, 68, false, true),
        Inst::new(LD, 0, 0, 64, false, true),
        Inst::new(LWU, 3, 0, 68, false, true),
        Inst::new(MULW, 4, 2, 3, false, false),
        Inst::new(AND, 0, 2, 3, false, false),
        Inst::new(XOR, 3, 2, 3, false, false),
        Inst::new(DIVUW, 4, 2, 0, false, false),
    ];
    ops.extend([Inst::new(SLLW, 6, 3, 0, false, true); 4]);
    ops.push(Inst::new(ADD, 5, 0, 0, false, true));
    ops.push(call);
    Arc::new(Image::new(ops, PC, PC))
}

fn request() -> RunRequest {
    let mut request = RunRequest::default();
    request.input.push(vec![0; 303]);
    request
}

fn check_replay(program: &Program, expected_rows: &[u32]) {
    let image = program.image();
    let (expected, _) =
        rv64_vm::rv64::run(image.clone(), MEMORY.to_vec(), request(), ExecutionConfig::default())
            .unwrap();
    let mut rows = Vec::new();
    let mut previous = WindowBoundary { pc: u64::from(PC), step: 1, registers: [0; 32] };
    let mut tails = replay::ShiftTails::default();
    let mut shifts = Vec::new();
    let (outcome, _) = program
        .execute(request(), ExecutionConfig::default(), |window| {
            assert_eq!(window.start, previous);
            previous = window.end;
            rows.push(window.counts.cpu_rows);
            let first = window.start.step == 1;
            let mut cpu = vec![MaybeUninit::uninit(); window.counts.cpu_rows as usize];
            let mut alu = window.counts.alu.map(|n| vec![MaybeUninit::uninit(); n as usize]);
            let mut ram = window.counts.ram.map(|n| vec![MaybeUninit::uninit(); n as usize]);
            let count = window.counts.alu[ALU_SHIFT];
            alu[ALU_SHIFT].clear();
            let mut shift = replay::ShiftBucketWriter::new(count as usize);
            let mut replay = replay::Replay {
                start: window.start,
                end: window.end,
                old_words: &window.old_words,
            };
            let mut run = |pass: &replay::Replay<'_>, shifts: &mut replay::ShiftBucketWriter| {
                let output = replay::Output {
                    cpu: &mut cpu,
                    alu: alu.each_mut().map(Vec::as_mut_slice),
                    ram: ram.each_mut().map(Vec::as_mut_slice),
                    shift: shifts,
                    shift_count: count,
                };
                pass.write(image, output, &window.calls, |_, _, _| Ok(()))
            };
            replay.end.registers[9] ^= 1;
            assert!(run(&replay, &mut replay::ShiftBucketWriter::new(5)).is_err());
            replay.end = window.end;
            run(&replay, &mut shift)?;
            let (complete, tail) = shift.finish();
            shifts.extend(complete);
            for record in tail.records() {
                if let Some(row) = tails.push(record) {
                    shifts.extend(row);
                }
            }
            assert_eq!(window.end.registers[0], 0);
            if first {
                // Replay initialized the entire output, including the discarded load into x0.
                unsafe {
                    assert_eq!(cpu[1].assume_init().old >> 32, 303);
                    assert_eq!(cpu[7].assume_init().old, 0);
                    assert_eq!(ram[127][0].assume_init().address(), HIGH);
                    assert_eq!(ram[0][0].assume_init().kind(), WriteKind::FullOverwrite as u16);
                    assert_eq!(cpu[6].assume_init().rhs_or_before, DATA);
                    assert_eq!(
                        ram[0][1].assume_init().after(),
                        (303u64 << 32) | (DATA as u32 as u64)
                    );
                    assert_eq!(ram[0][2].assume_init().after(), ram[0][1].assume_init().after());
                }
            }
            Ok(())
        })
        .unwrap();
    assert_eq!(shifts.len(), 4);
    assert!(shifts.iter().all(|rec| rec.slot == 3));
    assert_eq!(tails.records().next().unwrap().right, 32);
    assert_eq!(previous.pc, 0);
    assert_eq!(rows, expected_rows);
    assert_eq!(outcome.cycles, 19);
    assert_eq!(outcome, expected);
}

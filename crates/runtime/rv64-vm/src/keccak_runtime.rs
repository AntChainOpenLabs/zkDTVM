//! Check Keccak lane encoding and captured states against the same tiny-keccak
//! permutation used by the runtime.

use crate::{
    rv64::{run, Calls, PortableRam, Services},
    syscalls::SyscallCode,
    test::{add, call, cells, ecall, program, snapshot},
    ExecutionConfig,
};
use rv64::execution::{RunRequest, RunStatus};

fn words(lanes: &[u64; 25]) -> Vec<u32> {
    lanes
        .iter()
        .flat_map(|lane| {
            let b = lane.to_le_bytes();
            [
                u32::from_le_bytes(b[..4].try_into().unwrap()),
                u32::from_le_bytes(b[4..].try_into().unwrap()),
            ]
        })
        .collect()
}

fn lanes(words: &[u32]) -> [u64; 25] {
    let bytes: Vec<_> = words.iter().flat_map(|v| v.to_le_bytes()).collect();
    bytes
        .chunks_exact(8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}

fn bytes(lanes: &[u64; 25]) -> Vec<u8> {
    lanes.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn check_snapshot(calls: &Calls, ptr: u32, before: [u64; 25], after: [u64; 25]) {
    let count = (ptr as usize % 8 + 200).div_ceil(8);
    assert_eq!(snapshot(&calls.cells, ptr, 50), words(&before));
    assert_eq!(calls.cells[count..count + 25], after);
    assert_eq!(calls.headers[0].args, [ptr.into(), 0]);
}

fn case(name: &str, input: [u32; 50], ptr: u32, count: usize) {
    let code = SyscallCode::KECCAK_PERMUTE;
    let mut instructions = vec![add(5, code as u32), add(10, ptr), add(11, 0)];
    instructions.extend((0..count).map(|_| ecall()));
    instructions.extend([add(5, SyscallCode::PUBLIC_WRITE as u32), add(11, 200), ecall()]);
    let initial =
        cells(&input.iter().enumerate().map(|(i, &word)| (ptr + i as u32 * 4, word)).collect());
    let mut ram = PortableRam::new(&initial).unwrap();
    let (outcome, report) =
        run(program(instructions), initial, RunRequest::default(), ExecutionConfig::default())
            .unwrap();
    assert_eq!(outcome.status, RunStatus { exit_code: 0 });
    assert_eq!(report.syscall_counts[code], count as u64);
    assert_eq!(report.syscall_counts[SyscallCode::PUBLIC_WRITE], 1);
    let mut reference = lanes(&input);
    for _ in 0..count {
        let previous = reference;
        tiny_keccak::keccakf(&mut reference);
        let calls = call(&mut ram, code, [ptr.into(), 0, 0, 0]).unwrap();
        check_snapshot(&calls, ptr, previous, reference);
    }
    assert_eq!(outcome.public_output, bytes(&reference), "{name}");
}

#[test]
fn runtime_keccak_observations() {
    let dense =
        std::array::from_fn(|i| 0x8765_4321u32.rotate_left(i as u32) ^ (i as u32 * 0x0101_0101));
    [
        case("zero", [0; 50], 0x1000, 1),
        case("max", [u32::MAX; 50], 0x1000, 1),
        case("dense-four-aligned", dense, 0x1004, 1),
        case(
            "high-half",
            std::array::from_fn(|i| if i % 2 == 0 { i as u32 } else { 0x8000_0000 + i as u32 }),
            0x1000,
            1,
        ),
        case("dense-consecutive", dense, 0x1000, 3),
    ];
}

#[test]
fn hint_keccak_reads_backing_before_in_place_writes() {
    let ptr = 0x1000;
    let input: Vec<u8> = (0..200).map(|i| (i * 37 + 11) as u8).collect();
    let mut reference: [u64; 25] = input
        .chunks_exact(8)
        .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
        .collect::<Vec<_>>()
        .try_into()
        .unwrap();
    let pre_state = reference;
    tiny_keccak::keccakf(&mut reference);
    let image = program(vec![
        add(5, SyscallCode::HINT_READ as u32),
        add(10, ptr),
        add(11, 200),
        ecall(),
        add(5, SyscallCode::KECCAK_PERMUTE as u32),
        add(11, 0),
        ecall(),
        add(5, SyscallCode::PUBLIC_WRITE as u32),
        add(10, ptr),
        add(11, 200),
        ecall(),
    ]);
    let request = || RunRequest { input: vec![input.clone()], ..RunRequest::default() };
    let (outcome, _) = run(image, vec![], request(), ExecutionConfig::default()).unwrap();
    assert_eq!(outcome.public_output, bytes(&reference));

    let mut services = Services::new(request(), ExecutionConfig::default());
    let mut ram = PortableRam::default();
    let mut regs = [0; 32];
    regs[5] = SyscallCode::HINT_READ as u64;
    regs[10] = ptr.into();
    regs[11] = 200;
    services.execute(4, &mut regs, &mut ram, &mut Calls::default()).unwrap();
    regs[5] = SyscallCode::KECCAK_PERMUTE as u64;
    regs[11] = 0;
    let mut calls = Calls::default();
    services.execute(7, &mut regs, &mut ram, &mut calls).unwrap();
    assert_eq!(calls.headers[0].step, 7);
    check_snapshot(&calls, ptr, pre_state, reference);
}

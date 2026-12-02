//! Fixed-state Keccak runtime qualification. The oracle independently encodes lanes and records;
//! the standard tiny-keccak permutation is intentionally shared with production.
use crate::{
    engine::window::tests::recorded, syscalls::SyscallCode, ExecutionConfig, FastInterpreter,
    Image, Inst, Opcode, TestImageExt,
};
use rv32::execution::{RunRequest, RunStatus};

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
fn add(register: u8, value: u32) -> Inst {
    Inst::new(Opcode::ADD, register, 0, value, false, true)
}
fn ecall() -> Inst {
    Inst::new(Opcode::ECALL, 5, 10, 11, false, false)
}
fn image(input: &[u32; 50], ptr: u32, count: usize, arg2: u32) -> Image {
    let mut instructions =
        vec![add(5, SyscallCode::KECCAK_PERMUTE as u32), add(10, ptr), add(11, arg2)];
    instructions.extend((0..count).map(|_| ecall()));
    instructions.extend([
        add(5, SyscallCode::PUBLIC_WRITE as u32),
        add(10, ptr),
        add(11, 200),
        ecall(),
    ]);
    let mut image = Image::new(instructions, 0, 0);
    for (i, &value) in input.iter().enumerate() {
        image.memory_image.insert(ptr + 4 * i as u32, value);
    }
    image
}
fn case(name: &str, input: [u32; 50], ptr: u32, count: usize) {
    let image = image(&input, ptr, count, 0);
    let (fast, report) = FastInterpreter::new(
        image.clone().with_test_halt(),
        RunRequest::default(),
        ExecutionConfig::default(),
    )
    .run()
    .unwrap();
    let (window, calls, flat) =
        recorded(&image.with_test_halt(), RunRequest::default(), ExecutionConfig::default())
            .unwrap();
    assert_eq!(window, fast);
    assert_eq!(fast.status, RunStatus { exit_code: 0 });
    assert_eq!(report.syscall_counts[SyscallCode::KECCAK_PERMUTE], count as u64);
    assert_eq!(report.syscall_counts[SyscallCode::PUBLIC_WRITE], 1);
    let calls =
        calls.iter().filter(|call| call.code == SyscallCode::KECCAK_PERMUTE).collect::<Vec<_>>();
    let snapshots = flat.chunks_exact(100);
    assert!(snapshots.remainder().is_empty());
    assert_eq!((calls.len(), snapshots.len()), (count, count));
    let mut reference = lanes(&input);
    for (i, (call, event)) in calls.into_iter().zip(snapshots).enumerate() {
        let pc = 12 + i as u32 * 4;
        assert_eq!(
            (call.guest_step, call.next_pc, call.arg0, call.arg1),
            (pc / 4 + 1, pc + 4, ptr, 0)
        );
        let previous = reference;
        tiny_keccak::keccakf(&mut reference);
        assert_snapshot(event, previous, reference);
    }
    assert_eq!(fast.public_output, bytes(&reference), "{name}");
}

fn assert_snapshot(snapshot: &[u32], previous: [u64; 25], reference: [u64; 25]) {
    assert_eq!(&snapshot[..50], words(&previous));
    assert_eq!(&snapshot[50..], words(&reference));
}

fn correctness() {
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
fn reject_arg2() {
    let image = image(&[0; 50], 0x1000, 1, 1);
    let error = FastInterpreter::new(image, RunRequest::default(), ExecutionConfig::default())
        .run()
        .unwrap_err();
    assert_eq!(
        error,
        crate::RunError::InvalidSyscallUsage(u64::from(SyscallCode::KECCAK_PERMUTE.syscall_id()))
    );
}
#[test]
fn runtime_keccak_observations() {
    correctness();
    reject_arg2();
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
    let image = Image::new(
        vec![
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
        ],
        0,
        0,
    );
    let request = || RunRequest { input: vec![input.clone()], ..RunRequest::default() };
    let (fast, _) =
        FastInterpreter::new(image.clone().with_test_halt(), request(), ExecutionConfig::default())
            .run()
            .unwrap();
    assert_eq!(fast.public_output, bytes(&reference));
    let (window, calls, flat) =
        recorded(&image.with_test_halt(), request(), ExecutionConfig::default()).unwrap();
    assert_eq!(window, fast);
    let call = calls.iter().find(|call| call.code == SyscallCode::KECCAK_PERMUTE).unwrap();
    assert_eq!(call.guest_step, 7);
    let snapshots = flat.chunks_exact(100);
    assert!(snapshots.remainder().is_empty());
    assert_eq!(snapshots.len(), 1);
    assert_eq!(call.arg0, ptr);
    assert_snapshot(snapshots.into_iter().next().unwrap(), pre_state, reference);
}

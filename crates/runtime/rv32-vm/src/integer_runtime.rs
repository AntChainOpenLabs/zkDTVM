//! Integer precompiles through real sessions, with an independent byte/math and memory oracle.
use std::collections::BTreeMap;

use crate::{
    engine::window::tests::recorded, syscalls::SyscallCode, ExecutionConfig, FastInterpreter,
    Image, Inst, Opcode, TestImageExt,
};
use num::{BigUint, One, Zero};
use rv32::execution::{RunRequest, RunStatus};

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|x| x.to_le_bytes()).collect()
}
fn number(words: &[u32]) -> BigUint {
    BigUint::from_bytes_le(&bytes(words))
}
fn words(value: &BigUint, n: usize) -> Vec<u32> {
    assert!(value.bits() <= (32 * n) as u64);
    let mut encoded = value.to_bytes_le();
    encoded.resize(4 * n, 0);
    encoded.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
}
fn uint_result(x: &[u32], y: &[u32], m: &[u32]) -> Vec<u32> {
    let m = number(m);
    let modulus = if m.is_zero() { BigUint::one() << 256 } else { m };
    words(&(number(x) * number(y) % modulus), 8)
}
fn wide_result(a: &[u32], b: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let product = number(a) * number(b);
    let modulus = BigUint::one() << 2048;
    (words(&(&product % modulus), 64), words(&(product >> 2048), 8))
}
fn add(register: u8, value: u32) -> Inst {
    Inst::new(Opcode::ADD, register, 0, value, false, true)
}
fn ecall() -> Inst {
    Inst::new(Opcode::ECALL, 5, 10, 11, false, false)
}

struct Case {
    name: String,
    code: SyscallCode,
    a: u32,
    b: u32,
    lo: u32,
    hi: u32,
    count: usize,
    image: Image,
    outputs: Vec<(u32, usize)>,
}
impl Case {
    fn new(name: &str, code: SyscallCode, a: u32, b: u32, lo: u32, hi: u32, count: usize) -> Self {
        let mut instructions = vec![add(5, code as u32), add(10, a), add(11, b)];
        let mut outputs = vec![(a, 8)];
        if code == SyscallCode::UINT256_MUL {
            outputs.push((b, 16));
        } else {
            instructions.extend([add(12, lo), add(13, hi)]);
            outputs.extend([(b, 64), (lo, 64), (hi, 8)]);
        }
        instructions.extend((0..count).map(|_| ecall()));
        for &(ptr, n) in &outputs {
            instructions.extend([
                add(5, SyscallCode::PUBLIC_WRITE as u32),
                add(10, ptr),
                add(11, (4 * n) as u32),
                ecall(),
            ]);
        }
        let mut case = Self {
            name: name.to_owned(),
            code,
            a,
            b,
            lo,
            hi,
            count,
            image: Image::new(instructions, 0, 0),
            outputs,
        };
        // Initialize the entire observed image before installing operands, including aliases.
        for &(ptr, n) in &case.outputs {
            for i in 0..n {
                case.image.memory_image.insert(ptr + 4 * i as u32, 0xa5a5_5a5a);
            }
        }
        case
    }
    fn put(&mut self, ptr: u32, values: &[u32]) {
        for (i, &value) in values.iter().enumerate() {
            self.image.memory_image.insert(ptr + 4 * i as u32, value);
        }
    }
    fn entry_pc(&self) -> u32 {
        if self.code == SyscallCode::UINT256_MUL {
            12
        } else {
            20
        }
    }
}

struct MemoryOracle(BTreeMap<u32, u32>);
impl MemoryOracle {
    fn raw(&self, ptr: u32, n: usize) -> Vec<u32> {
        (0..n).map(|i| self.0[&(ptr + 4 * i as u32)]).collect()
    }

    fn check_wide(&mut self, case: &Case, words: &[u32]) {
        let a = self.raw(case.a, 8);
        let b = self.raw(case.b, 64);
        let (lo, hi) = wide_result(&a, &b);
        for (pointer, output) in [(case.lo, &lo), (case.hi, &hi)] {
            for (i, &word) in output.iter().enumerate() {
                self.0.insert(pointer + 4 * i as u32, word);
            }
        }
        assert_eq!(words, [a, b, lo, hi].concat());
    }

    fn output(&self, case: &Case) -> Vec<u8> {
        case.outputs.iter().flat_map(|&(ptr, n)| bytes(&self.raw(ptr, n))).collect()
    }
}

fn capture_case(case: Case) {
    let mut model = MemoryOracle(case.image.memory_image.iter().collect());
    let image = case.image.clone().with_test_halt();
    let (fast, report) =
        FastInterpreter::new(image.clone(), RunRequest::default(), ExecutionConfig::default())
            .run()
            .unwrap();
    assert_eq!(fast.status, RunStatus { exit_code: 0 });
    assert_eq!(report.syscall_counts[case.code], case.count as u64);
    assert_eq!(report.syscall_counts[SyscallCode::PUBLIC_WRITE], case.outputs.len() as u64);
    let (window, calls, words) =
        recorded(&image, RunRequest::default(), ExecutionConfig::default()).unwrap();
    let mut remaining = words.as_slice();
    let calls = calls.iter().filter(|call| call.code == case.code).collect::<Vec<_>>();
    assert_eq!(calls.len(), case.count);
    for (index, call) in calls.into_iter().enumerate() {
        let pc = case.entry_pc() + 4 * index as u32;
        assert_eq!(
            (call.guest_step, call.next_pc, call.arg0, call.arg1),
            (pc / 4 + 1, pc + 4, case.a, case.b)
        );
        let (actual, rest) = remaining.split_at(call.words_len as usize);
        remaining = rest;
        if case.code == SyscallCode::U256XU2048_MUL {
            assert_eq!(call.u256_ptrs, Some([case.lo, case.hi]));
            model.check_wide(&case, actual);
        } else {
            let x = model.raw(case.a, 8);
            let y = model.raw(case.b, 8);
            let modulus = model.raw(case.b + 32, 8);
            let result = uint_result(&x, &y, &modulus);
            assert_eq!(actual, [x, y, modulus, result.clone()].concat());
            for (i, value) in result.into_iter().enumerate() {
                model.0.insert(case.a + 4 * i as u32, value);
            }
        }
    }
    assert!(remaining.is_empty());
    assert_eq!(fast.public_output, model.output(&case), "{}: final memory", case.name);
    assert_eq!(window, fast);
}

fn uint_case(name: &str, x: &[u32], y: &[u32], m: &[u32], a: u32, count: usize) -> Case {
    let mut case = Case::new(name, SyscallCode::UINT256_MUL, a, 0x2000, 0, 0, count);
    case.put(a, x);
    case.put(case.b, y);
    case.put(case.b + 32, m);
    case
}
fn wide_case(name: &str, a: &[u32], b: &[u32], pointers: [u32; 4], count: usize) -> Case {
    let [a_ptr, b_ptr, lo, hi] = pointers;
    let mut case = Case::new(name, SyscallCode::U256XU2048_MUL, a_ptr, b_ptr, lo, hi, count);
    case.put(a_ptr, a);
    case.put(b_ptr, b);
    case
}
fn correctness() {
    let max = vec![u32::MAX; 8];
    let dense =
        vec![0x8765_4321, 0x1234_5678, 0xfedc_ba98, 0x7654_3210, 3, 0, 0xffff_ffff, 0x8000_0001];
    let zero = vec![0; 8];
    let limit = BigUint::one() << 256;
    let mut cases = Vec::new();
    for (name, m) in [
        ("zero-modulus-overflow", BigUint::zero()),
        ("modulus-one", BigUint::one()),
        ("modulus-two", BigUint::from(2u32)),
        ("modulus-2pow128", BigUint::one() << 128),
        ("high-even-modulus", (BigUint::one() << 255) + BigUint::from(42u32)),
        ("full-modulus", &limit - BigUint::one()),
    ] {
        cases.push(uint_case(name, &max, &dense, &words(&m, 8), 0x1000, 1));
    }
    cases.extend([
        uint_case("uint-zero", &zero, &max, &max, 0x1000, 1),
        uint_case("uint-max-square", &max, &max, &zero, 0x1000, 1),
        uint_case("uint-x-is-y", &dense, &max, &zero, 0x2000, 1),
        uint_case("uint-x-is-modulus", &dense, &max, &max, 0x2020, 1),
        uint_case("uint-cross-y-modulus", &max, &dense, &max, 0x201c, 1),
        uint_case("uint-consecutive", &dense, &dense, &max, 0x1000, 3),
    ]);
    let wide_max = vec![u32::MAX; 64];
    let wide_dense = (0..64).map(|i| 0x8765_4321u32.rotate_left(i)).collect::<Vec<_>>();
    for (name, a, b, ptrs, count) in [
        ("wide-zero", &zero, &wide_max, [0x1000, 0x2000, 0x3000, 0x4000], 1),
        ("wide-high-lanes", &dense, &wide_dense, [0x1000, 0x2000, 0x3000, 0x4000], 1),
        ("wide-max-square", &max, &wide_max, [0x1000, 0x2000, 0x3000, 0x4000], 1),
        ("wide-input-overlap", &dense, &wide_dense, [0x2004, 0x2000, 0x3000, 0x4000], 1),
        ("wide-output-over-input", &max, &wide_dense, [0x1000, 0x2000, 0x2000, 0x1000], 1),
        ("wide-lo-is-hi", &dense, &wide_max, [0x1000, 0x2000, 0x3000, 0x3000], 1),
        ("wide-hi-next-word", &max, &wide_dense, [0x1000, 0x2000, 0x3000, 0x3004], 1),
        ("wide-consecutive", &dense, &wide_dense, [0x1000, 0x2000, 0x3000, 0x4000], 3),
    ] {
        cases.push(wide_case(name, a, b, ptrs, count));
    }
    assert_eq!(cases.len(), 20);
    for case in cases {
        capture_case(case);
    }
}

#[test]
fn runtime_integer_observations() {
    correctness();
}

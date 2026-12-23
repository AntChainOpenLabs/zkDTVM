//! Check integer precompile outputs and memory writes against a BigUint model.

use std::collections::BTreeMap;

use crate::{
    rv64::{run, PortableRam},
    syscalls::SyscallCode,
    test::{add, call, cells, ecall, program, snapshot},
    ExecutionConfig, Image,
};
use num::{BigUint, One, Zero};
use rv64::execution::{RunRequest, RunStatus};

fn words_to_le_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn biguint_from_words(words: &[u32]) -> BigUint {
    BigUint::from_bytes_le(&words_to_le_bytes(words))
}

fn biguint_to_words(value: &BigUint, word_count: usize) -> Vec<u32> {
    assert!(value.bits() <= (32 * word_count) as u64);
    let mut encoded = value.to_bytes_le();
    encoded.resize(4 * word_count, 0);
    encoded.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect()
}

fn expected_u256_mul(x: &[u32], y: &[u32], m: &[u32]) -> Vec<u32> {
    let m = biguint_from_words(m);
    let modulus = if m.is_zero() { BigUint::one() << 256 } else { m };
    biguint_to_words(&(biguint_from_words(x) * biguint_from_words(y) % modulus), 8)
}

fn expected_u256x2048_mul(a: &[u32], b: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let product = biguint_from_words(a) * biguint_from_words(b);
    let modulus = BigUint::one() << 2048;
    (biguint_to_words(&(&product % modulus), 64), biguint_to_words(&(product >> 2048), 8))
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
    memory: BTreeMap<u32, u32>,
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
            image: program(instructions),
            memory: BTreeMap::new(),
            outputs,
        };
        // Initialize the entire observed image before installing operands, including aliases.
        for &(ptr, n) in &case.outputs {
            for i in 0..n {
                case.memory.insert(ptr + 4 * i as u32, 0xa5a5_5a5a);
            }
        }
        case
    }

    fn put(&mut self, ptr: u32, values: &[u32]) {
        for (i, &value) in values.iter().enumerate() {
            self.memory.insert(ptr + 4 * i as u32, value);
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
        let (lo, hi) = expected_u256x2048_mul(&a, &b);
        for (pointer, output) in [(case.lo, &lo), (case.hi, &hi)] {
            for (i, &word) in output.iter().enumerate() {
                self.0.insert(pointer + 4 * i as u32, word);
            }
        }
        assert_eq!(words, [a, b, lo, hi].concat());
    }

    fn output(&self, case: &Case) -> Vec<u8> {
        case.outputs.iter().flat_map(|&(ptr, n)| words_to_le_bytes(&self.raw(ptr, n))).collect()
    }
}

fn capture_case(case: Case) {
    let initial = cells(&case.memory);
    let mut model = MemoryOracle(case.memory.clone());
    let (outcome, report) =
        run(case.image.clone(), initial.clone(), RunRequest::default(), ExecutionConfig::default())
            .unwrap();
    assert_eq!(outcome.status, RunStatus { exit_code: 0 });
    assert_eq!(report.syscall_counts[case.code], case.count as u64);
    assert_eq!(report.syscall_counts[SyscallCode::PUBLIC_WRITE], case.outputs.len() as u64);

    let mut ram = PortableRam::new(&initial).unwrap();
    let args = [case.a, case.b, case.lo, case.hi].map(u64::from);
    for _ in 0..case.count {
        let calls = call(&mut ram, case.code, args).unwrap();
        assert_eq!(calls.headers[0].args, args[..2]);
        let n = if case.code == SyscallCode::UINT256_MUL { 16 } else { 64 };
        let mut actual = snapshot(&calls.cells, case.a, 8);
        let second = (case.a as usize % 8 + 32).div_ceil(8);
        actual.extend(snapshot(&calls.cells[second..], case.b, n));
        actual.extend_from_slice(&calls.outputs);
        if case.code == SyscallCode::U256XU2048_MUL {
            assert_eq!(calls.extra, [[args[2], args[3]]]);
            model.check_wide(&case, &actual);
        } else {
            let x = model.raw(case.a, 8);
            let y = model.raw(case.b, 8);
            let modulus = model.raw(case.b + 32, 8);
            let result = expected_u256_mul(&x, &y, &modulus);
            assert_eq!(actual, [x, y, modulus, result.clone()].concat());
            for (i, value) in result.into_iter().enumerate() {
                model.0.insert(case.a + 4 * i as u32, value);
            }
        }
    }
    assert_eq!(outcome.public_output, model.output(&case), "{}: final memory", case.name);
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

#[test]
fn runtime_integer_observations() {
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
        cases.push(uint_case(name, &max, &dense, &biguint_to_words(&m, 8), 0x1000, 1));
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
    for case in cases {
        capture_case(case);
    }
}

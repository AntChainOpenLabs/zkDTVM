//! Check FP2 products, captured operands and public output against a signed integer model.

use std::collections::BTreeMap;

use crate::{
    rv64::{run, PortableRam},
    syscalls::SyscallCode,
    test::{add, call, cells, ecall, program, snapshot},
    ExecutionConfig, Image,
};
use curves::{
    params::FieldParameters,
    weierstrass::{bls12_381::Bls12381BaseField, bn254::Bn254BaseField},
};
use num::{BigInt, BigUint, Integer, One, Zero};
use rv64::execution::RunRequest;

fn words(value: &BigUint, n: usize) -> Vec<u32> {
    let mut result = value.to_u32_digits();
    assert!(result.len() <= n);
    result.resize(n, 0);
    result
}

fn pair(a: BigUint, b: BigUint, n: usize) -> Vec<u32> {
    [words(&a, n), words(&b, n)].concat()
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|x| x.to_le_bytes()).collect()
}

// Form the signed difference before reducing it modulo the field prime.
fn expected(x: &[u32], y: &[u32], modulus: &BigUint) -> Vec<u32> {
    let n = x.len() / 2;
    let a0 = BigInt::from(BigUint::from_slice(&x[..n]));
    let a1 = BigInt::from(BigUint::from_slice(&x[n..]));
    let b0 = BigInt::from(BigUint::from_slice(&y[..n]));
    let b1 = BigInt::from(BigUint::from_slice(&y[n..]));
    let m = BigInt::from(modulus.clone());
    let c0 = (&a0 * &b0 - &a1 * &b1).mod_floor(&m).to_biguint().unwrap();
    let c1 = (&a0 * &b1 + &a1 * &b0).mod_floor(&m).to_biguint().unwrap();
    assert!(c0 < *modulus && c1 < *modulus);
    pair(c0, c1, n)
}

fn image(
    code: SyscallCode,
    x_ptr: u32,
    y_ptr: u32,
    count: usize,
    x: &[u32],
    y: &[u32],
) -> (Image, BTreeMap<u32, u32>) {
    let mut instructions = vec![add(5, code as u32), add(10, x_ptr), add(11, y_ptr)];
    instructions.extend((0..count).map(|_| ecall()));
    instructions.extend([
        add(5, SyscallCode::PUBLIC_WRITE as u32),
        add(10, x_ptr),
        add(11, (x.len() * 4) as u32),
        ecall(),
    ]);
    let mut memory = BTreeMap::new();
    for (ptr, operand) in [(x_ptr, x), (y_ptr, y)] {
        for (i, &word) in operand.iter().enumerate() {
            memory.insert(ptr + 4 * i as u32, word);
        }
    }
    (program(instructions), memory)
}

fn raw(memory: &BTreeMap<u32, u32>, ptr: u32, n: usize) -> Vec<u32> {
    (0..n).map(|i| memory[&(ptr + 4 * i as u32)]).collect()
}

fn capture_case(
    name: &str,
    code: SyscallCode,
    x_ptr: u32,
    y_ptr: u32,
    x: &[u32],
    y: &[u32],
    modulus: &BigUint,
) {
    let (image, memory) = image(code, x_ptr, y_ptr, 1, x, y);
    // Read both operands after initialization because their ranges may overlap.
    let x = raw(&memory, x_ptr, x.len());
    let y = raw(&memory, y_ptr, y.len());
    let result = expected(&x, &y, modulus);
    let initial = cells(&memory);
    let (outcome, report) =
        run(image, initial.clone(), RunRequest::default(), ExecutionConfig::default()).unwrap();
    assert_eq!(report.syscall_counts[code], 1);
    assert_eq!(outcome.public_output, bytes(&result), "{name}");

    let mut ram = PortableRam::new(&initial).unwrap();
    let args = [x_ptr.into(), y_ptr.into(), 0, 0];
    let calls = call(&mut ram, code, args).unwrap();
    assert_eq!(calls.headers[0].args, args[..2]);
    assert_eq!(snapshot(&calls.cells, x_ptr, x.len()), x);
    let second = (x_ptr as usize % 8 + 4 * x.len()).div_ceil(8);
    assert_eq!(snapshot(&calls.cells[second..], y_ptr, y.len()), y);
    assert_eq!(calls.outputs, result, "{name}");
}

fn field_cases<P: FieldParameters>(name: &str, code: SyscallCode) {
    let m = P::modulus();
    let n = P::NB_LIMBS / 4;
    let zero = pair(BigUint::zero(), BigUint::zero(), n);
    let neg = pair(BigUint::zero(), BigUint::one(), n);
    let dense = pair(&m - BigUint::one(), &m - BigUint::one(), n);
    let pos_x = pair(BigUint::from(3u32), BigUint::from(2u32), n);
    let pos_y = pair(BigUint::from(2u32), BigUint::one(), n);
    let raw_alias = pair(m.clone(), &m + BigUint::one(), n);
    let max = vec![u32::MAX; 2 * n];
    for (case, x, y, y_ptr) in [
        ("zero", &zero, &zero, 0x2000),
        ("negative", &neg, &neg, 0x2000),
        ("equal-dense", &dense, &dense, 0x2000),
        ("positive", &pos_x, &pos_y, 0x2000),
        ("alias-p-p1", &raw_alias, &raw_alias, 0x1000),
        ("raw-max", &max, &max, 0x2000),
        ("overlap-word", &raw_alias, &dense, 0x1004),
    ] {
        capture_case(&format!("{name}-{case}"), code, 0x1000, y_ptr, x, y, &m);
    }
}

fn field_trajectory<P: FieldParameters>(_name: &str, code: SyscallCode) {
    let m = P::modulus();
    let n = P::NB_LIMBS / 4;
    // Each call overwrites x and reuses y.
    let x = pair(&m - BigUint::from(123u32), &m - BigUint::from(321u32), n);
    let y = pair(&m - BigUint::from(17u32), &m - BigUint::from(29u32), n);
    let (image, memory) = image(code, 0x1000, 0x2000, 3, &x, &y);
    let mut result = x;
    for _ in 0..3 {
        result = expected(&result, &y, &m);
    }
    let (outcome, report) =
        run(image, cells(&memory), RunRequest::default(), ExecutionConfig::default()).unwrap();
    assert_eq!(report.syscall_counts[code], 3);
    assert_eq!(outcome.public_output, bytes(&result));
    assert_eq!(outcome.public_output.len(), 8 * n);
}

#[test]
fn runtime_fp2_observations() {
    field_cases::<Bn254BaseField>("bn254", SyscallCode::BN254_FP2_MUL);
    field_cases::<Bls12381BaseField>("bls12381", SyscallCode::BLS12381_FP2_MUL);
    field_trajectory::<Bn254BaseField>("bn254", SyscallCode::BN254_FP2_MUL);
    field_trajectory::<Bls12381BaseField>("bls12381", SyscallCode::BLS12381_FP2_MUL);
}

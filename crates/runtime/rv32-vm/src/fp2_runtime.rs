//! Runtime FP2 numeric, raw-memory and complete observation equivalence through real sessions.
use crate::{
    engine::window::tests::recorded, syscalls::SyscallCode, ExecutionConfig, FastInterpreter,
    Image, Inst, Opcode, TestImageExt,
};
use curves::{
    params::FieldParameters,
    weierstrass::{bls12_381::Bls12381BaseField, bn254::Bn254BaseField},
};
use num::{BigInt, BigUint, Integer, One, Zero};
use rv32::execution::RunRequest;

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

// Independent signed arithmetic: one full signed difference, then positive-modulus floor mod.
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
fn add(register: u8, value: u32) -> Inst {
    Inst::new(Opcode::ADD, register, 0, value, false, true)
}
fn image(code: SyscallCode, x_ptr: u32, y_ptr: u32, count: usize, x: &[u32], y: &[u32]) -> Image {
    let mut instructions = vec![add(5, code as u32), add(10, x_ptr), add(11, y_ptr)];
    instructions.extend((0..count).map(|_| Inst::new(Opcode::ECALL, 5, 10, 11, false, false)));
    instructions.extend([
        add(5, SyscallCode::PUBLIC_WRITE as u32),
        add(10, x_ptr),
        add(11, (x.len() * 4) as u32),
        Inst::new(Opcode::ECALL, 5, 10, 11, false, false),
    ]);
    let mut image = Image::new(instructions, 0, 0);
    for (ptr, operand) in [(x_ptr, x), (y_ptr, y)] {
        for (i, &word) in operand.iter().enumerate() {
            image.memory_image.insert(ptr + 4 * i as u32, word);
        }
    }
    image.with_test_halt()
}
fn raw(image: &Image, ptr: u32, n: usize) -> Vec<u32> {
    (0..n).map(|i| image.memory_image[&(ptr + 4 * i as u32)]).collect()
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
    let image = image(code, x_ptr, y_ptr, 1, x, y);
    // Alias initialization can overwrite either operand; only this shared image defines inputs.
    let x = raw(&image, x_ptr, x.len());
    let y = raw(&image, y_ptr, y.len());
    let result = expected(&x, &y, modulus);
    let (fast, report) =
        FastInterpreter::new(image.clone(), RunRequest::default(), ExecutionConfig::default())
            .run()
            .unwrap();
    assert_eq!(report.syscall_counts[code], 1);
    assert_eq!(fast.public_output, bytes(&result));
    assert_eq!(fast.public_output.len(), 4 * x.len());

    let (window, calls, words) =
        recorded(&image, RunRequest::default(), ExecutionConfig::default()).unwrap();
    assert_eq!(window, fast);
    let call = calls.iter().find(|call| call.code == code).unwrap();
    assert_eq!((call.guest_step, call.next_pc, call.arg0, call.arg1), (4, 16, x_ptr, y_ptr));
    assert_eq!(call.words_len as usize, words.len());
    assert_eq!(words, [x, y, result].concat(), "{name}");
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
    // Dense canonical fixed trajectory: x is rewritten on each call, y stays fixed.
    let x = pair(&m - BigUint::from(123u32), &m - BigUint::from(321u32), n);
    let y = pair(&m - BigUint::from(17u32), &m - BigUint::from(29u32), n);
    let image = image(code, 0x1000, 0x2000, 3, &x, &y);
    let mut result = x;
    for _ in 0..3 {
        result = expected(&result, &y, &m);
    }
    let session = FastInterpreter::new(image, RunRequest::default(), ExecutionConfig::default());
    let (outcome, report) = session.run().unwrap();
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

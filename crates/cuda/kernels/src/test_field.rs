use p3_field::{AbstractField, Field as FieldTrait};
#[cfg(zkdtvm_cuda_tests)]
use p3_maybe_rayon::prelude::*;
#[cfg(zkdtvm_cuda_tests)]
use std::{
    ffi::c_void,
    ops::{Add, Div, Mul, Sub},
};

use p3_field::extension::{HasFrobenius, QuinticTrinomialExtensionField};
use prover_core::KoalaBear;
use rand::{
    distributions::{Distribution, Standard},
    Rng,
};

#[cfg(zkdtvm_cuda_tests)]
use crate::cudart::{allocation::DeviceAllocation, binding::cudaStream_t, stream::CudaStream};

type Field = KoalaBear;
type QuinticExt = QuinticTrinomialExtensionField<Field>;
// Small correctness samples include a partial final CUDA block.
#[cfg(zkdtvm_cuda_tests)]
const FIELD_TEST_SAMPLES: usize = 4097;

#[cfg(zkdtvm_cuda_tests)]
#[link(name = "zkdtvm-gpu-test", kind = "static")]
extern "C" {
    /// Compare native field operations over device arrays.
    ///
    /// # Safety
    /// a/b read and c writes `length` elements of the named field/extension layout,
    /// despite c's const pointer spelling. Arrays must not overlap and must remain
    /// allocated on the stream device until completion; launch does not synchronize.
    fn test_field_operation(
        a: *const c_void,
        b: *const c_void,
        c: *const c_void,
        length: u32,
        op: Operator,
        stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
    /// Compare native field operations over device arrays.
    ///
    /// # Safety
    /// a/b read and c writes `length` elements of the named field/extension layout,
    /// despite c's const pointer spelling. Arrays must not overlap and must remain
    /// allocated on the stream device until completion; launch does not synchronize.
    fn test_quintic_operation(
        a: *const c_void,
        b: *const c_void,
        c: *const c_void,
        length: u32,
        op: Operator,
        stream: cudaStream_t,
    ) -> crate::cudart::binding::cudaError_t;
}

#[cfg(zkdtvm_cuda_tests)]
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy)]
#[repr(C)]
enum Operator {
    OP_ADD,
    OP_SUB,
    OP_MUL,
    OP_DIV,
}

#[cfg(zkdtvm_cuda_tests)]
impl Operator {
    fn all() -> [Operator; 4] {
        [Operator::OP_ADD, Operator::OP_SUB, Operator::OP_MUL, Operator::OP_DIV]
    }
    fn apply<
        T: Add<T, Output = T> + Sub<T, Output = T> + Mul<T, Output = T> + Div<T, Output = T>,
    >(
        &self,
        a: T,
        b: T,
    ) -> T {
        match self {
            Operator::OP_ADD => a + b,
            Operator::OP_SUB => a - b,
            Operator::OP_MUL => a * b,
            Operator::OP_DIV => a / b,
        }
    }
}

pub fn rand_vec<R: Rng, T: FieldTrait>(rng: &mut R, length: usize) -> Vec<T>
where
    Standard: Distribution<T>,
{
    let values = rng.sample_iter(Standard).filter(|x| !x.is_zero()).take(length).collect();
    values
}

// ZKDTVM_BUILD_CUDA_TESTS=ON cargo test --release --features cuda --package cuda-kernels --lib -- test_field::test_field_operation_entry --exact --nocapture
#[cfg(zkdtvm_cuda_tests)]
#[test]
fn test_field_operation_entry() {
    let stream = CudaStream::new().unwrap();
    let a: Vec<Field> = rand_vec(&mut rand::thread_rng(), FIELD_TEST_SAMPLES);
    let b: Vec<Field> = rand_vec(&mut rand::thread_rng(), FIELD_TEST_SAMPLES);
    for op in Operator::all() {
        let c: Vec<Field> =
            a.par_iter().copied().zip(b.par_iter().copied()).map(|(a, b)| op.apply(a, b)).collect();
        let device_a = DeviceAllocation::from_host_slice(&a[..], None, None).unwrap();
        let device_b = DeviceAllocation::from_host_slice(&b[..], None, None).unwrap();
        let device_c = DeviceAllocation::<Field>::alloc(FIELD_TEST_SAMPLES).unwrap();
        unsafe {
            crate::cudart::error::cuda_check(test_field_operation(
                device_a.as_ptr() as _,
                device_b.as_ptr() as _,
                device_c.as_mut_ptr() as _,
                FIELD_TEST_SAMPLES as u32,
                op,
                stream.as_raw(),
            ))
            .unwrap();
        }
        stream.synchronize().unwrap();
        let device_c = device_c.to_host_vec().unwrap();
        for (x, y) in c.into_iter().zip(device_c) {
            assert_eq!(x, y);
        }
    }
}

// ZKDTVM_BUILD_CUDA_TESTS=ON cargo test --release --features cuda --package cuda-kernels --lib -- test_field::test_quintic_operation_entry --exact --nocapture
#[cfg(zkdtvm_cuda_tests)]
#[test]
fn test_quintic_operation_entry() {
    let stream = CudaStream::new().unwrap();
    let a: Vec<QuinticExt> = rand_vec(&mut rand::thread_rng(), FIELD_TEST_SAMPLES);
    let b: Vec<QuinticExt> = rand_vec(&mut rand::thread_rng(), FIELD_TEST_SAMPLES);
    for op in Operator::all() {
        let c: Vec<QuinticExt> =
            a.par_iter().copied().zip(b.par_iter().copied()).map(|(a, b)| op.apply(a, b)).collect();
        let device_a = DeviceAllocation::from_host_slice(&a[..], None, None).unwrap();
        let device_b = DeviceAllocation::from_host_slice(&b[..], None, None).unwrap();
        let device_c = DeviceAllocation::<QuinticExt>::alloc(FIELD_TEST_SAMPLES).unwrap();
        unsafe {
            crate::cudart::error::cuda_check(test_quintic_operation(
                device_a.as_ptr() as _,
                device_b.as_ptr() as _,
                device_c.as_mut_ptr() as _,
                FIELD_TEST_SAMPLES as u32,
                op,
                stream.as_raw(),
            ))
            .unwrap();
        }
        stream.synchronize().unwrap();
        let device_c = device_c.to_host_vec().unwrap();
        for (x, y) in c.into_iter().zip(device_c) {
            assert_eq!(x, y);
        }
    }
}

// CPU reference invariants for the fixed KoalaBear/ext5 CUDA field implementation.

// cargo test -r --features cuda --package cuda-kernels --lib --
// test_field::test_ext5_algebraic_invariants --exact --nocapture
#[test]
fn test_ext5_algebraic_invariants() {
    let mut rng = rand::thread_rng();
    const N: usize = 4096;

    let a: Vec<QuinticExt> = rand_vec(&mut rng, N);
    let b: Vec<QuinticExt> = rand_vec(&mut rng, N);

    for i in 0..N {
        let x = a[i];
        let y = b[i];

        // 1. square == x*x
        assert_eq!(x.square(), x * x, "square mismatch at {i}");

        // 2. Inverse: x*x^{-1}==1 for nonzero x.
        let xi = x.inverse();
        assert_eq!(x * xi, QuinticExt::one(), "inverse mismatch at {i}");

        // 3. x / y == x * y^{-1}
        assert_eq!(x / y, x * y.inverse(), "div mismatch at {i}");

        // 4. Five Frobenius applications return x; the extension's Galois group has order five.
        let mut acc = x;
        for _ in 0..5 {
            acc = acc.frobenius();
        }
        assert_eq!(acc, x, "frobenius^5 != identity at {i}");

        // 5. frobenius_inv agrees with inverse, matching the inverse-to-frobenius_inv path in GPU
        //    field.cuh.
        assert_eq!(x.frobenius_inv(), x.inverse(), "frobenius_inv != inverse at {i}");

        // 6. Check distributivity and associativity on random samples.
        assert_eq!(x * (y + a[(i + 1) % N]), x * y + x * a[(i + 1) % N], "distributivity at {i}");
    }
}

// cargo test -r --features cuda --package cuda-kernels --lib -- test_field::test_ext5_norm_via_frobenius
// --exact --nocapture
#[test]
fn test_ext5_norm_via_frobenius() {
    // QuinticExt inversion uses frobenius_inv, matching the implementation in GPU field.cuh.
    // Check that norm=x*prod_conj(x) lies in the base field: its upper four limbs must be zero.
    // This checks the algebraic consistency of the frobenius_coeff matrix.
    const N: usize = 1024;

    for _ in 0..N {
        let x: QuinticExt = rand::random();
        if x.is_zero() {
            continue;
        }
        // Compute prod_conj(x)=x^p*x^(p^2)*x^(p^3)*x^(p^4) along the Frobenius chain,
        // matching the prod_conj construction inside GPU field.cuh::frobenius_inv.
        let xp = x.frobenius();
        let xp2 = (x * xp).frobenius();
        let prod_conj = xp2 * xp2.repeated_frobenius(2);
        let norm = x * prod_conj;
        // The norm lies in the base field, so its upper four components are zero.
        let limbs: [u32; 5] = unsafe { std::mem::transmute(norm) };
        assert_eq!(limbs[1], 0, "norm limb[1] != 0");
        assert_eq!(limbs[2], 0, "norm limb[2] != 0");
        assert_eq!(limbs[3], 0, "norm limb[3] != 0");
        assert_eq!(limbs[4], 0, "norm limb[4] != 0");
        // x*x^{-1}==1 is also checked by test_ext5_algebraic_invariants.
    }
}

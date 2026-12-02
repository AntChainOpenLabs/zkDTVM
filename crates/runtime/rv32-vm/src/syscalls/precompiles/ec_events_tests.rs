//! Exercise the real guest-call frame and memory access owner around host curve arithmetic.
use curves::{
    params::FieldParameters,
    weierstrass::bn254::{Bn254, Bn254BaseField},
    AffinePoint, BigUint,
};

use crate::{
    syscalls::GuestCallContext, ExecutionConfig, Image, PortableRam, WindowGuest, WitnessCapture,
};

use super::{ec_add, ec_double};

const POINTER: u32 = 0x1000;

fn make_image(words: &[u32]) -> Image {
    let mut image = Image::new(vec![], 0, 0);
    for (i, &value) in words.iter().enumerate() {
        image.memory_image.insert(POINTER + i as u32 * 4, value);
    }
    image
}

fn window(image: &Image) -> WindowGuest<PortableRam<'_>, ExecutionConfig, WitnessCapture> {
    WindowGuest::new(PortableRam::new(image), ExecutionConfig::default(), 0, Default::default())
}

#[test]
fn host_add_overlapping_memory_reads_before_write() {
    // Raw affine coordinates (1,2) and (2,3) overlap by one complete coordinate.
    // The host accepts these numerical inputs; this checks the memory contract, not curve validity.
    let mut initial = vec![0; 24];
    initial[0] = 1;
    initial[8] = 2;
    initial[16] = 3;
    let image = make_image(&initial);
    let mut frame = window(&image);
    ec_add::<Bn254, _>(&mut frame, POINTER, POINTER + 32, crate::syscalls::SyscallCode::BN254_ADD)
        .unwrap();
    let expected = AffinePoint::<Bn254>::new(Bn254BaseField::modulus() - 2u32, BigUint::from(1u32))
        .to_words_le();

    let words = frame.take_precompiles();
    assert_eq!(&words[..16], &initial[..16]);
    assert_eq!(&words[16..32], &initial[8..]);
    assert_eq!(&words[32..], &expected);
    assert_eq!(frame.read_words_untraced(POINTER, 16), expected);
}

#[test]
fn host_double_and_failed_add_preserve_memory() {
    let initial = Bn254::generator().to_words_le();
    let expected = Bn254::generator().sw_double().to_words_le();
    let image = make_image(&initial);
    let mut frame = window(&image);
    ec_double::<Bn254, _>(&mut frame, POINTER, 0, crate::syscalls::SyscallCode::BN254_DOUBLE)
        .unwrap();
    assert_eq!(frame.take_precompiles(), [initial.clone(), expected.clone()].concat());
    assert_eq!(frame.read_words_untraced(POINTER, 16), expected);

    // Observe the same live frame after the host arithmetic rejects identical raw coordinates.
    let image = make_image(&initial);
    let mut frame = window(&image);
    let before = frame.read_words_untraced(POINTER, 16);
    let err =
        ec_add::<Bn254, _>(&mut frame, POINTER, POINTER, crate::syscalls::SyscallCode::BN254_ADD)
            .unwrap_err();
    assert!(matches!(
        err,
        crate::RunError::InvalidSyscallUsage(id)
            if id == u64::from(crate::syscalls::SyscallCode::BN254_ADD.syscall_id())
    ));
    assert_eq!(frame.read_words_untraced(POINTER, 16), before, "failed add must not write output");
}

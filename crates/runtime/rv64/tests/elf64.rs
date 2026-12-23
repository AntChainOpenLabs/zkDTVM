#[test]
#[ignore = "requires an external RV64_TEST_ELF"]
fn decode_guest_image() {
    let bytes = std::fs::read(std::env::var_os("RV64_TEST_ELF").unwrap()).unwrap();
    let (image, cells) = rv64::Image::from_rv64_elf_bytes(&bytes, None).unwrap();
    assert!(!cells.is_empty());
    assert!(cells.windows(2).all(|w| w[0].0 < w[1].0));
    assert!(cells.iter().all(|(a, _)| *a >= 32 && *a < 1 << 48 && a % 8 == 0));
    assert!(image.instructions.get(((image.pc_start - image.pc_base) / 4) as usize).is_some());
}

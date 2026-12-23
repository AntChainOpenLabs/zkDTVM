#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use aot::runner::rv64::Program;
use rv64::execution::RunRequest;
use rv64_vm::{rv64::run, ExecutionConfig, Image};
use sha2::{Digest, Sha256};

#[test]
#[ignore = "requires rv64tox86 and ZKDTVM_TEST_AOT_ELF"]
fn real_elf_matches_interpreter() {
    let elf =
        std::env::var_os("ZKDTVM_TEST_AOT_ELF").expect("ZKDTVM_TEST_AOT_ELF must name a guest ELF");
    let elf = std::fs::read(elf).expect("read guest ELF");
    // Each path supplies one guest input frame, in order.
    let input = std::env::var_os("ZKDTVM_TEST_AOT_INPUT")
        .map(|paths| {
            std::env::split_paths(&paths)
                .map(|path| std::fs::read(path).expect("read guest input frame"))
                .collect::<Vec<_>>()
        })
        .unwrap_or_default();
    let (image, cells) = Image::from_rv64_elf_bytes(&elf, None).expect("load guest ELF");
    let cache = tempfile::tempdir().unwrap();
    let program =
        Program::prepare(image.clone().into(), Sha256::digest(elf).into(), &cells, cache.path())
            .expect("prepare AOT window");
    let request = || RunRequest { input: input.clone(), ..Default::default() };
    let (expected, _) =
        run(image, cells, request(), ExecutionConfig::default()).expect("interpreter execution");
    let (actual, _) =
        program.execute(request(), ExecutionConfig::default(), |_| Ok(())).expect("AOT execution");
    assert_eq!(actual, expected);
}

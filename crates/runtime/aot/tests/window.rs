#![cfg(all(target_os = "linux", target_arch = "x86_64"))]

use aot::runner::WindowRunner;
use rv32::execution::RunRequest;
use rv32_vm::{ExecutionConfig, FastInterpreter, Image};

#[test]
#[ignore = "requires rv2x86 and ZKDTVM_TEST_AOT_ELF"]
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
    let image = Image::from_elf_bytes(&elf).expect("load guest ELF");
    let (expected, _) = FastInterpreter::new(
        image,
        RunRequest { input: input.clone(), policy: Default::default() },
        ExecutionConfig::default(),
    )
    .run()
    .expect("interpreter execution");
    let actual = WindowRunner::from_elf(&elf)
        .expect("prepare AOT window")
        .run(RunRequest { input, policy: Default::default() }, ExecutionConfig::default())
        .expect("AOT execution");
    assert_eq!(actual, expected);
    println!("AOT matches interpreter for {} guest instructions", actual.cycles);
}

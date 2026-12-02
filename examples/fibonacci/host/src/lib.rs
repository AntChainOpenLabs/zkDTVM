use zkdtvm::Input;

pub fn default_elf_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../elf/fibonacci.elf")
}

pub fn load_elf(path: Option<&std::path::Path>) -> std::io::Result<Vec<u8>> {
    let default = default_elf_path();
    let path = path.unwrap_or(&default);
    std::fs::read(path).map_err(|error| {
        if error.kind() == std::io::ErrorKind::NotFound {
            return std::io::Error::new(error.kind(), format!(
                "missing {}; build it with `cd examples/fibonacci/program && zkdtvm build --elf-name fibonacci.elf --output-directory ../elf`",
                path.display()
            ));
        }
        error
    })
}

pub fn stdin(n: u32) -> Input {
    let mut stdin = Input::new();
    stdin.write_u32(n);
    stdin
}

pub fn check_output(values: &[u8], n: u32) -> (u32, u32) {
    assert_eq!(values.len(), 12);
    let word = |offset: usize| u32::from_le_bytes(values[offset..offset + 4].try_into().unwrap());
    assert_eq!(word(0), n, "proof must bind the requested n");
    let result = (word(4), word(8));
    let (mut a, mut b) = (0, 1);
    for _ in 0..n {
        (a, b) = (b, (a + b) % 7919);
    }
    assert_eq!(result, (a, b));
    result
}

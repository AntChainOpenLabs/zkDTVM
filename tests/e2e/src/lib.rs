//! Lazy access to the independent guest workspace.

use std::{
    path::{Path, PathBuf},
    sync::{Mutex, OnceLock},
};

use anyhow::{anyhow, Context, Result};
use zkdtvm_build::{execute_build_program, resolve_prebuilt_elf, BuildArgs};

#[derive(Clone, Copy)]
pub enum Guest {
    Minimal,
    MinimalBlake3,
    Rv32imIsa,
    IoAndWindows,
    Hash,
    Bigint,
    Curves,
    PatchedCrates,
    BatchSettlement,
    Tendermint,
}

impl Guest {
    pub const ALL: [Self; 10] = [
        Self::Minimal,
        Self::MinimalBlake3,
        Self::Rv32imIsa,
        Self::IoAndWindows,
        Self::Hash,
        Self::Bigint,
        Self::Curves,
        Self::PatchedCrates,
        Self::BatchSettlement,
        Self::Tendermint,
    ];

    pub const fn artifact(self) -> &'static str {
        match self {
            Self::Minimal => "minimal",
            Self::MinimalBlake3 => "minimal-blake3",
            Self::Rv32imIsa => "rv32im-isa",
            Self::IoAndWindows => "io-and-windows",
            Self::Hash => "hash",
            Self::Bigint => "bigint",
            Self::Curves => "curves",
            Self::PatchedCrates => "patched-crates",
            Self::BatchSettlement => "batch-settlement",
            Self::Tendermint => "tendermint",
        }
    }

    fn build(self, output: Option<&Path>) -> Result<PathBuf> {
        let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
        let workspace = manifest.join("../guests").canonicalize()?;
        let example = match self {
            Self::BatchSettlement => Some("batch-settlement"),
            Self::Tendermint => Some("tendermint"),
            _ => None,
        };
        let (package, features) = match self {
            Self::MinimalBlake3 => ("minimal", vec!["blake3".into()]),
            Self::BatchSettlement => ("batch-settlement-program", Vec::new()),
            Self::Tendermint => ("tendermint-program", Vec::new()),
            guest => (guest.artifact(), Vec::new()),
        };
        let args = BuildArgs {
            packages: vec![package.into()],
            features,
            workspace_target_directory: Some(workspace.join("target")),
            output_directory: output.map(|dir| dir.display().to_string()),
            elf_name: output.map(|_| self.artifact().into()),
            ..BuildArgs::default()
        };
        let program = match example {
            Some(name) => manifest.join("../../examples").join(name).join("program"),
            None => workspace.join(package),
        };
        let artifacts = execute_build_program(&args, Some(program))?;
        let [(_, elf)] = artifacts.as_slice() else {
            anyhow::bail!("expected one ELF for {}", self.artifact());
        };
        Ok(elf.as_std_path().to_owned())
    }

    pub fn elf(self) -> Result<&'static [u8]> {
        static BUILD: Mutex<()> = Mutex::new(());
        static ELFS: [OnceLock<Vec<u8>>; Guest::ALL.len()] =
            [const { OnceLock::new() }; Guest::ALL.len()];
        let elf = &ELFS[self as usize];
        if let Some(bytes) = elf.get() {
            return Ok(bytes);
        }
        let _build = BUILD.lock().map_err(|_| anyhow!("guest build lock poisoned"))?;
        if let Some(bytes) = elf.get() {
            return Ok(bytes);
        }
        let path = if let Some(dir) =
            std::env::var_os("ZKDTVM_PREBUILT_ELF_DIR").filter(|v| !v.is_empty())
        {
            resolve_prebuilt_elf(Path::new(&dir), self.artifact())?
        } else {
            self.build(None)?
        };
        let bytes =
            std::fs::read(&path).with_context(|| format!("read guest {}", path.display()))?;
        Ok(elf.get_or_init(|| bytes))
    }

    pub fn build_all(output: &Path) -> Result<()> {
        std::fs::create_dir_all(output)?;
        let output = output.canonicalize()?;
        for guest in Self::ALL {
            guest.build(Some(&output))?;
        }
        Ok(())
    }
}

/// Compressed BLS12-381 `-G1` generator (sign bit set) and its 4x decompressed public output.
pub fn bls12381_decompress_fixture() -> ([u8; 48], Vec<u8>) {
    let compressed: [u8; 48] = [
        0xb7, 0xf1, 0xd3, 0xa7, 0x31, 0x97, 0xd7, 0x94, 0x26, 0x95, 0x63, 0x8c, 0x4f, 0xa9, 0xac,
        0x0f, 0xc3, 0x68, 0x8c, 0x4f, 0x97, 0x74, 0xb9, 0x05, 0xa1, 0x4e, 0x3a, 0x3f, 0x17, 0x1b,
        0xac, 0x58, 0x6c, 0x55, 0xe8, 0x3f, 0xf9, 0x7a, 0x1a, 0xef, 0xfb, 0x3a, 0xf0, 0x0a, 0xdb,
        0x22, 0xc6, 0xbb,
    ];
    let uncompressed: [u8; 96] = [
        // X coordinate (48-byte big-endian)
        0x17, 0xf1, 0xd3, 0xa7, 0x31, 0x97, 0xd7, 0x94, 0x26, 0x95, 0x63, 0x8c, 0x4f, 0xa9, 0xac,
        0x0f, 0xc3, 0x68, 0x8c, 0x4f, 0x97, 0x74, 0xb9, 0x05, 0xa1, 0x4e, 0x3a, 0x3f, 0x17, 0x1b,
        0xac, 0x58, 0x6c, 0x55, 0xe8, 0x3f, 0xf9, 0x7a, 0x1a, 0xef, 0xfb, 0x3a, 0xf0, 0x0a, 0xdb,
        0x22, 0xc6, 0xbb, // Negated Y coordinate (p - y, 48-byte big-endian)
        0x11, 0x4d, 0x1d, 0x68, 0x55, 0xd5, 0x45, 0xa8, 0xaa, 0x7d, 0x76, 0xc8, 0xcf, 0x2e, 0x21,
        0xf2, 0x67, 0x81, 0x6a, 0xef, 0x1d, 0xb5, 0x07, 0xc9, 0x66, 0x55, 0xb9, 0xd5, 0xca, 0xac,
        0x42, 0x36, 0x4e, 0x6f, 0x38, 0xba, 0x0e, 0xcb, 0x75, 0x1b, 0xad, 0x54, 0xdc, 0xd6, 0xb9,
        0x39, 0xc2, 0xca,
    ];
    let mut expected = Vec::with_capacity(4 * uncompressed.len());
    for _ in 0..4 {
        expected.extend_from_slice(&uncompressed);
    }
    (compressed, expected)
}

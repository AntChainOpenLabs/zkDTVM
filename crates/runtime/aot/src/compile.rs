use std::{
    fs,
    io::BufWriter,
    path::{Path, PathBuf},
    process::{Command, ExitStatus},
};

use rv32::Image;
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::normalized::NormalizedProgram;

/// Version of the normalized program format and native artifact identity.
pub const AOT_ABI_VERSION: u32 = 1;

/// Every input that can change a compiled artifact's meaning.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AotCacheKey {
    /// SHA-256 of the complete ELF file bytes, independent of its path.
    pub elf_sha256: [u8; 32],
    pub guest_abi_version: u32,
    pub aot_abi_version: u32,
    /// Digest of the selected compiler paths and binary contents.
    pub compiler_fingerprint: [u8; 32],
    /// Ordered, tool-prefixed arguments; ordering contributes to the cache identity.
    pub compiler_flags: Vec<String>,
    /// Host architecture/OS string for the generated native library.
    pub target: String,
}

impl AotCacheKey {
    /// Combine an already-hashed ELF digest with the selected toolchain and target.
    pub fn from_elf_digest(
        elf_sha256: [u8; 32],
        compiler_fingerprint: [u8; 32],
        compiler_flags: Vec<String>,
        target: String,
    ) -> Self {
        Self {
            elf_sha256,
            guest_abi_version: abi::GUEST_ABI_VERSION,
            aot_abi_version: AOT_ABI_VERSION,
            compiler_fingerprint,
            compiler_flags,
            target,
        }
    }

    #[must_use]
    /// SHA-256 cache key using LE integers and length-prefixed strings in field order.
    pub fn fingerprint(&self) -> String {
        let mut hash = Sha256::new();
        hash.update(self.elf_sha256);
        hash.update(self.guest_abi_version.to_le_bytes());
        hash.update(self.aot_abi_version.to_le_bytes());
        hash.update(self.compiler_fingerprint);
        hash.update((self.target.len() as u64).to_le_bytes());
        hash.update(self.target.as_bytes());
        for flag in &self.compiler_flags {
            hash.update((flag.len() as u64).to_le_bytes());
            hash.update(flag.as_bytes());
        }
        format!("{:x}", hash.finalize())
    }
}

#[derive(Error, Debug, PartialEq, Eq)]
pub enum Rv2x86CompileError {
    #[error("dynlib path is a directory")]
    DynlibPathIsDirectory,
    #[error("rv2x86 not found")]
    Rv2x86NotFound,
    #[error("rv2x86 execute failed with status: {0} and stderr:\n{1}")]
    Rv2x86ExecuteFailed(ExitStatus, String),
    #[error("gcc not found")]
    GccNotFound,
    #[error("gcc execute fail with status: {0} and stderr:\n{1}")]
    GccExecuteFailed(ExitStatus, String),
    #[error("cannot create or publish AOT artifact: {0}")]
    ArtifactIo(String),
}

fn find_executable(name: &str) -> Option<PathBuf> {
    std::env::var_os("PATH").and_then(|path| {
        std::env::split_paths(&path)
            .map(|directory| directory.join(name))
            .find(|candidate| candidate.is_file())
    })
}

fn compiler_fingerprint(rv2x86: &Path, gcc: &Path) -> Result<[u8; 32], Rv2x86CompileError> {
    let mut hash = Sha256::new();
    for (path, error) in
        [(rv2x86, Rv2x86CompileError::Rv2x86NotFound), (gcc, Rv2x86CompileError::GccNotFound)]
    {
        let path_bytes = path.as_os_str().as_encoded_bytes();
        hash.update((path_bytes.len() as u64).to_le_bytes());
        hash.update(path_bytes);
        let bytes = fs::read(path).map_err(|_| error)?;
        hash.update((bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    }
    Ok(hash.finalize().into())
}

struct CompilerArguments {
    gcc: [&'static str; 3],
    memory_range: String,
}

impl CompilerArguments {
    fn new() -> Self {
        Self {
            gcc: ["-shared", "-fPIC", "-s"],
            memory_range: format!("32:{}", abi::consts::KOALABEAR_PRIME.next_multiple_of(4)),
        }
    }

    fn cache_flags(&self) -> Vec<String> {
        std::iter::once(format!("rv2x86:-b={}", self.memory_range))
            .chain(self.gcc.iter().map(|flag| format!("gcc:{flag}")))
            .collect()
    }
}

/// Compile an AOT artifact for fixed-window execution.
///
/// The compiler and GCC are resolved from PATH. An existing file at the derived cache
/// path is trusted and returned without loading it.
/// Compilation/linking use a private sibling directory; successful output atomically
/// replaces the selected cache entry.
pub fn compile(
    image: &Image,
    elf_sha256: [u8; 32],
    cache: &Path,
) -> Result<PathBuf, Rv2x86CompileError> {
    let rv2x86 = find_executable("rv2x86").ok_or(Rv2x86CompileError::Rv2x86NotFound)?;
    let gcc = find_executable("gcc").ok_or(Rv2x86CompileError::GccNotFound)?;
    compile_with_tools(image, elf_sha256, cache, false, &rv2x86, &gcc)
}

fn compile_with_tools(
    image: &Image,
    elf_sha256: [u8; 32],
    cache: &Path,
    force_recompile: bool,
    rv2x86: &Path,
    gcc: &Path,
) -> Result<PathBuf, Rv2x86CompileError> {
    let compiler_fingerprint = compiler_fingerprint(rv2x86, gcc)?;
    let arguments = CompilerArguments::new();
    let target = format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS);

    let cache_key = AotCacheKey::from_elf_digest(
        elf_sha256,
        compiler_fingerprint,
        arguments.cache_flags(),
        target,
    );
    let dynlib_path = cache.join(format!("{}.window.so", cache_key.fingerprint()));

    if dynlib_path.exists() {
        if dynlib_path.is_dir() {
            return Err(Rv2x86CompileError::DynlibPathIsDirectory);
        } else if !force_recompile {
            return Ok(dynlib_path);
        }
    }

    fs::create_dir_all(cache).map_err(|error| Rv2x86CompileError::ArtifactIo(error.to_string()))?;

    // Both compilers write only into a private sibling directory. Readers see the previous
    // complete artifact until the successful linker output is atomically renamed into place.
    let temporary = tempfile::Builder::new()
        .prefix(".zkdtvm-aot-")
        .tempdir_in(cache)
        .map_err(|error| Rv2x86CompileError::ArtifactIo(error.to_string()))?;
    let normalized_path = temporary.path().join("program.rv32");
    let asm_path = temporary.path().join("program.S");
    let compiled_path = temporary.path().join("program.so");

    fs::File::create(&normalized_path)
        .and_then(|file| NormalizedProgram(image).write(BufWriter::new(file)))
        .map_err(|error| Rv2x86CompileError::ArtifactIo(error.to_string()))?;

    let sanitized_path = |tool: &Path| {
        let mut entries = Vec::<std::path::PathBuf>::new();
        if let Some(parent) = tool.parent().filter(|p| !p.as_os_str().is_empty()) {
            entries.push(parent.to_path_buf());
        }
        for standard in ["/usr/local/bin", "/usr/bin", "/bin"] {
            let dir = Path::new(standard);
            if !entries.iter().any(|existing| existing == dir) {
                entries.push(dir.to_path_buf());
            }
        }
        std::env::join_paths(entries).unwrap_or_else(|_| std::ffi::OsString::from("/usr/bin:/bin"))
    };

    let mut rv2x86_command = Command::new(rv2x86);
    rv2x86_command
        .env_clear()
        .env("PATH", sanitized_path(rv2x86))
        .env("TMPDIR", temporary.path())
        .current_dir(temporary.path())
        .arg("-i")
        .arg(&normalized_path)
        .arg("-o")
        .arg(&asm_path)
        .arg("-b")
        .arg(&arguments.memory_range);

    match rv2x86_command.output() {
        Ok(output) => {
            if !output.status.success() {
                return Err(Rv2x86CompileError::Rv2x86ExecuteFailed(
                    output.status,
                    String::from_utf8_lossy(&output.stderr).into_owned(),
                ));
            }
        }
        Err(_) => return Err(Rv2x86CompileError::Rv2x86NotFound),
    }

    let mut gcc_command = Command::new(gcc);
    gcc_command
        .env_clear()
        .env("PATH", sanitized_path(gcc))
        .env("TMPDIR", temporary.path())
        .current_dir(temporary.path())
        .args(arguments.gcc)
        .arg(&asm_path)
        .arg("-o")
        .arg(&compiled_path);

    match gcc_command.output() {
        Ok(output) => {
            if !output.status.success() {
                return Err(Rv2x86CompileError::GccExecuteFailed(
                    output.status,
                    String::from_utf8_lossy(&output.stderr).into_owned(),
                ));
            }
        }
        Err(_) => return Err(Rv2x86CompileError::GccNotFound),
    }

    fs::rename(&compiled_path, &dynlib_path)
        .map_err(|error| Rv2x86CompileError::ArtifactIo(error.to_string()))?;

    Ok(dynlib_path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[test]
    fn failed_link_does_not_publish_partial_output_or_replace_success() {
        use std::os::unix::fs::PermissionsExt;

        let root = tempfile::tempdir().unwrap();
        let image = Image::default();
        let rv2x86 = root.path().join("rv2x86");
        let gcc = root.path().join("gcc");
        let failure = root.path().join("fail-link");
        fs::write(&rv2x86, "#!/bin/sh\nprintf assembly > \"$4\"\n").unwrap();
        fs::write(&gcc, format!(
            "#!/bin/sh\nprintf partial > \"$6\"\nif test -f '{}'; then echo deliberate-link-failure >&2; exit 23; fi\nprintf complete > \"$6\"\n",
            failure.display()
        )).unwrap();
        for tool in [&rv2x86, &gcc] {
            fs::set_permissions(tool, fs::Permissions::from_mode(0o700)).unwrap();
        }
        let elf_sha256: [u8; 32] = Sha256::digest(b"input ELF").into();
        let compile =
            |force| compile_with_tools(&image, elf_sha256, root.path(), force, &rv2x86, &gcc);
        fs::write(&failure, "").unwrap();
        let error = compile(false).unwrap_err();
        assert!(
            matches!(error, Rv2x86CompileError::GccExecuteFailed(_, ref stderr) if stderr.contains("deliberate-link-failure"))
        );
        assert!(!fs::read_dir(root.path()).unwrap().any(|entry| {
            let path = entry.unwrap().path();
            path.extension().is_some_and(|ext| ext == "so") || path.is_dir()
        }));

        fs::remove_file(&failure).unwrap();
        let artifact = compile(false).unwrap();
        assert_eq!(fs::read(&artifact).unwrap(), b"complete");
        fs::write(&failure, "").unwrap();
        assert_eq!(
            compile(false).unwrap(),
            artifact,
            "cache hit must not invoke the failing linker"
        );
        assert!(matches!(compile(true), Err(Rv2x86CompileError::GccExecuteFailed(_, _))));
        assert_eq!(fs::read(&artifact).unwrap(), b"complete");
        assert!(!fs::read_dir(root.path()).unwrap().any(|entry| entry.unwrap().path().is_dir()));
    }

    #[test]
    fn cache_key_covers_every_compatibility_axis() {
        let base = AotCacheKey {
            elf_sha256: [7; 32],
            guest_abi_version: 5,
            aot_abi_version: AOT_ABI_VERSION,
            compiler_fingerprint: [3; 32],
            compiler_flags: vec!["-O2".into()],
            target: "x86_64-linux".into(),
        };
        let baseline = base.fingerprint();
        let mut variants = Vec::new();
        let mut key = base.clone();
        key.elf_sha256[0] ^= 1;
        variants.push(key);
        let mut key = base.clone();
        key.guest_abi_version += 1;
        variants.push(key);
        let mut key = base.clone();
        key.aot_abi_version += 1;
        variants.push(key);
        let mut key = base.clone();
        key.compiler_fingerprint[0] ^= 1;
        variants.push(key);
        let mut key = base.clone();
        key.compiler_flags.push("-g".into());
        variants.push(key);
        let mut key = base.clone();
        key.target.push('x');
        variants.push(key);
        assert!(variants.into_iter().all(|key| key.fingerprint() != baseline));
    }
}

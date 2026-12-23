use std::{
    fs,
    io::BufWriter,
    path::{Path, PathBuf},
    process::{Command, ExitStatus},
};

use rv64::Image;
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::normalized::NormalizedProgram;

/// Version of the normalized program format and native artifact identity.
pub const AOT_ABI_VERSION: u32 = 3;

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
pub enum CompileError {
    #[error("dynlib path is a directory")]
    DynlibPathIsDirectory,
    #[error("rv64tox86 not found")]
    TranslatorNotFound,
    #[error("gcc not found")]
    GccNotFound,
    #[error("cannot {action} {path}: {reason}")]
    ToolIo { action: &'static str, path: PathBuf, reason: String },
    #[error("{path} failed with status {status}: {stderr}")]
    ToolFailed { path: PathBuf, status: ExitStatus, stderr: String },
    #[error("cannot create or publish AOT artifact: {0}")]
    ArtifactIo(String),
}

fn executable(path: &Path) -> bool {
    if !path.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        let Ok(name) = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()) else {
            return false;
        };
        // SAFETY: name is a live, NUL-terminated pathname.
        unsafe { libc::access(name.as_ptr(), libc::X_OK) == 0 }
    }
    #[cfg(not(unix))]
    {
        true
    }
}

fn find_executable(name: &str, path: &std::ffi::OsStr, cwd: &Path) -> Option<PathBuf> {
    // Keep the invocation name even when the selected tool is a symlink.
    std::env::split_paths(path)
        .map(|dir| cwd.join(dir).join(name))
        .find(|candidate| executable(candidate))
}

fn run_tool(command: &mut Command) -> Result<(), CompileError> {
    let path = PathBuf::from(command.get_program());
    let output = command.output().map_err(|error| CompileError::ToolIo {
        action: "start",
        path: path.clone(),
        reason: error.to_string(),
    })?;
    if !output.status.success() {
        return Err(CompileError::ToolFailed {
            path,
            status: output.status,
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }
    Ok(())
}

fn compiler_fingerprint(rv64tox86: &Path, gcc: &Path) -> Result<[u8; 32], CompileError> {
    let mut hash = Sha256::new();
    for path in [rv64tox86, gcc] {
        let path_bytes = path.as_os_str().as_encoded_bytes();
        hash.update((path_bytes.len() as u64).to_le_bytes());
        hash.update(path_bytes);
        let bytes = fs::read(path).map_err(|error| CompileError::ToolIo {
            action: "read",
            path: path.to_owned(),
            reason: error.to_string(),
        })?;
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
            // Higher addresses return to the sparse memory handler.
            memory_range: format!("32:{}", 1u64 << 32),
        }
    }

    fn cache_flags(&self) -> Vec<String> {
        // This flag label is part of the ABI v3 cache key.
        std::iter::once(format!("rv2x86:-b={}", self.memory_range))
            .chain(self.gcc.iter().map(|flag| format!("gcc:{flag}")))
            .collect()
    }
}

/// Compile an AOT artifact for fixed-window execution.
///
/// Resolves `rv64tox86` and `gcc` from `PATH`. A cache hit returns the existing
/// artifact without loading it. On a miss, both tools run in a private directory
/// and the linked library is published with an atomic rename.
pub fn compile(image: &Image, elf_sha256: [u8; 32], cache: &Path) -> Result<PathBuf, CompileError> {
    if !cache.is_absolute() {
        return Err(CompileError::ArtifactIo("expected absolute RV64 cache path".into()));
    }
    let cwd =
        std::env::current_dir().map_err(|error| CompileError::ArtifactIo(error.to_string()))?;
    let path = std::env::var_os("PATH").ok_or(CompileError::TranslatorNotFound)?;
    let rv64tox86 =
        find_executable("rv64tox86", &path, &cwd).ok_or(CompileError::TranslatorNotFound)?;
    let gcc = find_executable("gcc", &path, &cwd).ok_or(CompileError::GccNotFound)?;
    compile_with_tools(image, elf_sha256, cache, &rv64tox86, &gcc)
}

fn compile_with_tools(
    image: &Image,
    elf_sha256: [u8; 32],
    cache: &Path,
    rv64tox86: &Path,
    gcc: &Path,
) -> Result<PathBuf, CompileError> {
    let compiler_fingerprint = compiler_fingerprint(rv64tox86, gcc)?;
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
            return Err(CompileError::DynlibPathIsDirectory);
        }
        return Ok(dynlib_path);
    }
    build_artifact(image, &dynlib_path, arguments, rv64tox86, gcc)?;
    Ok(dynlib_path)
}

fn build_artifact(
    image: &Image,
    dynlib_path: &Path,
    arguments: CompilerArguments,
    rv64tox86: &Path,
    gcc: &Path,
) -> Result<(), CompileError> {
    let cache = dynlib_path.parent().expect("absolute artifact path");
    fs::create_dir_all(cache).map_err(|error| CompileError::ArtifactIo(error.to_string()))?;

    let temporary = tempfile::Builder::new()
        .prefix(".zkdtvm-aot-")
        .tempdir_in(cache)
        .map_err(|error| CompileError::ArtifactIo(error.to_string()))?;
    let normalized_path = temporary.path().join("program.rv64");
    let asm_path = temporary.path().join("program.S");
    let compiled_path = temporary.path().join("program.so");

    fs::File::create(&normalized_path)
        .and_then(|file| NormalizedProgram(image).write(BufWriter::new(file)))
        .map_err(|error| CompileError::ArtifactIo(error.to_string()))?;

    let command = |tool: &Path| -> Result<Command, CompileError> {
        let parent = tool.parent().expect("absolute compiler path");
        let mut entries = vec![parent];
        for standard in ["/usr/local/bin", "/usr/bin", "/bin"] {
            let dir = Path::new(standard);
            if dir != parent {
                entries.push(dir);
            }
        }
        let path = std::env::join_paths(entries).map_err(|error| CompileError::ToolIo {
            action: "set PATH for",
            path: tool.to_owned(),
            reason: error.to_string(),
        })?;
        let mut cmd = Command::new(tool);
        cmd.env_clear()
            .env("PATH", path)
            .env("TMPDIR", temporary.path())
            .current_dir(temporary.path());
        Ok(cmd)
    };

    run_tool(
        command(rv64tox86)?
            .arg("-i")
            .arg(&normalized_path)
            .arg("-o")
            .arg(&asm_path)
            .arg("-b")
            .arg(&arguments.memory_range),
    )?;
    run_tool(command(gcc)?.args(arguments.gcc).arg(&asm_path).arg("-o").arg(&compiled_path))?;

    fs::rename(&compiled_path, dynlib_path)
        .map_err(|error| CompileError::ArtifactIo(error.to_string()))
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
        let tools = tempfile::tempdir().unwrap();
        let path = std::env::join_paths(["blocked", "tools"]).unwrap();
        for dir in ["blocked", "tools"] {
            fs::create_dir(tools.path().join(dir)).unwrap();
        }
        let rv64tox86 = tools.path().join("tools/rv64tox86");
        let gcc = tools.path().join("tools/gcc");
        let failure = root.path().join("fail-link");
        fs::write(&rv64tox86, "#!/bin/sh\nprintf assembly > \"$4\"\n").unwrap();
        fs::write(&gcc, format!(
            "#!/bin/sh\nprintf partial > \"$6\"\nif test -f '{}'; then echo deliberate-link-failure >&2; exit 23; fi\nprintf complete > \"$6\"\n",
            failure.display()
        )).unwrap();
        for tool in [&rv64tox86, &gcc] {
            let name = tool.file_name().unwrap().to_str().unwrap();
            fs::write(tools.path().join("blocked").join(name), "").unwrap();
            fs::set_permissions(tool, fs::Permissions::from_mode(0o700)).unwrap();
        }
        let rv64tox86 = find_executable("rv64tox86", &path, tools.path()).unwrap();
        let gcc = find_executable("gcc", &path, tools.path()).unwrap();
        let elf_sha256: [u8; 32] = Sha256::digest(b"input ELF").into();
        let compile = || compile_with_tools(&image, elf_sha256, root.path(), &rv64tox86, &gcc);
        fs::write(&failure, "").unwrap();
        let error = compile().unwrap_err();
        assert!(matches!(
            error,
            CompileError::ToolFailed { ref stderr, .. } if stderr.contains("deliberate-link-failure")
        ));
        assert!(!fs::read_dir(root.path()).unwrap().any(|entry| {
            let path = entry.unwrap().path();
            path.extension().is_some_and(|ext| ext == "so") || path.is_dir()
        }));

        fs::remove_file(&failure).unwrap();
        let artifact = compile().unwrap();
        assert_eq!(fs::read(&artifact).unwrap(), b"complete");
        fs::write(&failure, "").unwrap();
        assert_eq!(compile().unwrap(), artifact, "cache hit must not invoke the failing linker");
        assert!(matches!(
            build_artifact(&image, &artifact, CompilerArguments::new(), &rv64tox86, &gcc),
            Err(CompileError::ToolFailed { .. })
        ));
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

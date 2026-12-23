use std::{
    env, fs,
    io::{self, Read},
    path::{Path, PathBuf},
    process::{Command, ExitCode},
    thread,
    time::Duration,
};

/// Minimal SHA-256 implementation so the wrapper can be compiled directly by the pinned rustc,
/// before Cargo starts compiling the guest dependency graph.
#[derive(Clone)]
struct Sha256 {
    state: [u32; 8],
    buffer: [u8; 64],
    buffer_len: usize,
    bytes: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
                0x5be0cd19,
            ],
            buffer: [0; 64],
            buffer_len: 0,
            bytes: 0,
        }
    }

    fn update(&mut self, mut input: &[u8]) {
        self.bytes = self.bytes.checked_add(input.len() as u64).expect("SHA-256 input too large");
        if self.buffer_len != 0 {
            let take = (64 - self.buffer_len).min(input.len());
            self.buffer[self.buffer_len..self.buffer_len + take].copy_from_slice(&input[..take]);
            self.buffer_len += take;
            input = &input[take..];
            if self.buffer_len == 64 {
                let block = self.buffer;
                self.compress(&block);
                self.buffer_len = 0;
            } else {
                return;
            }
        }
        while input.len() >= 64 {
            self.compress(input[..64].try_into().expect("64-byte chunk"));
            input = &input[64..];
        }
        self.buffer[..input.len()].copy_from_slice(input);
        self.buffer_len = input.len();
    }

    fn compress(&mut self, block: &[u8; 64]) {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut words = [0u32; 64];
        for (index, bytes) in block.chunks_exact(4).enumerate() {
            words[index] = u32::from_be_bytes(bytes.try_into().expect("four-byte word"));
        }
        for index in 16..64 {
            let s0 = words[index - 15].rotate_right(7)
                ^ words[index - 15].rotate_right(18)
                ^ (words[index - 15] >> 3);
            let s1 = words[index - 2].rotate_right(17)
                ^ words[index - 2].rotate_right(19)
                ^ (words[index - 2] >> 10);
            words[index] =
                words[index - 16].wrapping_add(s0).wrapping_add(words[index - 7]).wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for index in 0..64 {
            let sigma1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choose = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(sigma1)
                .wrapping_add(choose)
                .wrapping_add(K[index])
                .wrapping_add(words[index]);
            let sigma0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = sigma0.wrapping_add(majority);
            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        for (state, value) in self.state.iter_mut().zip([a, b, c, d, e, f, g, h]) {
            *state = state.wrapping_add(value);
        }
    }

    fn finish(mut self) -> [u8; 32] {
        let bit_len = self.bytes.checked_mul(8).expect("SHA-256 input too large");
        self.buffer[self.buffer_len] = 0x80;
        self.buffer_len += 1;
        if self.buffer_len > 56 {
            self.buffer[self.buffer_len..].fill(0);
            let block = self.buffer;
            self.compress(&block);
            self.buffer = [0; 64];
        } else {
            self.buffer[self.buffer_len..56].fill(0);
        }
        self.buffer[56..].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buffer;
        self.compress(&block);

        let mut digest = [0u8; 32];
        for (output, word) in digest.chunks_exact_mut(4).zip(self.state) {
            output.copy_from_slice(&word.to_be_bytes());
        }
        digest
    }
}

struct Identity(Sha256);

impl Identity {
    fn new() -> Self {
        Self(Sha256::new())
    }

    fn field(&mut self, label: &str, value: &[u8]) {
        self.0.update(&(label.len() as u64).to_be_bytes());
        self.0.update(label.as_bytes());
        self.0.update(&(value.len() as u64).to_be_bytes());
        self.0.update(value);
    }

    fn file(&mut self, label: &str, path: &Path) -> io::Result<()> {
        let mut file = fs::File::open(path)?;
        let mut contents = Vec::new();
        file.read_to_end(&mut contents)?;
        self.field(label, &contents);
        Ok(())
    }

    fn finish(self) -> String {
        self.0.finish().iter().map(|byte| format!("{byte:02x}")).collect()
    }
}

// The wrapper is compiled by rustc alone. Recognize only direct dependency
// keys and splice their values without rewriting the rest of the manifest.
fn dependency_path(key: &[&str]) -> bool {
    if key.contains(&"\0") {
        return false;
    }
    match key {
        [table, _, "path"] | ["target", _, table, _, "path"] => {
            matches!(*table, "dependencies" | "dev-dependencies" | "build-dependencies")
        }
        ["workspace", "dependencies", _, "path"] | ["patch", _, _, "path"] => true,
        _ => false,
    }
}

fn basic_string(raw: &str) -> Option<String> {
    let mut chars = raw.chars();
    let mut value = String::new();
    while let Some(c) = chars.next() {
        value.push(if c == '\\' {
            match chars.next()? {
                'b' => '\x08',
                't' => '\t',
                'n' => '\n',
                'f' => '\x0c',
                'r' => '\r',
                'e' => '\x1b',
                c @ ('"' | '\\') => c,
                code @ ('x' | 'u' | 'U') => {
                    let digits = match code {
                        'x' => 2,
                        'u' => 4,
                        _ => 8,
                    };
                    let mut n = 0;
                    for _ in 0..digits {
                        n = (n << 4) | chars.next()?.to_digit(16)?;
                    }
                    char::from_u32(n)?
                }
                _ => return None,
            }
        } else {
            c
        });
    }
    Some(value)
}

// Consume embedded TOML-looking lines too. Multiline strings are opaque.
fn quoted(bytes: &[u8], start: usize) -> Option<(usize, bool)> {
    let quote = bytes[start];
    let multi = bytes[start..].starts_with(&[quote; 3]);
    let mut i = start + if multi { 3 } else { 1 };
    while i < bytes.len() {
        if bytes[i] == quote {
            if !multi {
                return Some((i + 1, false));
            }
            let begin = i;
            while bytes.get(i) == Some(&quote) {
                i += 1;
            }
            if i - begin >= 3 {
                return Some((i, true));
            }
        } else {
            i += if quote == b'"' && bytes[i] == b'\\' { 2 } else { 1 };
        }
    }
    None
}

fn normalize_manifest(contents: &[u8]) -> Vec<u8> {
    let Ok(text) = std::str::from_utf8(contents) else { return contents.to_vec() };
    let mut output = Vec::with_capacity(contents.len());
    let mut copied = 0;
    let mut key = Vec::new();
    let mut table = 0;
    let mut inline = Vec::new();
    let mut array = 0;
    let mut value = false;
    let mut header = false;
    let bare = |c: u8| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-');
    let mut i = 0;
    while i < contents.len() {
        let start = i;
        let c = contents[i];
        i += 1;
        match c {
            b'#' => i += text[i..].find('\n').unwrap_or(contents.len() - i),
            b'\'' | b'"' => {
                let Some((end, multi)) = quoted(contents, start) else { break };
                i = end;
                if array != 0 {
                    continue;
                }
                let raw = &text[start + 1..end - 1];
                let escaped = c == b'"' && raw.contains('\\');
                if !value {
                    key.push(if multi || escaped { "\0" } else { raw });
                } else if !multi && dependency_path(&key) {
                    let decoded;
                    let path = if escaped {
                        let Some(s) = basic_string(raw) else { continue };
                        decoded = s;
                        decoded.as_str()
                    } else {
                        raw
                    };
                    if Path::new(path).is_absolute() {
                        output.extend_from_slice(&contents[copied..start + 1]);
                        output.extend_from_slice(b"<absolute-path>");
                        copied = end - 1;
                    }
                }
            }
            b'[' if value => array += 1,
            b']' if array != 0 => array -= 1,
            _ if array != 0 => (),
            b'[' => {
                key.clear();
                header = true;
                if contents.get(i) == Some(&b'[') {
                    key.push("\0");
                    i += 1;
                }
            }
            b']' if header => {
                table = key.len();
                header = false;
            }
            b'=' => value = true,
            b'{' if value => {
                inline.push(key.len());
                value = false;
            }
            b'}' => {
                inline.pop();
                value = true;
            }
            b',' | b'\n' => {
                key.truncate(inline.last().copied().unwrap_or(table));
                value = false;
            }
            _ if !value && bare(c) => {
                while i < contents.len() && bare(contents[i]) {
                    i += 1;
                }
                key.push(&text[start..i]);
            }
            _ => (),
        }
    }
    output.extend_from_slice(&contents[copied..]);
    output
}

fn collect_tree(
    directory: &Path,
    excluded: &[PathBuf],
    output: &mut Vec<PathBuf>,
) -> io::Result<()> {
    let mut entries = fs::read_dir(directory)?.collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        let path = entry.path();
        if entry.file_name() == ".git" {
            continue;
        }
        let metadata = fs::symlink_metadata(&path)?;
        if metadata.is_dir() {
            if !excluded.contains(&path) {
                collect_tree(&path, excluded, output)?;
            }
        } else if metadata.is_file() || metadata.file_type().is_symlink() {
            output.push(path);
        }
    }
    Ok(())
}

fn hash_crate_tree(identity: &mut Identity, manifest_dir: &Path) -> io::Result<()> {
    let mut paths = Vec::new();
    // Exclude the package's default target directory and the builder's private
    // guest target. A file or nested source directory named "target" is input.
    let mut excluded = vec![manifest_dir.join("target")];
    if let Some(target) = env::var_os("CARGO_TARGET_DIR").and_then(|p| fs::canonicalize(p).ok()) {
        excluded.push(target);
    }
    collect_tree(manifest_dir, &excluded, &mut paths)?;
    for path in paths {
        let relative = path.strip_prefix(manifest_dir).expect("crate file is below manifest");
        identity.field("crate-path", relative.to_string_lossy().as_bytes());
        let metadata = fs::symlink_metadata(&path)?;
        if metadata.file_type().is_symlink() {
            let target = fs::read_link(&path)?;
            let stable_target = target.file_name().unwrap_or_default().to_string_lossy();
            identity.field("crate-symlink", stable_target.as_bytes());
        } else if relative.file_name().is_some_and(|name| name == "Cargo.toml") {
            identity.field("crate-file", &normalize_manifest(&fs::read(path)?));
        } else {
            identity.file("crate-file", &path)?;
        }
    }
    Ok(())
}

fn stable_path(path: &Path, manifest_dir: Option<&Path>) -> String {
    if let Some(root) = manifest_dir {
        if let Ok(relative) = path.strip_prefix(root) {
            return format!("<crate>/{}", relative.display());
        }
    }
    if path.is_absolute() {
        format!("<external>/{}", path.file_name().unwrap_or_default().to_string_lossy())
    } else {
        path.to_string_lossy().into_owned()
    }
}

fn hash_extern(identity: &mut Identity, argument: &str) -> io::Result<()> {
    let Some((name, path)) = argument.split_once('=') else {
        identity.field("extern", argument.as_bytes());
        return Ok(());
    };
    identity.field("extern-name", name.as_bytes());
    let path = Path::new(path);
    if path.is_file() {
        let mut sidecar = path.as_os_str().to_owned();
        sidecar.push(".dtvm-unit-id");
        let sidecar = PathBuf::from(sidecar);
        let generated_in_target = env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .is_some_and(|target| path.starts_with(target));
        if generated_in_target {
            // Cargo can start a dependant as soon as pipelined metadata appears, before the
            // dependency wrapper has returned.  Never fall back to Cargo's path-derived archive
            // bytes for an artifact built by this wrapper; wait for its atomic identity record.
            for _ in 0..3_000 {
                if sidecar.is_file() {
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
            if !sidecar.is_file() {
                return Err(io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("missing stable unit identity for target artifact {}", path.display()),
                ));
            }
        }
        if sidecar.is_file() {
            // Rust archives and metadata contain Cargo's path-derived `extra-filename`, even when
            // their semantic crate disambiguator is stable.  Bind dependants to the complete unit
            // identity emitted by this wrapper instead of those path-derived container bytes.
            identity.file("extern-unit-identity", &sidecar)?;
        } else {
            identity.file("extern-content", path)?;
        }
    } else {
        identity.field("extern-missing", path.file_name().unwrap_or_default().as_encoded_bytes());
    }
    Ok(())
}

fn hash_search_path(identity: &mut Identity, argument: &str) -> io::Result<()> {
    let (kind, raw_path) = argument.split_once('=').unwrap_or(("all", argument));
    identity.field("library-search-kind", kind.as_bytes());
    // Cargo's shared dependency directory is mutated concurrently and Rust dependency identity is
    // already bound by each `--extern` file. Native search paths, by contrast, contain linker input
    // not represented by `--extern` and are complete before the dependent rustc invocation.
    if kind != "native" {
        return Ok(());
    }
    let path = Path::new(raw_path);
    if !path.is_dir() {
        return Ok(());
    }
    let mut files = Vec::new();
    collect_tree(path, &[], &mut files)?;
    for file in files {
        let relative = file.strip_prefix(path).expect("library search file is below root");
        identity.field("library-path", relative.to_string_lossy().as_bytes());
        if fs::symlink_metadata(&file)?.is_file() {
            identity.file("library-content", &file)?;
        }
    }
    Ok(())
}

fn hash_invocation(
    identity: &mut Identity,
    args: &[String],
    manifest_dir: Option<&Path>,
) -> io::Result<()> {
    let mut index = 0;
    while index < args.len() {
        let arg = &args[index];
        let target = if arg == "--target" {
            args.get(index + 1).map(String::as_str)
        } else {
            arg.strip_prefix("--target=")
        };
        if let Some(target) = target {
            let path = Path::new(target);
            if path.extension().is_some_and(|ext| ext == "json") {
                // The JSON file can move between builds. Its stem and contents identify the target.
                identity
                    .field("target-name", path.file_stem().unwrap_or_default().as_encoded_bytes());
                identity.file("target-spec", path)?;
            } else {
                identity.field("target-name", target.as_bytes());
            }
            index += if arg == "--target" { 2 } else { 1 };
            continue;
        }
        if arg == "-C" {
            let value = args.get(index + 1).map(String::as_str).unwrap_or_default();
            if !value.starts_with("metadata=") && !value.starts_with("extra-filename=") {
                identity.field("codegen", value.as_bytes());
            }
            index += 2;
            continue;
        }
        if let Some(value) = arg.strip_prefix("-C") {
            if !value.is_empty()
                && !value.starts_with("metadata=")
                && !value.starts_with("extra-filename=")
            {
                identity.field("codegen", value.as_bytes());
            }
            index += 1;
            continue;
        }
        if arg == "--out-dir" {
            identity.field("argument", b"--out-dir=<artifact-directory>");
            index += 2;
            continue;
        }
        if arg.starts_with("--out-dir=") {
            identity.field("argument", b"--out-dir=<artifact-directory>");
            index += 1;
            continue;
        }
        if arg == "--extern" {
            hash_extern(identity, args.get(index + 1).map(String::as_str).unwrap_or_default())?;
            index += 2;
            continue;
        }
        if let Some(value) = arg.strip_prefix("--extern=") {
            hash_extern(identity, value)?;
            index += 1;
            continue;
        }
        if arg == "-L" {
            let value = args.get(index + 1).map(String::as_str).unwrap_or_default();
            hash_search_path(identity, value)?;
            index += 2;
            continue;
        }
        if let Some(value) = arg.strip_prefix("-L") {
            if !value.is_empty() {
                hash_search_path(identity, value)?;
                index += 1;
                continue;
            }
        }
        if arg == "--remap-path-prefix" {
            let value = args.get(index + 1).map(String::as_str).unwrap_or_default();
            let destination =
                value.split_once('=').map(|(_, destination)| destination).unwrap_or(value);
            identity.field("remap-destination", destination.as_bytes());
            index += 2;
            continue;
        }
        if let Some(value) = arg.strip_prefix("--remap-path-prefix=") {
            let destination =
                value.split_once('=').map(|(_, destination)| destination).unwrap_or(value);
            identity.field("remap-destination", destination.as_bytes());
            index += 1;
            continue;
        }
        if arg == "--emit" {
            let value = args.get(index + 1).map(String::as_str).unwrap_or_default();
            for output in value.split(',') {
                identity.field(
                    "emit",
                    output.split_once('=').map(|(kind, _)| kind).unwrap_or(output).as_bytes(),
                );
            }
            index += 2;
            continue;
        }
        if let Some(value) = arg.strip_prefix("--emit=") {
            for output in value.split(',') {
                identity.field(
                    "emit",
                    output.split_once('=').map(|(kind, _)| kind).unwrap_or(output).as_bytes(),
                );
            }
            index += 1;
            continue;
        }
        let path = Path::new(arg);
        if arg.ends_with(".rs") && path.is_file() {
            identity.field("source-path", stable_path(path, manifest_dir).as_bytes());
            identity.file("source-content", path)?;
        } else {
            let normalized = manifest_dir
                .and_then(|root| {
                    arg.strip_prefix(root.to_string_lossy().as_ref())
                        .map(|tail| format!("<crate>{tail}"))
                })
                .unwrap_or_else(|| arg.clone());
            identity.field("argument", normalized.as_bytes());
        }
        index += 1;
    }
    Ok(())
}

fn option_value(args: &[String], option: &str) -> Option<String> {
    args.iter().enumerate().find_map(|(index, argument)| {
        if argument == option {
            args.get(index + 1).cloned()
        } else {
            argument.strip_prefix(&format!("{option}=")).map(str::to_owned)
        }
    })
}

fn codegen_value(args: &[String], key: &str) -> Option<String> {
    let prefix = format!("{key}=");
    let mut index = 0;
    while index < args.len() {
        let argument = &args[index];
        let value = if argument == "-C" {
            index += 1;
            args.get(index).map(String::as_str)
        } else {
            argument.strip_prefix("-C").filter(|value| !value.is_empty())
        };
        if let Some(value) = value {
            if let Some(value) = value.strip_prefix(&prefix) {
                return Some(value.to_owned());
            }
        }
        index += 1;
    }
    None
}

fn write_unit_sidecars(args: &[String], metadata: &str) -> io::Result<()> {
    let Some(out_dir) = option_value(args, "--out-dir").map(PathBuf::from) else {
        return Ok(());
    };
    let Some(crate_name) = option_value(args, "--crate-name") else {
        return Ok(());
    };
    let suffix = codegen_value(args, "extra-filename").unwrap_or_default();
    let prefixes = [format!("lib{crate_name}{suffix}"), format!("{crate_name}{suffix}")];
    let contents = format!("zkdtvm-rustc-unit\n{metadata}\n");
    for entry in fs::read_dir(out_dir)? {
        let entry = entry?;
        if !entry.file_type()?.is_file() {
            continue;
        }
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.ends_with(".dtvm-unit-id")
            || !prefixes
                .iter()
                .any(|prefix| name == *prefix || name.starts_with(&format!("{prefix}.")))
        {
            continue;
        }
        let mut sidecar = entry.path().as_os_str().to_owned();
        sidecar.push(".dtvm-unit-id");
        let sidecar = PathBuf::from(sidecar);
        let mut temporary = sidecar.as_os_str().to_owned();
        temporary.push(format!(".tmp.{}", std::process::id()));
        let temporary = PathBuf::from(temporary);
        fs::write(&temporary, &contents)?;
        fs::rename(temporary, sidecar)?;
    }
    Ok(())
}

fn infer_manifest_dir(args: &[String]) -> Option<PathBuf> {
    for argument in args {
        let source = Path::new(argument);
        if !argument.ends_with(".rs") || !source.is_file() {
            continue;
        }
        let source = source.canonicalize().ok()?;
        let mut directory = source.parent()?.to_path_buf();
        loop {
            if directory.join("Cargo.toml").is_file() {
                return Some(directory);
            }
            if !directory.pop() {
                break;
            }
        }
    }
    None
}

fn stable_metadata(
    args: &[String],
    manifest_dir: Option<&Path>,
    package_identity: &[(&str, &str)],
) -> io::Result<String> {
    let mut identity = Identity::new();
    identity.field("format", b"zkdtvm-rustc-unit");
    for (name, value) in package_identity {
        identity.field(name, value.as_bytes());
    }
    if let Some(directory) = manifest_dir {
        hash_crate_tree(&mut identity, directory)?;
    }
    hash_invocation(&mut identity, args, manifest_dir)?;
    Ok(identity.finish())
}

fn run() -> Result<ExitCode, String> {
    let mut invocation: Vec<String> = env::args().skip(1).collect();
    if invocation.is_empty() {
        return Err("missing rustc path".to_owned());
    }
    let rustc = invocation.remove(0);
    let manifest_dir = infer_manifest_dir(&invocation).or_else(|| {
        env::var_os("CARGO_MANIFEST_DIR")
            .map(PathBuf::from)
            .filter(|directory| directory.join("Cargo.toml").is_file())
    });
    let package_values: Vec<(String, String)> =
        ["CARGO_PKG_NAME", "CARGO_PKG_VERSION", "CARGO_CRATE_NAME"]
            .into_iter()
            .filter_map(|name| env::var(name).ok().map(|value| (name.to_owned(), value)))
            .collect();
    let package_identity: Vec<(&str, &str)> =
        package_values.iter().map(|(name, value)| (name.as_str(), value.as_str())).collect();
    let metadata = stable_metadata(&invocation, manifest_dir.as_deref(), &package_identity)
        .map_err(|error| format!("failed to identify compilation unit: {error}"))?;
    let mut index = 0;
    while index + 1 < invocation.len() {
        if invocation[index] == "-C" {
            if invocation[index + 1].starts_with("metadata=") {
                invocation[index + 1] = format!("metadata={metadata}");
            }
            index += 2;
        } else {
            index += 1;
        }
    }
    for argument in &mut invocation {
        if argument.starts_with("-Cmetadata=") {
            *argument = format!("-Cmetadata={metadata}");
        }
    }
    let status = Command::new(rustc)
        .args(&invocation)
        .status()
        .map_err(|error| format!("failed to invoke rustc: {error}"))?;
    if status.success() {
        write_unit_sidecars(&invocation, &metadata)
            .map_err(|error| format!("failed to record compilation unit identity: {error}"))?;
    }
    let code = status.code().unwrap_or(1);
    Ok(ExitCode::from(if code == 0 { 0 } else { code.clamp(1, 255) as u8 }))
}

fn main() -> ExitCode {
    match run() {
        Ok(code) => code,
        Err(error) => {
            eprintln!("zkdtvm-rustc-wrapper: {error}");
            ExitCode::from(1)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{
        fs,
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::{stable_metadata, Sha256};

    fn temp_root(label: &str) -> std::path::PathBuf {
        let unique = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        std::env::temp_dir().join(format!("dt-wrapper-{label}-{unique}"))
    }

    fn crate_at(root: &std::path::Path, source: &str, dependency: &str) {
        fs::create_dir_all(root.join("src")).unwrap();
        fs::write(
            root.join("Cargo.toml"),
            format!(
                "[package]\nname='same-name'\nversion='1.0.0'\nedition='2021'\n[dependencies]\ndep={{ path=\"{dependency}\" }}\n"
            ),
        )
        .unwrap();
        fs::write(root.join("src/lib.rs"), source).unwrap();
    }

    fn args(root: &std::path::Path, external: &std::path::Path) -> Vec<String> {
        vec![
            "--crate-name".into(),
            "same_name".into(),
            root.join("src/lib.rs").to_string_lossy().into_owned(),
            "--target".into(),
            "riscv64im-antchain-zkvm-elf".into(),
            "--cfg".into(),
            "feature=\"accelerated\"".into(),
            "-C".into(),
            "opt-level=3".into(),
            "-C".into(),
            "metadata=path-derived-value".into(),
            "--extern".into(),
            format!("dep={}", external.display()),
        ]
    }

    fn write_sidecar(path: &std::path::Path, identity: &str) {
        let mut sidecar = path.as_os_str().to_owned();
        sidecar.push(".dtvm-unit-id");
        fs::write(std::path::PathBuf::from(sidecar), identity).unwrap();
    }

    #[test]
    fn embedded_build_directory_is_not_a_crate_input() {
        let root = temp_root("embedded");
        let default_target = root.join("target");
        let target = root.join("custom/elf-compilation/clang");
        for dir in [&default_target, &target] {
            fs::create_dir_all(dir).unwrap();
            fs::write(dir.join("generated"), b"build").unwrap();
        }
        let data = root.join("custom/invoice.elf");
        fs::write(&data, b"input").unwrap();
        let embedded = root.join("custom/target");
        fs::write(&embedded, b"data").unwrap();
        fs::create_dir_all(root.join("src/target")).unwrap();
        let source = root.join("src/target/mod.rs");
        fs::write(&source, b"").unwrap();
        let mut paths = Vec::new();
        super::collect_tree(&root, &[default_target, target], &mut paths).unwrap();
        assert_eq!(paths, [data, embedded, source]);
        fs::remove_dir_all(root).unwrap();
    }

    #[test]
    fn custom_target_identity_uses_its_name_and_contents_across_directories() {
        let left = temp_root("target-left");
        let right = temp_root("target-right");
        fs::create_dir(&left).unwrap();
        fs::create_dir(&right).unwrap();
        let left_spec = left.join("guest.json");
        let right_spec = right.join("guest.json");
        fs::write(&left_spec, "{}").unwrap();
        fs::write(&right_spec, "{}").unwrap();

        let left_id =
            stable_metadata(&["--target".into(), left_spec.display().to_string()], None, &[])
                .unwrap();
        let right_args = [format!("--target={}", right_spec.display())];
        assert_eq!(left_id, stable_metadata(&right_args, None, &[]).unwrap());

        fs::write(&right_spec, r#"{"arch":"riscv64"}"#).unwrap();
        assert_ne!(left_id, stable_metadata(&right_args, None, &[]).unwrap());

        fs::remove_dir_all(left).unwrap();
        fs::remove_dir_all(right).unwrap();
    }

    #[test]
    fn sha256_known_vector() {
        let mut hash = Sha256::new();
        hash.update(b"abc");
        let actual: String = hash.finish().iter().map(|byte| format!("{byte:02x}")).collect();
        assert_eq!(actual, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }

    #[test]
    fn only_direct_dependency_paths_are_normalized() {
        let paths = r#"[dependencies]
'a.b' = { "path" = '/one', version = "1" }
dep.path = "\u002ftwo"
[dev-dependencies.z]
path = "/three"
[build-dependencies]
x = { path = "/four", features = ["path"] }
[workspace.dependencies]
a = { path = '/five' }
[target.'cfg(unix)'.dependencies]
b = { version = "1", path = "/six" }
[patch."https://example.org"]
a = { path = '/seven' }
"#;
        let mut expected = paths.to_owned();
        for raw in ["/one", r"\u002ftwo", "/three", "/four", "/five", "/six", "/seven"] {
            expected = expected.replace(raw, "<absolute-path>");
        }
        assert_eq!(super::normalize_manifest(paths.as_bytes()), expected.as_bytes());
        let unchanged = r#"[dependencies]
x = { other_path = "/a", path = "../dep", note = 'path = "/b"' } # path = "/c"
y = { path = "\q/unknown" }
[package.metadata.dependencies]
x.path = "/d"
[workspace.metadata]
path = "/e"
text = """
[dependencies.z]
path = "/f"
"""
[[bin]]
path = "/g"
"#;
        assert_eq!(super::normalize_manifest(unchanged.as_bytes()), unchanged.as_bytes());
    }

    #[test]
    fn checkout_paths_are_normalized_but_source_and_extern_identity_are_not() {
        let left = temp_root("left");
        let right = temp_root("right");
        // Keep raw externs out of the crate tree so only --extern binds their contents.
        let externs = temp_root("raw-externs");
        fs::create_dir_all(&externs).unwrap();
        let left_extern = externs.join("left.rmeta");
        let right_extern = externs.join("right.rmeta");
        crate_at(&left, "pub fn value() -> u8 { 1 }\n", "/checkout-a/dependency");
        crate_at(&right, "pub fn value() -> u8 { 1 }\n", "/checkout-b/dependency");
        fs::write(&left_extern, b"same dependency metadata").unwrap();
        fs::write(&right_extern, b"same dependency metadata").unwrap();
        let package = [("CARGO_PKG_NAME", "same-name"), ("CARGO_PKG_VERSION", "1.0.0")];

        let left_id = stable_metadata(&args(&left, &left_extern), Some(&left), &package).unwrap();
        let right_id =
            stable_metadata(&args(&right, &right_extern), Some(&right), &package).unwrap();
        assert_eq!(left_id, right_id);
        for root in [&left, &right] {
            fs::create_dir(root.join("nested")).unwrap();
            fs::write(root.join("nested/Cargo.toml"), format!(
                "[dependencies]\n'dep.with.dot' = {{ path = '{}/dep' }}\n[package.metadata]\npath = '/fixed'\n", root.display()
            )).unwrap();
        }
        let left_id = stable_metadata(&args(&left, &left_extern), Some(&left), &package).unwrap();
        let current =
            || stable_metadata(&args(&right, &right_extern), Some(&right), &package).unwrap();
        assert_eq!(left_id, current());
        let nested = right.join("nested/Cargo.toml");
        let original = fs::read_to_string(&nested).unwrap();
        fs::write(&nested, original.replace("/fixed", "/changed")).unwrap();
        assert_ne!(left_id, current());
        fs::write(&nested, original).unwrap();
        let manifest = right.join("Cargo.toml");
        let original = fs::read_to_string(&manifest).unwrap();
        fs::write(&manifest, original.replace("1.0.0", "1.0.1")).unwrap();
        assert_ne!(left_id, current());
        fs::write(&manifest, original).unwrap();

        fs::write(right.join("src/lib.rs"), "pub fn value() -> u8 { 2 }\n").unwrap();
        let changed_source =
            stable_metadata(&args(&right, &right_extern), Some(&right), &package).unwrap();
        assert_ne!(left_id, changed_source);

        fs::write(right.join("src/lib.rs"), "pub fn value() -> u8 { 1 }\n").unwrap();
        fs::write(&right_extern, b"different dependency metadata").unwrap();
        let changed_extern =
            stable_metadata(&args(&right, &right_extern), Some(&right), &package).unwrap();
        assert_ne!(left_id, changed_extern);

        fs::remove_dir_all(externs).unwrap();
        fs::remove_dir_all(left).unwrap();
        fs::remove_dir_all(right).unwrap();
    }

    #[test]
    fn cargo_container_names_do_not_replace_semantic_extern_identity() {
        let left = temp_root("container-left");
        let right = temp_root("container-right");
        let externs = temp_root("container-externs");
        fs::create_dir_all(&externs).unwrap();
        let left_extern = externs.join("libdep-checkout-a.rlib");
        let right_extern = externs.join("libdep-checkout-b.rlib");
        crate_at(&left, "pub fn value() -> u8 { 1 }\n", "/checkout-a/dependency");
        crate_at(&right, "pub fn value() -> u8 { 1 }\n", "/checkout-b/dependency");
        fs::write(&left_extern, b"archive with Cargo suffix A").unwrap();
        fs::write(&right_extern, b"archive with Cargo suffix B").unwrap();
        write_sidecar(&left_extern, "zkdtvm-rustc-unit\nsemantic-dependency\n");
        write_sidecar(&right_extern, "zkdtvm-rustc-unit\nsemantic-dependency\n");
        let package = [("CARGO_PKG_NAME", "same-name"), ("CARGO_PKG_VERSION", "1.0.0")];

        let left_id = stable_metadata(&args(&left, &left_extern), Some(&left), &package).unwrap();
        let right_id =
            stable_metadata(&args(&right, &right_extern), Some(&right), &package).unwrap();
        assert_eq!(left_id, right_id);

        write_sidecar(&right_extern, "zkdtvm-rustc-unit\nchanged-dependency\n");
        let changed =
            stable_metadata(&args(&right, &right_extern), Some(&right), &package).unwrap();
        assert_ne!(left_id, changed);

        fs::remove_dir_all(left).unwrap();
        fs::remove_dir_all(right).unwrap();
        fs::remove_dir_all(externs).unwrap();
    }
}

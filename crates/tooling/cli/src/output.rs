use std::{
    fs,
    io::{self, Write},
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

pub(crate) fn check<'a>(
    outputs: impl IntoIterator<Item = &'a Path>,
    inputs: impl IntoIterator<Item = &'a Path>,
) -> io::Result<()> {
    let inputs = inputs.into_iter().map(file_identity).collect::<io::Result<Vec<_>>>()?;
    let mut seen = Vec::new();
    for path in outputs {
        if path.is_dir() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "expected an output file"));
        }
        let name = path.file_name().ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "expected an output file")
        })?;
        let resolved = parent(path).canonicalize()?.join(name);
        let file = match file_identity(&resolved) {
            Ok(file) => Some(file),
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            Err(error) => return Err(error),
        };
        if file.as_ref().is_some_and(|file| inputs.contains(file))
            || seen.iter().any(|(previous_path, previous_file)| {
                *previous_path == resolved || (file.is_some() && *previous_file == file)
            })
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("output path conflicts with another input or output: {}", path.display()),
            ));
        }
        seen.push((resolved, file));
    }
    Ok(())
}

#[cfg(unix)]
fn file_identity(path: &Path) -> io::Result<(u64, u64)> {
    use std::os::unix::fs::MetadataExt;

    // Inspect a frame's identity without consuming its input stream.
    let metadata = fs::metadata(path)?;
    Ok((metadata.dev(), metadata.ino()))
}

#[cfg(not(unix))]
fn file_identity(path: &Path) -> io::Result<same_file::Handle> {
    same_file::Handle::from_path(path)
}

pub(crate) fn write(path: &Path, bytes: &[u8]) -> io::Result<()> {
    write_with(path, |file| file.write_all(bytes))
}

pub(crate) fn write_with(
    path: &Path,
    write: impl FnOnce(&mut fs::File) -> io::Result<()>,
) -> io::Result<()> {
    static NEXT_ID: AtomicU64 = AtomicU64::new(0);
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    let temp = parent(path).join(format!(".zkdtvm-{}-{seq}.tmp", std::process::id()));
    let mut file = fs::OpenOptions::new().write(true).create_new(true).open(&temp)?;
    let result = (|| {
        write(&mut file)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result
}

fn parent(path: &Path) -> &Path {
    path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."))
}

#[test]
fn failed_receipt_write_leaves_destination_intact() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("proof.receipt");
    fs::write(&path, b"original").unwrap();
    let error = write_with(&path, |file| {
        file.write_all(b"header")?;
        Err(io::Error::other("interrupted"))
    })
    .unwrap_err();
    assert_eq!(error.to_string(), "interrupted");
    assert_eq!(fs::read(path).unwrap(), b"original");
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
}

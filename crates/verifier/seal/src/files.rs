use std::{
    boxed::Box,
    fs::File,
    io::{self, Read},
    path::Path,
    vec::Vec,
};

use crate::{
    SealKey, VerifiedSeal, VerifyError, MAX_PUBLIC_BYTES, MAX_SEAL_BYTES, MAX_SEAL_RECEIPT_BYTES,
    RECEIPT_MAGIC,
};

pub fn read_key(argument: &Path) -> Result<SealKey, Box<dyn core::error::Error>> {
    if let Some(key) = argument.to_str().and_then(|text| text.parse::<SealKey>().ok()) {
        return Ok(key);
    }
    let raw = read_bounded(File::open(argument)?, 128)?;
    match <[u8; 32]>::try_from(raw.as_slice()) {
        Ok(key) => Ok(SealKey::from_bytes(key)),
        Err(_) => Ok(core::str::from_utf8(&raw)?.trim().parse()?),
    }
}

pub fn read_proof(path: &Path) -> io::Result<Vec<u8>> {
    let mut file = File::open(path)?;
    let mut magic = [0; 8];
    file.read_exact(&mut magic)?;
    let limit = if magic == RECEIPT_MAGIC { MAX_SEAL_RECEIPT_BYTES } else { MAX_SEAL_BYTES };
    read_bounded(magic.as_slice().chain(file), limit)
}

fn read_bounded(reader: impl Read, limit: usize) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reader.take(limit as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "input exceeds its size limit"));
    }
    Ok(bytes)
}

pub fn verify_public(
    verified: &VerifiedSeal,
    mut reader: impl Read,
) -> Result<(), Box<dyn core::error::Error>> {
    let mut hash = verified.output_hash.hasher();
    let mut chunk = [0; 64 * 1024];
    let mut total = 0usize;
    loop {
        let count = reader.read(&mut chunk)?;
        if count == 0 {
            break;
        }
        total = total.saturating_add(count);
        if total > MAX_PUBLIC_BYTES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "public output exceeds its size limit",
            )
            .into());
        }
        hash.update(&chunk[..count]);
    }
    if hash.finish() != verified.output_digest {
        return Err(VerifyError::PublicOutputMismatch.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use alloc::string::ToString;

    use super::*;

    struct RemoveOnDrop(std::path::PathBuf);

    impl Drop for RemoveOnDrop {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.0);
        }
    }

    #[test]
    fn prefixed_key_filename_is_read_as_a_path() {
        let filename = alloc::format!("0x{:x}.key", std::process::id());
        let path = Path::new(&filename);
        let key = SealKey::from_bytes([0x42; 32]);
        let mut file = File::create_new(path).unwrap();
        let _cleanup = RemoveOnDrop(path.to_path_buf());
        std::io::Write::write_all(&mut file, key.to_string().as_bytes()).unwrap();
        assert_eq!(read_key(path).unwrap(), key);
    }

    #[test]
    fn hexadecimal_literal_takes_precedence_over_a_file_in_cwd() {
        let filename_key = SealKey::from_bytes([0x11; 32]);
        let content_key = SealKey::from_bytes([0x22; 32]);
        let filename = filename_key.to_string();
        let path = std::path::PathBuf::from(".").join(&filename);
        let _file = std::fs::OpenOptions::new().write(true).create_new(true).open(&path).unwrap();
        let cleanup = RemoveOnDrop(path);
        let path = &cleanup.0;
        std::fs::write(path, content_key.as_bytes()).unwrap();
        assert_eq!(read_key(path).unwrap(), content_key);
        assert_eq!(read_key(Path::new(&filename)).unwrap(), filename_key);
    }
}

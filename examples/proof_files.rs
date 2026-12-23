use std::{
    fs::{self, File},
    io::{self, Write},
    path::{Path, PathBuf},
};

// Reserve all names before starting CUDA. Drop removes only unfinished outputs.
struct Output {
    path: PathBuf,
    file: File,
    complete: bool,
}

impl Output {
    fn reserve(path: PathBuf) -> io::Result<Self> {
        let file = File::create_new(&path).map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("cannot create {}: {error}; use a new directory or stem", path.display()),
            )
        })?;
        Ok(Self { path, file, complete: false })
    }

    fn write(mut self, write: impl FnOnce(&mut File) -> io::Result<()>) -> io::Result<()> {
        write(&mut self.file)?;
        self.complete = true;
        Ok(())
    }
}

impl Drop for Output {
    fn drop(&mut self) {
        if !self.complete {
            let _ = fs::remove_file(&self.path);
        }
    }
}

pub struct ProofFiles {
    receipt: Output,
    seal: Output,
    key: Output,
}

impl ProofFiles {
    pub fn reserve(path: &Path) -> io::Result<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        Ok(Self {
            receipt: Output::reserve(path.to_owned())?,
            seal: Output::reserve(path.with_extension("seal"))?,
            key: Output::reserve(path.with_extension("key"))?,
        })
    }

    pub fn save(self, receipt: &zkdtvm::Receipt, key: &zkdtvm::SealKey) -> io::Result<()> {
        self.write_parts(
            |file| receipt.write_to(file),
            receipt.seal_bytes(),
            key.to_uri().as_bytes(),
        )
    }

    pub(super) fn write_parts(
        self,
        receipt: impl FnOnce(&mut File) -> io::Result<()>,
        seal: &[u8],
        key: &[u8],
    ) -> io::Result<()> {
        self.receipt.write(receipt)?;
        self.seal.write(|file| file.write_all(seal))?;
        self.key.write(|file| file.write_all(key))
    }
}

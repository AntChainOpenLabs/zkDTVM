use std::io;

use rv32::execution::HostServices;

/// Resource limits for one guest execution.
#[derive(Clone, Copy, Debug, Default)]
pub struct ExecutionConfig {
    pub max_write_bytes: Option<usize>,
    pub remaining_write_bytes: Option<u64>,
}

impl HostServices for ExecutionConfig {
    type Error = io::Error;

    fn reserve_write(&mut self, bytes: usize) -> Result<(), Self::Error> {
        if self.max_write_bytes.is_some_and(|limit| bytes > limit) {
            return Err(io::Error::other("host I/O allocation budget exceeded"));
        }
        if let Some(remaining) = &mut self.remaining_write_bytes {
            *remaining = remaining
                .checked_sub(bytes as u64)
                .ok_or_else(|| io::Error::other("host I/O total budget exceeded"))?;
        }
        Ok(())
    }

    fn write_stdout(&mut self, bytes: &[u8]) -> Result<(), Self::Error> {
        tracing::debug!("{}", String::from_utf8_lossy(bytes));
        Ok(())
    }

    fn write_stderr(&mut self, bytes: &[u8]) -> Result<(), Self::Error> {
        self.write_stdout(bytes)
    }
}

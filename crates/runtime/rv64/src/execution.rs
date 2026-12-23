//! Backend-neutral execution contracts.
//!
//! CPU and AOT sessions share execution inputs and outputs.

/// Execution limits shared by concrete sessions.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RunPolicy {
    /// Maximum total guest instruction count.
    pub max_cycles: Option<u64>,
}

/// Pure data needed for one execution.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct RunRequest {
    /// Ordered chunks, including empty chunks, as observed by guest reads.
    pub input: Vec<Vec<u8>>,
    pub policy: RunPolicy,
}

/// Host operations that may be requested by a concrete execution session.
pub trait HostServices {
    type Error;

    /// Reserve one guest output or oracle request before the runtime allocates its request buffer.
    /// Trusted local hosts may leave this unlimited.
    fn reserve_write(&mut self, _bytes: usize) -> Result<(), Self::Error> {
        Ok(())
    }

    fn write_stdout(&mut self, bytes: &[u8]) -> Result<(), Self::Error>;
    fn write_stderr(&mut self, bytes: &[u8]) -> Result<(), Self::Error>;
}

/// Terminal state reported by an execution session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RunStatus {
    pub exit_code: u32,
}

/// Backend-neutral execution result. Proof shape and machine claims are not
/// execution outcomes and intentionally do not appear here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunOutcome {
    pub status: RunStatus,
    /// Total executed guest instructions, independent of the proof clock encoding.
    pub cycles: u64,
    pub public_output: Vec<u8>,
    pub committed_digest: [u32; 8],
}

impl RunOutcome {
    /// The eight guest COMMIT words in little-endian order.
    pub fn committed_digest_bytes(&self) -> [u8; 32] {
        let mut bytes = [0; 32];
        for (chunk, word) in bytes.chunks_exact_mut(4).zip(self.committed_digest) {
            chunk.copy_from_slice(&word.to_le_bytes());
        }
        bytes
    }
}

use super::{available_memory_bytes, memory_gib, ExecutionLimits};
use crate::ProveError;

/// CPU proving limits. Use [`CpuConfig::new`] for an explicit budget or
/// [`CpuConfig::try_memory_gb`] to diagnose automatic memory detection.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CpuConfig {
    memory_gb: Option<usize>,
    pub(crate) limits: ExecutionLimits,
}

impl CpuConfig {
    /// Set an explicit, nonzero host memory budget in GiB, bypassing auto-detection.
    pub fn new(memory_gb: usize) -> Result<Self, ProveError> {
        memory_gib(Some(memory_gb), available_memory_bytes, "CpuConfig::new")?;
        Ok(Self { memory_gb: Some(memory_gb), ..Self::default() })
    }

    /// Limit guest instructions including HALT. Proofs independently cap steps,
    /// input sites and each tracked relation at 2,130,706,432. Other resource
    /// limits may bind earlier.
    pub const fn with_cycle_limit(mut self, cycles: u64) -> Self {
        self.limits.max_cycles = Some(cycles);
        self
    }

    /// Limit ELF expansion before allocation by summing `ceil(p_memsz / 4)`
    /// across LOAD segments. The image catalog separately counts 8-byte cells
    /// and gaps.
    pub const fn with_max_elf_words(mut self, words: u64) -> Self {
        self.limits.max_elf_words = Some(words);
        self
    }

    /// Limit each payload and the cumulative bytes of public writes, debug writes
    /// and oracle requests. Oracle reply frames are accounted for separately.
    pub const fn with_io_limits(mut self, per_write: usize, total: u64) -> Self {
        self.limits.max_write_bytes = Some(per_write);
        self.limits.total_write_bytes = Some(total);
        self
    }

    /// Return the configured or detected whole GiB, or zero if unavailable or insufficient.
    pub fn memory_gb(&self) -> usize {
        self.try_memory_gb().unwrap_or(0)
    }

    /// Resolve the current host budget with the same diagnostics as CPU preparation.
    /// Automatic detection rounds down to GiB. Linux caps `MemAvailable` by readable
    /// cgroup v2 headroom along the process hierarchy. macOS uses total physical
    /// memory (`hw.memsize`), regardless of current usage. Detection does not guarantee
    /// allocation. On shared hosts set an explicit budget with [`Self::new`].
    pub fn try_memory_gb(&self) -> Result<usize, ProveError> {
        match self.memory_gb {
            Some(gib) => Ok(gib),
            None => memory_gib(None, available_memory_bytes, "CpuConfig::new"),
        }
    }
}

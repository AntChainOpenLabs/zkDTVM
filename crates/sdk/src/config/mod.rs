mod cpu;

pub use cpu::CpuConfig;

/// Shared untrusted-input execution guards for CPU and CUDA provers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExecutionLimits {
    pub(crate) max_cycles: Option<u64>,
    pub(crate) max_elf_words: Option<u64>,
    pub(crate) max_write_bytes: Option<usize>,
    pub(crate) total_write_bytes: Option<u64>,
}

/// Visible CUDA ordinals and host memory budget for a reusable prover.
#[cfg(feature = "cuda")]
#[derive(Clone, Debug)]
pub struct GpuConfig {
    pub devices: Vec<usize>,
    pub host_memory_gb: Option<usize>,
    pub(crate) limits: ExecutionLimits,
}

#[cfg(feature = "cuda")]
impl Default for GpuConfig {
    fn default() -> Self {
        Self { devices: vec![0], host_memory_gb: None, limits: ExecutionLimits::default() }
    }
}

#[cfg(feature = "cuda")]
impl GpuConfig {
    /// Configure visible CUDA device ordinals (one GPU or two distinct GPUs).
    pub fn new(devices: Vec<usize>) -> Self {
        Self { devices, ..Self::default() }
    }

    /// Override the host working-set memory budget in GiB.
    pub const fn with_host_memory_gb(mut self, memory_gb: usize) -> Self {
        self.host_memory_gb = Some(memory_gb);
        self
    }

    /// Limit constrained execution using the runtime's existing instruction counter.
    pub const fn with_cycle_limit(mut self, cycles: u64) -> Self {
        self.limits.max_cycles = Some(cycles);
        self
    }

    /// Reject ELF expansion above this number of memory-image words, before allocating them.
    pub const fn with_max_elf_words(mut self, words: u64) -> Self {
        self.limits.max_elf_words = Some(words);
        self
    }

    /// Bound each guest WRITE allocation and the cumulative public and debug output.
    pub const fn with_io_limits(mut self, per_write: usize, total: u64) -> Self {
        self.limits.max_write_bytes = Some(per_write);
        self.limits.total_write_bytes = Some(total);
        self
    }
}

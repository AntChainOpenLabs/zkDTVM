/// Resolve the default budget at prepare time, when the actual host is known.
fn available_memory_gib() -> usize {
    let bytes = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines().find_map(|line| {
                line.strip_prefix("MemAvailable:")
                    .and_then(|v| v.split_whitespace().next())
                    .and_then(|v| v.parse::<u64>().ok())
            })
        })
        .map(|kib| kib * 1024);
    if let Some(mut bytes) = bytes {
        if let Ok(cgroup) = std::fs::read_to_string("/proc/self/cgroup") {
            if let Some(path) = cgroup.lines().find_map(|line| line.strip_prefix("0::/")) {
                let root = std::path::Path::new("/sys/fs/cgroup");
                let group = root.join(path);
                let read = |path| {
                    std::fs::read_to_string(path).ok().and_then(|s| s.trim().parse::<u64>().ok())
                };
                for parent in group.ancestors().take_while(|p| p.starts_with(root)) {
                    if let (Some(limit), Some(current)) =
                        (read(parent.join("memory.max")), read(parent.join("memory.current")))
                    {
                        bytes = bytes.min(limit.saturating_sub(current));
                    }
                }
            }
        }
        return (bytes >> 30) as usize;
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) =
            std::process::Command::new("/usr/sbin/sysctl").args(["-n", "hw.memsize"]).output()
        {
            if let Ok(value) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>() {
                return (value >> 30) as usize;
            }
        }
    }
    0
}

use super::ExecutionLimits;

/// Validated selection of the existing CPU resource profile.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CpuConfig {
    memory_gb: Option<usize>,
    pub(crate) limits: ExecutionLimits,
}

impl CpuConfig {
    pub fn new(memory_gb: usize) -> Result<Self, crate::ProveError> {
        if memory_gb == 0 {
            return Err(crate::ProveError::InvalidConfig(
                "CPU memory profile must be at least 1 GiB".into(),
            ));
        }
        Ok(Self { memory_gb: Some(memory_gb), ..Self::default() })
    }

    /// Limit constrained CPU execution using the runtime's existing instruction counter.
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

    pub fn memory_gb(&self) -> usize {
        self.memory_gb.unwrap_or_else(available_memory_gib)
    }
}

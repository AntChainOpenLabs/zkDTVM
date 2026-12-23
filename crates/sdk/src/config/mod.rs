use crate::ProveError;
use rv64::execution::RunPolicy;
use rv64_vm::ExecutionConfig;

mod cpu;

pub use cpu::CpuConfig;

/// Resolve the default budget at prepare time, when the actual host is known.
fn available_memory_bytes() -> Option<u64> {
    let bytes = std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|s| {
            s.lines().find_map(|line| {
                line.strip_prefix("MemAvailable:")
                    .and_then(|v| v.split_whitespace().next())
                    .and_then(|v| v.parse::<u64>().ok())
            })
        })
        .and_then(|kib| kib.checked_mul(1024));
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
        return Some(bytes);
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) =
            std::process::Command::new("/usr/sbin/sysctl").args(["-n", "hw.memsize"]).output()
        {
            if let Ok(value) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>() {
                return Some(value);
            }
        }
    }
    None
}

fn memory_gib(
    configured: Option<usize>,
    detect: impl FnOnce() -> Option<u64>,
    setter: &str,
) -> Result<usize, ProveError> {
    let gib = match configured {
        Some(0) => {
            return Err(ProveError::InvalidConfig(format!(
                "zero host memory budget; use {setter} with at least 1 GiB"
            )))
        }
        Some(gib) => gib as u64,
        None => {
            let bytes = detect().ok_or_else(|| {
                ProveError::InvalidConfig(format!(
                    "cannot detect available host memory; set a safe GiB budget with {setter}"
                ))
            })?;
            if bytes < 1 << 30 {
                return Err(ProveError::InvalidConfig(
                    "less than 1 GiB available; free host memory or raise the cgroup limit".into(),
                ));
            }
            bytes >> 30
        }
    };
    if gib > (usize::MAX >> 30) as u64 {
        return Err(ProveError::InvalidConfig(format!(
            "host memory budget overflows bytes; use a smaller GiB value with {setter}"
        )));
    }
    Ok(gib as usize)
}

/// Shared untrusted-input execution guards for CPU and CUDA provers.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct ExecutionLimits {
    pub(crate) max_cycles: Option<u64>,
    pub(crate) max_elf_words: Option<u64>,
    pub(crate) max_write_bytes: Option<usize>,
    pub(crate) total_write_bytes: Option<u64>,
}

impl ExecutionLimits {
    pub(crate) fn request(&self) -> (ExecutionConfig, RunPolicy) {
        let context = ExecutionConfig {
            max_write_bytes: self.max_write_bytes,
            remaining_write_bytes: self.total_write_bytes,
        };
        (context, RunPolicy { max_cycles: self.max_cycles })
    }
}

/// Visible CUDA ordinals and host memory budget for a reusable prover.
/// Use [`GpuConfig::with_host_memory_gb`] to bypass automatic detection.
/// Workers validate the configured GiB budget at startup.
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

    /// Set a nonzero host budget in GiB. Worker startup validates it without auto-detection.
    pub const fn with_host_memory_gb(mut self, memory_gb: usize) -> Self {
        self.host_memory_gb = Some(memory_gb);
        self
    }

    pub(crate) fn host_memory_bytes(&self) -> Result<usize, ProveError> {
        let gib = memory_gib(
            self.host_memory_gb,
            available_memory_bytes,
            "GpuConfig::with_host_memory_gb",
        )?;
        Ok(gib << 30)
    }

    /// Limit guest instructions including HALT, subject to the same proof
    /// budgets as [`CpuConfig::with_cycle_limit`].
    pub const fn with_cycle_limit(mut self, cycles: u64) -> Self {
        self.limits.max_cycles = Some(cycles);
        self
    }

    /// Limit ELF expansion in four-byte words, counted per LOAD segment as
    /// in [`CpuConfig::with_max_elf_words`].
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
}

#[test]
fn memory_budget_distinguishes_detection_and_configuration_errors() {
    let resolve = |value, bytes| memory_gib(value, || bytes, "setter").unwrap_err().to_string();
    assert!(resolve(None, None).contains("cannot detect"));
    assert!(resolve(None, Some((1 << 30) - 1)).contains("less than 1 GiB"));
    assert!(resolve(Some(0), None).contains("zero"));
    assert!(resolve(Some(usize::MAX), None).contains("overflows"));
    assert_eq!(memory_gib(Some(3), || unreachable!(), "setter").unwrap(), 3);
}

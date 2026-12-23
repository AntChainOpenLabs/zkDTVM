use std::{
    fmt::{Display, Formatter, Result as FmtResult},
    ops::{Add, AddAssign},
};

use enum_map::{EnumArray, EnumMap};
use hashbrown::HashMap;

use crate::{syscalls::SyscallCode, Opcode};

/// An execution report.
#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct RunReport {
    /// Counts by decoded instruction kind. ADD includes ADDI, LUI and basic
    /// FENCE, so the original mnemonic frequencies cannot be recovered.
    pub opcode_counts: Box<EnumMap<Opcode, u64>>,
    /// The syscall counts.
    pub syscall_counts: Box<EnumMap<SyscallCode, u64>>,
    /// The cycle tracker counts.
    pub cycle_tracker: HashMap<String, u64>,
    /// Tracker for the number of `cycle-tracker-report-*` invocations for a specific label.
    pub invocation_tracker: HashMap<String, u64>,
    /// Number of 8-byte sparse RAM cells at exit, including preloaded cells,
    /// cells materialized by reads or writes, and imports. Reports sum this per run.
    pub touched_memory_addresses: u64,
}

impl RunReport {
    /// Compute the total number of instructions run during the execution.
    #[must_use]
    pub fn total_instruction_count(&self) -> u64 {
        self.opcode_counts.values().sum()
    }

    /// Compute the total number of syscalls made during the execution.
    #[must_use]
    pub fn total_syscall_count(&self) -> u64 {
        self.syscall_counts.values().sum()
    }
}

/// Add corresponding opcode or syscall counters.
fn counts_add_assign<K, V>(lhs: &mut EnumMap<K, V>, rhs: EnumMap<K, V>)
where
    K: EnumArray<V>,
    V: AddAssign,
{
    for (k, v) in rhs {
        lhs[k] += v;
    }
}

impl AddAssign for RunReport {
    fn add_assign(&mut self, rhs: Self) {
        counts_add_assign(&mut self.opcode_counts, *rhs.opcode_counts);
        counts_add_assign(&mut self.syscall_counts, *rhs.syscall_counts);
        self.touched_memory_addresses += rhs.touched_memory_addresses;
        for (label, cycles) in rhs.cycle_tracker {
            *self.cycle_tracker.entry(label).or_default() += cycles;
        }
        for (label, count) in rhs.invocation_tracker {
            *self.invocation_tracker.entry(label).or_default() += count;
        }
    }
}

impl Add for RunReport {
    type Output = Self;

    fn add(mut self, rhs: Self) -> Self::Output {
        self += rhs;
        self
    }
}

impl Display for RunReport {
    fn fmt(&self, f: &mut Formatter<'_>) -> FmtResult {
        writeln!(f, "opcode counts ({} total instructions):", self.total_instruction_count())?;
        write_counts(f, &self.opcode_counts)?;

        writeln!(f, "syscall counts ({} total syscall instructions):", self.total_syscall_count())?;
        write_counts(f, &self.syscall_counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aggregation_preserves_overlapping_and_distinct_trackers() {
        let mut lhs = RunReport::default();
        lhs.opcode_counts[Opcode::ADD] = 3;
        lhs.cycle_tracker.extend([("shared".into(), 10), ("left".into(), 2)]);
        lhs.invocation_tracker.insert("shared".into(), 1);
        let mut rhs = RunReport::default();
        rhs.opcode_counts[Opcode::ADD] = 4;
        rhs.cycle_tracker.extend([("shared".into(), 20), ("right".into(), 5)]);
        rhs.invocation_tracker.extend([("shared".into(), 2), ("right".into(), 1)]);
        let total = lhs + rhs;
        assert_eq!(total.total_instruction_count(), 7);
        assert_eq!(total.cycle_tracker["shared"], 30);
        assert_eq!(total.cycle_tracker["left"], 2);
        assert_eq!(total.cycle_tracker["right"], 5);
        assert_eq!(total.invocation_tracker["shared"], 3);
        assert_eq!(total.invocation_tracker["right"], 1);
    }
}

/// Break ties by key order (Opcode or SyscallCode) before lowercasing labels.
fn write_counts<K: EnumArray<u64> + Ord + Display>(
    f: &mut Formatter<'_>,
    counts: &EnumMap<K, u64>,
) -> FmtResult {
    let mut entries = counts.iter().filter(|(_, count)| **count != 0).collect::<Vec<_>>();
    entries.sort_unstable_by(|a, b| b.1.cmp(a.1).then_with(|| a.0.cmp(&b.0)));
    let Some((_, max)) = entries.first() else { return Ok(()) };
    let width = max.ilog10() as usize + 1;
    for (key, count) in entries {
        writeln!(f, "    {count:>width$} {}", key.to_string().to_lowercase())?;
    }
    Ok(())
}

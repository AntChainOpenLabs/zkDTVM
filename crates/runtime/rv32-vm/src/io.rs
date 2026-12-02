use crate::RunReport;
use hashbrown::HashMap;
use rv32::execution::HostServices;

/// Buffered stdout/stderr and cycle spans for one execution session.
#[derive(Clone, Debug, Default)]
pub struct TextOutput {
    buffers: [String; 2],
    cycles: HashMap<String, (u64, u32)>,
}

impl TextOutput {
    /// Process one UTF-8 WRITE to fd 1 or 2, returning complete lines including their newlines.
    /// Cycle commands are recognized only in a single fd-1 WRITE, never across buffered writes.
    /// `clock` uses the caller's execution clock; report counters accumulate completed spans.
    /// `log_cycle` receives diagnostics; replay supplies a callback that suppresses external
    /// logging.
    pub fn write(
        &mut self,
        fd: u32,
        text: &str,
        clock: u64,
        report: &mut RunReport,
        mut log_cycle: impl FnMut(&str),
    ) -> String {
        if fd == 1 {
            if let Some((command, name)) = text.split_once(':') {
                let name = name.trim();
                match command {
                    "cycle-tracker-start" | "cycle-tracker-report-start" => {
                        let depth = self.cycles.len().min(64) as u32;
                        self.cycles.insert(name.to_owned(), (clock, depth));
                        log_cycle(&format!("{}┌╴{}", "│ ".repeat(depth as usize), name));
                        return String::new();
                    }
                    "cycle-tracker-end" | "cycle-tracker-report-end" => {
                        if let Some((start, depth)) = self.cycles.remove(name) {
                            let cycles = clock - start;
                            log_cycle(&format!(
                                "{}└╴{} cycles",
                                "│ ".repeat(depth as usize),
                                cycles
                            ));
                            if command == "cycle-tracker-report-end" {
                                *report.cycle_tracker.entry(name.to_owned()).or_default() += cycles;
                                *report.invocation_tracker.entry(name.to_owned()).or_default() += 1;
                            }
                        }
                        return String::new();
                    }
                    _ => {}
                }
            }
        }
        let buffer = &mut self.buffers[(fd - 1) as usize];
        buffer.push_str(text);
        match buffer.rfind('\n') {
            Some(last) => buffer.drain(..=last).collect(),
            None => String::new(),
        }
    }

    /// Consume unterminated output once at normal termination, in descriptor order.
    /// Replay must drain the same state without emitting these bytes to host services.
    pub fn take_tails(&mut self) -> [String; 2] {
        std::mem::take(&mut self.buffers)
    }
}

/// Emit already processed text without reserving a second WRITE budget.
/// Writer failures retain the established log-only policy.
pub fn emit_text<H: HostServices + ?Sized>(host: &mut H, descriptor: u32, bytes: &[u8]) {
    if bytes.is_empty() {
        return;
    }
    let result = if descriptor == 1 { host.write_stdout(bytes) } else { host.write_stderr(bytes) };
    if result.is_err() {
        tracing::error!("guest output failed for descriptor {descriptor}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn write_boundaries_newlines_and_cycle_reports() {
        let mut output = TextOutput::default();
        let mut report = RunReport::default();
        assert_eq!(output.write(1, "a\nb\n\npart", 1, &mut report, |_| {}), "a\nb\n\n");
        assert_eq!(output.write(1, "ial\ntail", 2, &mut report, |_| {}), "partial\n");
        assert_eq!(
            output.write(1, "cycle-tracker-report-start: work", 10, &mut report, |_| {}),
            ""
        );
        assert_eq!(output.write(1, "cycle-tracker-report-end: work", 30, &mut report, |_| {}), "");
        assert_eq!(report.cycle_tracker["work"], 20);
        assert_eq!(report.invocation_tracker["work"], 1);
        assert_eq!(
            output.write(2, "cycle-tracker-start: literal\n", 40, &mut report, |_| {}),
            "cycle-tracker-start: literal\n"
        );
        assert_eq!(output.take_tails(), ["tail", ""]);
        assert_eq!(output.take_tails(), ["", ""]);
        output.write(1, "cycle-tracker-", 50, &mut report, |_| {});
        assert_eq!(
            output.write(1, "start: split\n", 51, &mut report, |_| {}),
            "cycle-tracker-start: split\n"
        );
        assert!(output.cycles.is_empty());
    }
}

use crate::RunReport;
use hashbrown::HashMap;
use rv64::execution::HostServices;

/// DEBUG_WRITE carries one merged stream per execution.
#[derive(Default)]
pub(crate) struct TextOutput {
    line: String,
    cycles: HashMap<String, (u64, u32)>,
    label_bytes: usize,
    peak_labels: usize,
    peak_line: usize,
}

impl TextOutput {
    /// Charge persistent debug buffers before growing them. Completed span
    /// statistics only belong to the interpreter's optional report.
    pub(crate) fn debug_write(
        &mut self,
        text: &str,
        clock: u64,
        report: Option<&mut RunReport>,
        storage: &mut crate::rv64::CaptureStorage,
    ) -> Result<String, crate::RunError> {
        match text.split_once(':') {
            Some(("cycle-tracker-start" | "cycle-tracker-report-start", label)) => {
                // Include hash table slack and the owned name of each open span.
                let bytes = (self.cycles.len() + 1) * 128 + self.label_bytes + label.len();
                charge_growth(storage, &mut self.peak_labels, bytes)?;
                let name = label.trim();
                let depth = self.cycles.len().min(64) as u32;
                if self.cycles.insert(name.to_owned(), (clock, depth)).is_none() {
                    self.label_bytes += name.len();
                }
                tracing::debug!("{}┌╴{}", "│ ".repeat(depth as usize), name);
            }
            Some((command @ ("cycle-tracker-end" | "cycle-tracker-report-end"), label)) => {
                let name = label.trim();
                if let Some((start, depth)) = self.cycles.remove(name) {
                    self.label_bytes -= name.len();
                    let cycles = clock - start;
                    tracing::debug!("{}└╴{} cycles", "│ ".repeat(depth as usize), cycles);
                    if let Some(report) = report.filter(|_| command == "cycle-tracker-report-end") {
                        *report.cycle_tracker.entry(name.to_owned()).or_default() += cycles;
                        *report.invocation_tracker.entry(name.to_owned()).or_default() += 1;
                    }
                }
            }
            _ => {
                // String growth and the completed lines may coexist until emission.
                let bytes = (self.line.len() + text.len()).saturating_mul(3);
                charge_growth(storage, &mut self.peak_line, bytes)?;
                if let Some(last) = text.rfind('\n') {
                    let mut complete = self.take_tail();
                    complete.push_str(&text[..=last]);
                    self.line.push_str(&text[last + 1..]);
                    return Ok(complete);
                }
                self.line.push_str(text);
            }
        }
        Ok(String::new())
    }

    pub(crate) fn take_tail(&mut self) -> String {
        std::mem::take(&mut self.line)
    }
}

fn charge_growth(
    storage: &mut crate::rv64::CaptureStorage,
    peak: &mut usize,
    bytes: usize,
) -> Result<(), crate::RunError> {
    if bytes > *peak {
        storage.charge(bytes - *peak)?;
        *peak = bytes;
    }
    Ok(())
}

pub(crate) fn emit_text(host: &mut impl HostServices, text: &str) {
    if !text.is_empty() && host.write_stdout(text.as_bytes()).is_err() {
        tracing::error!("guest debug output failed");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_growth_requires_credit_before_buffering() {
        use crate::rv64::CaptureStorage;
        let mut output = TextOutput::default();
        let mut denied = CaptureStorage::new(|_| Err("no credit".into()));
        for text in ["unfinished", "cycle-tracker-start: work"] {
            assert_eq!(
                output.debug_write(text, 1, None, &mut denied),
                Err(crate::RunError::CaptureLimit)
            );
        }
        assert!(output.cycles.is_empty());
        assert!(output.take_tail().is_empty());
        let mut credit = CaptureStorage::default();
        output.debug_write("cycle-tracker-report-start: work", 1, None, &mut credit).unwrap();
        output.debug_write("cycle-tracker-report-end: work", 5, None, &mut credit).unwrap();
        assert_eq!(output.label_bytes, 0);
        assert!(output.cycles.is_empty());
    }

    #[test]
    fn write_boundaries_newlines_and_cycle_reports() {
        let mut output = TextOutput::default();
        let mut report = RunReport::default();
        let mut storage = crate::rv64::CaptureStorage::default();
        let mut write = |text: &str, clock| {
            output.debug_write(text, clock, Some(&mut report), &mut storage).unwrap()
        };
        assert_eq!(write("a\nb\n\npart", 1), "a\nb\n\n");
        assert_eq!(write("ial\n", 2), "partial\n");
        assert_eq!(write("cycle-tracker-report-start: work", 10), "");
        assert_eq!(write("cycle-tracker-report-end: work", 30), "");
        assert_eq!(write("cycle-tracker-", 50), "");
        assert_eq!(write("start: split\ntail", 51), "cycle-tracker-start: split\n");
        assert_eq!(report.cycle_tracker["work"], 20);
        assert_eq!(report.invocation_tracker["work"], 1);
        assert_eq!(output.take_tail(), "tail");
        assert_eq!(output.take_tail(), "");
        assert!(output.cycles.is_empty());
    }
}

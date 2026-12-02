//! Lightweight execution for simulation and instruction counting.

use rv32::execution::{HostServices, RunOutcome, RunRequest};

use crate::{Image, PlainRuntime, RunError, RunReport};

/// No-capture product session used by simulation and gas estimation.
pub struct FastInterpreter<H: HostServices> {
    inner: PlainRuntime<H>,
}

impl<H: HostServices> FastInterpreter<H> {
    #[must_use]
    /// Take ownership of the prepared image, input frames, execution policy, and host services.
    pub fn new(image: Image, request: RunRequest, host: H) -> Self {
        Self { inner: PlainRuntime::new(image, request, host) }
    }

    /// Execute to completion and consume the session, returning owned output and diagnostics.
    pub fn run(mut self) -> Result<(RunOutcome, RunReport), RunError> {
        self.inner.run()?;
        Ok(self.inner.into_outcome())
    }
}

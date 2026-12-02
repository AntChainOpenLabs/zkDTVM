use std::path::Path;

use libloading::Library;

use crate::{
    window::ExecutorWindow, ExecutorEntryFn, ExecutorExitCode, LoadProgramError,
    EXECUTOR_ENTRY_LABEL,
};

/// A trusted rv2x86 artifact. The handle owns the native code used by each invocation.
pub struct CompiledProgram {
    executor_entry: ExecutorEntryFn,
    _library: Library,
}

// Native code is immutable and each call borrows its own executor state.
unsafe impl Send for CompiledProgram {}
unsafe impl Sync for CompiledProgram {}

impl CompiledProgram {
    /// Load native executable code from a trusted cache.
    /// The artifact, its dependencies, and parent directories must be protected from
    /// untrusted writes while in use.
    pub fn open(path: &Path) -> Result<Self, LoadProgramError> {
        unsafe {
            let library = Library::new(path).map_err(|source| LoadProgramError::Library {
                path: path.display().to_string(),
                source,
            })?;
            let executor_entry = *library
                .get::<ExecutorEntryFn>(EXECUTOR_ENTRY_LABEL.as_bytes())
                .map_err(|source| LoadProgramError::Symbol {
                path: path.display().to_string(),
                symbol: EXECUTOR_ENTRY_LABEL,
                source,
            })?;
            Ok(Self { executor_entry, _library: library })
        }
    }

    /// Run until the instruction budget reaches a block boundary or a host call.
    ///
    /// # Safety
    /// All memory and recording buffers addressed by `window` must remain valid and
    /// exclusively borrowed during the invocation. The old-word buffer must have
    /// room for at least `window.steps_left` words.
    pub unsafe fn execute(&self, window: &mut ExecutorWindow) -> ExecutorExitCode {
        (self.executor_entry)(window)
    }
}

use std::path::Path;

use libloading::Library;

use crate::{
    window::ExecutorWindow, ExecutorEntryFn, ExecutorExitCode, LoadProgramError,
    EXECUTOR_ENTRY_LABEL,
};

/// A trusted rv64tox86 artifact. The handle owns the native code used by each invocation.
pub struct CompiledProgram {
    executor_entry: ExecutorEntryFn,
    _library: Library,
}

fn require_bmi2(available: bool) -> Result<(), LoadProgramError> {
    if !available {
        return Err(LoadProgramError::MissingBmi2);
    }
    Ok(())
}

impl CompiledProgram {
    /// Load native executable code from a trusted cache on a host with BMI2.
    /// A missing host capability is reported after validating the entry point.
    /// The artifact, its dependencies, and parent directories must be protected from
    /// untrusted writes while in use.
    pub fn open(path: &Path) -> Result<Self, LoadProgramError> {
        if !path.is_absolute() {
            return Err(LoadProgramError::RelativePath);
        }
        let symbol = EXECUTOR_ENTRY_LABEL;
        // SAFETY: The trusted translator exports the entry point with this ABI.
        unsafe {
            let library = Library::new(path).map_err(|source| LoadProgramError::Library {
                path: path.display().to_string(),
                source,
            })?;
            let executor_entry =
                *library.get::<ExecutorEntryFn>(symbol.as_bytes()).map_err(|source| {
                    LoadProgramError::Symbol { path: path.display().to_string(), symbol, source }
                })?;
            // Native memory-access bitmaps use SHLX.
            require_bmi2(std::is_x86_feature_detected!("bmi2"))?;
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

#[test]
fn reject_relative_library_path() {
    assert!(matches!(
        CompiledProgram::open(Path::new("program.so")),
        Err(LoadProgramError::RelativePath)
    ));
}

#[test]
fn native_windows_require_bmi2() {
    assert!(matches!(require_bmi2(false), Err(LoadProgramError::MissingBmi2)));
}

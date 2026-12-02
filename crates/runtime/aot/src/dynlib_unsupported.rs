/// Dynamic loading is unavailable outside Linux x86-64.
#[derive(Debug)]
pub struct CompiledProgram;

impl CompiledProgram {
    pub fn open(path: &std::path::Path) -> Result<Self, crate::LoadProgramError> {
        Err(crate::LoadProgramError::Unsupported { path: path.display().to_string() })
    }
}

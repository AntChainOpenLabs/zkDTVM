//! Window capture shared by portable execution and native translation.

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
mod native;
mod portable;
mod shared;

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use std::path::Path;
use std::{io, sync::Arc, time::Instant};

use rv32::{
    execution::{HostServices, RunOutcome, RunRequest},
    Image,
};
use rv32_vm::{CapturePolicy, SnapshotCapture};
#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
use sha2::{Digest, Sha256};

use shared::{boundary, close, record_edge};
pub use shared::{CompletedWindow, WindowWords};

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
const MEMORY_END: u32 = abi::consts::KOALABEAR_PRIME.next_multiple_of(4);

pub struct WindowRunner {
    engine: Engine,
}

enum Engine {
    Portable {
        image: Arc<Image>,
        steps: u32,
    },
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    Native(native::NativeProgram),
}

impl WindowRunner {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub const RESIDENT_BYTES: usize = native::NativeProgram::RESIDENT_BYTES;

    pub fn portable(image: Arc<Image>, log_capacity: usize) -> Self {
        let steps = crate::window::WINDOW_STEPS.min(1 << log_capacity.saturating_sub(1));
        Self { engine: Engine::Portable { image, steps } }
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub fn prepare(
        image: Arc<Image>,
        identity: &[u8; 32],
        memory: &[(u32, u32)],
    ) -> Result<Self, String> {
        let program = native::NativeProgram::prepare(image, identity, memory)?;
        Ok(Self { engine: Engine::Native(program) })
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub fn from_elf(elf: &[u8]) -> Result<Self, String> {
        Self::from_elf_in_cache(elf, &native::cache_dir()?)
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub fn from_elf_in_cache(elf: &[u8], cache: &Path) -> Result<Self, String> {
        let image = Arc::new(Image::from_elf_bytes(elf).map_err(|error| error.to_string())?);
        let memory = image.memory_image.iter().collect::<Vec<_>>();
        let program = native::NativeProgram::prepare_in_cache(
            image,
            &Sha256::digest(elf).into(),
            &memory,
            cache,
        )?;
        Ok(Self { engine: Engine::Native(program) })
    }

    pub fn run(
        &self,
        request: RunRequest,
        host: impl HostServices<Error = io::Error>,
    ) -> Result<RunOutcome, String> {
        self.capture::<SnapshotCapture, _>(request, host, |_| Ok(())).map(|(outcome, _)| outcome)
    }

    pub fn capture<C, H>(
        &self,
        request: RunRequest,
        host: H,
        publish: impl FnMut(CompletedWindow) -> Result<(), String>,
    ) -> Result<(RunOutcome, Instant), String>
    where
        C: CapturePolicy,
        H: HostServices<Error = io::Error>,
    {
        match &self.engine {
            Engine::Portable { image, steps } => {
                portable::capture::<C, H>(image, *steps, request, host, publish)
            }
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Engine::Native(program) => program.capture::<C, H>(request, host, publish),
        }
    }
}

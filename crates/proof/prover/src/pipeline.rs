//! CPU numerical backend for the native proof chain.
use super::application::{ApplicationProver, OutputHash};
use prover_core::engine::working_set::WorkingSet;
use rv32_vm::Image;
use std::sync::Arc;

mod bundle;
mod driver;
mod early;
mod originals;
pub(super) mod schedule;
pub use bundle::HartProofBundle;
pub use driver::Output;

pub use prover_core::engine::backend::Cpu as CpuBackend;
pub type CpuApplication = ApplicationProver<CpuBackend>;

impl CpuApplication {
    pub fn prepare(
        image: Arc<Image>,
        program_identity: [u8; 32],
        memory_gb: usize,
    ) -> Result<Self, String> {
        Self::prepare_with_output_hash(image, program_identity, memory_gb, OutputHash::default())
    }
    pub fn prepare_with_output_hash(
        image: Arc<Image>,
        program_identity: [u8; 32],
        memory_gb: usize,
        output_hash: OutputHash,
    ) -> Result<Self, String> {
        Self::prepare_with_cpu_budget(image, program_identity, memory_gb, 23, output_hash)
    }
    #[cfg(feature = "test-utils")]
    pub fn prepare_with_test_capacity(
        image: Arc<Image>,
        program_identity: [u8; 32],
        memory_gb: usize,
        exec_log: usize,
    ) -> Result<Self, String> {
        Self::prepare_with_cpu_budget(
            image,
            program_identity,
            memory_gb,
            exec_log,
            OutputHash::default(),
        )
    }
    fn prepare_with_cpu_budget(
        image: Arc<Image>,
        program_identity: [u8; 32],
        memory_gb: usize,
        exec_log: usize,
        output_hash: OutputHash,
    ) -> Result<Self, String> {
        let bytes =
            memory_gb.checked_mul(1 << 30).filter(|&n| n != 0).ok_or("CPU memory budget")?;
        ApplicationProver::prepare_native(
            CpuBackend,
            image,
            program_identity,
            &WorkingSet::new(bytes),
            exec_log,
            output_hash,
        )
    }
}

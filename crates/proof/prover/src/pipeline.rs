//! CPU numerical backend for the native proof chain.
use super::application::{ApplicationProver, GuestImage, OutputHash};
use prover_core::engine::working_set::WorkingSet;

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
        image: GuestImage,
        program_identity: [u8; 32],
        memory_gb: usize,
    ) -> Result<Self, String> {
        Self::prepare_with_output_hash(image, program_identity, memory_gb, OutputHash::default())
    }

    pub fn prepare_with_output_hash(
        image: GuestImage,
        program_identity: [u8; 32],
        memory_gb: usize,
        output_hash: OutputHash,
    ) -> Result<Self, String> {
        Self::prepare_with_cpu_budget(
            image,
            program_identity,
            memory_gb,
            rv64_air::cpu::LOG_CAPACITY,
            output_hash,
        )
    }

    #[cfg(feature = "test-utils")]
    pub fn prepare_with_test_capacity(
        image: GuestImage,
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
        image: GuestImage,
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

#[cfg(test)]
mod tests {
    use super::{early::EarlyLane, CpuApplication, CpuBackend, OutputHash, WorkingSet};
    use crate::{
        application::{ApplicationKey, RuntimeConfig},
        backend::DeviceInputs,
        packet::Registry,
        window::Program,
    };
    use p3_field::AbstractExtensionField;
    use prover_core::{
        engine::working_set::Ingress, protocol::Challenge, schema::manifest::profile::Profile,
    };
    use rv64::{syscalls::SyscallCode, Image, Inst, Opcode::*};
    use rv64_vm::{rv64::CapturedRun, ExecutionConfig};
    use std::{sync::Arc, time::Instant};

    const PC: u32 = 0x20_1000;

    /// Generate and verify a Hart proof across multiple portable replay windows.
    #[test]
    fn cpu_proves_replayed_windows_without_a_device() -> Result<(), String> {
        for hash in [OutputHash::Sha256, OutputHash::Blake3] {
            prove_windows(hash)?;
        }
        Ok(())
    }

    fn prove_windows(hash: OutputHash) -> Result<(), String> {
        let mut ops = vec![
            Inst::new(LD, 1, 0, 64, false, true),
            Inst::new(XOR, 2, 1, 1, false, true),
            Inst::new(SD, 2, 0, 72, false, true),
            Inst::new(SLL, 3, 2, 32, false, true),
            Inst::new(ADD, 5, 0, SyscallCode::COMMIT as u32, false, true),
        ];
        // The SHA-256 program has 32 instructions. Add three for BLAKE3 to exercise padding.
        if hash == OutputHash::Blake3 {
            ops.push(Inst::new(MUL, 4, 3, 1, false, false));
            ops.push(Inst::new(DIVU, 4, 1, 2, false, false));
            ops.push(Inst::new(LB, 6, 0, 65, false, true));
        }
        let ecall = Inst::new(ECALL, 5, 10, 11, false, false);
        for (index, word) in hash.digest(&[]).as_chunks::<4>().0.iter().enumerate() {
            ops.push(Inst::new(ADD, 10, 0, index as u32, false, true));
            ops.push(Inst::new(ADD, 11, 0, u32::from_le_bytes(*word), false, true));
            ops.push(ecall);
        }
        ops.push(Inst::new(ADD, 5, 0, SyscallCode::HALT as u32, false, true));
        ops.push(Inst::new(ADD, 10, 0, 0, false, true));
        ops.push(ecall);
        let cycles = ops.len() as u64;
        let image = Arc::new(Image::new(ops, PC, PC));
        let cells: Arc<[(u64, u64)]> = Arc::from([(64, u64::MAX)]);
        let runner = aot::runner::rv64::Program::portable(image.clone(), cells.clone(), 3);
        let budget = WorkingSet::new(8 << 30);
        let _dft = budget.prepare_cpu_dft()?;
        let registry = Registry::setup_with_budget(
            Program::from_image(image, cells)?,
            [0; 32],
            rv64_air::cpu::LOG_CAPACITY,
            crate::memory::MAX_MEMORY_LOG_CAPACITY,
            Some(budget.clone()),
            hash,
        )?;
        let key = ApplicationKey::from_registry(&registry, [0; 32], hash);
        let config = RuntimeConfig::prepare(&CpuBackend);
        let slot_bytes = registry.cpu.event_memory_bound(registry.facts.program.rom.len());
        let slots = config.manifest + 1;
        budget.finish_preparation(crate::window::capture_memory_need() + slots * slot_bytes)?;
        let ingress = Ingress::new(&budget, slots, slot_bytes)?;
        std::thread::scope(|scope| {
            let started = Instant::now();
            let mut lane =
                EarlyLane::new(scope, &registry, &CpuBackend, ingress, None, &config, started)?;
            let CapturedRun { outcome, public_storage: _public_storage } = registry
                .execute_windows(
                    &runner,
                    &DeviceInputs { rom: None, image: None },
                    Default::default(),
                    ExecutionConfig::default(),
                    &mut lane,
                    started,
                )?;
            assert_eq!(outcome.cycles, cycles);
            let mut mismatched = outcome.clone();
            mismatched.committed_digest[0] ^= 1;
            assert!(matches!(
                CpuApplication::commit_request(&CpuBackend, hash, registry.application, &mut lane, &mismatched, started),
                Err(error) if error.contains("guest commitment")
            ));
            let (header, final_cv, context, gamma) = CpuApplication::commit_request(
                &CpuBackend,
                hash,
                registry.application,
                &mut lane,
                &outcome,
                started,
            )?;
            for profile in
                [Profile::Cpu, Profile::Program, Profile::Image, Profile::SortedRam, Profile::Byte]
            {
                assert!(
                    lane.originals.entries.iter().any(|entry| entry.profile == profile),
                    "{profile:?}"
                );
            }
            let context = context.map(Challenge::from_base);
            let proof = lane.close_hart(header, final_cv, &context, &gamma)?;
            let bytes = bincode::serialize(&proof).unwrap();
            let proof: super::HartProofBundle = bincode::deserialize(&bytes).unwrap();
            assert!(outcome.public_output.is_empty());
            proof.verify(&key, &[])?;
            assert!(proof.verify(&key, &[1]).is_err());
            Ok(())
        })
    }
}

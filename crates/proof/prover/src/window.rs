//! Replay prepared guest windows into the proof's native record families.

use rv64_vm::Image;
use std::{sync::Arc, time::Instant};

pub(crate) mod precompiles;
pub(crate) mod windows;

/// Native application facts.
pub struct Program {
    pub(super) image: Arc<Image>,
    pub(super) rom: Arc<[rv64_air::cpu::rom::RomRow]>,
    rom_records: std::sync::OnceLock<Vec<rv64::native_record::CpuRomRecord>>,
    /// Absolute instruction index (entry PC in four-byte units).
    pub entry_index: u32,
    pub pc_base: u32,
    pub ordered_memory: Arc<[(u64, u64)]>,
}

impl Program {
    pub(super) fn rom_records(&self) -> &[rv64::native_record::CpuRomRecord] {
        self.rom_records.get_or_init(|| self.rom.iter().map(|row| row.device_record()).collect())
    }

    pub fn from_image(
        image: Arc<Image>,
        ordered_memory: Arc<[(u64, u64)]>,
    ) -> Result<Self, &'static str> {
        if !rv64::semantics::decoded::valid_pc(u64::from(image.pc_start)) {
            return Err("invalid RV64 entry PC");
        }
        let rom = super::dictionary::decode_rom(image.pc_base, &image.instructions)?;
        Ok(Self {
            rom: rom.into(),
            rom_records: std::sync::OnceLock::new(),
            entry_index: image.pc_start / 4,
            pc_base: image.pc_base,
            ordered_memory,
            image,
        })
    }
}

/// Incremental whole-request owner: every concrete Chip family packs full shards independently.
pub struct Request<'a, W: rv64::witness::DeviceWitness> {
    registry: &'a super::packet::Registry,
    cpu: super::core::CpuBuilder<W>,
    alu: super::alu::AluPools,
    pools: super::packing::Packer<'a>,
    input: super::input::Builder,
    sorted_ram: super::memory::SortedRamBuilder<W>,
    demand: super::static_keys::Demand<W>,
    ram_image: Option<&'a W::RamImage>,
    started: Instant,
}

pub(crate) fn capture_memory_need() -> usize {
    // Keep headroom for the currently captured window and its replay handoff.
    64 << 20
}

impl<'a, W: rv64::witness::DeviceWitness> Request<'a, W> {
    pub fn new(
        registry: &'a super::packet::Registry,
        inputs: &'a crate::backend::DeviceInputs<W>,
        lengths: impl ExactSizeIterator<Item = u64> + DoubleEndedIterator,
        emit: &impl super::packet::NativeSink<Witness = W>,
    ) -> Result<Self, &'static str> {
        let budget = registry.cpu.working_set.clone();
        let device = inputs
            .rom
            .as_ref()
            .map(|rom| {
                emit.allocate_program_counts(registry.facts.catalogs[0].authority.count)
                    .map(|counts| (rom.clone(), counts))
            })
            .transpose()?;
        let program = &registry.facts.program;
        let cpu = super::core::CpuBuilder { rom: Arc::clone(&program.image), device };
        Ok(Self {
            registry,
            cpu,
            alu: super::alu::AluPools::new(budget.clone()),
            pools: registry.facts.geometry.packer(),
            input: super::input::InputKeys::builder(&registry.input, lengths)?,
            sorted_ram: super::memory::SortedRamBuilder::with_budget(budget),
            demand: super::static_keys::Demand::new(
                &registry.facts.catalogs,
                [inputs.rom.is_some(), inputs.image.is_some()],
            ),
            ram_image: inputs.image.as_ref(),
            started: Instant::now(),
        })
    }

    fn computation(
        registry: &super::packet::Registry,
        started: Instant,
        packet: super::packing::Packet,
        emit: &mut impl super::packet::NativeSink<Witness = W>,
    ) -> Result<(), String> {
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics",
                "ZKDTVM_HART_PACKET_SEALED profile={:?} ordinal={} seconds={:.6}",
                packet.profile,
                packet.ordinal,
                started.elapsed().as_secs_f64()
            );
        }
        emit.submit(registry, super::packet::Sealed::Computation(packet))
    }

    pub fn finish(
        mut self,
        emit: &mut impl super::packet::NativeSink<Witness = W>,
    ) -> Result<prover_core::schema::input::CallState, String> {
        let registry = self.registry;
        // At the replay boundary all RAM accesses and imports are known.
        // Submit numeric row writers before the remaining ALU and input queues drain.
        let (state, accesses) =
            self.sorted_ram.finish(registry, self.ram_image, &mut self.demand, emit, |emit| {
                let mut packets = self.pools.finish()?;
                emit.prepare_computations(&mut packets)?;
                for packet in packets {
                    Self::computation(registry, self.started, packet, emit)?;
                }
                self.alu.finish(registry, emit)?;
                self.input.finish(registry, emit)
            })?;
        self.demand.device_program = self.cpu.device.map(|(_, counts)| counts);
        emit.submit_ram_accesses(registry, accesses, self.demand)?;
        Ok(state)
    }
}

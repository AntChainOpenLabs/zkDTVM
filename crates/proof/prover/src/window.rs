//! Replay prepared guest windows into the proof's native record families.

use rv32::native_record::HintImportRecord;
use rv32_vm::Image;
use std::{sync::Arc, time::Instant};

mod windows;

/// Native application facts.
pub struct Program {
    pub(super) rom: Arc<[rv32_air::cpu::RomRow]>,
    pub(super) rom_records: Arc<[rv32::native_record::CpuRomRecord]>,
    pub pc_start: u32,
    pub pc_base: u32,
    pub ordered_memory: Arc<[(u32, u32)]>,
}

impl Program {
    pub fn from_image(image: &Image) -> Self {
        let memory = image.memory_image.iter().collect::<Vec<_>>();
        let rom = image
            .instructions
            .iter()
            .enumerate()
            .map(|(i, &instruction)| {
                rv32_air::cpu::RomRow::from_inst(image.pc_base + 4 * i as u32, instruction)
            })
            .collect::<Vec<_>>();
        let rom_records =
            rom.iter().copied().map(rv32_air::cpu::RomRow::device_record).collect::<Arc<[_]>>();
        Self {
            rom: rom.into(),
            rom_records,
            pc_start: image.pc_start,
            pc_base: image.pc_base,
            ordered_memory: memory.into(),
        }
    }
}

/// Incremental whole-request owner: every concrete Chip family packs full shards independently.
pub struct Request<'a, W: rv32::witness::Rv32DeviceWitness> {
    registry: &'a super::packet::Registry,
    cpu: super::core::CpuBuilder<W>,
    alu: super::alu::AluPools,
    pools: super::packing::Packer,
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

impl<'a, W: rv32::witness::Rv32DeviceWitness> Request<'a, W> {
    pub fn new(
        registry: &'a super::packet::Registry,
        inputs: &'a crate::backend::DeviceInputs<W>,
        lengths: impl IntoIterator<Item = u64>,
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
        let cpu = super::core::CpuBuilder::new(
            Arc::clone(&registry.facts.program.rom),
            registry.facts.program.pc_base,
            device,
        );
        Ok(Self {
            registry,
            cpu,
            alu: super::alu::AluPools::new(budget.clone()),
            pools: registry.facts.pools.empty(),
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
                for packet in self.pools.finish()? {
                    Self::computation(registry, self.started, packet, emit)?;
                }
                self.alu.finish(registry, emit)?;
                self.input.finish(registry, emit)
            })?;
        if let Some(counts) = self.cpu.device_program_counts() {
            self.demand.device_program = Some(counts.clone());
        }
        emit.submit_ram_accesses(registry, accesses, self.demand)?;
        Ok(state)
    }
}

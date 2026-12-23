//! Native application authority and exact readers prepared before stdin.

use super::{bridge::PreparedRegions, packet::Registry, window::Program};
use aot::runner::rv64::Program as WindowRunner;
use prover_core::engine::working_set::{Lease, WorkingSet};
pub use recursion::seal::ladder::RetentionMode;
use recursion::seal::ladder::{Ladder, LadderKeys, PhysicalProfile};
use rv64::Image;
use std::sync::Arc;
pub use zkdtvm_verifier::OutputHash;

mod key;
pub(crate) use key::application_digest;
pub use key::{native_profile, ApplicationKey};

/// Decoded RV64 program and initial RAM cells as `(byte address, value)` pairs in address order.
pub type GuestImage = (Arc<Image>, Arc<[(u64, u64)]>);

fn seal_catalog() -> Result<&'static zkdtvm_verifier::air::BakedCatalog, String> {
    zkdtvm_verifier::Verifier::new()
        .map(|verifier| verifier.into_catalog())
        .map_err(|error| error.to_string())
}

pub fn derive_seal_key(
    image: GuestImage,
    elf_sha256: [u8; 32],
    output_hash: OutputHash,
) -> Result<zkdtvm_verifier::SealKey, String> {
    let authority = build_application_authority(
        image,
        elf_sha256,
        output_hash,
        RetentionMode::KeyOnly,
        rv64_air::cpu::LOG_CAPACITY,
        Some(WorkingSet::new(usize::MAX)),
    )?;
    Ok(authority.seal_key())
}

fn prepare_registry(
    (image, cells): GuestImage,
    program_identity: [u8; 32],
    exec_log: usize,
    budget: Option<Arc<WorkingSet>>,
    output_hash: OutputHash,
) -> Result<Registry, String> {
    Registry::setup_with_budget(
        Program::from_image(image, cells)?,
        program_identity,
        exec_log,
        super::memory::MAX_MEMORY_LOG_CAPACITY,
        budget,
        output_hash,
    )
}

fn prepare_ladder(
    profile: PhysicalProfile,
    authority: Arc<prover_core::schema::composite::Authority>,
    budget: Option<Arc<WorkingSet>>,
    program_identity: [u8; 32],
    output_hash: OutputHash,
    retention: RetentionMode,
) -> Result<(LadderKeys, Option<Ladder>), String> {
    Ladder::setup_with_budget(
        authority,
        profile,
        budget,
        program_identity,
        output_hash,
        seal_catalog()?,
        retention,
    )
    .map_err(|e| e.to_string())
}

pub fn verify_bare_seal(
    expected: &zkdtvm_verifier::SealKey,
    seal: &[u8],
    public: Option<&[u8]>,
) -> Result<zkdtvm_verifier::VerifiedSeal, String> {
    zkdtvm_verifier::Verifier::new()
        .and_then(|verifier| verifier.verify_with_public(expected, seal, public))
        .map_err(|error| error.to_string())
}

pub(super) const MAX_RESIDENT: usize = 3;

pub(super) struct RuntimeConfig {
    pub resident: usize,
    pub manifest: usize,
}

impl RuntimeConfig {
    pub(super) fn prepare(backend: &impl crate::backend::CoreBackend) -> Self {
        let resident = if backend.worker_count() == 2 { MAX_RESIDENT } else { 2 };
        let manifest = if backend.uses_packed_originals() {
            let extra_prefetch_slot = backend.worker_count() == 1
                && std::env::var_os("ZKDTVM_PREFETCH_EXTRA_SLOT").as_deref()
                    == Some(std::ffi::OsStr::new("1"));
            MAX_RESIDENT + usize::from(extra_prefetch_slot)
        } else {
            resident
        };
        Self { resident, manifest }
    }
}

pub struct ApplicationProver<B: crate::backend::CoreBackend> {
    // Drain the runner before returning the program credit held by the authority.
    pub(super) execution: PreparedExecution,
    authority: Arc<ApplicationAuthority>,
    pub(super) prepared_backend: PreparedBackend<B>,
    #[cfg(feature = "test-utils")]
    pub(super) qualification_mode: Option<zkdtvm_verifier::SealMode>,
}

/// Application identities and circuit data prepared without a device or executable window.
pub struct ApplicationAuthority {
    seal: zkdtvm_verifier::SealKey,
    proving: Option<ProvingAuthority>,
}

impl ApplicationAuthority {
    pub fn seal_key(&self) -> zkdtvm_verifier::SealKey {
        self.seal
    }
}

pub(super) struct ProvingAuthority {
    program_identity: [u8; 32],
    pub(super) output_hash: OutputHash,
    apex_pin: [u32; 16],
    pub registry: Registry,
    pub working_set: Arc<WorkingSet>,
    _program_storage: Lease,
    pub regions: PreparedRegions,
    pub ladder: Ladder,
    pub(super) payload_slot_bytes: usize,
}

pub struct PreparedBackend<B: crate::backend::CoreBackend> {
    pub(super) backend: B,
    pub(super) device_inputs: crate::backend::DeviceInputs<B::Witness>,
    pub(super) runtime: RuntimeConfig,
}

pub struct PreparedExecution {
    pub(super) window_runner: WindowRunner,
    _window_storage: Option<Lease>,
}

impl<B: crate::backend::CoreBackend> ApplicationProver<B> {
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    pub fn prepare_fixed_windows(&mut self) -> Result<(), String> {
        self.execution =
            attach_execution(&self.authority, true, self.prepared_backend.runtime.manifest)?;
        Ok(())
    }

    pub(super) fn proving(&self) -> &ProvingAuthority {
        self.authority.proving.as_ref().expect("attached proving authority")
    }

    pub fn verifying_key(&self) -> ApplicationKey {
        let data = self.proving();
        let mut key =
            ApplicationKey::from_registry(&data.registry, data.program_identity, data.output_hash);
        key.set_recursive_keys(self.seal_key(), data.apex_pin);
        key
    }

    pub fn registry(&self) -> &Registry {
        &self.proving().registry
    }

    pub fn regions(&self) -> &PreparedRegions {
        &self.proving().regions
    }

    pub fn ladder(&self) -> &Ladder {
        &self.proving().ladder
    }

    pub fn seal_key(&self) -> zkdtvm_verifier::SealKey {
        self.authority.seal_key()
    }

    /// Perform formal request-independent setup once, regardless of the
    /// execution backend that will use the resulting roots and exact readers.
    pub fn prepare_on(
        backend: B,
        image: GuestImage,
        program_identity: [u8; 32],
        host: &WorkingSet,
    ) -> Result<Self, String> {
        Self::prepare_on_with_output_hash(
            backend,
            image,
            program_identity,
            host,
            OutputHash::default(),
        )
    }

    pub fn prepare_on_with_output_hash(
        backend: B,
        image: GuestImage,
        program_identity: [u8; 32],
        host: &WorkingSet,
        output_hash: OutputHash,
    ) -> Result<Self, String> {
        Self::prepare_native(
            backend,
            image,
            program_identity,
            host,
            rv64_air::cpu::LOG_CAPACITY,
            output_hash,
        )
    }

    #[cfg(feature = "test-utils")]
    pub fn force_seal_mode(&mut self, mode: zkdtvm_verifier::SealMode) {
        self.qualification_mode = Some(mode);
    }

    pub(super) fn prepare_native(
        backend: B,
        image: GuestImage,
        program_identity: [u8; 32],
        host: &WorkingSet,
        exec_log: usize,
        output_hash: OutputHash,
    ) -> Result<Self, String> {
        let authority = Arc::new(build_application_authority(
            image,
            program_identity,
            output_hash,
            RetentionMode::Proving,
            exec_log,
            Some(host.application()),
        )?);
        let prepared_backend = attach_backend(&authority, backend)?;
        let execution = attach_execution(&authority, false, prepared_backend.runtime.manifest)?;
        Ok(Self {
            authority,
            prepared_backend,
            execution,
            #[cfg(feature = "test-utils")]
            qualification_mode: None,
        })
    }
}

pub fn build_application_authority(
    (image, cells): GuestImage,
    program_identity: [u8; 32],
    output_hash: OutputHash,
    retention: RetentionMode,
    exec_log: usize,
    working_set: Option<Arc<WorkingSet>>,
) -> Result<ApplicationAuthority, String> {
    if retention.keeps_prover() && working_set.is_none() {
        return Err("proving authority requires a shared host working set".into());
    }
    let _dft = working_set.as_ref().map(WorkingSet::prepare_cpu_dft).transpose()?;
    let program_storage = if let Some(working_set) = &working_set {
        use p3_field::{Field, PackedValue};

        let lanes = <<prover_core::protocol::Val as Field>::Packing as PackedValue>::WIDTH;
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics",
                "ZKDTVM_HART_PREPARE rayon={} packed_lanes={lanes} host_limit_bytes={}",
                rayon::current_num_threads(),
                working_set.limit()
            );
        }
        let program_bytes = cells
            .len()
            .checked_mul(128)
            .and_then(|cell_bytes| {
                cell_bytes.checked_add(
                    image.instructions.len()
                        * (std::mem::size_of::<rv64::Inst>()
                            + std::mem::size_of::<rv64_air::cpu::rom::RomRow>()
                            + std::mem::size_of::<rv64::native_record::CpuRomRecord>()),
                )
            })
            .ok_or("program storage size")?;
        Some(working_set.reserve(program_bytes, "CPU program facts")?)
    } else {
        None
    };
    let registry = prepare_registry(
        (image, cells),
        program_identity,
        exec_log,
        working_set.clone(),
        output_hash,
    )?;
    let (regional, regions) = PreparedRegions::prepare(&registry, retention)?;
    // The profile uses the instruction index (the guest byte PC divided by four).
    let profile = PhysicalProfile {
        application: registry.application,
        entry_pc: registry.facts.program.entry_index,
    };
    let retained = if let Some(regions) = regions {
        Some((registry, regions))
    } else {
        drop(registry);
        None
    };
    let (keys, ladder) = prepare_ladder(
        profile,
        regional,
        working_set.clone(),
        program_identity,
        output_hash,
        retention,
    )?;
    let proving = retained.map(|(registry, regions)| {
        let payload_slot_bytes =
            registry.cpu.event_memory_bound(registry.facts.program.rom.len()).div_ceil(1 << 20)
                * (1 << 20);
        ProvingAuthority {
            program_identity,
            output_hash,
            apex_pin: keys.complete.pin(),
            registry,
            regions,
            working_set: working_set.expect("admitted proving working set"),
            _program_storage: program_storage.expect("admitted proving program storage"),
            ladder: ladder.expect("retained proving ladder"),
            payload_slot_bytes,
        }
    });
    Ok(ApplicationAuthority { seal: keys.seal, proving })
}

pub fn attach_backend<B: crate::backend::CoreBackend>(
    authority: &Arc<ApplicationAuthority>,
    mut backend: B,
) -> Result<PreparedBackend<B>, String> {
    let ProvingAuthority { registry, regions, ladder, .. } =
        authority.proving.as_ref().ok_or("backend requires proving authority")?;
    let runtime = RuntimeConfig::prepare(&backend);
    let device_inputs = if backend.uses_packed_originals() {
        let rom = backend
            .prepare_cpu_rom(registry.facts.program.rom_records())?
            .ok_or("RV64 GPU ROM not prepared")?;
        let image = super::dictionary::image_rows(&registry.facts.program.ordered_memory)
            .map(|row| rv64::native_record::RamImageEntry {
                lower: row.lower,
                upper: row.upper,
                value: row.value,
            })
            .collect::<Vec<_>>();
        crate::backend::DeviceInputs { rom: Some(rom), image: backend.prepare_ram_image(&image)? }
    } else {
        crate::backend::DeviceInputs { rom: None, image: None }
    };
    if backend.uses_packed_originals() {
        let matrices = registry
            .facts
            .catalogs
            .iter()
            .flat_map(|catalog| catalog.blocks.iter().flat_map(|block| block.sources()))
            .chain(regions.catalog_matrices())
            .chain(ladder.seal_preprocessing())
            .cloned()
            .collect::<Vec<_>>();
        backend.prepare_original_preprocessing(&matrices)?;
    }
    let mut programs = registry.terminal_programs();
    if programs.iter().any(|(program, _)| {
        program.lookup_key_degree() > prover_core::schema::range::MAX_NATIVE_KEY_DEGREE
    }) {
        return Err("native original lookup degree exceeds protocol bound".into());
    }
    if programs.iter().any(|(program, _)| {
        program.fingerprint_degree() > prover_core::schema::range::MAX_NATIVE_GATE_DEGREE
    }) {
        return Err("native original gate beta degree exceeds protocol bound".into());
    }
    programs.extend(regions.terminal_programs());
    programs.extend(ladder.terminal_programs());
    backend.prepare_programs(&programs)?;
    Ok(PreparedBackend { backend, device_inputs, runtime })
}

fn attach_execution(
    authority: &ApplicationAuthority,
    fixed_windows: bool,
    manifest_slots: usize,
) -> Result<PreparedExecution, String> {
    let data = authority.proving.as_ref().ok_or("execution requires proving authority")?;
    let program = &data.registry.facts.program;
    let execution = if fixed_windows {
        #[cfg(not(all(target_os = "linux", target_arch = "x86_64")))]
        return Err("fixed-window execution requires Linux x86-64".into());
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        {
            let storage =
                data.working_set.reserve(WindowRunner::RESIDENT_BYTES, "prepared guest RAM")?;
            let runner = WindowRunner::prepare(
                Arc::clone(&program.image),
                data.program_identity,
                &program.ordered_memory,
                &aot::runner::cache_dir()?,
            )?;
            PreparedExecution { window_runner: runner, _window_storage: Some(storage) }
        }
    } else {
        let runner = WindowRunner::portable(
            Arc::clone(&program.image),
            Arc::clone(&program.ordered_memory),
            data.registry.cpu.log_capacity,
        );
        PreparedExecution { window_runner: runner, _window_storage: None }
    };
    // Capture may hold the next payload while all manifest slots are occupied.
    data.working_set.finish_preparation(
        super::window::capture_memory_need() + (manifest_slots + 1) * data.payload_slot_bytes,
    )?;
    Ok(execution)
}

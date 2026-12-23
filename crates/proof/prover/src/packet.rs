//! Reconstruct physical packet identities from the roots and registry geometry
//! used by the verifier.

use super::{
    alu::{AluKeys, AluPacket},
    byte::ByteKeys,
    core::{CpuKeys, CpuPacket},
    hash::HashKeys,
    input::InputKeys,
    memory::{SortedRamKeys, SortedRamPacket},
    numeric::NumericKeys,
    packing,
    static_keys::{StaticCatalog, StaticKeys},
    unit::{Forecast, NativeCommitFacts, Unit},
    window::Program,
};
use crate::backend::CoreBackend;
use ::protocol::{
    chip::{ChipIdentity, HartChip, StaticChip},
    interaction::native_request::CPU_ROWS_SLOT,
};
use p3_field::AbstractField;
use prover_core::{
    engine::proof::VerifyingKey,
    ir::{air::AirSchema, program::Program as TerminalProgram},
    protocol::{hash::digest_limbs, Challenge, HartSuite, Val as F},
    schema::manifest::{physical, profile::Profile, tree::Digest, MemberDescription},
    AirSet,
};
use rv64::witness::DeviceWitness;
use std::{collections::BTreeMap, sync::Arc};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CommitPass {
    Manifest,
    /// Reuse the manifest's Main commitment and trace after sampling challenges.
    Retain,
    Proof,
}

impl CommitPass {
    pub(super) fn storage(
        self,
        proof: prover_core::engine::backend::OriginalUse,
    ) -> prover_core::engine::backend::OriginalUse {
        match self {
            Self::Manifest => prover_core::engine::backend::OriginalUse::DigestOnly,
            Self::Retain => prover_core::engine::backend::OriginalUse::Late,
            Self::Proof => proof,
        }
    }

    pub(super) fn keeps_commitment(self) -> bool {
        matches!(self, Self::Retain | Self::Proof)
    }

    pub(super) fn collects_bytes(self) -> bool {
        matches!(self, Self::Manifest | Self::Retain)
    }
}

fn descriptor<A: AirSchema<F>>(
    machine: &AirSet<HartSuite, A>,
    trusted: &VerifyingKey<HartSuite>,
    roots: &[Digest],
    facts: &NativeCommitFacts,
) -> Result<Vec<F>, &'static str> {
    let NativeCommitFacts { public, names, heights, byte_scope, .. } = facts;
    if names.len() != heights.len() {
        return Err("physical descriptor geometry");
    }
    let sources = machine
        .chips
        .iter()
        .map(|chip| {
            let position = names.iter().position(|name| *name == chip.name());
            [
                F::from_bool(position.is_some()),
                F::from_canonical_usize(position.map_or(0, |i| heights[i])),
                F::from_canonical_usize(position.unwrap_or(0)),
            ]
        })
        .collect::<Vec<_>>();
    Ok(physical::descriptor(
        &super::application::native_profile(trusted),
        roots,
        &public.iter().copied().map(physical::field).collect::<Vec<_>>(),
        &sources,
        F::from_canonical_u8(*byte_scope),
    ))
}

/// Keys for a numeric or hash profile.
pub enum ComputationKeys<P = prover_core::engine::proof::ProvingKey<HartSuite>> {
    Numeric(NumericKeys<P>),
    Hash(HashKeys<P>),
}

impl<P> ComputationKeys<P> {
    pub fn verifying(&self) -> &VerifyingKey<HartSuite> {
        match self {
            Self::Numeric(k) => &k.verifying,
            Self::Hash(k) => &k.verifying,
        }
    }
}

impl ComputationKeys {
    fn main_rows<B: CoreBackend>(
        &self,
        packet: &packing::Packet,
        backend: &B,
        pass: CommitPass,
        device_bytes: Option<&<B::Witness as DeviceWitness>::ByteCounts>,
    ) -> Result<super::unit::MainRows<B>, &'static str> {
        match self {
            Self::Numeric(k) => k.main_rows(packet, backend, pass, device_bytes),
            Self::Hash(k) => k.main_rows(packet, backend, pass, device_bytes),
        }
    }
}

pub struct ProverFacts {
    pub geometry: packing::Geometry,
    pub program: Program,
    pub catalogs: [StaticCatalog; 2],
}

pub struct Registry<P = prover_core::engine::proof::ProvingKey<HartSuite>, Facts = ProverFacts> {
    pub facts: Facts,
    pub cpu: CpuKeys<P>,
    pub alu: AluKeys<P>,
    pub computation: BTreeMap<Profile, ComputationKeys<P>>,
    pub sorted_ram: SortedRamKeys<P>,
    pub ram_origin: SortedRamKeys<P>,
    pub input: [InputKeys<P>; Profile::INPUT.len()],
    pub providers: [StaticKeys<P>; 2],
    pub byte: ByteKeys<P>,
    pub application: Digest,
}

impl Registry {
    pub fn setup_with_budget(
        program: Program,
        program_identity: [u8; 32],
        exec_log: usize,
        memory_log: usize,
        budget: Option<Arc<prover_core::engine::working_set::WorkingSet>>,
        output_hash: zkdtvm_verifier::OutputHash,
    ) -> Result<Self, String> {
        use prover_core::schema::static_provider::CatalogKind;
        let cpu = CpuKeys::setup_with_budget(program.entry_index, exec_log, budget.clone())?;
        let alu = AluKeys::setup_with_budget(budget.clone())?;
        let mut computation = BTreeMap::new();
        for profile in Profile::ALL {
            if let Some(native) = packing::numeric_profile(profile) {
                computation.insert(
                    profile,
                    ComputationKeys::Numeric(NumericKeys::setup_with_budget(
                        native,
                        budget.clone(),
                    )?),
                );
            } else if let Some(native) = packing::hash_profile(profile) {
                computation.insert(
                    profile,
                    ComputationKeys::Hash(HashKeys::setup_with_budget(native, budget.clone())?),
                );
            }
        }
        let sorted_ram = SortedRamKeys::setup_with_budget(memory_log, false, budget.clone())?;
        let ram_origin = SortedRamKeys::setup_with_budget(memory_log, true, budget.clone())?;
        let input: [_; Profile::INPUT.len()] = Profile::INPUT
            .into_iter()
            .map(|p| InputKeys::setup_with_budget(p, budget.clone()))
            .collect::<Result<Vec<_>, _>>()?
            .try_into()
            .ok()
            .unwrap();
        let catalogs = [
            StaticCatalog::new_with_budget(&program, CatalogKind::Program, budget.as_ref())?,
            StaticCatalog::new_with_budget(&program, CatalogKind::Image, budget.as_ref())?,
        ];
        let providers = [
            StaticKeys::setup_with_budget(catalogs[0].authority.clone(), budget.clone())?,
            StaticKeys::setup_with_budget(catalogs[1].authority.clone(), budget.clone())?,
        ];
        let byte = ByteKeys::setup(budget.clone())?;
        let keys = Profile::ALL.into_iter().map(|profile| {
            let key = match profile {
                Profile::Cpu => &cpu.verifying,
                p if p.is_alu() => alu.verifying(p),
                Profile::SortedRam => &sorted_ram.verifying,
                Profile::RamOrigin => &ram_origin.verifying,
                Profile::Program => &providers[0].verifying,
                Profile::Image => &providers[1].verifying,
                p if p.input().is_some() => &input[p.input().unwrap()].verifying,
                Profile::Byte => &byte.verifying,
                _ => computation[&profile].verifying(),
            };
            (profile, key)
        });
        let application = super::application::application_digest(
            &program_identity,
            exec_log,
            memory_log,
            output_hash,
            keys,
            catalogs.each_ref().map(|c| &c.authority),
        )?;
        let geometry = packing::Geometry::new(&computation, budget);
        let registry = Self {
            facts: ProverFacts { program, catalogs, geometry },
            cpu,
            alu,
            computation,
            sorted_ram,
            ram_origin,
            input,
            providers,
            byte,
            application,
        };
        registry.validate_native_inventory()?;
        Ok(registry)
    }
}

impl<P, Facts> Registry<P, Facts> {
    pub(super) fn ram(&self, profile: Profile) -> &SortedRamKeys<P> {
        match profile {
            Profile::SortedRam => &self.sorted_ram,
            Profile::RamOrigin => &self.ram_origin,
            _ => unreachable!("RAM stream profile"),
        }
    }

    pub fn descriptor_for(
        &self,
        profile: Profile,
        facts: &NativeCommitFacts,
        members: &[super::unit::TailMember],
    ) -> Result<Vec<F>, &'static str> {
        let roots = [digest_limbs(facts.root.as_ref())];
        if profile == Profile::TailBundle {
            if members.is_empty()
                || !facts.public.is_empty()
                || members.len() != facts.names.len()
                || members.len() != facts.heights.len()
                || members.windows(2).any(|pair| pair[0].profile >= pair[1].profile)
            {
                return Err("native tail descriptor inventory");
            }
            let mut members = members.iter().zip(&facts.heights).peekable();
            let mut words = Vec::new();
            for slot in Profile::TAIL {
                let width = self.tail_public_width(slot);
                if members.peek().is_some_and(|(member, _)| member.profile == slot) {
                    let (member, &height) = members.next().unwrap();
                    if member.public.len() != width
                        || height > pcs::whir::paired::CompactGeometry::BUNDLE.source_log_height()
                    {
                        return Err("native tail member geometry");
                    }
                    let ordinal =
                        u16::try_from(member.ordinal).map_err(|_| "native tail logical ordinal")?;
                    words.extend([
                        F::one(),
                        F::from_canonical_u16(ordinal),
                        F::from_canonical_usize(height),
                        F::from_canonical_u8(member.byte_scope),
                    ]);
                    words.extend(member.public.iter().copied().flat_map(physical::field));
                } else {
                    words.resize(words.len() + 4 + 2 * width, F::zero());
                }
            }
            if members.next().is_some() {
                return Err("native tail profile inventory");
            }
            return Ok(physical::tail_descriptor(&self.application, &roots[0], words));
        }
        if !members.is_empty() {
            return Err("unexpected native tail members");
        }
        match profile {
            Profile::Cpu => descriptor(&self.cpu.machine, &self.cpu.verifying, &roots, facts),
            Profile::WideHigh => descriptor(
                &self.alu.wide_high.machine,
                &self.alu.wide_high.verifying,
                &roots,
                facts,
            ),
            Profile::ByteMem => {
                descriptor(&self.alu.byte_mem.machine, &self.alu.byte_mem.verifying, &roots, facts)
            }
            Profile::Bitwise => {
                descriptor(&self.alu.bitwise.machine, &self.alu.bitwise.verifying, &roots, facts)
            }
            Profile::Shift => {
                descriptor(&self.alu.shift.machine, &self.alu.shift.verifying, &roots, facts)
            }
            Profile::Mul => {
                descriptor(&self.alu.mul.machine, &self.alu.mul.verifying, &roots, facts)
            }
            Profile::DivRem => {
                descriptor(&self.alu.divrem.machine, &self.alu.divrem.verifying, &roots, facts)
            }
            p @ (Profile::SortedRam | Profile::RamOrigin) => {
                let keys = self.ram(p);
                descriptor(&keys.machine, &keys.verifying, &roots, facts)
            }
            p if p.input().is_some() => {
                let keys = &self.input[p.input().unwrap()];
                descriptor(&keys.machine, &keys.verifying, &roots, facts)
            }
            p @ (Profile::Program | Profile::Image) => {
                let keys = &self.providers[p.dictionary().unwrap()];
                descriptor(&keys.machine, &keys.verifying, &roots, facts)
            }
            Profile::Byte => descriptor(&self.byte.machine, &self.byte.verifying, &roots, facts),
            profile => {
                match self.computation.get(&profile).ok_or("physical computation profile")? {
                    ComputationKeys::Numeric(k) => {
                        descriptor(&k.machine, &k.verifying, &roots, facts)
                    }
                    ComputationKeys::Hash(k) => descriptor(&k.machine, &k.verifying, &roots, facts),
                }
            }
        }
    }

    pub(super) fn tail_public_width(&self, profile: Profile) -> usize {
        profile.input().map_or(0, |index| self.input[index].machine.num_pv_elts())
    }

    fn description_geometry(
        &self,
        profile: Profile,
        names: &[String],
        heights: &[usize],
    ) -> Result<MemberDescription, &'static str> {
        Ok(match profile {
            Profile::Cpu => self.cpu.description(names, heights)?,
            p if p.is_alu() => self.alu.description(p, *heights.first().ok_or("ALU height")?),
            p @ (Profile::SortedRam | Profile::RamOrigin) => {
                self.ram(p).description(*heights.first().ok_or("RAM stream height")?)
            }
            p if p.input().is_some() => {
                self.input[p.input().unwrap()].description_geometry(names, heights)
            }
            p @ (Profile::Program | Profile::Image) => {
                self.providers[p.dictionary().unwrap()].description_geometry(names, heights)
            }
            Profile::Byte => super::byte::description(),
            profile => {
                match self.computation.get(&profile).ok_or("physical computation profile")? {
                    ComputationKeys::Numeric(k) => k.description_geometry(names, heights),
                    ComputationKeys::Hash(k) => k.description_geometry(names, heights),
                }
            }
        })
    }
}

/// Packet inputs and shape fixed before the Main commitment.
pub enum Sealed<W: DeviceWitness, R> {
    Cpu(CpuPacket<W>),
    Alu(AluPacket),
    SortedRam(SortedRamPacket<W>),
    Computation(packing::Packet),
    Input {
        profile: Profile,
        ordinal: u64,
        packet: Arc<super::input::Packet>,
    },
    TailBundle {
        ordinal: u64,
        members: Vec<Sealed<W, R>>,
    },
    Byte {
        scope: u8,
        counts: rv64::byte::ByteCounts,
    },
    Static {
        ordinal: u64,
        kind: usize,
        index: usize,
        counts: Vec<u32>,
        payload: prover_core::engine::working_set::Payload,
    },
    DeviceStatic {
        ordinal: u64,
        kind: usize,
        index: usize,
        trace: prover_core::engine::raw::BackendTrace<R>,
    },
}

impl<W: DeviceWitness, R: Send + Sync + 'static> Sealed<W, R> {
    pub(super) fn main_shape<'a>(
        &'a self,
        registry: &Registry,
    ) -> Option<std::borrow::Cow<'a, [(String, usize)]>> {
        use std::borrow::Cow;
        match self {
            Self::Cpu(packet) => Some(Cow::Owned(vec![packet.main_shape()])),
            Self::Alu(packet) => Some(Cow::Owned(vec![packet.owned_shape()])),
            Self::SortedRam(packet) => {
                Some(Cow::Owned(vec![registry.ram(packet.profile()).packet_shape(packet)]))
            }
            Self::Computation(packet) => Some(Cow::Borrowed(&packet.shapes)),
            Self::Input { profile, packet, .. } => Some(Cow::Owned(
                packet
                    .shapes
                    .iter()
                    .filter(|(source, _, _)| source == profile)
                    .map(|(_, name, height)| (name.clone(), *height))
                    .collect(),
            )),
            _ => None,
        }
    }

    pub(super) fn manifest_ops(
        &self,
        registry: &Registry,
    ) -> Result<prover_core::engine::cost::WorkVector, &'static str> {
        use pcs::whir::paired::CompactGeometry;

        let (logical, geometry) = if let Self::TailBundle { members, .. } = self {
            let mut logical = Vec::with_capacity(members.len());
            for member in members {
                let shape = member.main_shape(registry).ok_or("nested tail commitment")?;
                logical.extend(registry.original_geometry(member.identity().0, &shape)?);
            }
            (logical, CompactGeometry::BUNDLE)
        } else {
            let shape = match self {
                Self::Byte { .. } => std::borrow::Cow::Owned(vec![(
                    rv64_air::bytes::NAME.into(),
                    rv64_air::bytes::LOG_HEIGHT,
                )]),
                Self::Static { kind, index, .. } | Self::DeviceStatic { kind, index, .. } => {
                    let height = registry.facts.catalogs[*kind].blocks[*index].dimensions[0].height;
                    std::borrow::Cow::Owned(vec![(
                        rv64_air::static_provider::name(*kind),
                        height.ilog2() as usize,
                    )])
                }
                _ => self.main_shape(registry).ok_or("native Main geometry")?,
            };
            (registry.original_geometry(self.identity().0, &shape)?, CompactGeometry::CORE)
        };
        registry.main_commit_ops(&logical, geometry)
    }

    pub(super) fn retire_ingress(&mut self) -> Result<(), String> {
        match self {
            Self::Alu(_) | Self::Byte { .. } | Self::DeviceStatic { .. } => Ok(()),
            Self::Cpu(packet) => packet.retire_ingress(),
            Self::SortedRam(packet) => packet.retire_ingress(),
            Self::Computation(packet) => packet.retire_ingress(),
            Self::Input { profile: Profile::Input | Profile::InputWords, packet, .. } => {
                packet.payload.lock().unwrap().retire_ingress()
            }
            Self::Input { .. } => Ok(()),
            Self::TailBundle { members, .. } => {
                members.iter_mut().try_for_each(Sealed::retire_ingress)
            }
            Self::Static { payload, .. } => payload.retire_ingress(),
        }
    }

    pub fn identity(&self) -> (Profile, u64) {
        match self {
            Self::Byte { scope, .. } => (Profile::Byte, u64::from(*scope)),
            Self::Cpu(p) => (Profile::Cpu, p.ordinal),
            Self::Alu(p) => (p.profile, p.ordinal),
            Self::SortedRam(p) => (p.profile(), p.ordinal),
            Self::Computation(p) => (p.profile, p.ordinal),
            Self::Input { profile, ordinal, .. } => (*profile, *ordinal),
            Self::TailBundle { ordinal, .. } => (Profile::TailBundle, *ordinal),
            Self::Static { kind, ordinal, .. } | Self::DeviceStatic { kind, ordinal, .. } => {
                (Profile::DICTIONARIES[*kind], *ordinal)
            }
        }
    }

    fn tail_rows<B: CoreBackend<Witness = W, Resident = R>>(
        members: &[Self],
        registry: &Registry,
        backend: &B,
        pass: CommitPass,
        byte_scopes: &[u8],
        device_bytes: &[Option<W::ByteCounts>],
    ) -> Vec<Result<super::unit::MainRows<B>, &'static str>> {
        use rayon::prelude::*;

        let byte_counts = |index| device_bytes.get(index).and_then(Option::as_ref);
        let scope_at = |index| byte_scopes.get(index).copied().unwrap_or(0);
        for member in members {
            if let Self::Computation(packet) = member {
                packet.wait_cpu_rows();
            }
        }
        let materialize = |index, member: &Self| {
            member
                .main_rows(registry, backend, pass, byte_counts(index))
                .map(|rows| rows.with_byte_scope(scope_at(index)).retain_bundle_rows())
        };
        // Keep one slot per member to preserve bundle order across both passes.
        let mut rows = (0..members.len()).map(|_| None).collect::<Vec<_>>();
        // Input siblings share a cache built with Rayon. Process them serially to
        // avoid waiting on a stolen task. Packed device writers need a CUDA permit.
        for (index, (row, member)) in rows.iter_mut().zip(members).enumerate() {
            let is_input = matches!(member, Self::Input { .. });
            let uses_device = backend.uses_packed_originals()
                && packing::calls::device_profile(member.identity().0);
            if is_input || uses_device {
                *row = Some(materialize(index, member));
            }
        }
        rows.par_iter_mut().zip(members).enumerate().for_each(|(index, (row, member))| {
            if row.is_none() {
                *row = Some(materialize(index, member));
            }
        });
        rows.into_iter().map(|row| row.expect("tail member rows")).collect()
    }

    /// Release a retained bundle's sources during commitment. A manifest-only
    /// pass needs the original calls for replay after sampling challenges.
    pub(super) fn commit_retained<B: CoreBackend<Witness = W, Resident = R>>(
        &mut self,
        registry: &Registry,
        backend: &B,
        byte_scopes: &[u8],
        device_bytes: &[Option<W::ByteCounts>],
    ) -> Result<super::unit::Pending<B>, String> {
        use rayon::prelude::*;

        let Self::TailBundle { ordinal, members } = self else {
            return Ok(self.commit_unit(
                registry,
                backend,
                CommitPass::Retain,
                byte_scopes,
                device_bytes,
            )?);
        };
        let pass = CommitPass::Retain;
        let rows = Self::tail_rows(members, registry, backend, pass, byte_scopes, device_bytes);
        // Rows now own the trace buffers. Keep each source charged until its
        // last reader drops it, and join cleanup before returning the commitment.
        members.iter_mut().try_for_each(Sealed::retire_ingress)?;
        let sources = std::mem::take(members);
        let start = std::time::Instant::now();
        let result = std::thread::scope(|scope| {
            let cleanup = scope.spawn(move || {
                sources.into_par_iter().for_each(|member| {
                    if let Self::Computation(packet) = member {
                        packet.release_sources();
                    }
                });
                start.elapsed()
            });
            let pending =
                super::unit::MainRows::commit_bundle(registry, *ordinal, rows, backend, pass);
            let committed = start.elapsed();
            let released = cleanup.join().map_err(|_| "retained tail release panicked")?;
            if prover_core::diag_enabled() {
                tracing::debug!(
                    target: "zkdtvm::diagnostics",
                    "TAIL_RELEASE ordinal={} release_ns={} commit_ns={} joined_ns={}",
                    *ordinal,
                    released.as_nanos(),
                    committed.as_nanos(),
                    start.elapsed().as_nanos(),
                );
            }
            pending
        });
        Ok(result?)
    }

    pub(super) fn commit_unit<B: CoreBackend<Witness = W, Resident = R>>(
        &self,
        registry: &Registry,
        backend: &B,
        pass: CommitPass,
        byte_scopes: &[u8],
        device_bytes: &[Option<W::ByteCounts>],
    ) -> Result<super::unit::Pending<B>, &'static str> {
        let byte_counts = |index| device_bytes.get(index).and_then(Option::as_ref);
        let scope_at = |index| byte_scopes.get(index).copied().unwrap_or(0);
        let mut pending = match self {
            Self::Cpu(packet) => registry.cpu.commit_packet(packet, backend, pass, byte_counts(0)),
            Self::Alu(packet) => registry.alu.commit_packet(packet, backend, pass, byte_counts(0)),
            Self::SortedRam(packet) => {
                registry.ram(packet.profile()).commit_packet(packet, backend, pass, byte_counts(0))
            }
            Self::Computation(_) | Self::Input { .. } => {
                if let Self::Computation(packet) = self {
                    packet.wait_cpu_rows();
                }
                self.main_rows(registry, backend, pass, byte_counts(0))?.commit(
                    registry.cpu.machine.config(),
                    backend,
                    pass,
                )
            }
            Self::TailBundle { ordinal, members } => {
                let rows =
                    Self::tail_rows(members, registry, backend, pass, byte_scopes, device_bytes);
                return super::unit::MainRows::commit_bundle(
                    registry, *ordinal, rows, backend, pass,
                );
            }
            Self::Byte { scope, counts } => {
                return registry.byte.commit(*scope, counts, backend, pass)
            }
            Self::Static { ordinal, kind, index, counts, .. } => registry.providers[*kind]
                .commit_counts(
                    &registry.facts.catalogs[*kind],
                    *index,
                    *ordinal,
                    counts,
                    backend,
                    pass,
                ),
            Self::DeviceStatic { ordinal, kind, index, trace } => registry.providers[*kind]
                .commit_resident(
                    &registry.facts.catalogs[*kind],
                    *index,
                    *ordinal,
                    trace,
                    backend,
                    pass,
                ),
        }?;
        pending.facts.byte_scope = scope_at(0);
        for (scope, _) in &mut pending.byte_counts {
            *scope = pending.facts.byte_scope;
        }
        Ok(pending)
    }

    fn main_rows<B: CoreBackend<Witness = W, Resident = R>>(
        &self,
        registry: &Registry,
        backend: &B,
        pass: CommitPass,
        device_bytes: Option<&W::ByteCounts>,
    ) -> Result<super::unit::MainRows<B>, &'static str> {
        match self {
            Self::Computation(packet) => {
                registry.computation[&packet.profile].main_rows(packet, backend, pass, device_bytes)
            }
            Self::Input { profile, ordinal, packet } => registry.input[profile.input().unwrap()]
                .main_rows(*profile, *ordinal, packet, backend.uses_packed_originals(), pass),
            Self::Alu(packet) => registry.alu.main_rows(packet, backend, device_bytes),
            _ => Err("packet has no standalone Main writer"),
        }
    }

    pub(super) fn tail_dimensions(
        &self,
        registry: &Registry,
    ) -> Result<Option<[Vec<p3_matrix::Dimensions>; 2]>, &'static str> {
        use pcs::whir::{paired::CompactGeometry, PairedBatchKind};
        let profile = self.identity().0;
        if !Profile::TAIL.contains(&profile) {
            return Ok(None);
        }
        let shape = match self {
            Self::Computation(packet) if packet.profile != Profile::KeccakRounds => {
                let [(name, height)] = packet.shapes.as_slice() else { return Ok(None) };
                (name.as_str(), *height)
            }
            Self::Input { profile, packet, .. } => {
                let (_, name, height) = packet
                    .shapes
                    .iter()
                    .find(|(p, _, _)| p == profile)
                    .ok_or("Input chip not in group")?;
                (name.as_str(), *height)
            }
            Self::Alu(packet) if packet.profile == Profile::DivRem => packet.shape(),
            _ => return Ok(None),
        };
        let geometry = CompactGeometry::BUNDLE;
        if shape.1 > geometry.source_log_height() || (profile.optional_tail() && shape.1 > 16) {
            return Ok(None);
        }
        let shard =
            registry.forecast_shard(profile, &mut [shape], geometry, Forecast::Dimensions)?;
        let mut dimensions = [Vec::new(), Vec::new()];
        for (kind, dims) in shard.batches {
            match kind {
                PairedBatchKind::Main => dimensions[0] = dims,
                PairedBatchKind::P => dimensions[1] = dims,
                PairedBatchKind::Preprocessed => return Ok(None),
            }
        }
        Ok(prover_core::engine::hart_rows::bundle_fits(&dimensions[0], &dimensions[1])
            .then_some(dimensions))
    }
}

pub trait NativeSink {
    type Witness: DeviceWitness;
    type Resident: Send + Sync + 'static;

    fn prepare_computations(&self, _: &mut [packing::Packet]) -> Result<(), String> {
        Ok(())
    }

    fn submit(
        &mut self,
        registry: &Registry,
        packet: Sealed<Self::Witness, Self::Resident>,
    ) -> Result<(), String>;

    fn finish_tails(&mut self) -> Result<(), String>;

    fn submit_ram_accesses(
        &mut self,
        registry: &Registry,
        accesses: Vec<SortedRamPacket<Self::Witness>>,
        demand: super::static_keys::Demand<Self::Witness>,
    ) -> Result<(), String>
    where
        Self: Sized;

    fn stage_replayed_ram<R>(
        &mut self,
        produce: impl FnOnce(
            &mut Self,
            std::sync::mpsc::Sender<crate::backend::RamReplay>,
        ) -> Result<R, String>,
    ) -> Result<(R, crate::backend::RamInput<Self::Witness>), String>
    where
        Self: Sized;

    fn allocate_program_counts(
        &self,
        _: usize,
    ) -> Result<<Self::Witness as DeviceWitness>::ProgramCounts, &'static str>;

    fn program_witness(
        &mut self,
        _: &<Self::Witness as DeviceWitness>::ProgramCounts,
        _: usize,
    ) -> Result<Vec<Option<prover_core::engine::raw::BackendTrace<Self::Resident>>>, String>;

    fn image_witness(
        &mut self,
        _: &<Self::Witness as DeviceWitness>::ImageCounts,
        _: usize,
    ) -> Result<Vec<Option<prover_core::engine::raw::BackendTrace<Self::Resident>>>, String>;

    fn prepare_ram_while<R>(
        &mut self,
        _: &<Self::Witness as DeviceWitness>::RamImage,
        _: crate::backend::RamInput<Self::Witness>,
        _: usize,
        _: impl FnOnce(&mut Self) -> Result<R, String>,
    ) -> Result<(rv64::witness::RamPlan<Self::Witness>, R), String>
    where
        Self: Sized;

    fn admits_reader(&self, _profile: Profile, _members: &[&[(String, usize)]]) -> bool;
}

fn global_registry<A: AirSchema<F>>(
    description: MemberDescription,
    machine: &AirSet<HartSuite, A>,
    selected: impl Fn(&A) -> bool,
) -> MemberDescription {
    let sources = machine
        .chips
        .iter()
        .filter(|chip| selected(&chip.air))
        .map(|chip| {
            let identity = chip.identity();
            let height = description
                .root_sources
                .iter()
                .find(|s| s.identity == identity)
                .map_or(0, |s| s.log_height);
            prover_core::schema::manifest::SourceDescription {
                identity,
                log_height: height,
                width: chip.terminal_program().main_width,
            }
        })
        .collect::<Vec<_>>();
    let source_indices = sources
        .iter()
        .map(|s| {
            description.root_sources.iter().position(|original| original.identity == s.identity)
        })
        .collect();
    MemberDescription {
        kind: description.kind,
        sources,
        source_indices,
        root_sources: description.root_sources,
    }
}

impl<P, Facts> Registry<P, Facts> {
    pub fn global_description_for(
        &self,
        profile: Profile,
        facts: &NativeCommitFacts,
    ) -> Result<MemberDescription, &'static str> {
        self.global_description_geometry(profile, &facts.names, &facts.heights)
    }

    pub(super) fn global_description_geometry(
        &self,
        profile: Profile,
        names: &[String],
        heights: &[usize],
    ) -> Result<MemberDescription, &'static str> {
        let description = self.description_geometry(profile, names, heights)?;
        use recursion::chips::input::InputAir;
        Ok(match profile {
            p if p.input().is_some() => {
                global_registry(description, &self.input[p.input().unwrap()].machine, |air| {
                    matches!(
                        air,
                        InputAir::Calls(_)
                            | InputAir::Prefix(_)
                            | InputAir::Frame(_)
                            | InputAir::Words(_)
                    )
                })
            }
            _ => description,
        })
    }

    pub(super) fn descriptor_fields(&self, profile: Profile) -> usize {
        use rv64_air::{cpu, ram, static_provider};
        let (public, sources) = match profile {
            Profile::Cpu => (cpu::PUBLIC_WIDTH, self.cpu.machine.chips.len()),
            Profile::SortedRam => (ram::access::PUBLIC_WIDTH, 1),
            Profile::RamOrigin => (ram::PUBLIC_WIDTH, 1),
            p if p.is_alu() => (0, 1),
            p if p.input().is_some() => (self.input[p.input().unwrap()].machine.num_pv_elts(), 1),
            Profile::Program | Profile::Image => (static_provider::PUBLIC_WIDTH, 1),
            Profile::Byte => (0, 1),
            Profile::TailBundle => {
                return 34
                    + Profile::TAIL
                        .iter()
                        .map(|&member| 4 + 2 * self.tail_public_width(member))
                        .sum::<usize>()
            }
            p => (
                0,
                match &self.computation[&p] {
                    ComputationKeys::Numeric(k) => k.machine.chips.len(),
                    ComputationKeys::Hash(k) => k.machine.chips.len(),
                },
            ),
        };
        physical::descriptor_fields(1, public, sources)
    }

    fn terminal_sources(
        &self,
        profile: Profile,
    ) -> Vec<(&TerminalProgram<Challenge>, usize, ChipIdentity)> {
        fn sources<A: AirSchema<F>>(
            machine: &AirSet<HartSuite, A>,
        ) -> Vec<(&TerminalProgram<Challenge>, usize, ChipIdentity)> {
            machine
                .chips
                .iter()
                .map(|chip| (chip.terminal_program(), chip.max_trace_log_height(), chip.identity()))
                .collect()
        }
        match profile {
            Profile::Cpu => sources(&self.cpu.machine),
            Profile::WideHigh => sources(&self.alu.wide_high.machine),
            Profile::ByteMem => sources(&self.alu.byte_mem.machine),
            Profile::Bitwise => sources(&self.alu.bitwise.machine),
            Profile::Shift => sources(&self.alu.shift.machine),
            Profile::Mul => sources(&self.alu.mul.machine),
            Profile::DivRem => sources(&self.alu.divrem.machine),
            Profile::SortedRam | Profile::RamOrigin => sources(&self.ram(profile).machine),
            Profile::Program | Profile::Image => {
                sources(&self.providers[profile.dictionary().unwrap()].machine)
            }
            p if p.input().is_some() => sources(&self.input[p.input().unwrap()].machine),
            Profile::Byte => sources(&self.byte.machine),
            p => match &self.computation[&p] {
                ComputationKeys::Numeric(k) => sources(&k.machine),
                ComputationKeys::Hash(k) => sources(&k.machine),
            },
        }
    }

    fn validate_native_inventory(&self) -> Result<(), String> {
        use prover_core::schema::range::MAX_BYTE_DEMAND;

        // Tail members retain this same logical profile and ordinal as standalone members.
        for profile in Profile::ALL {
            let mut member_slots = [0u64; 2];
            for (program, height, identity) in self.terminal_sources(profile) {
                let cpu_rows = usize::from(profile == Profile::Cpu);
                if program.native_relation_sites[CPU_ROWS_SLOT] != cpu_rows {
                    return Err(format!("{profile:?} has an invalid CPU row budget"));
                }
                if profile.input().is_some() {
                    continue;
                }
                if height >= 31 {
                    return Err(format!("{profile:?} exceeds the native member height bound"));
                }
                // The JumpdestFsm static dictionary is unique within its private namespace.
                let weighted_receives = matches!(
                    identity,
                    ChipIdentity::Static(StaticChip::JumpdestFsm | StaticChip::K1Comb)
                        | ChipIdentity::Hart(HartChip::K1Recover)
                );
                for lookup in &program.lookups {
                    if lookup.request || lookup.request_byte || (!lookup.send && weighted_receives)
                    {
                        continue;
                    }
                    member_slots[usize::from(lookup.send)] += 1u64 << height;
                }
                match identity {
                    ChipIdentity::Static(StaticChip::K1Comb) => {
                        member_slots[0] += protocol::k1_comb::ROWS as u64 * u64::from(u16::MAX);
                    }
                    ChipIdentity::Hart(HartChip::K1Recover) => {
                        member_slots[0] +=
                            (1u64 << height) * rv64_air::precompiles::k1_recover::FUSED_ROWS as u64;
                    }
                    _ => {}
                }
            }
            if member_slots.into_iter().any(|slots| slots > MAX_BYTE_DEMAND) {
                return Err(format!("{profile:?} exceeds the native member lookup budget"));
            }
        }
        Ok(())
    }

    pub fn terminal_programs(&self) -> Vec<(&TerminalProgram<Challenge>, bool)> {
        Profile::ALL
            .into_iter()
            .flat_map(|profile| self.terminal_sources(profile))
            .map(|(program, _, _)| (program, false))
            .collect()
    }
}

pub struct ClosedOutput {
    pub region: Unit,
    pub storage: Vec<prover_core::engine::working_set::Lease>,
    pub(super) owned_bytes: usize,
}

impl ClosedOutput {
    pub fn from_region(region: Unit) -> Self {
        Self { region, storage: Vec::new(), owned_bytes: 0 }
    }
}

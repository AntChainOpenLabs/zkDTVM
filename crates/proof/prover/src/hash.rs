//! Hash packet commitment and trusted controller geometry.

use super::{
    backend::CoreBackend,
    packing::Packet,
    unit::{into_backend_rows, MainRows},
};
use prover_core::{
    engine::{
        proof::{ProvingKey, VerifyingKey},
        working_set::WorkingSet,
    },
    ir::air::AirSchema,
    protocol::HartSuite as S,
    AirSet, Chip,
};
use rv64::witness::DeviceWitness;
use rv64_air::hash::{HashAir, Profile, Record};
use std::sync::Arc;

pub struct HashKeys<P = ProvingKey<S>> {
    pub machine: AirSet<S, HashAir>,
    pub proving: P,
    pub verifying: VerifyingKey<S>,
    profile: Profile,
}

impl HashKeys {
    pub fn setup_with_budget(
        profile: Profile,
        budget: Option<Arc<WorkingSet>>,
    ) -> Result<Self, String> {
        let airs = HashAir::all(profile);
        let mut machine =
            AirSet::new(S::default(), airs.into_iter().map(Chip::new_terminal).collect(), 0);
        machine.set_working_set(budget)?;
        let (proving, verifying) = machine.setup(Default::default(), vec![])?;
        Ok(Self { machine, proving, verifying, profile })
    }

    pub(super) fn main_rows<B: CoreBackend>(
        &self,
        packet: &Packet,
        backend: &B,
        pass: super::packet::CommitPass,
        device_bytes: Option<&<B::Witness as DeviceWitness>::ByteCounts>,
    ) -> Result<MainRows<B>, &'static str> {
        MainRows::materialize(
            packet.profile,
            packet.ordinal,
            &self.machine,
            &self.proving,
            &packet.shapes,
            &[],
            backend.uses_packed_originals(),
            |owner| {
                if let Some(trace) = packet.native_device(backend, device_bytes)? {
                    return Ok((vec![(self.profile.name(), trace)], Vec::new(), None));
                }
                let (traces, counts) = if self.profile.keccak_rounds() {
                    let chunks = packet.keccak_records();
                    if backend.uses_packed_originals() {
                        let (layout, widths) = rv64_air::hash::keccak_witness_layout();
                        if let Some(trace) =
                            backend.keccak_witness(&chunks, &layout, widths, device_bytes)?
                        {
                            return Ok((vec![(self.profile.name(), trace)], Vec::new(), None));
                        }
                    }
                    let record =
                        Record::from_keccak_chunks(self.profile, &chunks, pass.collects_bytes())?;
                    record.into_proving_traces(owner)
                } else {
                    packet.native_host(
                        backend.uses_packed_originals(),
                        owner,
                        pass.collects_bytes(),
                    )?
                };
                Ok((into_backend_rows(traces), Vec::new(), counts))
            },
        )
    }
}

impl<P> HashKeys<P> {
    pub fn description_geometry(
        &self,
        names: &[String],
        heights: &[usize],
    ) -> prover_core::schema::manifest::MemberDescription {
        use prover_core::schema::manifest::{MemberDescription, MemberKind, SourceDescription};
        let root_sources = names
            .iter()
            .zip(heights)
            .filter_map(|(name, &log_height)| {
                let chip = self.machine.chips.iter().find(|chip| chip.name() == *name)?;
                Some(SourceDescription {
                    identity: chip.identity(),
                    log_height,
                    width: chip.terminal_program().main_width,
                })
            })
            .collect::<Vec<_>>();
        MemberDescription {
            kind: MemberKind::Function,
            sources: Vec::new(),
            source_indices: Vec::new(),
            root_sources,
        }
    }
}

impl HashKeys<()> {
    pub fn from_verifying(verifying: VerifyingKey<S>, profile: Profile) -> Self {
        let airs = HashAir::all(profile);
        let machine =
            AirSet::new(S::default(), airs.into_iter().map(Chip::new_terminal).collect(), 0);
        Self { machine, proving: (), verifying, profile }
    }
}

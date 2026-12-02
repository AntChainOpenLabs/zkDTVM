//! Hash packet commitment and trusted controller geometry.
use prover_core::{
    engine::proof::{ProvingKey, VerifyingKey},
    ir::air::AirSchema,
    protocol::HartSuite as S,
    AirSet, Chip,
};
use rv32_air::hash::{HashAir, Profile, Record};

pub struct HashKeys<P = ProvingKey<S>> {
    pub machine: AirSet<S, HashAir>,
    pub proving: P,
    pub verifying: VerifyingKey<S>,
    profile: Profile,
}
impl HashKeys {
    pub fn setup_with_budget(
        profile: Profile,
        budget: Option<std::sync::Arc<prover_core::engine::working_set::WorkingSet>>,
    ) -> Result<Self, String> {
        let airs = HashAir::all(profile);
        let mut machine =
            AirSet::new(S::default(), airs.into_iter().map(Chip::new_terminal).collect(), 0);
        machine.set_working_set(budget)?;
        let (proving, verifying) = machine.setup(Default::default(), vec![])?;
        Ok(Self { machine, proving, verifying, profile })
    }

    pub(super) fn main_rows<B: crate::backend::CoreBackend>(
        &self,
        packet: &super::packing::Packet,
        backend: &B,
        device_bytes: Option<&<B::Witness as rv32::witness::Rv32DeviceWitness>::ByteCounts>,
    ) -> Result<super::unit::MainRows<B>, &'static str> {
        super::unit::MainRows::materialize(
            packet.profile,
            packet.ordinal,
            &self.machine,
            &self.proving,
            &packet.shapes,
            &[],
            backend.uses_packed_originals(),
            |owner| {
                if let Some((traces, counts)) = packet.take_cpu_rows()? {
                    return Ok((super::unit::into_backend_rows(traces), Vec::new(), Some(counts)));
                }
                let record = if let Some((layout, widths)) = self.profile.keccak_witness_layout() {
                    let chunks = packet.keccak_records();
                    if backend.uses_packed_originals() {
                        if let Some(trace) =
                            backend.keccak_witness(&chunks, &layout, widths, device_bytes)?
                        {
                            return Ok((vec![(self.profile.name(), trace)], Vec::new(), None));
                        }
                    }
                    Record::from_keccak_chunks(self.profile, &chunks)?
                } else {
                    Record::from_chunks(self.profile, &packet.call_chunks())?
                };
                let (traces, counts) = record.into_proving_traces(owner);
                Ok((super::unit::into_backend_rows(traces), Vec::new(), Some(counts)))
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

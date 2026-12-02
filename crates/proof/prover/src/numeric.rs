//! Numerical packet owner and trusted geometry for its typed arithmetic and Byte sources.
use prover_core::{
    engine::proof::{ProvingKey, VerifyingKey},
    ir::air::AirSchema,
    protocol::HartSuite as S,
    AirSet, Chip,
};
use rv32_air::numeric::{Kind, NumericAir};

pub struct NumericKeys<P = ProvingKey<S>> {
    pub machine: AirSet<S, NumericAir>,
    pub proving: P,
    pub verifying: VerifyingKey<S>,
    kind: Kind,
}
impl NumericKeys {
    pub fn setup_with_budget(
        kind: Kind,
        budget: Option<std::sync::Arc<prover_core::engine::working_set::WorkingSet>>,
    ) -> Result<Self, String> {
        let airs = NumericAir::all(kind);
        let mut machine =
            AirSet::new(S::default(), airs.into_iter().map(Chip::new_terminal).collect(), 0);
        machine.set_working_set(budget)?;
        use prover_core::engine::fixed::Table;
        let prep = match kind {
            Kind::Jumpdest => Some(prover_core::PrepSource {
                identity: NumericAir::JumpdestDictionary.identity(),
                dimensions: Table::JumpdestFsm.dimensions(),
                generate: Box::new(rv32_air::precompiles::direct::jumpdest::dictionary_prep),
            }),
            Kind::K1Recover => Some(prover_core::PrepSource {
                identity: NumericAir::K1Dictionary.identity(),
                dimensions: Table::K1Comb.dimensions(),
                generate: Box::new(rv32_air::precompiles::k1_recover::dictionary_prep),
            }),
            _ => None,
        };
        let (proving, verifying) = machine.setup(Default::default(), prep.into_iter().collect())?;
        Ok(Self { machine, proving, verifying, kind })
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
                if let Some(widths) =
                    self.kind.fixed_storage_widths().filter(|_| backend.uses_packed_originals())
                {
                    if self.kind == Kind::Uint256DivRem {
                        let trace = backend
                            .divrem256_witness(&packet.divrem256_records(), widths, device_bytes)?
                            .ok_or("division precompile CUDA writer unavailable")?;
                        return Ok((vec![(self.kind.source_name(), trace)], Vec::new(), None));
                    }
                    let code = self.kind.fixed_code().expect("fixed precompile shape") as u32;
                    let trace = backend
                        .fixed256_witness(code, &packet.fixed256_records(), widths, device_bytes)?
                        .ok_or("fixed precompile CUDA writer unavailable")?;
                    return Ok((vec![(self.kind.source_name(), trace)], Vec::new(), None));
                }
                if let Some((mut traces, counts)) = packet.take_cpu_rows()? {
                    for (_, trace) in &mut traces {
                        if let prover_core::engine::raw::HostTrace::Packed(packed) = trace {
                            std::sync::Arc::get_mut(packed)
                                .expect("unpublished packed rows")
                                .lease = owner.cloned();
                        }
                    }
                    return Ok((super::unit::into_backend_rows(traces), Vec::new(), Some(counts)));
                }
                if self.kind.is_stream() && backend.uses_packed_originals() {
                    let (traces, counts) =
                        self.kind.packed_host_rows(&packet.call_chunks(), owner)?;
                    return Ok((super::unit::into_backend_rows(traces), Vec::new(), Some(counts)));
                }
                let record = packet.numeric_rows(self.kind)?;
                let (traces, counts) = record.into_traces();
                let traces = traces.into_iter().map(|(name, trace)| (name, trace.into())).collect();
                Ok((traces, Vec::new(), Some(counts)))
            },
        )
    }
}

impl<P> NumericKeys<P> {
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
            kind: MemberKind::Numeric,
            sources: Vec::new(),
            source_indices: Vec::new(),
            root_sources,
        }
    }
}

impl NumericKeys<()> {
    pub fn from_verifying(verifying: VerifyingKey<S>, kind: Kind) -> Self {
        let airs = NumericAir::all(kind);
        let machine =
            AirSet::new(S::default(), airs.into_iter().map(Chip::new_terminal).collect(), 0);
        Self { machine, proving: (), verifying, kind }
    }
}

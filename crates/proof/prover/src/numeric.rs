//! Keys and trace geometry for numerical precompile packets.
use crate::packet::CommitPass;
use prover_core::{
    engine::proof::{ProvingKey, VerifyingKey},
    ir::air::AirSchema,
    protocol::HartSuite as S,
    AirSet, Chip,
};
use rv64_air::numeric::{blake2f, Kind, NumericAir};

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
                generate: Box::new(rv64_air::precompiles::direct::jumpdest::dictionary_prep),
            }),
            Kind::K1Recover => Some(prover_core::PrepSource {
                identity: NumericAir::K1Dictionary.identity(),
                dimensions: Table::K1Comb.dimensions(),
                generate: Box::new(rv64_air::precompiles::k1_recover::dictionary_prep),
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
        pass: CommitPass,
        device_bytes: Option<&<B::Witness as rv64::witness::DeviceWitness>::ByteCounts>,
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
                if self.kind == Kind::Blake2f {
                    let calls = packet.blake2f_calls()?;
                    let collect_bytes = pass.collects_bytes();
                    let (head, mut counts) = blake2f::head_trace(&calls, collect_bytes)?;
                    let (segments, active_rows) = blake2f::build_round_segments(&calls)?;
                    let mut traces =
                        super::unit::into_backend_rows(vec![(self.kind.source_name(), head)]);
                    let round_name = protocol::chip::HartChip::Blake2fRound.name().to_owned();
                    let round = if backend.uses_call_writer() {
                        backend.blake2f_witness(
                            &segments,
                            active_rows,
                            blake2f::round_widths(),
                            device_bytes,
                        )?
                    } else {
                        None
                    };
                    if let Some(round) = round {
                        traces.push((round_name, round));
                    } else {
                        let (round, round_counts) = if backend.uses_packed_originals() {
                            let (planes, counts) =
                                blake2f::packed_round_planes(&segments, active_rows, collect_bytes);
                            (planes.into_trace(owner), counts)
                        } else {
                            blake2f::compressed_round_trace(&segments, active_rows, collect_bytes)
                        };
                        if let Some(round_counts) = round_counts {
                            counts.get_or_insert_with(Default::default).merge(round_counts);
                        }
                        traces.extend(super::unit::into_backend_rows(vec![(round_name, round)]));
                    }
                    return Ok((traces, Vec::new(), counts));
                }
                // Device writers use the optional device counters. Host writers
                // return their counts alongside the traces.
                if let Some(trace) = packet.native_device(backend, device_bytes)? {
                    return Ok((vec![(self.kind.source_name(), trace)], Vec::new(), None));
                }
                let (traces, byte_counts) = packet.native_host(
                    backend.uses_packed_originals(),
                    owner,
                    pass.collects_bytes(),
                )?;
                Ok((super::unit::into_backend_rows(traces), Vec::new(), byte_counts))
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

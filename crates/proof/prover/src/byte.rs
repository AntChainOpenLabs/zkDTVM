use crate::backend::CoreBackend;
use prover_core::{
    engine::{
        proof::{ProvingKey, VerifyingKey},
        working_set::WorkingSet,
    },
    ir::air::AirSchema,
    protocol::HartSuite as S,
    schema::manifest::{profile::Profile, MemberDescription, MemberKind},
    AirSet, Chip,
};
use rv64_air::bytes::{self as byte, ByteAir};
use std::sync::Arc;

pub struct ByteKeys<P = ProvingKey<S>> {
    pub machine: AirSet<S, ByteAir>,
    pub proving: P,
    pub verifying: VerifyingKey<S>,
}

fn machine() -> AirSet<S, ByteAir> {
    AirSet::new(S::default(), vec![Chip::new_terminal(ByteAir)], 0)
}

impl ByteKeys {
    pub fn setup(budget: Option<Arc<WorkingSet>>) -> Result<Self, String> {
        let mut machine = machine();
        machine.set_working_set(budget)?;
        let (proving, verifying) = machine.setup(
            Default::default(),
            vec![prover_core::PrepSource {
                identity: ByteAir.identity(),
                dimensions: prover_core::engine::fixed::Table::Byte.dimensions(),
                generate: Box::new(byte::fixed_prep),
            }],
        )?;
        Ok(Self { machine, proving, verifying })
    }

    pub(super) fn commit<B: CoreBackend>(
        &self,
        scope: u8,
        counts: &rv64::byte::ByteCounts,
        backend: &B,
        pass: super::packet::CommitPass,
    ) -> Result<super::unit::Pending<B>, &'static str> {
        let mut pending = super::unit::Pending::commit(
            Profile::Byte,
            u64::from(scope),
            &self.machine,
            &self.proving,
            &[(byte::NAME.into(), byte::LOG_HEIGHT)],
            backend,
            pass,
            |_| Ok((vec![(byte::NAME.into(), ByteAir.trace(counts).into())], Vec::new(), None)),
        )?;
        pending.facts.byte_scope = scope;
        Ok(pending)
    }
}

impl ByteKeys<()> {
    pub fn from_verifying(verifying: VerifyingKey<S>) -> Self {
        Self { machine: machine(), proving: (), verifying }
    }
}

pub fn description() -> MemberDescription {
    MemberDescription {
        kind: MemberKind::Byte,
        sources: Vec::new(),
        root_sources: Vec::new(),
        source_indices: Vec::new(),
    }
}

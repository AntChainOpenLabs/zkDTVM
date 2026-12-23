//! Complete original-root native CPU receipts and cold verification.
use crate::{application::ApplicationKey, reader, unit::Unit};
use p3_field::{AbstractExtensionField, AbstractField, PrimeField32};
use prover_core::{
    protocol::{Challenge as E, Val as F},
    schema::{
        manifest::{
            physical::{self, Header},
            profile::COUNT,
            tree::{Digest, NativeHasher},
        },
        range::Summary,
    },
};
use recursion::{
    dsl::{bounded::IntegerRecorder, circuit, hash::HashRecorder},
    readers::{
        coverage as range,
        physical::{record_header, RegionalRequest},
    },
};
use serde::{Deserialize, Serialize};

const CORE_SCHEMA: u32 = 36;
#[derive(Serialize, Deserialize)]
pub struct HartProofBundle {
    schema: u32,
    pub header: Header,
    pub final_cv: Digest,
    pub regions: Vec<Unit>,
    #[serde(skip)]
    pub(super) storage: Vec<prover_core::engine::working_set::Lease>,
}
impl HartProofBundle {
    pub fn new(header: Header, final_cv: Digest) -> Self {
        Self { schema: CORE_SCHEMA, header, final_cv, regions: vec![], storage: vec![] }
    }
    pub fn verify(&self, key: &ApplicationKey, public: &[u8]) -> Result<(), String> {
        if self.schema != CORE_SCHEMA
            || self.regions.is_empty()
            || self.header.application != key.application()
            || self.header.output != key.output_hash().digest(public)
        {
            return Err("native CPU receipt schema/output".into());
        }
        let registry = key.registry()?;
        let initial = self.header.digest(&mut NativeHasher)?;
        let base = physical::context(&mut NativeHasher, &initial, &self.final_cv)?;
        let gamma = prover_core::schema::manifest::physical::lookup_challenges(
            prover_core::schema::manifest::physical::lookup_transcript(&base),
            self.header.lookup_nonce,
        )?;
        let context = physical::challenged_context(
            &mut NativeHasher,
            &base,
            physical::field(F::from_canonical_u32(self.header.lookup_nonce)),
        )?;
        let request =
            RegionalRequest::from_commitment(&self.header, self.final_cv, context, gamma.clone())?;
        let context = context.map(E::from_base);
        let mut counts = [0u16; COUNT];
        let mut previous_profile = None;
        let mut summaries = Vec::<Summary>::with_capacity(self.regions.len());
        for region in &self.regions {
            registry.verify_shard(region, &context, &gamma)?;
            let profile = region.profile;
            if previous_profile.is_some_and(|p| p > profile)
                || region.ordinal != u64::from(counts[profile as usize])
            {
                return Err("native physical order/ordinal".into());
            }
            previous_profile = Some(profile);
            counts[profile as usize] =
                counts[profile as usize].checked_add(1).ok_or("physical profile overflow")?;
            let compiled = reader::member(&registry, &request, region, None, false, None)?;
            summaries.push(compiled.node);
        }
        if counts.as_slice() != self.header.counts {
            return Err("native physical header inventory".into());
        }
        let (_program, witness, result) = circuit::compile(|| -> Result<(), String> {
            let mut integers = IntegerRecorder::default();
            let mut hash = HashRecorder::new(31);
            let header = record_header(&self.header, key.application(), &mut integers, &mut hash)?;
            let leaves = summaries
                .iter()
                .map(|summary| range::input(summary, &mut integers))
                .collect::<Result<Vec<_>, _>>()?;
            let node = range::join_ordered(leaves.into_iter(), &mut integers, &mut hash)?;
            let input = |v: F| circuit::Variable::input(E::from_base(v), circuit::Input::Private);
            range::complete(
                &node,
                &header,
                &self.final_cv.map(input),
                key.pc_start().as_canonical_u32(),
                &mut integers,
            )?;
            Ok(())
        });
        result?;
        if let Some(gate) = witness.first_failed_assertion {
            return Err(format!("native complete closure equation {gate}"));
        }
        Ok(())
    }
}

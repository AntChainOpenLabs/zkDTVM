//! Fold-group lookup challenges and bounded count declarations.
use crate::{
    dsl::{
        bounded::{Counter, IntegerRecorder, Prefix},
        circuit::Variable as V,
    },
    seal::config::F,
};
use p3_field::{AbstractField, PrimeField32};
use prover_core::{
    engine::{auxiliary, counts, global_rows},
    schema::{manifest::GlobalChallenges, summary::ACCOUNT_COUNT},
};

type MemberCounts = ([[Counter; 2]; ACCOUNT_COUNT], Counter);

pub fn record_lookup_challenges(
    context: &[V; 16],
    nonce: [V; 2],
    proof_id: usize,
    materialize: bool,
    credit: Option<std::sync::Arc<prover_core::engine::working_set::RecordCredit>>,
) -> Result<(GlobalChallenges<V>, crate::dsl::system::RecursionProofRecord), String> {
    use prover_core::schema::manifest::physical;
    let mut tape =
        crate::readers::local::BoundedTranscript::for_reader(proof_id, materialize, credit)?;
    for word in physical::lookup_prefix(context) {
        tape.observe_base(V::one(), word);
    }
    tape.check_lookup_work(
        nonce[0] + V::from_canonical_u32(65536) * nonce[1],
        prover_core::schema::range::NATIVE_POW_BITS,
    );
    let fingerprint = (tape.sample_ext(V::one()), tape.sample_ext(V::one()));
    let challenges =
        GlobalChallenges { fingerprints: [fingerprint; auxiliary::GLOBAL_FINGERPRINTS] };
    Ok((
        challenges,
        crate::dsl::system::RecursionProofRecord {
            proof_idx: proof_id,
            transcript: tape.challenger.into_record()?,
            ..Default::default()
        },
    ))
}

pub(crate) fn record_counts(
    sites: &[global_rows::Site<V>],
    site_heights: &[Prefix],
    present: impl Fn(usize) -> V,
    account_proof: &counts::CountProof,
    integers: &mut IntegerRecorder,
) -> Result<(MemberCounts, counts::Encoded<V>), &'static str> {
    let mut bounds: [[Counter; 2]; ACCOUNT_COUNT] =
        core::array::from_fn(|_| core::array::from_fn(|_| Counter::constant(0)));
    let mut tally_bound = Counter::constant(0);
    for (i, (site, height)) in sites.iter().zip(site_heights).enumerate() {
        if site.account().is_none() && !site.tally() {
            continue;
        }
        let size = integers.power_of_two(height)?;
        let size = Counter::select(present(i), &size, &Counter::constant(0));
        let bound = integers.multiply_small(&size, 1)?;
        if let Some((a, s)) = site.account() {
            bounds[a][s] = integers.add(&bounds[a][s], &bound)?;
        }
        if site.tally() {
            tally_bound = integers.add(&tally_bound, &bound)?;
        }
    }
    let mut read = |bound: &Counter, value: u64| -> Result<(Counter, V), &'static str> {
        integers.difference(&Counter::constant(u64::from(F::ORDER_U32) - 1), bound)?;
        let count = integers.input(value);
        integers.difference(bound, &count)?;
        let scalar = count.limbs[0] + V::from_canonical_u32(65536) * count.limbs[1];
        integers.bind_field(&count, scalar)?;
        Ok((count, scalar))
    };
    let mut count_values = Vec::new();
    let mut scalars = Vec::new();
    for a in 0..ACCOUNT_COUNT {
        let left = read(&bounds[a][0], account_proof.counts[a][0])?;
        let right = read(&bounds[a][1], account_proof.counts[a][1])?;
        count_values.push([left.0, right.0]);
        scalars.push([left.1, right.1]);
    }
    let (tally, tally_scalar) = read(&tally_bound, account_proof.input_actual)?;
    let count_values: [[Counter; 2]; ACCOUNT_COUNT] = count_values.try_into().unwrap();
    let encoded = core::array::from_fn(|a| core::array::from_fn(|s| count_values[a][s].limbs));
    let encoding = (encoded, tally.limbs, scalars.try_into().unwrap(), tally_scalar);
    Ok(((count_values, tally), encoding))
}

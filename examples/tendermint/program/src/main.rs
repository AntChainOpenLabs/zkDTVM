#![no_main]

use std::time::Duration;
use tendermint::trust_threshold::TrustThresholdFraction;
use tendermint_light_client_verifier::{
    options::Options,
    types::{TrustedBlockState, UntrustedBlockState},
    ProdVerifier, Verdict, Verifier,
};
use tendermint_types::{
    UpdateInput, UpdateOutput, CLOCK_DRIFT_SECS, POLICY, TRUSTING_PERIOD_SECS,
    TRUST_THRESHOLD_DENOMINATOR, TRUST_THRESHOLD_NUMERATOR,
};

zkdtvm_guest::entrypoint!(main);

pub fn main() {
    let input: UpdateInput = serde_json::from_slice(zkdtvm_guest::io::read_slice()).unwrap();
    let trusted = &input.trusted_header;
    assert_eq!(trusted.chain_id.as_str(), input.checkpoint.chain_id);
    assert_eq!(trusted.height.value(), input.checkpoint.height);
    assert_eq!(trusted.hash().to_string(), input.checkpoint.hash);
    // The verifier assumes the caller authenticates this validator set.
    assert_eq!(input.trusted_next_validators.hash(), trusted.next_validators_hash);
    for set in [&input.trusted_next_validators, &input.validators, &input.next_validators] {
        assert!(
            set.validators().iter().all(|v| v.pub_key.ed25519().is_some()),
            "only Ed25519 is supported"
        );
    }
    let verdict = ProdVerifier::default().verify_update_header(
        UntrustedBlockState {
            signed_header: &input.target,
            validators: &input.validators,
            next_validators: Some(&input.next_validators),
        },
        TrustedBlockState {
            chain_id: &trusted.chain_id,
            header_time: trusted.time,
            height: trusted.height,
            next_validators: &input.trusted_next_validators,
            next_validators_hash: trusted.next_validators_hash,
        },
        &Options {
            trust_threshold: TrustThresholdFraction::new(
                TRUST_THRESHOLD_NUMERATOR,
                TRUST_THRESHOLD_DENOMINATOR,
            )
            .unwrap(),
            trusting_period: Duration::from_secs(TRUSTING_PERIOD_SECS),
            clock_drift: Duration::from_secs(CLOCK_DRIFT_SECS),
        },
        input.now,
    );
    assert_eq!(verdict, Verdict::Success, "light-client update rejected");
    let target = &input.target.header;
    zkdtvm_guest::io::commit(&UpdateOutput {
        checkpoint: input.checkpoint,
        target_height: target.height.value(),
        target_hash: target.hash().to_string(),
        app_hash: target.app_hash.to_string(),
        verification_time: input.now.to_string(),
        policy: POLICY.to_owned(),
    });
}

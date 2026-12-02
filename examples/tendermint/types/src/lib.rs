use serde::{Deserialize, Serialize};
use tendermint::{
    block::{signed_header::SignedHeader, Header},
    validator::Set,
    Time,
};

pub const TRUST_THRESHOLD_NUMERATOR: u64 = 1;
pub const TRUST_THRESHOLD_DENOMINATOR: u64 = 3;
pub const TRUSTING_PERIOD_SECS: u64 = 14 * 24 * 60 * 60;
pub const CLOCK_DRIFT_SECS: u64 = 5;
pub const POLICY: &str = "zkdtvm/tendermint/v1:trust=1/3;period=1209600s;drift=5s";

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Checkpoint {
    pub chain_id: String,
    pub height: u64,
    pub hash: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpdateInput {
    pub checkpoint: Checkpoint,
    pub trusted_header: Header,
    pub trusted_next_validators: Set,
    pub target: SignedHeader,
    pub validators: Set,
    pub next_validators: Set,
    pub now: Time,
}

// Plain strings/integers keep public values independent of upstream JSON serde adapters.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct UpdateOutput {
    pub checkpoint: Checkpoint,
    pub target_height: u64,
    pub target_hash: String,
    pub app_hash: String,
    pub verification_time: String,
    pub policy: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_matches_constants() {
        assert_eq!(
            format!(
                "zkdtvm/tendermint/v1:trust={TRUST_THRESHOLD_NUMERATOR}/{TRUST_THRESHOLD_DENOMINATOR};period={TRUSTING_PERIOD_SECS}s;drift={CLOCK_DRIFT_SECS}s"
            ),
            POLICY
        );
    }
}

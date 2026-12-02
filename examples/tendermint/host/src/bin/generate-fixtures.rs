use std::path::PathBuf;
use tendermint::Time;
use tendermint_testgen::{Generator, Header, LightBlock, Validator};
use tendermint_types::{Checkpoint, UpdateInput, UpdateOutput, POLICY};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let output = std::env::args_os()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../fixtures"));
    let validators: Vec<_> = ["settlement-a", "settlement-b", "settlement-c"]
        .iter()
        .map(|name| Validator::new(name).voting_power(10))
        .collect();
    let changed = vec![
        validators[0].clone(),
        validators[1].clone(),
        Validator::new("settlement-d").voting_power(10),
    ];
    let make_header = |height, seconds, vals: &[Validator], next: &[Validator]| {
        Header::new(vals)
            .chain_id("zkdtvm-example-1")
            .height(height)
            .time(Time::from_unix_timestamp(seconds, 0).unwrap())
            .next_validators(next)
            .app_hash(vec![height as u8; 32].try_into().unwrap())
    };
    let trusted = LightBlock::new_default_with_header(make_header(
        10,
        1_700_000_000,
        &validators,
        &validators,
    ))
    .next_validators(&validators)
    .generate()?;
    let target =
        LightBlock::new_default_with_header(make_header(12, 1_700_000_020, &changed, &changed))
            .next_validators(&changed)
            .generate()?;
    let checkpoint = Checkpoint {
        chain_id: trusted.signed_header.header.chain_id.to_string(),
        height: trusted.signed_header.header.height.value(),
        hash: trusted.signed_header.header.hash().to_string(),
    };
    let now = Time::from_unix_timestamp(1_700_000_025, 0)?;
    let expected = UpdateOutput {
        checkpoint: checkpoint.clone(),
        target_height: target.signed_header.header.height.value(),
        target_hash: target.signed_header.header.hash().to_string(),
        app_hash: target.signed_header.header.app_hash.to_string(),
        verification_time: now.to_string(),
        policy: POLICY.to_owned(),
    };
    let input = UpdateInput {
        checkpoint: checkpoint.clone(),
        trusted_header: trusted.signed_header.header,
        trusted_next_validators: trusted.next_validators,
        target: target.signed_header,
        validators: target.validators,
        next_validators: target.next_validators,
        now,
    };
    std::fs::create_dir_all(&output)?;
    for (name, value) in [
        ("update.json", serde_json::to_value(input)?),
        ("checkpoint.json", serde_json::to_value(checkpoint)?),
        ("expected.json", serde_json::to_value(expected)?),
    ] {
        std::fs::write(output.join(name), format!("{}\n", serde_json::to_string_pretty(&value)?))?;
    }
    println!("Generated deterministic test-chain fixtures in {}", output.display());
    Ok(())
}

//! Stable export of the parameters used by the proof soundness calculation.

use ::protocol::interaction::native_request::{
    BOUNDED, CPU_SENT_BOUNDED_MASK, HASH_ROUND_MASK, NATIVE_RELATION_BUDGETS, RELATION_BUDGET_NAMES,
};
use core::fmt::{self, Display, Formatter};
use p3_field::{AbstractExtensionField, PrimeField32, TwoAdicField};
use pcs::whir::paired::{COMPACT_BATCH_EQ_BITS, CORE_PHYSICAL_LOG_HEIGHT, CORE_TERMINAL_BITS};

use crate::{
    protocol::{config::SEAL_MAX_STACKED_WIDTH, protocol_config, Challenge, ConfigClass, Val},
    schema::{
        range::{
            BYTE_DEMAND_CLASSES, LOCAL_LOOKUP_POW_BITS, MAX_BYTE_SCOPES, MAX_NATIVE_GATE_DEGREE,
            MAX_NATIVE_KEY_DEGREE, MAX_NATIVE_POLES, NATIVE_POW_BITS,
        },
        static_provider::CatalogKind,
    },
};

/// Exports the live configuration without introducing a serialization dependency.
pub struct ProtocolSpec;

impl Display for ProtocolSpec {
    fn fmt(&self, out: &mut Formatter<'_>) -> fmt::Result {
        let protocol = protocol_config();
        let inner = protocol.stage(ConfigClass::Hart);
        let seal = protocol.stage(ConfigClass::Seal);
        let stack = seal.stacking.as_ref().ok_or(fmt::Error)?;
        // The Program row starts with a real-row flag, followed by the ROM lookup tuple.
        let rom_tuple_width = CatalogKind::Program.width() - 1;

        writeln!(out, "{{")?;
        writeln!(out, r#"  "schema": 1, "hash": "BLAKE3-256","#)?;
        writeln!(
            out,
            r#"  "field": {{"order": {}, "extension_degree": {}, "two_adicity": {}}},"#,
            Val::ORDER_U32,
            <Challenge as AbstractExtensionField<Val>>::D,
            Val::TWO_ADICITY,
        )?;
        writeln!(
            out,
            concat!(
                r#"  "native": {{"max_poles": {}, "max_key_degree": {}, "max_gate_degree": {},"#,
                r#" "grinding_bits": {}, "local_grinding_bits": {}, "byte_classes": {},"#,
                r#" "byte_scopes": {}, "relation_budgets": {}, "budget_names": {:?},"#,
                r#" "bounded": {:?}, "cpu_mask": {}, "round_mask": {}, "rom_fields": {}}},"#,
            ),
            MAX_NATIVE_POLES,
            MAX_NATIVE_KEY_DEGREE,
            MAX_NATIVE_GATE_DEGREE,
            NATIVE_POW_BITS,
            LOCAL_LOOKUP_POW_BITS,
            BYTE_DEMAND_CLASSES,
            MAX_BYTE_SCOPES,
            NATIVE_RELATION_BUDGETS,
            RELATION_BUDGET_NAMES,
            BOUNDED,
            CPU_SENT_BOUNDED_MASK,
            HASH_ROUND_MASK,
            rom_tuple_width,
        )?;
        writeln!(
            out,
            concat!(
                r#"  "inner": {{"log_blowup": {}, "log_height": {}, "terminal_bits": {},"#,
                r#" "batching_dimensions": {}, "queries": {}, "query_pow": {}, "batching_pow": {},"#,
                r#" "folding_pow": {}}},"#,
            ),
            inner.log_blowup,
            CORE_PHYSICAL_LOG_HEIGHT,
            CORE_TERMINAL_BITS,
            COMPACT_BATCH_EQ_BITS,
            inner.num_queries,
            inner.grinding_bits_query,
            inner.grinding_bits_batching,
            inner.grinding_bits_folding,
        )?;
        writeln!(
            out,
            concat!(
                r#"  "seal": {{"log_blowup": {}, "log_height": {}, "max_width": {},"#,
                r#" "terminal_bits": {}, "ood_samples": {}, "round_queries": {:?},"#,
                r#" "query_pow": {}, "batching_pow": {}, "folding_pow": {}}}"#,
            ),
            seal.log_blowup,
            stack.log_height,
            SEAL_MAX_STACKED_WIDTH,
            seal.log_final_poly_len,
            stack.ood_samples,
            stack.round_query_counts,
            seal.grinding_bits_query,
            seal.grinding_bits_batching,
            seal.grinding_bits_folding,
        )?;
        writeln!(out, "}}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn protocol_spec_exports_the_live_configuration_as_json() {
        let spec: serde_json::Value = serde_json::from_str(&ProtocolSpec.to_string()).unwrap();
        assert_eq!(spec["schema"], 1);
        assert_eq!(spec["hash"], "BLAKE3-256");
        assert_eq!(spec["field"]["order"], Val::ORDER_U32);
        assert_eq!(spec["native"]["max_poles"], MAX_NATIVE_POLES);
        assert_eq!(spec["native"]["grinding_bits"], NATIVE_POW_BITS);
        assert_eq!(spec["native"]["local_grinding_bits"], LOCAL_LOOKUP_POW_BITS);
        assert_eq!(spec["native"]["byte_classes"], BYTE_DEMAND_CLASSES);
        assert_eq!(spec["native"]["byte_scopes"], MAX_BYTE_SCOPES);
        assert_eq!(spec["native"]["relation_budgets"], NATIVE_RELATION_BUDGETS);
        let protocol = protocol_config();
        assert_eq!(spec["inner"]["queries"], protocol.stage(ConfigClass::Hart).num_queries);
        let seal = protocol.stage(ConfigClass::Seal).stacking.as_ref().unwrap();
        assert_eq!(spec["seal"]["round_queries"], serde_json::json!(seal.round_query_counts));
    }
}

//! Integer capacity of the three Merkle routing buses.
//!
//! The Compact Merkle walk deduplicates leaf and node events by commitment, level, and index.
//! Hence a digest edge has at most two physical producers. An input leaf block
//! is published once; an IOPP leaf and a root are visited at most Q times for
//! their commitment. Commitments, levels and child proof indices are separate
//! bus keys. Q comes from the trusted child protocol, never an observed witness.
//!
//! Counts use nonnegative binary decompositions. The padded heights of the
//! Merkle path and Compact reader chips are bounded by H <= (p-1)/(2Q).
//! There is one of each family in an accepted machine. Consequently each side:
//! DigestChain <= max(H, 2*3*H); CommitmentRoot <= max(Q*H, Q*H + Q*H);
//! LeafBlock <= max(2*Q*H, (2+1+5+2+10)*2^24 + 5*2^19). All are strictly below p.
//! These totals include all child proofs: H is the entire machine matrix height.
use p3_field::PrimeField32;
use prover_core::protocol::{protocol_config, ConfigClass};

pub const MERKLE_COUNT_BITS: usize = 8;
pub fn max_query_multiplicity() -> usize {
    [ConfigClass::Hart, ConfigClass::Recursive, ConfigClass::Apex]
        .into_iter()
        .map(|role| protocol_config().stage(role).num_queries)
        .max()
        .unwrap()
}
pub fn weighted_max_log_height() -> usize {
    let q = max_query_multiplicity();
    assert!((3..1 << MERKLE_COUNT_BITS).contains(&q));
    let max_height = (crate::seal::config::F::ORDER_U32 as usize - 1) / (2 * q);
    max_height.ilog2() as usize
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_compression_and_byte_bounds_cover_all_admitted_consumers() {
        let p = crate::seal::config::F::ORDER_U32 as u64;
        let h = 1u64 << weighted_max_log_height();
        // BlakeBlock, TranscriptInput and union Merkle receive complete compressions.
        // Replay segments consume child relations; neither creates another provider.
        assert!(2 * (1u64 << 24) + h < p);
        let transcript_cap = ConfigClass::Recursive.max_original_log_height();
        assert!(17 * (1u64 << transcript_cap) < p);
        // Complete provider external weights must match this bounded receiver sum.
        // The full canonical accumulator and native admission certify unit byte
        // requests, including those from inactive padding.
        let mut budget = prover_core::LookupBudget::default();
        budget.add::<crate::seal::config::F>(1353, 20).unwrap();
        assert!(budget.add::<crate::seal::config::F>(700, 20).is_err());
    }
    #[test]
    fn weighted_bus_totals_do_not_wrap() {
        let q = max_query_multiplicity() as u64;
        let h = 1u64 << weighted_max_log_height();
        let p = crate::seal::config::F::ORDER_U32 as u64;
        for (send, recv) in [(h, 6 * h), (2 * q * h, q * h), (8 * (1 << 24), 2 * q * h)] {
            assert!(send < p && recv < p);
        }
        assert!(2 * q * (2 * h) >= p, "next padded height must be rejected");
        assert_eq!(q, prover_core::protocol::COMPACT_NUM_QUERIES as u64);
    }
    #[test]
    fn compact_provider_and_route_bus_totals_do_not_wrap() {
        let p = crate::seal::config::F::ORDER_U32 as u64;
        let source = 1u64 << 13;
        let column = 1u64 << 19;
        let pool = 1u64 << 12;
        let prefix = 1u64 << 21;
        let geometries =
            [pcs::whir::paired::CompactGeometry::CORE, pcs::whir::paired::CompactGeometry::APEX];
        let prelude =
            geometries.map(crate::chips::whir::prelude::height).into_iter().max().unwrap() as u64;
        let prep_layout = 1u64 << weighted_max_log_height();
        let round =
            geometries.map(crate::chips::whir::round::height).into_iter().max().unwrap() as u64;
        let terminal = 1u64 << 19;
        let merkle = 1u64 << weighted_max_log_height();
        let children = crate::chips::whir::CORE_SOURCE_CONTEXT_CAPACITY as u64;
        // Trusted geometry has one selector row per coordinate and child. The
        // narrow prefix requests three low coordinates four times and two high
        // coordinates once per block. Count chunk and combine rows separately;
        // neither padding nor row order creates an additional provider.
        let selector_providers = children * (3 * 4 + 2) * ((1 << 17) - 1);
        // Per side, sum every registered family over its entire admitted node.
        // Powers of two conservatively bound the corresponding binary counters.
        for (send, recv) in [
            ((1 << 17) * prelude, prelude + source + pool + prep_layout), // LayoutInfo
            ((1 << 17) * source, column), // SourceInfo (logical width)
            (column, 8 * prefix),         // OriginalColumn
            (prefix, 4 * prefix),         // chunk partials / combines
            (selector_providers, 3 * prefix), // low/high selector demands
            (children * ((1 << 17) - 1), prefix), // beta / combine rows
            ((1 << 11) * column, 2 * (1 << 24)), /* opened evaluations: DAG
                                           * and Fold consumers */
            (4 * source + 2 * prelude, 16 * prep_layout), // complete PrepWord inventory and frame
            (source, pool),
            (source, pool * (1 << 8)), // source/pool span endpoints
            (pool, prefix),
            (pool * (1 << 15), prefix), // PoolInfo and global block base
            (prelude + pool, prelude + pool), // merged global pool order
            (3 * prelude + pool, 3 * prelude + pool), // within-batch pool order
            (16 * prefix, prefix),
            (16 * prefix, 1u64 << 21),   // block/tail coefficient inputs
            (30 * prelude, 4 * prelude), // original point tail consumers
            (prelude, round),
            (24 * prelude, round),             // PCS point / initial statement
            (3 * prelude + round, merkle),     // trusted root shape
            (160 * (prelude + round), merkle), // trusted leaf geometry
            (160 * merkle, merkle),
            (merkle, merkle), // shared root shape / leaf route
            (320 * terminal, 12 * (1u64 << 19) + 2 * terminal + round), // both terminal consumers
        ] {
            assert!(send < p && recv < p, "send={send} recv={recv} p={p}");
        }
    }
    #[test]
    fn compact_whole_node_bus_totals_do_not_wrap() {
        let p = crate::seal::config::F::ORDER_U32 as u64;
        let leaf = 1u64 << 24;
        let weighted = 1u64 << 21;
        let grouped = 1u64 << 19;
        let merkle = 1u64 << weighted_max_log_height();
        let q = max_query_multiplicity() as u64;
        // Each bound counts all registered producers and all child indices.
        for (send, receive) in [
            (20 * leaf + 5 * grouped, 2 * q * merkle), // MerkleLeafBlock
            (160 * weighted, 32 * leaf),               // WhirCoefficient
            (2 * leaf + weighted, 2 * leaf),           // CoreLeafChain
            (2 * leaf, weighted),                      // CoreUnitResult
            (160 * weighted, weighted),                // CoreUnitValue
            (grouped, 160 * weighted),                 // CoreInputRequest
            (160 * weighted, grouped),                 // CoreInputValue
            (weighted, weighted),                      // CoreInputChain
            (160 * (1u64 << 12), weighted),            // occupied directory entries
            (160 * (1u64 << 12), weighted),            // authenticated M headers
            (3 * (1u64 << 12), 1u64 << 12),            // directory batch offsets/counts
            (11 * (1u64 << 11), 1u64 << 19),           // global terminal geometry and sizes
            (2 * (1u64 << 19), 2 * (1u64 << 19)),      // complete terminal coverage
            (8 * 160 * grouped, 6 * grouped),          // CoreGroupValue
            (160 * grouped, 6 * grouped),              // CoreGroupOutput
        ] {
            assert!(send < p && receive < p, "send={send} receive={receive} p={p}");
        }
    }
}

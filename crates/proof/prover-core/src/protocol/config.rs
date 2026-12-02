//! Package-owned, fixed KoalaBear/ext5 proof parameters and their semantic identity.

pub use ::protocol::revision::WHIR_PROTOCOL_VERSION;

/// Fixed log2 row count of the Seal commit-local stack.
pub const SEAL_STACK_LOG_HEIGHT: usize = 20;
/// Logical AIR admission and GKR domain are independent of the PCS stack.
pub const SEAL_MAX_ORIGINAL_LOG_HEIGHT: usize = 19;
/// Audited maximum physical Prep plus Main width for Seal power batching.
pub(crate) const SEAL_MAX_STACKED_WIDTH: usize = 1200;
/// Rate-1/4 Johnson list decoding with multiplicity 8 and 16-bit EQ batching.
pub const COMPACT_NUM_QUERIES: usize = 122;
pub const COMPACT_QUERY_POW_BITS: usize = 22;
pub const COMPACT_BATCHING_POW_BITS: usize = 22;
pub const COMPACT_FOLDING_POW_BITS: usize = 18;

/// Proof-parameter class; Bridge and Fold share Recursive parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigClass {
    Hart,
    Recursive,
    Apex,
    Seal,
}
impl ConfigClass {
    pub const fn compact_geometry(self) -> pcs::whir::paired::CompactGeometry {
        match self {
            Self::Apex => pcs::whir::paired::CompactGeometry::APEX,
            Self::Hart => pcs::whir::paired::CompactGeometry::CORE,
            Self::Recursive => pcs::whir::paired::CompactGeometry::RECURSIVE,
            Self::Seal => panic!("Seal uses generic stacking"),
        }
    }
    /// Original AIR admission does not expand when the PCS rate changes.
    pub const fn max_original_log_height(self) -> usize {
        match self {
            Self::Hart => 23,
            Self::Recursive | Self::Apex => 22,
            Self::Seal => SEAL_MAX_ORIGINAL_LOG_HEIGHT,
        }
    }
}

/// Commit-local stacking parameters; absent for the non-stacking WHIR path.
#[derive(Debug)]
pub struct StackingConfig {
    pub log_height: usize,
    /// Queries for each committed round; independent of the global query count.
    pub round_query_counts: &'static [usize],
    /// Independent out-of-domain samples following each nonterminal commitment.
    pub ood_samples: usize,
}

/// Parameters consumed by one suite. Logarithms are base two and grinding costs are bits.
#[derive(Debug)]
pub struct StageConfig {
    pub log_blowup: usize,
    pub num_queries: usize,
    pub grinding_bits_query: usize,
    pub grinding_bits_batching: usize,
    pub grinding_bits_folding: usize,
    pub log_final_poly_len: usize,
    pub num_committed_groups: usize,
    pub stacking: Option<StackingConfig>,
}

/// Fixed four WHIR parameter classes (Hart, Recursive, Apex, Seal).
#[derive(Debug)]
pub struct ProtocolConfig {
    stages: [StageConfig; 4],
}

impl ProtocolConfig {
    pub fn stage(&self, class: ConfigClass) -> &StageConfig {
        &self.stages[class as usize]
    }

    /// BLAKE3 derive-key digest of the semantic parameter encoding.
    fn digest(&self) -> [u8; 32] {
        let mut buf = Vec::with_capacity(512);
        let push_u64 = |b: &mut Vec<u8>, v: usize| b.extend_from_slice(&(v as u64).to_le_bytes());
        buf.extend_from_slice(&WHIR_PROTOCOL_VERSION.to_le_bytes());
        for value in [
            pcs::whir::paired::CORE_PREFIX_BITS,
            pcs::whir::paired::CORE_PHYSICAL_LOG_HEIGHT,
            pcs::whir::paired::CORE_SOURCE_LOG_HEIGHT,
            pcs::whir::paired::CORE_MAX_FOLD_BITS,
            pcs::whir::paired::CORE_TERMINAL_BITS,
            pcs::whir::paired::COMPACT_BATCH_EQ_BITS,
            pcs::whir::paired::MAX_COMPACT_MAIN_ROOTS,
        ] {
            push_u64(&mut buf, value);
        }
        for profile in crate::schema::manifest::profile::Profile::ALU {
            push_u64(&mut buf, profile.lanes());
        }
        for geometry in [
            ConfigClass::Recursive.compact_geometry(),
            ConfigClass::Apex.compact_geometry(),
            pcs::whir::paired::CompactGeometry::BUNDLE,
        ] {
            for value in [
                geometry.prefix_bits(),
                geometry.source_log_height(),
                geometry.physical_log_height(),
            ] {
                push_u64(&mut buf, value);
            }
        }
        push_u64(&mut buf, SEAL_MAX_ORIGINAL_LOG_HEIGHT);
        push_u64(&mut buf, SEAL_MAX_STACKED_WIDTH);
        for stage in &self.stages {
            for value in [
                stage.log_blowup,
                stage.num_queries,
                stage.grinding_bits_query,
                stage.grinding_bits_batching,
                stage.grinding_bits_folding,
                stage.log_final_poly_len,
                stage.num_committed_groups,
            ] {
                push_u64(&mut buf, value);
            }
            buf.push(u8::from(stage.stacking.is_some()));
            if let Some(stacking) = &stage.stacking {
                push_u64(&mut buf, stacking.log_height);
                push_u64(&mut buf, stacking.ood_samples);
                push_u64(&mut buf, stacking.round_query_counts.len());
                for &queries in stacking.round_query_counts {
                    push_u64(&mut buf, queries);
                }
            }
        }
        crate::protocol::blake3::descriptor(b"zkdtvm/whir-parameters", [buf])
    }
}

static WHIR_CONFIG: ProtocolConfig = ProtocolConfig {
    stages: [
        StageConfig {
            log_blowup: 2,
            num_queries: COMPACT_NUM_QUERIES,
            grinding_bits_query: COMPACT_QUERY_POW_BITS,
            grinding_bits_batching: COMPACT_BATCHING_POW_BITS,
            grinding_bits_folding: COMPACT_FOLDING_POW_BITS,
            log_final_poly_len: 6,
            num_committed_groups: 4,
            stacking: None,
        },
        StageConfig {
            log_blowup: 2,
            num_queries: COMPACT_NUM_QUERIES,
            grinding_bits_query: COMPACT_QUERY_POW_BITS,
            grinding_bits_batching: COMPACT_BATCHING_POW_BITS,
            grinding_bits_folding: COMPACT_FOLDING_POW_BITS,
            log_final_poly_len: 6,
            num_committed_groups: 4,
            stacking: None,
        },
        StageConfig {
            log_blowup: 2,
            num_queries: COMPACT_NUM_QUERIES,
            grinding_bits_query: COMPACT_QUERY_POW_BITS,
            grinding_bits_batching: COMPACT_BATCHING_POW_BITS,
            grinding_bits_folding: COMPACT_FOLDING_POW_BITS,
            log_final_poly_len: 6,
            num_committed_groups: 4,
            stacking: None,
        },
        StageConfig {
            log_blowup: 4,
            num_queries: 57,
            grinding_bits_query: 20,
            grinding_bits_batching: 25,
            grinding_bits_folding: 22,
            log_final_poly_len: 8,
            num_committed_groups: 3,
            stacking: Some(StackingConfig {
                log_height: SEAL_STACK_LOG_HEIGHT,
                round_query_counts: &[63, 35, 24],
                ood_samples: 2,
            }),
        },
    ],
};

/// The only fixed parameter owner consumed by CPU and CUDA suites.
pub fn protocol_config() -> &'static ProtocolConfig {
    &WHIR_CONFIG
}

/// Canonical identity consumed by statements, application keys, and the Seal AIR catalog.
pub fn protocol_id() -> [u8; 32] {
    static DIGEST: std::sync::OnceLock<[u8; 32]> = std::sync::OnceLock::new();
    *DIGEST.get_or_init(|| {
        use crate::schema::range;
        use ::protocol::interaction::native_request::NATIVE_RELATION_BUDGETS;
        use ::protocol::revision::{
            CONSTRAINT_PROGRAM_SCHEMA_VERSION, RECURSION_AIR_REGISTRY_VERSION,
        };
        crate::protocol::blake3::descriptor(
            b"zkdtvm/protocol",
            [
                parameter_digest().as_slice(),
                &CONSTRAINT_PROGRAM_SCHEMA_VERSION.to_le_bytes(),
                &RECURSION_AIR_REGISTRY_VERSION.to_le_bytes(),
                &crate::schema::statement::VERSION.to_le_bytes(),
                &crate::schema::manifest::physical::VERSION.to_le_bytes(),
                &range::VERSION.to_le_bytes(),
                &range::MAX_NATIVE_POLES.to_le_bytes(),
                &(range::NATIVE_POW_BITS as u32).to_le_bytes(),
                &(range::LOCAL_LOOKUP_POW_BITS as u32).to_le_bytes(),
                &(range::MAX_BYTE_SCOPES as u32).to_le_bytes(),
                &(NATIVE_RELATION_BUDGETS as u32).to_le_bytes(),
                &crate::protocol::blake3::inner_profile_id(),
                // These bind counts only. Reordering entries or changing fixed table
                // contents still requires bumping the owning schema or registry revision.
                &(crate::schema::manifest::profile::COUNT as u32).to_le_bytes(),
                &(range::BYTE_DEMAND_CLASSES as u32).to_le_bytes(),
            ],
        )
    })
}

pub(crate) fn parameter_digest() -> [u8; 32] {
    protocol_config().digest()
}

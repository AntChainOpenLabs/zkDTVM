//! Native AIR declarations for the symbolic proof compiler.

use serde::{Deserialize, Serialize};

use crate::{ir::air::native_air_builder::NativeAirBuilder, PROOF_MAX_NUM_PVS};

/// A column in the current row of an original trace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RowColumn {
    Prep(usize),
    Main(usize),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FiniteLookupNamespace {
    pub kind: u32,
    pub schema: u32,
}

/// Device lowering of the primitive's checked native XOR-bytes tuple address contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FiniteLookupMapping {
    pub projection: u8,
}

/// Native capability of an actual finite XOR-bytes provider, independent of chip names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FiniteLookupProvider {
    pub namespaces: Vec<FiniteLookupNamespace>,
    pub entries: usize,
}

/// An AIR declares its original-row gates and lookups through one builder.
pub trait NativeAir<AB: NativeAirBuilder>: Send + Sync {
    /// Identify an actual provider for native preparation only.
    fn finite_lookup_provider(&self) -> Option<FiniteLookupProvider> {
        None
    }

    /// Returns the number of main trace columns for this AIR.
    fn width(&self) -> usize;

    /// Returns the number of expected public values.
    ///
    /// Default implementation returns `PROOF_MAX_NUM_PVS`.
    fn num_public_values(&self) -> usize {
        PROOF_MAX_NUM_PVS
    }

    /// Returns the maximum power of beta required for lookup denominator computations.
    ///
    /// This is used to determine how many beta powers need to be generated during
    /// the proving phase.
    fn required_max_beta_power(&self) -> usize {
        0
    }

    fn build(&self, builder: &mut AB);
}

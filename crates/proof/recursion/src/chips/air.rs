//! AIR families shared across recursion stages.

use crate::chips::RecursionAirRows;
use ::protocol::chip::ChipIdentity;
use p3_air::BaseAir;
use prover_core::{
    engine::trace::CompressedMatrix,
    ir::air::{AirSchema, NativeAir},
};

use crate::{
    chips::{
        primitives::range::RangeCheckerAir, transcript::merkle_path::MerklePathAir,
        whir::WhirTwiddleTableAir,
    },
    dsl::system::{RecursionProgram, RecursionRecord},
    seal::config::F,
};

/// The shared AIR families whose logical identity is independent of
/// the recursion layer.
#[derive(Debug, Clone)]
pub enum SharedAir {
    MerklePath(MerklePathAir),
    WhirTwiddleTable(WhirTwiddleTableAir),
    WhirGroupFold(crate::chips::whir::group::CoreGroupAir),
    WhirCoefficient(crate::chips::whir::coefficient::CoreCoefficientAir),
    WhirPrefix(crate::chips::whir::prefix::CorePrefixAir),
    WhirBatchEq(crate::chips::whir::batch_eq::CoreBatchEqAir),
    WhirColumn(crate::chips::whir::layout::CoreColumnAir),
    CoreTerminalGeometry(crate::chips::whir::terminal::CoreTerminalGeometryAir),

    Range8(RangeCheckerAir<8>),
}

macro_rules! dispatch_shared_air {
    ($self:expr, $air:ident => $body:expr) => {
        match $self {
            SharedAir::MerklePath($air) => $body,
            SharedAir::WhirTwiddleTable($air) => $body,
            SharedAir::WhirGroupFold($air) => $body,
            SharedAir::WhirCoefficient($air) => $body,
            SharedAir::WhirPrefix($air) => $body,
            SharedAir::WhirBatchEq($air) => $body,
            SharedAir::WhirColumn($air) => $body,
            SharedAir::CoreTerminalGeometry($air) => $body,

            SharedAir::Range8($air) => $body,
        }
    };
}

impl BaseAir<F> for SharedAir {
    fn width(&self) -> usize {
        dispatch_shared_air!(self, air => BaseAir::<F>::width(air))
    }
}

impl<AB> NativeAir<AB> for SharedAir
where
    AB: prover_core::ir::air::NativeAirBuilder<F = F>,
{
    fn width(&self) -> usize {
        dispatch_shared_air!(self, air => NativeAir::<AB>::width(air))
    }

    fn num_public_values(&self) -> usize {
        dispatch_shared_air!(self, air => NativeAir::<AB>::num_public_values(air))
    }

    fn finite_lookup_provider(&self) -> Option<prover_core::ir::air::FiniteLookupProvider> {
        dispatch_shared_air!(self, air => NativeAir::<AB>::finite_lookup_provider(air))
    }

    fn required_max_beta_power(&self) -> usize {
        dispatch_shared_air!(self, air => NativeAir::<AB>::required_max_beta_power(air))
    }

    fn build(&self, builder: &mut AB) {
        dispatch_shared_air!(self, air => NativeAir::<AB>::build(air, builder))
    }
}

impl AirSchema<F> for SharedAir {
    fn identity(&self) -> ChipIdentity {
        dispatch_shared_air!(self, air => AirSchema::<F>::identity(air))
    }

    fn preprocessed_width(&self) -> usize {
        dispatch_shared_air!(self, air => AirSchema::<F>::preprocessed_width(air))
    }

    fn padding_row(&self) -> Vec<F> {
        dispatch_shared_air!(self, air => AirSchema::<F>::padding_row(air))
    }
}

impl RecursionAirRows for SharedAir {
    fn preprocessed_num_rows(
        &self,
        program: &RecursionProgram<F>,
        instrs_len: usize,
    ) -> Option<usize> {
        dispatch_shared_air!(self, air =>
            RecursionAirRows::preprocessed_num_rows(air, program, instrs_len)
        )
    }

    fn generate_preprocessed_trace(
        &self,
        program: &RecursionProgram<F>,
    ) -> Option<CompressedMatrix<F>> {
        dispatch_shared_air!(self, air =>
            RecursionAirRows::generate_preprocessed_trace(air, program)
        )
    }

    fn num_rows(&self, input: &RecursionRecord) -> Option<usize> {
        dispatch_shared_air!(self, air => RecursionAirRows::num_rows(air, input))
    }

    fn generate_trace(&self, input: &RecursionRecord) -> CompressedMatrix<F> {
        dispatch_shared_air!(self, air => RecursionAirRows::generate_trace(air, input))
    }

    fn included(&self, record: &RecursionRecord) -> bool {
        dispatch_shared_air!(self, air => RecursionAirRows::included(air, record))
    }
}

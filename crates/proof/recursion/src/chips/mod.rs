pub mod air;
pub mod compression;
pub mod input;
pub mod interaction;
pub mod interaction_full_air;
pub mod interaction_registry;
pub mod machine;
pub mod primitives;
pub mod transcript;
pub mod whir;

/// Row production for a recorded recursive stage.
pub trait RecursionAirRows {
    fn included(&self, record: &crate::dsl::system::RecursionRecord) -> bool;
    fn num_rows(&self, record: &crate::dsl::system::RecursionRecord) -> Option<usize>;
    fn generate_trace(
        &self,
        record: &crate::dsl::system::RecursionRecord,
    ) -> prover_core::engine::trace::CompressedMatrix<prover_core::protocol::Val>;

    fn preprocessed_num_rows(
        &self,
        _program: &crate::dsl::system::RecursionProgram<prover_core::protocol::Val>,
        _: usize,
    ) -> Option<usize> {
        None
    }

    fn generate_preprocessed_trace(
        &self,
        _program: &crate::dsl::system::RecursionProgram<prover_core::protocol::Val>,
    ) -> Option<prover_core::engine::trace::CompressedMatrix<prover_core::protocol::Val>> {
        None
    }
}

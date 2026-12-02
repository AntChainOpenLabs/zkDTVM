use p3_air::BaseAir;
use p3_field::Field;

pub use ::protocol::chip::{BridgeGeometry, ChipIdentity};

/// Identity and compile-time geometry shared by proving and verification.
pub trait AirSchema<F: Field>: BaseAir<F> + 'static + Send + Sync {
    fn identity(&self) -> ChipIdentity;

    fn name(&self) -> String {
        self.identity().name().into_owned()
    }

    /// Additional AIR-specific integer-capacity bound, checked by the verifier.
    fn max_trace_log_height(&self) -> usize {
        usize::MAX
    }

    /// Exact step population: the mandatory boundary has only a public
    /// index, while each participating opcode also names its active column.
    fn terminal_step_count(&self) -> Option<(usize, Vec<usize>)> {
        None
    }

    fn kernel_hints(&self) -> crate::ir::program::KernelHints {
        Default::default()
    }

    fn native_lookup_keys(&self) -> bool {
        false
    }

    fn allows_weighted_member_send(&self) -> bool {
        false
    }

    /// The width of the preprocessed trace.
    fn preprocessed_width(&self) -> usize {
        0
    }

    /// This AIR reads authenticated preprocessing supplied by its outer authority.
    fn external_preprocessed(&self) -> bool {
        false
    }

    /// Returns a representative padding row for this chip.
    ///
    /// The default implementation returns a row of all zeros with the correct width.
    /// Chips that use non-zero padding values should override this method to ensure
    /// consistency between trace generation and constraint checking.
    fn padding_row(&self) -> Vec<F> {
        vec![F::zero(); self.width()]
    }
}

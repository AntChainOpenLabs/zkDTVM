//! Stable contracts shared by zkDTVM guest programs and the host runtime.
//!
//! Numeric changes in this crate are guest ABI changes.
//! The guest's compatibility RNG uses a public deterministic seed. Applications
//! that need unpredictable bytes must receive them as inputs.

#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod consts;
pub mod k1_recover;
pub mod memory_precompile;
mod oracle;
pub mod rlp_branch;
pub mod syscalls;

pub use memory_precompile::Aligned256Slot;
pub use oracle::OracleId;

/// Version of the syscall, memory-layout, and hint protocol contract.
pub const GUEST_ABI_VERSION: u32 = 1;

/// Result returned by the raw hint-vector ABI.
/// A null pointer denotes EOF. An empty frame has a nonnull aligned sentinel and
/// zero length/capacity. For a nonempty frame, take ownership once with the guest global
/// allocator and layout `(capacity, 1)`. Only `len` bytes are initialized. Capacity is
/// rounded up to four bytes with the bump allocator and equals `len` with the embedded allocator.
#[derive(Debug)]
#[repr(C)]
pub struct ReadVecResult {
    /// Transfer-owned buffer or the EOF/empty-frame sentinel described above.
    pub ptr: *mut u8,
    /// Initialized byte count.
    pub len: usize,
    /// Allocation capacity in bytes.
    pub capacity: usize,
}

#[cfg(test)]
mod tests {
    use core::mem::{align_of, offset_of, size_of};

    use super::ReadVecResult;

    #[test]
    fn read_vec_result_c_layout_is_frozen() {
        assert_eq!(offset_of!(ReadVecResult, ptr), 0);
        assert_eq!(offset_of!(ReadVecResult, len), size_of::<*mut u8>());
        assert_eq!(offset_of!(ReadVecResult, capacity), size_of::<*mut u8>() + size_of::<usize>());
        assert_eq!(size_of::<ReadVecResult>(), size_of::<*mut u8>() + 2 * size_of::<usize>());
        assert_eq!(align_of::<ReadVecResult>(), align_of::<usize>());
    }
}

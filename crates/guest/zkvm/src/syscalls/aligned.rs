use super::{
    Aligned256Slot, DivRemProjection, RecoveryInput, RecoveryOutput, RlpBranchDescriptor,
    BLAKE2B_ROUNDS, REVERSE_COPY32, RLP_BRANCH_SCAN, SECP256K1_RECOVER, STORE_U32_ZEXT256,
    UINT256_DIVREM,
};
use abi::rlp_branch::OFFSETS;

#[inline]
#[allow(unused_variables)]
unsafe fn ecall(selector: u32, first: usize, second: usize) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        // The runtime checks all 64 bits of t0. Zero-extend the encoded selector.
        core::arch::asm!(
            "ecall",
            inlateout("t0") selector as usize => _,
            inlateout("a0") first => _,
            inlateout("a1") second => _,
        );
    }
    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}

/// Store a 32-bit value in a zero-extended 256-bit slot.
///
/// # Safety
///
/// `dst` must be 32-byte aligned and writable for 32 bytes of guest RAM.
#[inline]
pub unsafe fn syscall_store_u32_zext256(dst: *mut Aligned256Slot, value: u32) {
    unsafe { ecall(STORE_U32_ZEXT256, dst as usize, value as usize) };
}

/// Replace `dst` with the quotient or remainder selected by `projection`.
///
/// # Safety
///
/// Both pointers must be 32-byte aligned and address distinct, non-overlapping,
/// initialized guest RAM slots. `dst` must also be writable. The divisor
/// selected by `projection.dst_is_dividend` must be nonzero.
#[inline]
pub unsafe fn syscall_uint256_divrem_project(
    dst: *mut Aligned256Slot,
    other: *const Aligned256Slot,
    projection: DivRemProjection,
) {
    let selector = UINT256_DIVREM | (u32::from(projection.encode()) << 16);
    unsafe { ecall(selector, dst as usize, other as usize) };
}

/// Reverse a short big-endian integer into a zero-extended little-endian slot.
///
/// # Safety
///
/// `len` must be in `1..=31`. `dst` must be 32-byte aligned and writable
/// for 32 bytes. `src` may be unaligned and must be readable for `len`
/// initialized bytes in guest RAM. The machine reads the source first.
#[inline]
pub unsafe fn syscall_reverse_to_slot(dst: *mut Aligned256Slot, src: *const u8, len: usize) {
    debug_assert!((1..=31).contains(&len));
    let selector = REVERSE_COPY32 | (((32 - len) as u32) << 16);
    unsafe { ecall(selector, dst as usize, src as usize) };
}

/// Reverse exactly 32 bytes.
///
/// # Safety
///
/// `src` must be readable for 32 initialized bytes and `dst` writable for
/// 32 bytes in guest RAM. Both may be unaligned. The machine reads the source
/// first and preserves bytes outside the destination span.
#[inline]
pub unsafe fn syscall_reverse_copy32(dst: *mut u8, src: *const u8) {
    unsafe { ecall(REVERSE_COPY32, dst as usize, src as usize) };
}

/// Recover the Ethereum secp256k1 public key using the given y parity.
///
/// # Safety
///
/// Both pointers must be 8-byte aligned. `input` must be readable for 96 bytes
/// in guest RAM and contain a big-endian digest and little-endian r and s.
/// `output` must be writable for the first 68 bytes of the 72-byte structure.
/// These two spans must be disjoint. The types' alignment alone provides no
/// aliasing guarantee, so the caller must supply separate storage. The output
/// coordinates are big-endian `x || y`.
#[inline]
pub unsafe fn syscall_secp256k1_recover(
    output: *mut RecoveryOutput,
    input: *const RecoveryInput,
    odd_y: bool,
) {
    let selector = SECP256K1_RECOVER | (u32::from(odd_y) << 16);
    unsafe { ecall(selector, output as usize, input as usize) };
}

#[inline]
unsafe fn scan_rlp_branch(
    node: *const u8,
    begin: u32,
    end: u32,
    offsets_addr: usize,
    selector: u32,
) -> bool {
    // The node address occupies one RV64 cell. The u32 bounds share the next.
    let mut descriptor =
        RlpBranchDescriptor { node: node.addr() as u64, begin, end, matched: 0, reserved: 0 };
    unsafe { ecall(selector, (&raw mut descriptor) as usize, offsets_addr) };
    descriptor.matched != 0
}

/// Scan an RLP branch and write its 18 offsets on a match.
///
/// # Safety
///
/// `begin <= end` and `node + [begin, end)` must be a readable, initialized
/// guest RAM range without address wraparound. `offsets` must be writable for
/// 18 u16 values, 2-byte aligned and disjoint from this call's stack descriptor.
/// An `end` above `u16::MAX` cannot match.
#[inline]
pub unsafe fn syscall_rlp_branch_scan_u16(
    node: *const u8,
    begin: u32,
    end: u32,
    offsets: *mut [u16; OFFSETS],
) -> bool {
    unsafe { scan_rlp_branch(node, begin, end, offsets as usize, RLP_BRANCH_SCAN) }
}

/// Scan an RLP branch and write its 18 wide offsets on a match.
///
/// # Safety
///
/// `begin <= end` and `node + [begin, end)` must be a readable, initialized
/// guest RAM range without address wraparound. `offsets` must be writable for
/// 18 u32 values, 4-byte aligned and disjoint from this call's stack descriptor.
#[inline]
pub unsafe fn syscall_rlp_branch_scan_u32(
    node: *const u8,
    begin: u32,
    end: u32,
    offsets: *mut [u32; OFFSETS],
) -> bool {
    unsafe { scan_rlp_branch(node, begin, end, offsets as usize, RLP_BRANCH_SCAN | (1 << 16)) }
}

/// Run BLAKE2b compression rounds in place on the first half of `buffer`.
///
/// # Safety
///
/// `buffer` must refer to initialized, eight-byte-aligned guest RAM containing
/// 16 state words followed by 16 message words. The state must be writable.
/// `rounds` must be in `1..=abi::blake2f::MAX_ROUNDS`.
#[inline]
pub unsafe fn syscall_blake2b_rounds(buffer: *mut [u64; abi::blake2f::TOTAL_WORDS], rounds: u32) {
    unsafe { ecall(BLAKE2B_ROUNDS, buffer as usize, rounds as usize) };
}

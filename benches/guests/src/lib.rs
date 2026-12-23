use zkdtvm_guest::io;

pub fn input<const N: usize>() -> (u32, [u8; N]) {
    let frame = io::read_slice();
    let (size, data) = frame.split_at(4);
    (u32::from_le_bytes(size.try_into().unwrap()), data.try_into().unwrap())
}

pub fn commit_words(words: [u32; 3]) {
    let mut output = [0; 12];
    for (bytes, word) in output.chunks_exact_mut(4).zip(words) {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
    io::commit_slice(&output);
}

pub fn commit_digest(size: u32, digest: &[u8]) {
    let mut output = [0; 36];
    output[..4].copy_from_slice(&size.to_le_bytes());
    output[4..].copy_from_slice(digest);
    io::commit_slice(&output);
}

/// Absorb one rate block or finalize a short input using the guest ABI.
///
/// # Safety
/// The selector must match the state of the sponge identified by `digest`.
/// `source` must be word-aligned and readable for the input length encoded
/// by the selector. The input and digest storage must be disjoint.
#[inline(always)]
#[allow(unused_variables)]
pub unsafe fn keccak_call(selector: u32, digest: &mut [u32; 8], source: *const u8) {
    #[cfg(target_os = "zkvm")]
    unsafe {
        core::arch::asm!(
            "ecall",
            inlateout("t0") selector as usize => _,
            inlateout("a0") digest.as_mut_ptr() => _,
            inlateout("a1") source => _,
            options(nostack),
        );
    }
    #[cfg(not(target_os = "zkvm"))]
    unreachable!()
}

pub fn digest_bytes(words: [u32; 8]) -> [u8; 32] {
    let mut output = [0; 32];
    for (bytes, word) in output.chunks_exact_mut(4).zip(words) {
        bytes.copy_from_slice(&word.to_le_bytes());
    }
    output
}

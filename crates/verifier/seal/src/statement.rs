use core::mem::{offset_of, size_of};

/// Field order shared by the prover's statement and the portable verifier.
#[repr(C)]
pub struct StatementSlots<T> {
    pub output: [T; 16],
    pub application: [T; 16],
    pub fold_key: [T; 16],
    pub context: [T; 16],
    pub node: [T; 16],
    pub version: T,
    pub stage: T,
    pub complete: T,
    pub exit: [T; 2],
    pub digest: [T; 16],
}

impl StatementSlots<u8> {
    pub const OUTPUT: usize = offset_of!(Self, output);
    pub const APPLICATION: usize = offset_of!(Self, application);
    pub const FOLD_KEY: usize = offset_of!(Self, fold_key);
    pub const CONTEXT: usize = offset_of!(Self, context);
    pub const NODE: usize = offset_of!(Self, node);
    pub const VERSION: usize = offset_of!(Self, version);
    pub const STAGE: usize = offset_of!(Self, stage);
    pub const COMPLETE: usize = offset_of!(Self, complete);
    pub const EXIT: usize = offset_of!(Self, exit);
    pub const DIGEST: usize = offset_of!(Self, digest);
    pub const WIDTH: usize = size_of::<Self>();
}

const _: () = {
    type Slots = StatementSlots<u8>;
    assert!(Slots::WIDTH == 101);
    assert!(Slots::OUTPUT == 0 && Slots::APPLICATION == 16);
    assert!(Slots::FOLD_KEY == 32 && Slots::CONTEXT == 48 && Slots::NODE == 64);
    assert!(Slots::VERSION == 80 && Slots::STAGE == 81 && Slots::COMPLETE == 82);
    assert!(Slots::EXIT == 83 && Slots::DIGEST == 85);
};

#[doc(hidden)]
pub fn limbs(bytes: &[u8; 32]) -> [u16; 16] {
    core::array::from_fn(|i| u16::from_le_bytes([bytes[2 * i], bytes[2 * i + 1]]))
}

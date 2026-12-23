//! ECALL selectors are encoded as u32, including any immediate. Pass the result
//! as usize in t0 so the high half of the RV64 register is always zero.

mod aligned;
mod bigint;
mod bls12381;
mod bn254;
mod fptower;
mod halt;
mod io;
mod keccak_permute;
mod memory;
mod secp256k1;
mod secp256r1;
mod sha_compress;
mod sha_extend;
mod sys;
mod u256x2048_mul;
mod uint256_mul;

pub use abi::{
    k1_recover::{RecoveryInput, RecoveryOutput},
    rlp_branch::Descriptor as RlpBranchDescriptor,
    syscalls::*,
    Aligned256Slot,
};
pub use aligned::*;
pub use bigint::*;
pub use bls12381::*;
pub use bn254::*;
pub use fptower::*;
pub use halt::*;
pub use io::*;
pub use keccak_permute::*;
pub use memory::*;
pub use secp256k1::*;
pub use secp256r1::*;
pub use sha_compress::*;
pub use sha_extend::*;
pub use sys::*;
pub use u256x2048_mul::*;
pub use uint256_mul::*;

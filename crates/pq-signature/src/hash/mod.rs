//! Pluggable hash backend abstraction for PQ signatures (`PqHashSpec` + `PqHashCircuit`).
//!
//! All signature-structure AIRs operate exclusively on 16-byte nodes (`8 x u16` limbs), 32-byte
//! digests (`16 x u16` limbs), and the compact 16-byte `Adrs16` (`8 x u16` limbs). The `Adrs16`
//! travels in the key half of `blake3::keyed_hash` next to `pk_seed`, so every `F` / `H` call is
//! a single keyed compression whose CV is `[adrs16 || pk_seed]`.
//!
//! Replacing the default BLAKE3 backend with SHAKE256 or another primitive only requires a new
//! module implementing `PqHashSpec + PqHashCircuit` plus its own compression/permutation provider.

pub mod blake3;
pub mod keccak;

use p3_field::PrimeField32;
use prover_core::ir::air::NativeAirBuilder;

use crate::spec::{Adrs16, N, SLH_M};

/// Fixed 16-byte domain prefix shared by `H_msg` across all hash backends.
pub const DOMAIN_HMSG_PREFIX: [u8; 16] = *b"ZKDTVM_PQ_MSG_V1";

/// Pure-Rust reference hash semantics for keygen, signing, verification, and witness generation.
pub trait PqHashSpec: Clone + Copy + Default + Send + Sync + 'static {
    /// Stable 1-byte hash backend ID embedded in `Scheme::tag(HASH_ID)`.
    const HASH_ID: u8;
    const HASH_NAME: &'static str;

    /// Tweakable 1-to-1 hash `F(pk_seed, adrs, x) -> 16 B` (WOTS+C chain steps & FORS leaves).
    fn eval_f(pk_seed: &[u8; N], adrs: &Adrs16, x: &[u8; N]) -> [u8; N];

    /// Tweakable 2-to-1 hash `H(pk_seed, adrs, left, right) -> 16 B` (Merkle / FORS / Hypertree).
    fn eval_h(pk_seed: &[u8; N], adrs: &Adrs16, left: &[u8; N], right: &[u8; N]) -> [u8; N];

    /// Multi-leaf tweakable hash `T_len(pk_seed, adrs, leaves) -> 16 B` (`T_71` & `T_14`).
    fn eval_t_len(pk_seed: &[u8; N], adrs: &Adrs16, leaves: &[[u8; N]]) -> [u8; N];

    /// Randomized message hash `H_msg(r_rand, pk_seed, pk_root, msg_digest) -> 32 B`
    /// (XMSS consumes the first 18 bytes, SLH-DSA consumes 30 bytes).
    fn eval_h_msg(
        r_rand: &[u8; N],
        pk_seed: &[u8; N],
        pk_root: &[u8; N],
        msg_digest: &[u8; 32],
    ) -> [u8; SLH_M];

    /// Full 32-byte `H_msg` output.
    fn eval_h_msg_full(
        r_rand: &[u8; N],
        pk_seed: &[u8; N],
        pk_root: &[u8; N],
        msg_digest: &[u8; 32],
    ) -> [u8; 32];

    /// Hypertree layer message hash `H_ht_msg(pk_seed, adrs, child_root, ctr) -> 18 B`
    /// (the 4-byte counter is the per-layer grinding nonce).
    fn eval_ht_msg(pk_seed: &[u8; N], adrs: &Adrs16, child_root: &[u8; N], ctr: u32) -> [u8; 18] {
        let full = Self::eval_ht_msg_full(pk_seed, adrs, child_root, ctr);
        let mut out = [0u8; 18];
        out.copy_from_slice(&full[..18]);
        out
    }

    /// Full 32-byte `H_ht_msg` output.
    fn eval_ht_msg_full(
        pk_seed: &[u8; N],
        adrs: &Adrs16,
        child_root: &[u8; N],
        ctr: u32,
    ) -> [u8; 32];

    /// Secret-key PRF used only during keygen/signing (not inside verification AIR).
    fn eval_prf(pk_seed: &[u8; N], sk_seed: &[u8; N], adrs: &Adrs16) -> [u8; N];
}

/// Zero-overhead AIR emission trait for pluggable hash backends.
///
/// Signature AIR chips emit tweakable hash requests in place (no intermediate bridge chip)
/// directly onto the hash backend's underlying compression/permutation lookup bus.
pub trait PqHashCircuit: PqHashSpec {
    /// Maximum beta power needed by the `emit_*` lookup denominators.
    const HASH_MAX_BETA_POWER: usize;

    /// Emit a single `F(pk_seed, adrs, x) -> out` lookup with affine multiplicity `active`.
    #[allow(clippy::too_many_arguments)]
    fn emit_f<AB: NativeAirBuilder>(
        builder: &mut AB,
        active: AB::VarMaybeExt,
        pk_seed: &[AB::VarMaybeExt; 8],
        adrs: &[AB::VarMaybeExt; 8],
        x: &[AB::VarMaybeExt; 8],
        out: &[AB::VarMaybeExt; 8],
        out_hi: &[AB::VarMaybeExt; 8],
    ) where
        AB::F: PrimeField32;

    /// Emit a single `H(pk_seed, adrs, left, right) -> out` lookup with multiplicity `active`.
    #[allow(clippy::too_many_arguments)]
    fn emit_h<AB: NativeAirBuilder>(
        builder: &mut AB,
        active: AB::VarMaybeExt,
        pk_seed: &[AB::VarMaybeExt; 8],
        adrs: &[AB::VarMaybeExt; 8],
        left: &[AB::VarMaybeExt; 8],
        right: &[AB::VarMaybeExt; 8],
        out: &[AB::VarMaybeExt; 8],
        out_hi: &[AB::VarMaybeExt; 8],
    ) where
        AB::F: PrimeField32;

    /// Emit a single `H_msg(r_rand, pk_seed, pk_root, msg_digest) -> out32` lookup.
    #[allow(clippy::too_many_arguments)]
    fn emit_h_msg<AB: NativeAirBuilder>(
        builder: &mut AB,
        active: AB::VarMaybeExt,
        r_rand: &[AB::VarMaybeExt; 8],
        pk_seed: &[AB::VarMaybeExt; 8],
        pk_root: &[AB::VarMaybeExt; 8],
        msg_digest: &[AB::VarMaybeExt; 16],
        out: &[AB::VarMaybeExt; 16],
    ) where
        AB::F: PrimeField32;

    /// Emit a single `H_ht_msg(pk_seed, adrs, child_root, ctr) -> out32` lookup. The counter
    /// travels as two `u16` limbs (`ctr = ctr_lo + 65536 * ctr_hi`).
    #[allow(clippy::too_many_arguments)]
    fn emit_ht_msg<AB: NativeAirBuilder>(
        builder: &mut AB,
        active: AB::VarMaybeExt,
        pk_seed: &[AB::VarMaybeExt; 8],
        adrs: &[AB::VarMaybeExt; 8],
        child_root: &[AB::VarMaybeExt; 8],
        ctr_lo: AB::VarMaybeExt,
        ctr_hi: AB::VarMaybeExt,
        out: &[AB::VarMaybeExt; 16],
    ) where
        AB::F: PrimeField32;
}

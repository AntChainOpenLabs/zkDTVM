//! Guest-call semantics shared by plain execution, tracked execution, and supported AOT calls.

mod commit;
mod context;
mod fixed256;
mod halt;
mod hint;
mod jumpdest;
mod k1_recover;
mod memory_stream;
mod rlp_branch;
pub mod sponge;
pub(crate) use hint::validate_hint;
mod io;
mod oracle;
pub(crate) mod precompiles;

use commit::CommitSyscall;
use halt::HaltSyscall;

pub(crate) use context::GuestCallContext;
use hint::{HintLenSyscall, HintReadSyscall};
use precompiles::{
    fptower::{Fp2AddSubSyscall, Fp2MulSyscall, FpOpSyscall},
    keccak256::permute::Keccak256PermuteSyscall,
    sha256::{compress::Sha256CompressSyscall, extend::Sha256ExtendSyscall},
    u256x2048_mul::U256xU2048MulSyscall,
    uint256::Uint256MulSyscall,
    weierstrass::{add::WeierstrassAddAssignSyscall, double::WeierstrassDoubleAssignSyscall},
};
pub use rv32::syscalls::SyscallCode;

use curves::weierstrass::{
    bls12_381::{Bls12381, Bls12381BaseField},
    bn254::{Bn254, Bn254BaseField},
    secp256k1::Secp256k1,
    secp256r1::Secp256r1,
};

use rv32::{field_op::FieldOperation, GuestCallResult};

use crate::RunError;

/// Apply policy shared by plain execution and tracked replay around one direct
/// guest-call dispatch.
pub(crate) fn execute_guest_call<C: GuestCallContext>(
    context: &mut C,
    raw_code: u32,
    code: SyscallCode,
    first_argument: u32,
    second_argument: u32,
    next_pc: u32,
) -> Result<GuestCallResult, RunError> {
    let syscall_id = code.syscall_id();
    if code == SyscallCode::COMMIT
        && first_argument as usize >= crate::ExecutionCommitments::default().committed_digest.len()
    {
        return Err(RunError::InvalidSyscallUsage(u64::from(syscall_id)));
    }
    if code == SyscallCode::HALT && !context.sponges().is_empty() {
        return Err(RunError::InvalidSyscallUsage(u64::from(syscall_id)));
    }
    context.record_syscall(code);
    context.prepare_guest_call(next_pc);
    let result = dispatch_guest_call(
        context,
        code,
        first_argument,
        second_argument,
        code.immediate(raw_code),
    )?;
    let exit_code = context.exit_code();
    if code == SyscallCode::HALT && exit_code != 0 {
        return Err(RunError::HaltWithNonZeroExitCode(exit_code));
    }
    Ok(GuestCallResult {
        code,
        returned: result.unwrap_or(raw_code),
        first_argument,
        second_argument,
        next_pc: context.next_pc(),
    })
}

/// A system call in the zkDTVM RISC-V zkVM.
///
/// Implementations run in both plain execution and tracked execution.
pub(crate) trait Syscall {
    /// Executes the syscall.
    ///
    /// `Some(value)` replaces X5/t0; `None` retains the original syscall number.
    /// `arg1` and `arg2` are X10/a0 and X11/a1. Memory-writing precompiles usually
    /// return `None`, while HINT_LEN returns the next frame length or the EOF sentinel.
    fn execute<C: GuestCallContext>(
        &self,
        ctx: &mut C,
        syscall_code: SyscallCode,
        arg1: u32,
        arg2: u32,
    ) -> Result<Option<u32>, RunError>;
}

/// Dispatch a guest call without a heap allocation or dynamic lookup.
#[allow(clippy::too_many_lines)]
pub(crate) fn dispatch_guest_call<C: GuestCallContext>(
    context: &mut C,
    code: SyscallCode,
    arg1: u32,
    arg2: u32,
    immediate: u16,
) -> Result<Option<u32>, RunError> {
    fn invoke<C: GuestCallContext>(
        handler: &impl Syscall,
        context: &mut C,
        code: SyscallCode,
        arg1: u32,
        arg2: u32,
    ) -> Result<Option<u32>, RunError> {
        handler.execute(context, code, arg1, arg2)
    }

    match code {
        SyscallCode::JUMPDEST_SCAN => jumpdest::execute(context, arg1, arg2),
        SyscallCode::SECP256K1_RECOVER => k1_recover::execute(context, arg1, arg2, immediate),
        SyscallCode::RLP_BRANCH_SCAN => rlp_branch::execute(context, arg1, arg2, immediate),
        SyscallCode::MEMCPY_STREAM_IMM | SyscallCode::MEMSET_ZERO => {
            memory_stream::execute(context, code, arg1, arg2, immediate)
        }
        SyscallCode::STORE_U32_ZEXT256 => memory_stream::store_u32_zext256(context, arg1, arg2),
        SyscallCode::REVERSE_COPY32 | SyscallCode::UINT256_MUL_LO => {
            fixed256::execute(context, code, arg1, arg2, immediate)
        }
        SyscallCode::UINT256_DIVREM => fixed256::execute_divrem(context, arg1, arg2, immediate),
        SyscallCode::UINT256_ADDMOD => fixed256::execute_addmod(context, arg1, arg2),
        SyscallCode::UINT256_SHL
        | SyscallCode::UINT256_SHR
        | SyscallCode::UINT256_SAR
        | SyscallCode::UINT256_SHL_IMM
        | SyscallCode::UINT256_SHR_IMM => fixed256::execute_shift(context, code, arg1, arg2),
        SyscallCode::KECCAK256_SHORT
        | SyscallCode::KECCAK256_INIT
        | SyscallCode::KECCAK256_MID
        | SyscallCode::KECCAK256_FINAL => sponge::execute(context, code, arg1, arg2, immediate),
        SyscallCode::UINT256_SWAP
        | SyscallCode::UINT256_ADD
        | SyscallCode::UINT256_REVERSE_SUB
        | SyscallCode::UINT256_LT
        | SyscallCode::UINT256_GT
        | SyscallCode::UINT256_SLT
        | SyscallCode::UINT256_SGT
        | SyscallCode::UINT256_EQ
        | SyscallCode::UINT256_IS_ZERO => fixed256::execute_aligned(context, code, arg1, arg2),
        SyscallCode::HALT => invoke(&HaltSyscall, context, code, arg1, arg2),
        SyscallCode::SHA_EXTEND => invoke(&Sha256ExtendSyscall, context, code, arg1, arg2),
        SyscallCode::SHA_COMPRESS => invoke(&Sha256CompressSyscall, context, code, arg1, arg2),
        SyscallCode::KECCAK_PERMUTE => invoke(&Keccak256PermuteSyscall, context, code, arg1, arg2),
        SyscallCode::SECP256K1_ADD => {
            invoke(&WeierstrassAddAssignSyscall::<Secp256k1>::new(), context, code, arg1, arg2)
        }
        SyscallCode::SECP256K1_DOUBLE => {
            invoke(&WeierstrassDoubleAssignSyscall::<Secp256k1>::new(), context, code, arg1, arg2)
        }
        SyscallCode::SECP256R1_ADD => {
            invoke(&WeierstrassAddAssignSyscall::<Secp256r1>::new(), context, code, arg1, arg2)
        }
        SyscallCode::SECP256R1_DOUBLE => {
            invoke(&WeierstrassDoubleAssignSyscall::<Secp256r1>::new(), context, code, arg1, arg2)
        }
        SyscallCode::BN254_ADD => {
            invoke(&WeierstrassAddAssignSyscall::<Bn254>::new(), context, code, arg1, arg2)
        }
        SyscallCode::BN254_DOUBLE => {
            invoke(&WeierstrassDoubleAssignSyscall::<Bn254>::new(), context, code, arg1, arg2)
        }
        SyscallCode::BLS12381_ADD => {
            invoke(&WeierstrassAddAssignSyscall::<Bls12381>::new(), context, code, arg1, arg2)
        }
        SyscallCode::BLS12381_DOUBLE => {
            invoke(&WeierstrassDoubleAssignSyscall::<Bls12381>::new(), context, code, arg1, arg2)
        }
        SyscallCode::UINT256_MUL => invoke(&Uint256MulSyscall, context, code, arg1, arg2),
        SyscallCode::U256XU2048_MUL => invoke(&U256xU2048MulSyscall, context, code, arg1, arg2),
        SyscallCode::BLS12381_FP_ADD => invoke(
            &FpOpSyscall::<Bls12381BaseField, 6>::new(FieldOperation::Add),
            context,
            code,
            arg1,
            arg2,
        ),
        SyscallCode::BLS12381_FP_SUB => invoke(
            &FpOpSyscall::<Bls12381BaseField, 6>::new(FieldOperation::Sub),
            context,
            code,
            arg1,
            arg2,
        ),
        SyscallCode::BLS12381_FP_MUL => invoke(
            &FpOpSyscall::<Bls12381BaseField, 6>::new(FieldOperation::Mul),
            context,
            code,
            arg1,
            arg2,
        ),
        SyscallCode::BLS12381_FP2_ADD => invoke(
            &Fp2AddSubSyscall::<Bls12381BaseField, 6>::new(FieldOperation::Add),
            context,
            code,
            arg1,
            arg2,
        ),
        SyscallCode::BLS12381_FP2_SUB => invoke(
            &Fp2AddSubSyscall::<Bls12381BaseField, 6>::new(FieldOperation::Sub),
            context,
            code,
            arg1,
            arg2,
        ),
        SyscallCode::BLS12381_FP2_MUL => {
            invoke(&Fp2MulSyscall::<Bls12381BaseField, 6>::new(), context, code, arg1, arg2)
        }
        SyscallCode::BN254_FP_ADD => invoke(
            &FpOpSyscall::<Bn254BaseField, 4>::new(FieldOperation::Add),
            context,
            code,
            arg1,
            arg2,
        ),
        SyscallCode::BN254_FP_SUB => invoke(
            &FpOpSyscall::<Bn254BaseField, 4>::new(FieldOperation::Sub),
            context,
            code,
            arg1,
            arg2,
        ),
        SyscallCode::BN254_FP_MUL => invoke(
            &FpOpSyscall::<Bn254BaseField, 4>::new(FieldOperation::Mul),
            context,
            code,
            arg1,
            arg2,
        ),
        SyscallCode::BN254_FP2_ADD => invoke(
            &Fp2AddSubSyscall::<Bn254BaseField, 4>::new(FieldOperation::Add),
            context,
            code,
            arg1,
            arg2,
        ),
        SyscallCode::BN254_FP2_SUB => invoke(
            &Fp2AddSubSyscall::<Bn254BaseField, 4>::new(FieldOperation::Sub),
            context,
            code,
            arg1,
            arg2,
        ),
        SyscallCode::BN254_FP2_MUL => {
            invoke(&Fp2MulSyscall::<Bn254BaseField, 4>::new(), context, code, arg1, arg2)
        }
        SyscallCode::PUBLIC_WRITE => io::public_write(context, arg1, arg2),
        SyscallCode::DEBUG_WRITE => io::debug_write(context, arg1, arg2),
        SyscallCode::HINT_ORACLE => oracle::execute(context, arg1, arg2),
        SyscallCode::COMMIT => invoke(&CommitSyscall, context, code, arg1, arg2),
        SyscallCode::HINT_LEN => invoke(&HintLenSyscall, context, code, arg1, arg2),
        SyscallCode::HINT_READ => invoke(&HintReadSyscall, context, code, arg1, arg2),
    }
}

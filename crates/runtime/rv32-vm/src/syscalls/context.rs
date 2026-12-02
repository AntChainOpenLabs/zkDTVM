use super::SyscallCode;
use crate::{ArchitecturalRegister, RunError};

/// Narrow static capability contract shared by guest execution entry points.
/// Handlers cannot reach a program image, boundary meter, execution limits,
/// checkpoint lifecycle, or replay scheduler through this interface.
pub(crate) trait GuestCallContext {
    const WITNESS: bool;
    const FIXED_WINDOW: bool = false;

    fn try_fixed_words(&mut self, _: SyscallCode, _: u32, _: u32) -> bool {
        false
    }

    fn try_aligned_256(&mut self, _: abi::syscalls::Aligned256, _: u32, _: u32) -> bool {
        false
    }

    fn record_words(&mut self, _parts: &[&[u32]]) {}

    fn sponge_step(&self) -> u32;
    fn sponges(&mut self) -> &mut super::sponge::Contexts;

    fn take_jumpdest_words(&mut self) -> Vec<u32> {
        Vec::new()
    }

    fn record_jumpdest(&mut self, words: Vec<u32>) {
        self.record_words(&[&words]);
    }
    fn try_fp2(
        &mut self,
        _: curves::weierstrass::FieldType,
        _: u32,
        _: u32,
        _: rv32::field_op::FieldOperation,
    ) -> bool {
        false
    }

    fn try_affine_256(
        &mut self,
        _: curves::CurveType,
        _: u32,
        _: u32,
        _: bool,
    ) -> Result<bool, RunError> {
        Ok(false)
    }

    fn next_pc(&self) -> u32;
    fn mr(&mut self, address: u32) -> u32;
    fn mr_slice(&mut self, address: u32, len: usize) -> Vec<u32>;
    fn mw(&mut self, address: u32, value: u32);
    fn mw_slice(&mut self, address: u32, values: &[u32]);
    /// Read without a read witness or access-stamp update. The read does not materialize memory.
    fn read_word_untraced(&mut self, address: u32) -> u32;
    /// Read `len` consecutive four-byte words with the same checkpoint effects as
    /// `read_word_untraced`; callers validate the span before this access.
    fn read_words_untraced(&mut self, address: u32, len: usize) -> Vec<u32>;
    fn register(&mut self, register: ArchitecturalRegister) -> u32;
    fn byte(&mut self, address: u32) -> u8;
    fn set_next_pc(&mut self, next_pc: u32);
    fn set_exit_code(&mut self, exit_code: u32);
    fn commit(&mut self, index: u32, word: u32);
    fn hint_len(&self) -> u32;
    fn read_hint(&mut self, address: u32, len: u32) -> Result<(), RunError>;
    fn record_syscall(&mut self, code: SyscallCode);
    fn prepare_guest_call(&mut self, next_pc: u32);
    fn exit_code(&self) -> u32;
    fn push_input_front(&mut self, value: Vec<u8>);
    fn append_public_output(&mut self, bytes: &[u8]);
    fn process_text_write(&mut self, descriptor: u32, text: &str) -> String;
    fn reserve_host_write(&mut self, bytes: usize) -> Result<(), RunError>;
    fn write_host(&mut self, descriptor: u32, bytes: &[u8]);
}

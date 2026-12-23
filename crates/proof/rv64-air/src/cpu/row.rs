//! Layout of the RV64 producer and the shared CPU operation equations.
//!
//! Constraint specification
//! The ROM supplies opcode flags and immediates. Register reads and writes
//! use Twist, and byte lookups bound decomposed limbs. Full rows are active
//! single-step instructions. Only the ordinary layout carries padding,
//! microsteps and explicit activity flags. Both layouts preserve the PC and
//! step values consumed by the CPU shard boundary checks.
//! On static and JALR rows the ROM signed flag carries bit 32 of a positive
//! PC-relative result or link into the third 16-bit limb.
#[cfg(test)]
use super::Air;

use core::{borrow::BorrowMut, mem::offset_of};

use ::protocol::bus::EffectTuple;
use derive::AlignedBorrow;
use p3_field::{AbstractField, Field};
use prover_core::engine::twist::{Operand, RegisterColumns, Row as RegisterRow};
use rv64::{byte::ByteRecord, syscalls::SyscallCode};

use super::{limbs_f, ByteSlot};

#[repr(C)]
#[derive(AlignedBorrow)]
pub struct Row<T> {
    pub fetch_pc: T,
    pub previous_active: T,
    pub is_micro: T,
    pub next_micro: T,
    pub pc: T,
    pub next_pc: T,
    pub step: [T; 2],
    pub next_step: [T; 2],
    pub registers: RegisterColumns<T, 4>,
    pub target_or_opcode: T,
    pub rom_b: [T; 2],
    pub rom_c: [T; 2],
    pub fill_b: T,
    pub fill_c: T,
    pub is_cmp: T,
    pub is_branch: T,
    pub is_static: T,
    pub is_jalr: T,
    pub is_ext: T,
    pub is_ecall: T,
    pub sub_or_invert: T,
    pub is_signed: T,
    pub is_eq: T,
    pub ext_bus: T,
    pub word_add: T,
    pub is_mem: T,
    pub is_store: T,
    pub is_byte: T,
    pub is_half: T,
    pub is_double: T,
    pub cmp_signed_hi: T,
    pub ecall_b1: T,
    pub effect: [T; 13],
    pub scratch: [T; 7],
    pub byte_a: ByteSlot<T>,
    pub byte_b: ByteSlot<T>,
}

pub const WIDTH: usize = size_of::<Row<u8>>();
pub use prover_core::schema::manifest::profile::CPU_FULL_WIDTH as FULL_WIDTH;
const _: () = assert!(WIDTH == 104 && offset_of!(Row<u8>, byte_a) == 96);
const _: () = assert!(offset_of!(Row<u8>, registers) == 10);
const _: () = assert!(offset_of!(Row<u8>, effect) == 76 && offset_of!(Row<u8>, scratch) == 89);
const _: () = assert!(offset_of!(Row<u8>, byte_b) == 100);

const EFFECT: usize = offset_of!(Row<u8>, effect);
const SCRATCH: usize = offset_of!(Row<u8>, scratch);
const BYTE_A: usize = offset_of!(Row<u8>, byte_a);
const BYTE_B: usize = offset_of!(Row<u8>, byte_b);
const ADD_FAMILY: usize = offset_of!(Row<u8>, is_static);
const EXTERNAL: usize = offset_of!(Row<u8>, is_ext);

// Full omits lifecycle flags, redundant register selectors and ROM literals.
// Use those physical slots for the remaining effect, scratch and byte limbs.
pub(crate) const fn full_source(i: usize) -> usize {
    match i {
        0 => BYTE_A,
        1 => BYTE_A + 1,
        2 => BYTE_B + 1,
        3 => EFFECT + 12,
        6..=9 => SCRATCH + (i - 6),
        10 => EFFECT + 4,
        12 => EFFECT + 5,
        13 => EFFECT + 6,
        22 => EFFECT + 7,
        24 => EFFECT + 8,
        25 => EFFECT + 9,
        36 => EFFECT + 10,
        37 => EFFECT + 11,
        54 => SCRATCH + 4,
        55 => SCRATCH + 5,
        57 => SCRATCH + 6,
        _ => i,
    }
}

// Expansion uses disjoint swaps into the unused tail of the logical row.
const _: () = {
    let mut seen = [false; WIDTH];
    let mut i = 0;
    while i < FULL_WIDTH {
        let src = full_source(i);
        assert!(src == i || src >= FULL_WIDTH);
        assert!(src < WIDTH && !seen[src]);
        seen[src] = true;
        i += 1;
    }
};

pub fn full_columns<T: AbstractField + Copy>(main: &[T; WIDTH]) -> [T; FULL_WIDTH] {
    use core::borrow::Borrow;
    let row: &Row<T> = main.as_slice().borrow();
    let mut compact = core::array::from_fn(|i| main[full_source(i)]);
    // Keep both CPU multiplicities short enough for NativeProjectionSplit.
    compact[ADD_FAMILY] = row.add_family();
    compact[EXTERNAL] = row.is_mem + row.is_ext + row.is_ecall;
    compact
}

/// Use the same short wide-add multiplicity as Full, retaining all
/// ordinary lifecycle columns and the original external selector.
pub fn tail_columns<T: AbstractField + Copy>(main: &[T; WIDTH]) -> [T; WIDTH] {
    use core::borrow::Borrow;
    let row: &Row<T> = main.as_slice().borrow();
    let mut tail = *main;
    tail[offset_of!(Row<u8>, is_static)] = row.add_family();
    tail
}

/// Physical storage shared by the CUDA writer, commitment, Hart, and Twist.
pub fn storage_widths(full: bool) -> Vec<u8> {
    let mut raw = [0u8; WIDTH];
    let r: &mut Row<u8> = raw.as_mut_slice().borrow_mut();
    r.fetch_pc = 4;
    r.pc = 4;
    r.next_pc = 4;
    r.step = [2; 2];
    r.next_step = [2; 2];
    for read in &mut r.registers.reads {
        read.word = [2; 4];
    }
    r.registers.after = [2; 4];
    r.rom_b = [2; 2];
    r.rom_c = [2; 2];
    r.target_or_opcode = 4;
    r.ext_bus = 1;
    r.effect = [2; 13];
    r.scratch[..4].fill(4);
    r.scratch[6] = 2; // selected low half of a 32-bit memory access
    for slot in [&mut r.byte_a, &mut r.byte_b] {
        slot.a1 = 2;
        slot.b = 1;
        slot.c = 1;
    }
    if full {
        (0..FULL_WIDTH).map(|i| raw[full_source(i)]).collect()
    } else {
        raw.to_vec()
    }
}

pub(super) fn word<F: AbstractField>(value: u64) -> [F; 4] {
    core::array::from_fn(|i| F::from_canonical_u16((value >> (16 * i)) as u16))
}

/// Construct a primary ECALL row from the integer values observed by the
/// executor. The receiver owns the operation-specific argument and length rules.
pub fn ecall_main<F: Field>(
    pc: u32,
    step: u32,
    selector: u64,
    arguments: [u64; 2],
    returned: u64,
    bytes: &mut impl ByteRecord,
) -> Result<[F; WIDTH], &'static str> {
    let (code, _) = SyscallCode::decode(selector).ok_or("invalid ECALL selector")?;
    let base = code as u32;
    let numeric = base >> 8 == 1;
    if numeric && returned != selector {
        return Err("NumericCall changed x5");
    }
    if matches!(code, SyscallCode::HALT | SyscallCode::COMMIT) && returned != selector {
        return Err("HALT or COMMIT changed x5");
    }
    match code {
        SyscallCode::HALT => {
            rv64::semantics::decoded::halt_exit_code(arguments[0])
                .ok_or("HALT exit code exceeds u32")?;
        }
        SyscallCode::COMMIT => {
            rv64::semantics::decoded::commit_digest_word(arguments[0], arguments[1])
                .ok_or("COMMIT digest index outside 0..8")?;
        }
        _ => {}
    }
    if !rv64::semantics::decoded::valid_pc(u64::from(pc)) {
        return Err("invalid ECALL fetch PC");
    }
    let micro = code == SyscallCode::U256XU2048_MUL;
    let halt = code == SyscallCode::HALT;
    let next_step = step.checked_add(u32::from(!micro)).ok_or("CPU step overflow")?;
    let next_pc = if halt {
        0
    } else if micro {
        pc
    } else {
        pc.checked_add(4).ok_or("ECALL successor outside ROM")?
    };
    let mut main = [F::zero(); WIDTH];
    let row: &mut Row<F> = main.as_mut_slice().borrow_mut();
    row.pc = F::from_canonical_u32(pc / 4);
    row.fetch_pc = row.pc;
    row.previous_active = F::one();
    row.next_micro = F::from_bool(micro);
    row.next_pc = F::from_canonical_u32(next_pc / 4);
    row.step = limbs_f(step);
    row.next_step = limbs_f(next_step);
    row.is_ecall = F::one();
    row.ecall_b1 = F::from_bool(numeric);
    let reads = [(10, arguments[0]), (11, arguments[1]), (5, selector)]
        .map(|(register, value)| Operand { register, value: word(value), enabled: true });
    let result = word(returned);
    row.registers.write_row(RegisterRow { reads, write: Some(result) });
    let base = F::from_canonical_u32(base);
    row.effect = EffectTuple::rv64(row.step, base, reads[0].value, reads[1].value, result).payload;
    row.scratch[0] = base.try_inverse().unwrap_or(F::zero());
    row.scratch[1] = (base - F::from_canonical_u32(SyscallCode::U256XU2048_MUL as u32))
        .try_inverse()
        .unwrap_or(F::zero());
    row.scratch[4] = F::from_bool(halt);
    row.byte_a.set_bit_range(code.syscall_id() as u16, 8, bytes);
    Ok(main)
}

impl<T: AbstractField> Row<T> {
    /// Emit the call-specific roots and the common external/call Effect bindings.
    /// The caller owns ROM authentication, lifecycle, Byte slots, PC and Step,
    /// register consistency, and the authorized receiving AIRs.
    pub(super) fn eval_call_and_external_bindings(
        &self,
        full: bool,
        mut assert_zero: impl FnMut(T),
    ) {
        let c = self.is_ecall.clone();
        let numeric = self.ecall_b1.clone();
        let micro = self.next_micro.clone();
        let base = self.effect[0].clone();
        let u256_delta = base.clone() - T::from_canonical_u32(SyscallCode::U256XU2048_MUL as u32);
        let halt = self.scratch[4].clone();
        let z = &self.registers.reads[2].word;
        // At c=1 the zero and inverse identities force halt to 0 or 1.
        assert_zero(c.clone() * base.clone() * halt.clone());
        assert_zero(c.clone() * (base.clone() * self.scratch[0].clone() - T::one() + halt));
        if !full {
            assert_zero(micro.clone() * (micro.clone() - c.clone()));
            assert_zero(micro.clone() * u256_delta.clone());
        }
        assert_zero((c.clone() - micro) * (u256_delta * self.scratch[1].clone() - T::one()));
        assert_zero(numeric.clone() * (numeric.clone() - c.clone()));
        assert_zero(
            c.clone()
                * (z[0].clone()
                    - self.byte_a.a1.clone()
                    - T::from_canonical_u16(256) * numeric.clone()),
        );
        assert_zero(c.clone() * z[2].clone());
        assert_zero(c.clone() * z[3].clone());
        assert_zero((c.clone() - numeric.clone()) * z[1].clone());
        // ROM selects disjoint main operations. A micro row has no main operation.
        let reads = &self.registers.reads;
        // Reuse the coefficient already bound by the Effect send.
        let on = self.is_mem.clone() + self.is_ext.clone() + c.clone() + self.is_micro.clone();
        assert_zero(
            on.clone() * base
                - c.clone() * z[0].clone()
                - self.is_ext.clone() * self.target_or_opcode.clone()
                - self.is_micro.clone() * reads[0].word[0].clone(),
        );
        let data = self.registers.reads[0]
            .word
            .iter()
            .chain(&self.registers.reads[1].word)
            .chain(&self.registers.after);
        let requesting = c + self.is_ext.clone();
        let non_memory = requesting.clone() + self.is_micro.clone();
        for (i, value) in (1..13).zip(data) {
            let field = self.effect[i].clone();
            // Calls start at field 1; a micro row starts at 0 and ends at 7.
            let residual = if i == 4 {
                on.clone() * field - requesting.clone() * value.clone()
                    - self.is_micro.clone() * reads[1].word[0].clone()
                    // Authenticated ROM implies store => mem. Share the SD product with the memory gates.
                    - (self.is_store.clone() + self.is_store.clone() * self.is_double.clone())
            } else if full {
                requesting.clone() * (field - value.clone())
            } else if i >= 8 {
                non_memory.clone() * field - requesting.clone() * value.clone()
            } else {
                requesting.clone() * (field.clone() - value.clone())
                    + self.is_micro.clone() * (field - reads[i / 4].word[i % 4].clone())
            };
            assert_zero(residual);
        }
    }
}

impl<T: AbstractField> Row<T> {
    // Keep a single selector encoding for setup and the request lookup.
    pub fn rom_fields(&self) -> [T; super::ROM_TUPLE_WIDTH] {
        use protocol::bus::{BusTuple, RomFetchTuple};
        let instruction = [
            self.registers.reads[2].enabled(),
            self.fetch_pc.clone(),
            self.target_or_opcode.clone(),
            self.rom_b[0].clone(),
            self.rom_b[1].clone(),
            self.rom_c[0].clone(),
            self.rom_c[1].clone(),
            self.fill_b.clone(),
            self.fill_c.clone(),
            self.registers.write.clone(),
            self.is_cmp.clone(),
            self.is_branch.clone(),
            self.is_static.clone(),
            self.is_jalr.clone(),
            self.is_ext.clone(),
            self.is_ecall.clone(),
            self.sub_or_invert.clone(),
            self.is_signed.clone(),
            self.is_eq.clone(),
            self.ext_bus.clone(),
            self.word_add.clone(),
            self.is_mem.clone(),
            self.is_store.clone(),
            self.is_byte.clone(),
            self.is_half.clone(),
            self.is_double.clone(),
        ];
        let register_selectors = core::array::from_fn(|index| {
            let port = index / 8;
            let bit = index % 8;
            let read = &self.registers.reads[port];
            let v = match bit {
                0..4 => read.high[bit].clone(),
                4..7 => read.middle[bit - 4].clone(),
                _ => read.low.clone(),
            };
            if (port < 2 && matches!(bit, 0 | 4 | 5)) || (port == 1 && bit == 7) {
                v - self.is_micro.clone()
            } else {
                v
            }
        });
        let tuple = RomFetchTuple { instruction, register_selectors };
        let mut fields = tuple.fields();
        core::array::from_fn(|_| fields.next().unwrap())
    }
}

#[test]
fn full_projection_round_trip() {
    use prover_core::KoalaBear as F;
    let mut main = core::array::from_fn(|i| F::from_canonical_usize(i + 1));
    let row: &mut Row<F> = main.as_mut_slice().borrow_mut();
    // Zero literals keep the local RHS equal to the register opened by Twist.
    // The five register address bits use only the first two high selectors.
    for read in &mut row.registers.reads {
        read.high[2..].fill(F::zero());
    }
    row.rom_b = [F::zero(); 2];
    row.fill_b = F::zero();
    let full = full_columns(&main);
    let air = Air { full: true, ..Default::default() };
    let expanded = air.expanded_columns(full.to_vec());
    for i in 0..FULL_WIDTH {
        let src = full_source(i);
        assert_eq!(expanded[src], main[src], "physical column {i}");
    }
    assert_eq!(full_columns(expanded.as_slice().try_into().unwrap()), full);
}

//! Guest words are little-endian halves of an eight-byte RAM cell.
use std::collections::BTreeMap;

use crate::{
    rv64::{Calls, PortableRam, Services},
    syscalls::SyscallCode,
    ExecutionConfig, Image, Inst, Opcode, RunError,
};

pub fn cells(words: &BTreeMap<u32, u32>) -> Vec<(u64, u64)> {
    let mut memory = BTreeMap::<u64, u64>::new();
    for (&addr, &word) in words {
        *memory.entry(u64::from(addr & !7)).or_default() |= u64::from(word) << (8 * (addr & 4));
    }
    memory.into_iter().collect()
}

pub fn snapshot(cells: &[u64], ptr: u32, len: usize) -> Vec<u32> {
    cells
        .iter()
        .flat_map(|&cell| [cell as u32, (cell >> 32) as u32])
        .skip((ptr as usize & 4) / 4)
        .take(len)
        .collect()
}

pub fn call(ram: &mut PortableRam, code: SyscallCode, args: [u64; 4]) -> Result<Calls, RunError> {
    let mut regs = [0; 32];
    regs[5] = code as u64;
    regs[10..14].copy_from_slice(&args);
    let mut services = Services::new(Default::default(), ExecutionConfig::default());
    let mut calls = Calls::default();
    services.execute(1, &mut regs, ram, &mut calls)?;
    Ok(calls)
}

pub fn program(mut instructions: Vec<Inst>) -> Image {
    instructions.extend([add(5, SyscallCode::HALT as u32), add(10, 0), ecall()]);
    Image::new(instructions, 0x201000, 0x201000)
}

pub fn add(register: u8, value: u32) -> Inst {
    Inst::new(Opcode::ADD, register, 0, value, false, true)
}

pub fn ecall() -> Inst {
    Inst::new(Opcode::ECALL, 5, 10, 11, false, false)
}

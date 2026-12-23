//! ELF loading and RISC-V instruction transpilation.

mod elf;
mod rrs;

pub(crate) use elf::decode;

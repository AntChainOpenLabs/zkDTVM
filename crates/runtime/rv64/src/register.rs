//! Registers for the zkDTVM.

use serde::{Deserialize, Serialize};

/// Identifies one of the 32 RV64 integer registers. Each holds a 64-bit value.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum ArchitecturalRegister {
    /// %x0
    X0 = 0,
    /// %x1
    X1 = 1,
    /// %x2
    X2 = 2,
    /// %x3
    X3 = 3,
    /// %x4
    X4 = 4,
    /// %x5
    X5 = 5,
    /// %x6
    X6 = 6,
    /// %x7
    X7 = 7,
    /// %x8
    X8 = 8,
    /// %x9
    X9 = 9,
    /// %x10
    X10 = 10,
    /// %x11
    X11 = 11,
    /// %x12
    X12 = 12,
    /// %x13
    X13 = 13,
    /// %x14
    X14 = 14,
    /// %x15
    X15 = 15,
    /// %x16
    X16 = 16,
    /// %x17
    X17 = 17,
    /// %x18
    X18 = 18,
    /// %x19
    X19 = 19,
    /// %x20
    X20 = 20,
    /// %x21
    X21 = 21,
    /// %x22
    X22 = 22,
    /// %x23
    X23 = 23,
    /// %x24
    X24 = 24,
    /// %x25
    X25 = 25,
    /// %x26
    X26 = 26,
    /// %x27
    X27 = 27,
    /// %x28
    X28 = 28,
    /// %x29
    X29 = 29,
    /// %x30
    X30 = 30,
    /// %x31
    X31 = 31,
}

impl ArchitecturalRegister {
    /// Create a new register from a u8.
    ///
    /// # Panics
    ///
    /// This function will panic if the register is invalid.
    #[inline]
    #[must_use]
    pub const fn from_u8(value: u8) -> Self {
        match value {
            0 => ArchitecturalRegister::X0,
            1 => ArchitecturalRegister::X1,
            2 => ArchitecturalRegister::X2,
            3 => ArchitecturalRegister::X3,
            4 => ArchitecturalRegister::X4,
            5 => ArchitecturalRegister::X5,
            6 => ArchitecturalRegister::X6,
            7 => ArchitecturalRegister::X7,
            8 => ArchitecturalRegister::X8,
            9 => ArchitecturalRegister::X9,
            10 => ArchitecturalRegister::X10,
            11 => ArchitecturalRegister::X11,
            12 => ArchitecturalRegister::X12,
            13 => ArchitecturalRegister::X13,
            14 => ArchitecturalRegister::X14,
            15 => ArchitecturalRegister::X15,
            16 => ArchitecturalRegister::X16,
            17 => ArchitecturalRegister::X17,
            18 => ArchitecturalRegister::X18,
            19 => ArchitecturalRegister::X19,
            20 => ArchitecturalRegister::X20,
            21 => ArchitecturalRegister::X21,
            22 => ArchitecturalRegister::X22,
            23 => ArchitecturalRegister::X23,
            24 => ArchitecturalRegister::X24,
            25 => ArchitecturalRegister::X25,
            26 => ArchitecturalRegister::X26,
            27 => ArchitecturalRegister::X27,
            28 => ArchitecturalRegister::X28,
            29 => ArchitecturalRegister::X29,
            30 => ArchitecturalRegister::X30,
            31 => ArchitecturalRegister::X31,
            _ => panic!("invalid register"),
        }
    }
}

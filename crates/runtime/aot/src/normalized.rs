use std::io::{self, Write};

use rv32::{Image, Operands, ValueSource};

use crate::AOT_ABI_VERSION;

/// The instructions already admitted by the Rust ELF loader, in translator wire order.
/// The native tool only needs the executable extent. Rust initializes the guest memory.
pub(crate) struct NormalizedProgram<'a>(pub &'a Image);

impl NormalizedProgram<'_> {
    pub fn write(&self, mut output: impl Write) -> io::Result<()> {
        let image = self.0;
        let count = u32::try_from(image.instructions.len())
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidInput, error))?;
        output.write_all(b"DTRV2X86")?;
        output.write_all(&AOT_ABI_VERSION.to_le_bytes())?;
        output.write_all(&image.pc_base.to_le_bytes())?;
        output.write_all(&count.to_le_bytes())?;
        for instruction in &image.instructions {
            use Operands::*;
            use ValueSource::{Immediate, Register};
            let source = |value| match value {
                Register(reg) => (u32::from(reg as u8), false),
                Immediate(literal) => (literal, true),
            };
            let (a, b, c, imm_b, imm_c) = match instruction.operands {
                Binary { destination, left, right } => {
                    let (b, imm_b) = source(left);
                    let (c, imm_c) = source(right);
                    (destination as u8, b, c, imm_b, imm_c)
                }
                Load { destination: first, base, offset }
                | Store { source: first, base, offset }
                | Branch { left: first, right: base, offset }
                | Jump { destination: first, base: Some(base), offset } => {
                    (first as u8, base as u32, offset, false, true)
                }
                Jump { destination, base: None, offset } => {
                    (destination as u8, offset, 0, true, true)
                }
                PcRelative { destination, offset } => {
                    (destination as u8, offset, offset, true, true)
                }
                GuestCall => (5, 10, 11, false, false),
                Breakpoint => (0, 0, 0, false, false),
                Unimplemented => (0, 0, 0, true, true),
            };
            output.write_all(&[
                instruction.kind as u8,
                a,
                u8::from(imm_b) | (u8::from(imm_c) << 1),
                0,
            ])?;
            output.write_all(&b.to_le_bytes())?;
            output.write_all(&c.to_le_bytes())?;
        }
        output.flush()
    }
}

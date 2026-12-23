//! RV64IM execution fixture for the interpreter and window runners.
//! Exercise the decoder and check selected results against fixed expectations.

pub fn main() {
    // Only signed DIV and REM are checked here. Other ALU operations exercise decoding.
    let (quotient, remainder): (i64, i64);
    unsafe {
        core::arch::asm!(
            "li   t1, 123",
            "li   t2, 17",

            "add  t0, t1, t2",
            "sub  t0, t1, t2",
            "and  t0, t1, t2",
            "or   t0, t1, t2",
            "xor  t0, t1, t2",
            "sll  t0, t1, t2",
            "srl  t0, t1, t2",
            "sra  t0, t1, t2",
            "slt  t0, t1, t2",
            "sltu t0, t1, t2",

            "addi  t0, t1, 100",
            "slti  t0, t1, 100",
            "sltiu t0, t1, 100",
            "xori  t0, t1, 0xFF",
            "ori   t0, t1, 0xFF",
            "andi  t0, t1, 0xFF",
            "slli  t0, t1, 7",
            "srli  t0, t1, 7",
            "srai  t0, t1, 7",

            "mul    t0, t1, t2",
            "mulh   t0, t1, t2",
            "mulhsu t0, t1, t2",
            "mulhu  t0, t1, t2",
            "div {quotient}, t1, t2",
            "divu   t0, t1, t2",
            "rem {remainder}, t1, t2",
            "remu   t0, t1, t2",

            "lui   t0, 0x12345",
            "auipc t0, 0",

            quotient = out(reg) quotient,
            remainder = out(reg) remainder,
            out("t0") _,
            out("t1") _,
            out("t2") _,
        );
    }
    assert_eq!((quotient, remainder), (7, 4));

    // Also test with negative values to exercise signed arithmetic paths.
    let (quotient, remainder): (i64, i64);
    unsafe {
        core::arch::asm!(
            "li   t1, -100",
            "li   t2, 7",

            "add  t0, t1, t2",
            "sub  t0, t1, t2",
            "mul  t0, t1, t2",
            "mulh t0, t1, t2",
            "div {quotient}, t1, t2",
            "rem {remainder}, t1, t2",
            "sra  t0, t1, t2",
            "slt  t0, t1, t2",
            "sltu t0, t1, t2",

            quotient = out(reg) quotient,
            remainder = out(reg) remainder,
            out("t0") _,
            out("t1") _,
            out("t2") _,
        );
    }
    assert_eq!((quotient, remainder), (-14, -2));

    // The same low word must sign-extend for LW and ADDIW and zero-extend for LWU.
    let mut cell = 0u64;
    let value = 0x1234_5678_8000_0001u64;
    let (full, signed, unsigned, incremented): (u64, u64, u64, u64);
    // SAFETY: cell is writable and aligned for a doubleword. All accesses stay inside it.
    unsafe {
        core::arch::asm!(
            "sd {value}, 0({ptr})",
            "ld {full}, 0({ptr})",
            "lw {signed}, 0({ptr})",
            "lwu {unsigned}, 0({ptr})",
            "addiw {incremented}, {full}, 1",
            ptr = in(reg) &mut cell,
            value = in(reg) value,
            full = out(reg) full,
            signed = out(reg) signed,
            unsigned = out(reg) unsigned,
            incremented = out(reg) incremented,
        );
    }
    assert_eq!(full, value);
    assert_eq!(signed, 0xffff_ffff_8000_0001);
    assert_eq!(unsigned, 0x8000_0001);
    assert_eq!(incremented, 0xffff_ffff_8000_0002);

    // SLL uses six bits of the shift count. SLLW uses five and sign-extends.
    let (shifted, word): (u64, u64);
    unsafe {
        core::arch::asm!(
            "sll {shifted}, {value}, {count}",
            "sllw {word}, {value}, {count}",
            value = in(reg) value,
            count = in(reg) 32u64,
            shifted = out(reg) shifted,
            word = out(reg) word,
        );
    }
    assert_eq!(shifted, 0x8000_0001_0000_0000);
    assert_eq!(word, 0xffff_ffff_8000_0001);

    // Exercise subword stores and loads.
    let mut buf = [0, 0xa5a5_a5a5u32, 0, 0];
    let ptr = buf.as_mut_ptr() as *mut u8;
    unsafe {
        core::arch::asm!(
            "li   t0, 0x12345678",

            // ---- Store ----
            "sw   t0, 0({ptr})",     // SW  (store word)
            "sh   t0, 4({ptr})",     // SH  (store halfword)
            "sb   t0, 6({ptr})",     // SB  (store byte)

            ptr = in(reg) ptr,
            out("t0") _,
        );
    }

    assert_eq!(buf[..2], [0x1234_5678, 0xa578_5678]);

    let (lh, lhu, lb, lbu): (i64, u64, i64, u64);
    unsafe {
        core::arch::asm!(
            "li t0, -1",
            "sw t0, 8({ptr})",
            "lh {lh}, 8({ptr})",
            "lhu {lhu}, 8({ptr})",
            "lb {lb}, 8({ptr})",
            "lbu {lbu}, 8({ptr})",
            ptr = in(reg) ptr,
            lh = out(reg) lh,
            lhu = out(reg) lhu,
            lb = out(reg) lb,
            lbu = out(reg) lbu,
            out("t0") _,
        );
    }
    assert_eq!((lh, lhu, lb, lbu), (-1, 65_535, -1, 255));

    // Count fallthroughs separately for branches that must jump and those
    // that must continue, so errors in opposite directions cannot cancel.
    let (unexpected, expected): (u64, u64);
    unsafe {
        core::arch::asm!(
            "li t0, -1", // u64::MAX
            "li t1, 1",
            "li t2, -1",
            "li {unexpected}, 0",
            "li {expected}, 0",

            "beq t0, t2, 2f",
            "addi {unexpected}, {unexpected}, 1",
            "2: bne t0, t1, 2f",
            "addi {unexpected}, {unexpected}, 1",
            "2: blt t0, t1, 2f",
            "addi {unexpected}, {unexpected}, 1",
            "2: bge t1, t0, 2f",
            "addi {unexpected}, {unexpected}, 1",
            "2: bltu t1, t0, 2f",
            "addi {unexpected}, {unexpected}, 1",
            "2: bgeu t0, t1, 2f",
            "addi {unexpected}, {unexpected}, 1",

            "2: beq t0, t1, 2f",
            "addi {expected}, {expected}, 1",
            "2: bne t0, t2, 2f",
            "addi {expected}, {expected}, 1",
            "2: blt t1, t0, 2f",
            "addi {expected}, {expected}, 1",
            "2: bge t0, t1, 2f",
            "addi {expected}, {expected}, 1",
            "2: bltu t0, t1, 2f",
            "addi {expected}, {expected}, 1",
            "2: bgeu t1, t0, 2f",
            "addi {expected}, {expected}, 1",
            "2:",
            unexpected = out(reg) unexpected,
            expected = out(reg) expected,
            out("t0") _,
            out("t1") _,
            out("t2") _,
        );
    }
    assert_eq!((unexpected, expected), (0, 6));

    // JALR must read the old base before writing its link and clear bit 0.
    // RV64IM instructions here are four bytes wide, relative to AUIPC.
    let (base, direct, indirect, path): (u64, u64, u64, u64);
    unsafe {
        core::arch::asm!(
            "li {path}, 0",
            "auipc {base}, 0",
            "jal {direct}, 2f",
            "addi {path}, {path}, 1",
            "2: addi {indirect}, {base}, 25", // target 3 plus one
            "jalr {indirect}, {indirect}, 0",
            "addi {path}, {path}, 2",
            "3: addi {path}, {path}, 4",
            base = out(reg) base,
            direct = out(reg) direct,
            indirect = out(reg) indirect,
            path = out(reg) path,
        );
    }
    assert_eq!(path, 4);
    assert_eq!(direct - base, 8);
    assert_eq!(indirect - base, 20);

    let mut acc: u32 = 0;
    for i in 0u32..64 {
        acc = acc.wrapping_add(i.wrapping_mul(i));
        acc ^= i << (i & 7);
    }

    // Make the results observable without promising a particular loop or instruction sequence.
    core::hint::black_box(acc);
    core::hint::black_box(&buf);
}

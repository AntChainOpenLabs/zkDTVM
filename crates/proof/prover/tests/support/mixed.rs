use super::OutputHash;
use rv64_vm::syscalls::SyscallCode;

pub const DEFAULT_BASE: u64 = 0x0020_1000;
pub const HIGH_BASE: u64 = 0x9000_0000;

// The guest computes Keccak and SHA in guest RAM and commits the digest of empty public output.
pub fn fixture_elf(alias_and_oracle: bool, base: u64) -> Vec<u8> {
    let mut code = Vec::<u32>::new();
    let addi =
        |rd: u32, rs: u32, value: u32| ((value & 4095) << 20) | (rs << 15) | (rd << 7) | 0x13;
    let load = |code: &mut Vec<u32>, rd: u32, value: u32| {
        let high = value.wrapping_add(2048) & !4095;
        code.push(high | (rd << 7) | 0x37);
        code.push(addi(rd, rd, value.wrapping_sub(high)));
        // RV64 LUI sign-extends. Pass unsigned syscall words with clear upper bits.
        if high >> 31 != 0 || value >> 31 != 0 {
            code.push((32 << 20) | (rd << 15) | (1 << 12) | (rd << 7) | 0x13); // slli
            code.push((32 << 20) | (rd << 15) | (5 << 12) | (rd << 7) | 0x13); // srli
        }
    };
    let call = |code: &mut Vec<u32>, syscall: SyscallCode, a: u32, b: u32| {
        load(code, 5, syscall as u32);
        load(code, 10, a);
        load(code, 11, b);
        code.push(0x73);
    };
    if base == HIGH_BASE {
        // AUIPC computes the address of the first cell above the low 4 GiB mapping.
        code.extend([0x7000_0397, 0x0073_b023, 0x0ff0_000f, 0x0003_b403]); // x7 = 4 GiB, sd, fence, ld
        code.push(addi(9, 0, u32::MAX));
        for op in [
            0,
            0x4000_0000,
            0x1000,
            0x5000,
            0x4000_5000,
            0x0200_0000,
            0x0200_4000,
            0x0200_5000,
            0x0200_6000,
            0x0200_7000,
        ] {
            code.push(op | (9 << 20) | (8 << 15) | (14 << 7) | 0x3b);
        }
        code.extend([0x0093_8023, 0x0003_8703]); // sb, lb

        // A bad load must change execution, even though the public output is empty.
        code.extend([0x0083_8463, 0x0010_0073]); // beq x7,x8,+8; ebreak
    }
    call(&mut code, SyscallCode::HINT_LEN, 0, 0);
    call(&mut code, SyscallCode::HINT_READ, 0x800, 4);
    load(&mut code, 21, 0x800);
    code.push((21 << 15) | (2 << 12) | (20 << 7) | 0x03); // lw s4,0(s5)
    call(&mut code, SyscallCode::HINT_LEN, 0, 0);
    code.push(addi(11, 5, 0)); // HINT_LEN returns the actual length in t0.
    load(&mut code, 5, SyscallCode::HINT_READ as u32);
    load(&mut code, 10, 0x900);
    code.push(0x73);
    let branch = |rs: u32, nonzero: bool, offset: i32| {
        let offset = offset as u32;
        ((offset >> 12 & 1) << 31)
            | ((offset >> 5 & 63) << 25)
            | (rs << 15)
            | ((nonzero as u32) << 12)
            | ((offset >> 1 & 15) << 8)
            | ((offset >> 11 & 1) << 7)
            | 0x63
    };
    let check = code.len();
    code.push(0); // beq s4,zero,done
    let body = code.len();
    call(&mut code, SyscallCode::KECCAK_PERMUTE, 0x800, 0);
    call(&mut code, SyscallCode::SHA_EXTEND, 0xb00, 0);
    call(&mut code, SyscallCode::SHA_COMPRESS, 0xb00, 0xc00);
    load(&mut code, 21, 256);
    code.push(addi(21, 21, u32::MAX));
    code.push(branch(21, true, -4));
    code.push(addi(20, 20, u32::MAX));
    code.push(branch(20, true, (body as i32 - code.len() as i32) * 4));
    code[check] = branch(20, false, (code.len() as i32 - check as i32) * 4);
    if alias_and_oracle {
        // Reuse the normal U256 read/read and write/write alias history.
        // The actual four arguments bind both input pointers and both outputs.
        for i in 0..64u32 {
            load(&mut code, 21, 0x1000 + 4 * i);
            load(&mut code, 22, 0xa5a5_0000 ^ i.wrapping_mul(0x0102_0304));
            code.push((22 << 20) | (21 << 15) | (2 << 12) | 0x23);
        }
        load(&mut code, 12, 0x2000);
        load(&mut code, 13, 0x2000);
        call(&mut code, SyscallCode::U256XU2048_MUL, 0x1000, 0x1000);
        // Read the status and root of sqrt(4) modulo 11 after both host frames.
        load(&mut code, 21, 0x10000);
        load(&mut code, 22, 0x0100_0000);
        code.push((22 << 20) | (21 << 15) | (2 << 12) | 0x23);
        load(&mut code, 21, 0x10004);
        load(&mut code, 22, 0x0002_0b04);
        code.push((22 << 20) | (21 << 15) | (2 << 12) | 0x23);
        call(&mut code, SyscallCode::HINT_ORACLE, abi::OracleId::FpSqrt.pack_arg0(7), 0x10000);
        call(&mut code, SyscallCode::HINT_LEN, 0, 0);
        call(&mut code, SyscallCode::HINT_READ, 0x50000, 1);
        call(&mut code, SyscallCode::HINT_READ, 0x50008, 1);
    }
    let digest = OutputHash::Sha256.digest(&[]);
    for (index, bytes) in digest.chunks_exact(4).enumerate() {
        call(
            &mut code,
            SyscallCode::COMMIT,
            index as u32,
            u32::from_le_bytes(bytes.try_into().unwrap()),
        );
    }
    call(&mut code, SyscallCode::HALT, 0, 0);
    let size = code.len() as u64 * 4;
    let section_offset = (256 + size).next_multiple_of(8);
    let mut elf = vec![0; section_offset as usize + 64];
    elf[..7].copy_from_slice(b"\x7fELF\x02\x01\x01");
    elf[16..20].copy_from_slice(&[2, 0, 243, 0]);
    elf[20..24].copy_from_slice(&1u32.to_le_bytes());
    elf[24..32].copy_from_slice(&base.to_le_bytes());
    elf[32..40].copy_from_slice(&64u64.to_le_bytes());
    elf[40..48].copy_from_slice(&section_offset.to_le_bytes());
    elf[52..62].copy_from_slice(&[64, 0, 56, 0, 1, 0, 64, 0, 1, 0]);
    elf[64..68].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
    elf[68..72].copy_from_slice(&5u32.to_le_bytes()); // PF_R | PF_X
    for (i, word) in [256, base, base, size, size, 8].into_iter().enumerate() {
        elf[72 + i * 8..80 + i * 8].copy_from_slice(&word.to_le_bytes());
    }
    for (i, word) in code.into_iter().enumerate() {
        elf[256 + i * 4..260 + i * 4].copy_from_slice(&word.to_le_bytes());
    }
    elf
}

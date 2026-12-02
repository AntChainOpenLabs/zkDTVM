use abi::syscalls::{JUMPDEST_SCAN, MEMCPY_STREAM_IMM, MEMSET_ZERO};
use core::arch::asm;
use zkdtvm_guest::syscalls::{
    syscall_reverse_copy32, syscall_reverse_to_slot, syscall_rlp_branch_scan_u16,
    syscall_rlp_branch_scan_u32, Aligned256Slot,
};

fn call(selector: u32, dst: usize, second: usize) {
    unsafe {
        asm!(
            "ecall",
            inlateout("t0") selector => _,
            inlateout("a0") dst => _,
            inlateout("a1") second => _,
        );
    }
}

pub fn main() {
    let source: [u8; 32] = core::array::from_fn(|i| i as u8 + 1);
    let mut reversed = [0; 32];
    unsafe { syscall_reverse_copy32(reversed.as_mut_ptr(), source.as_ptr()) };
    assert_eq!(reversed, core::array::from_fn(|i| source[31 - i]));
    let mut slot = Aligned256Slot([u32::MAX; 8]);
    unsafe { syscall_reverse_to_slot(&mut slot, source.as_ptr(), 3) };
    assert_eq!(slot.0, [0x010203, 0, 0, 0, 0, 0, 0, 0]);

    let node = [0x80; 17];
    let mut short = [0; 18];
    let mut wide = [0; 18];
    assert!(unsafe { syscall_rlp_branch_scan_u16(node.as_ptr(), 0, 17, &mut short) });
    assert!(unsafe { syscall_rlp_branch_scan_u32(node.as_ptr(), 0, 17, &mut wide) });
    assert_eq!(wide, core::array::from_fn(|i| i as u32));
    assert_eq!(short.map(u32::from), wide);

    #[repr(align(4))]
    struct Code([u8; 64]);
    let mut code = Code([0; 64]);
    code.0[1] = 0x5b;
    code.0[30..36].copy_from_slice(&[0x62, 0x5b, 0x5b, 0x5b, 0x5b, 0x5b]);

    let mut bitmap = [0u32; 2];
    let descriptor = [bitmap.as_mut_ptr() as u32, code.0.len() as u32];
    call(JUMPDEST_SCAN, code.0.as_ptr() as usize, descriptor.as_ptr() as usize);
    zkdtvm_guest::io::commit_slice(&bitmap.map(u32::to_le_bytes).concat());

    let mut output = [0xcccc_ccccu32; 3];
    let dst = output.as_mut_ptr().cast::<u8>() as usize;
    let src = code.0.as_ptr() as usize;
    call(MEMCPY_STREAM_IMM | (6 << 16), dst + 1, src + 29);
    call(MEMSET_ZERO, dst + 4, 2);
    zkdtvm_guest::io::commit_slice(&output.map(u32::to_le_bytes).concat());
}

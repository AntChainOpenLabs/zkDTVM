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
            inlateout("t0") selector as usize => _,
            inlateout("a0") dst => _,
            inlateout("a1") second => _,
        );
    }
}

// Call the linked symbols even when LLVM recognizes the C memory builtins.
fn memory_symbols() {
    use core::{ffi::c_void, hint::black_box};

    type CopyFn = unsafe extern "C" fn(*mut c_void, *const c_void, usize) -> *mut c_void;
    type FillFn = unsafe extern "C" fn(*mut c_void, i32, usize) -> *mut c_void;
    extern "C" {
        fn memcpy(dst: *mut c_void, src: *const c_void, len: usize) -> *mut c_void;
        fn memmove(dst: *mut c_void, src: *const c_void, len: usize) -> *mut c_void;
        fn memset(dst: *mut c_void, value: i32, len: usize) -> *mut c_void;
    }

    const LEN: usize = 273;
    let len = black_box(LEN);
    let pattern = |i: usize| (i % 251 + 1) as u8;
    // The destination starts 277 bytes after the source, at a different offset modulo four.
    let mut storage = [0xff; 2 * LEN + 6];
    let (src, dst) = storage.split_at_mut(LEN + 3);
    for (i, byte) in src[..LEN].iter_mut().enumerate() {
        *byte = pattern(i);
    }
    let p = dst.as_mut_ptr();
    unsafe { black_box(memcpy as CopyFn)(p.add(1).cast(), src.as_ptr().cast(), len) };
    assert_eq!((dst[0], dst[LEN + 1]), (0xff, 0xff));
    for i in 0..LEN {
        assert_eq!(dst[i + 1], pattern(i));
    }

    // A forward copy would overwrite the first byte needed by the second chunk.
    unsafe { black_box(memmove as CopyFn)(p.add(2).cast(), p.add(1).cast(), len) };
    assert_eq!((dst[1], dst[LEN + 2]), (pattern(0), 0xff));
    for i in 0..LEN {
        assert_eq!(dst[i + 2], pattern(i));
    }

    unsafe { black_box(memset as FillFn)(p.add(2).cast(), 0, len) };
    assert_eq!((dst[1], dst[LEN + 2]), (pattern(0), 0xff));
    assert!(dst[2..2 + LEN].iter().all(|&byte| byte == 0));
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
    let descriptor = [bitmap.as_mut_ptr() as usize, code.0.len()];
    call(JUMPDEST_SCAN, code.0.as_ptr() as usize, descriptor.as_ptr() as usize);
    zkdtvm_guest::io::commit_slice(&bitmap.map(u32::to_le_bytes).concat());

    let mut output = [0xcccc_ccccu32; 3];
    let dst = output.as_mut_ptr().cast::<u8>() as usize;
    let src = code.0.as_ptr() as usize;
    // Direct calls encode a seven-byte copy and a two-byte fill, independent of --wrap.
    call(MEMCPY_STREAM_IMM | (6 << 16), dst + 1, src + 29);
    call(MEMSET_ZERO, dst + 4, 2);
    zkdtvm_guest::io::commit_slice(&output.map(u32::to_le_bytes).concat());

    memory_symbols();
}

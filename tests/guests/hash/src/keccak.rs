use zkdtvm_guest::syscalls::syscall_keccak_permute;

pub fn main() {
    for _ in 0..2 {
        let mut state = [1u64; 25];
        unsafe { syscall_keccak_permute(&mut state) };
    }
}

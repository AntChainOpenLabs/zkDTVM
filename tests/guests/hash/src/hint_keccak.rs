pub fn main() {
    let layout = std::alloc::Layout::from_size_align(200, 8).unwrap();
    // Fresh storage keeps the hint unmaterialized until the precompile reads it.
    let state = unsafe { std::alloc::alloc(layout) };
    if state.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    unsafe {
        zkdtvm_guest::syscalls::syscall_hint_read(state, 200);
        zkdtvm_guest::syscalls::syscall_keccak_permute(state.cast());
    }
    let output = unsafe { core::slice::from_raw_parts(state, 200) };
    zkdtvm_guest::io::commit_slice(output);
    unsafe { std::alloc::dealloc(state, layout) };
}

use crate::EMBEDDED_RESERVED_INPUT_START;
use alloc::alloc::{GlobalAlloc, Layout};
use critical_section::RawRestoreState;
use embedded_alloc::TlsfHeap as Heap;

#[global_allocator]
static HEAP: EmbeddedAlloc = EmbeddedAlloc;

/// General-purpose heap below the separately reserved input region.
pub static INNER_HEAP: Heap = Heap::empty();

struct CriticalSection;
critical_section::set_impl!(CriticalSection);

// Guest execution is single threaded, so no interrupt or concurrent allocator access can occur.
unsafe impl critical_section::Impl for CriticalSection {
    unsafe fn acquire() -> RawRestoreState {}

    unsafe fn release(_token: RawRestoreState) {}
}

/// Initialize the guest heap below the reserved input region before any allocation.
/// # Safety
/// Called exactly once by single-threaded startup, with no live allocations or concurrent access.
pub unsafe fn init() {
    extern "C" {
        // https://lld.llvm.org/ELF/linker_script.html#sections-command
        static _end: u8;
    }
    let heap_pos: usize = unsafe { (&_end) as *const u8 as usize };
    assert!(heap_pos <= EMBEDDED_RESERVED_INPUT_START);
    // The heap size that is available for the program is the total memory minus the reserved input
    // region and the heap position.
    let heap_size: usize = EMBEDDED_RESERVED_INPUT_START - heap_pos;
    unsafe { INNER_HEAP.init(heap_pos, heap_size) };
}

struct EmbeddedAlloc;

unsafe impl GlobalAlloc for EmbeddedAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        INNER_HEAP.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // The reserved input region has no owning allocations. Guard it against accidental frees.
        if (ptr as usize) >= EMBEDDED_RESERVED_INPUT_START {
            return;
        }
        INNER_HEAP.dealloc(ptr, layout)
    }
}

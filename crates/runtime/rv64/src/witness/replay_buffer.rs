use std::{mem::MaybeUninit, sync::Arc};

/// # Safety
/// Both views must cover the same exclusively owned page-locked allocation
/// throughout its lifetime. No mutation is allowed through shared references.
pub unsafe trait ReplayStorage<T>: Send + Sync + 'static {
    fn slots(&self) -> &[MaybeUninit<T>];
    fn slots_mut(&mut self) -> &mut [MaybeUninit<T>];
}

/// Keep a CPU shard writable only until replay publishes its initialized prefix.
pub struct ReplayBuffer<T: Copy + 'static> {
    storage: Option<Arc<dyn ReplayStorage<T>>>,
    heap: Vec<T>,
    len: usize,
}

impl<T: Copy + 'static> ReplayBuffer<T> {
    pub fn pinned(storage: Arc<dyn ReplayStorage<T>>) -> Self {
        Self { storage: Some(storage), heap: Vec::new(), len: 0 }
    }

    pub fn new(capacity: usize) -> Self {
        Self { storage: None, heap: Vec::with_capacity(capacity), len: 0 }
    }

    pub fn capacity(&self) -> usize {
        self.storage.as_ref().map_or(self.heap.capacity(), |s| s.slots().len())
    }

    pub fn spare_capacity_mut(&mut self) -> &mut [MaybeUninit<T>] {
        match &mut self.storage {
            Some(s) => &mut Arc::get_mut(s).expect("published CPU replay").slots_mut()[self.len..],
            None => self.heap.spare_capacity_mut(),
        }
    }

    /// # Safety
    /// The caller must initialize every slot in the published prefix.
    pub unsafe fn set_len(&mut self, len: usize) {
        assert!(len <= self.capacity());
        if self.storage.is_none() {
            unsafe { self.heap.set_len(len) };
        }
        self.len = len;
    }

    pub fn split_off(&mut self, at: usize) -> Self {
        let heap =
            if self.storage.is_some() { self[at..].to_vec() } else { self.heap.split_off(at) };
        self.len = at;
        Self { storage: None, len: heap.len(), heap }
    }

    pub fn dma_owner(&self) -> Option<Arc<dyn ReplayStorage<T>>> {
        self.storage.clone()
    }
}

impl<T: Copy + 'static> std::ops::Deref for ReplayBuffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match &self.storage {
            // set_len publishes only initialized slots. split_off can only shorten this view.
            Some(s) => unsafe { std::slice::from_raw_parts(s.slots().as_ptr().cast(), self.len) },
            None => &self.heap,
        }
    }
}

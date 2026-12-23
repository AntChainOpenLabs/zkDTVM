use std::{
    ops::Deref,
    sync::{Arc, Mutex},
};

const RETAINED_WINDOW_BUFFERS: usize = 32;

pub struct WindowWords {
    pub(super) words: Vec<u64>,
    pub(super) pool: Arc<Mutex<Vec<Vec<u64>>>>,
}

impl WindowWords {
    pub(super) fn borrow(pool: &Arc<Mutex<Vec<Vec<u64>>>>, steps: u32) -> Self {
        let words =
            pool.lock().unwrap().pop().unwrap_or_else(|| Vec::with_capacity(steps as usize));
        Self { words, pool: Arc::clone(pool) }
    }
}

impl Deref for WindowWords {
    type Target = [u64];

    fn deref(&self) -> &[u64] {
        &self.words
    }
}

impl Drop for WindowWords {
    fn drop(&mut self) {
        let mut pool = self.pool.lock().unwrap();
        if pool.len() < RETAINED_WINDOW_BUFFERS {
            self.words.clear();
            pool.push(std::mem::take(&mut self.words));
        }
    }
}

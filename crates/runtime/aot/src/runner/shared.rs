use std::{
    io,
    ops::Deref,
    sync::{Arc, Mutex},
};

use rv32::execution::HostServices;
use rv32_vm::{CapturePolicy, WindowCall, WindowEdge, WindowGuest, WindowMemory};

use crate::window::{self, WindowBoundary, WindowCounts, WINDOW_STEPS};

const RETAINED_WINDOW_BUFFERS: usize = 32;
pub struct WindowWords {
    pub(super) words: Vec<u32>,
    pub(super) pool: Arc<Mutex<Vec<Vec<u32>>>>,
}

impl WindowWords {
    pub(super) fn borrow(pool: &Arc<Mutex<Vec<Vec<u32>>>>) -> Self {
        let words =
            pool.lock().unwrap().pop().unwrap_or_else(|| Vec::with_capacity(WINDOW_STEPS as usize));
        Self { words, pool: Arc::clone(pool) }
    }
}

impl Deref for WindowWords {
    type Target = [u32];

    fn deref(&self) -> &[u32] {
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

pub struct CompletedWindow {
    pub start: WindowBoundary,
    pub end: WindowBoundary,
    pub counts: WindowCounts,
    pub old_words: WindowWords,
    pub calls: Vec<WindowCall>,
    pub precompile_words: Vec<u32>,
}

pub(super) fn boundary<M: WindowMemory, C: CapturePolicy, H: HostServices<Error = io::Error>>(
    guest: &WindowGuest<M, H, C>,
) -> WindowBoundary {
    WindowBoundary { pc: guest.pc(), step: guest.steps() as u32 + 1, registers: *guest.registers() }
}

pub(super) fn close<M, C, H>(
    guest: &mut WindowGuest<M, H, C>,
    start: WindowBoundary,
    words: &mut WindowWords,
    calls: &mut Vec<WindowCall>,
    counts: &mut WindowCounts,
    microsteps: &mut u32,
) -> CompletedWindow
where
    M: WindowMemory,
    C: CapturePolicy,
    H: HostServices<Error = io::Error>,
{
    let end = boundary(guest);
    let precompile_words = guest.take_precompiles();
    counts.cpu_rows = end.step - start.step + std::mem::take(microsteps);
    let next_words = WindowWords::borrow(&words.pool);
    CompletedWindow {
        start,
        end,
        counts: std::mem::take(counts),
        calls: std::mem::take(calls),
        precompile_words,
        old_words: std::mem::replace(words, next_words),
    }
}

pub(super) fn record_edge(
    edge: WindowEdge,
    words: &mut Vec<u32>,
    calls: &mut Vec<WindowCall>,
    counts: &mut WindowCounts,
    microsteps: &mut u32,
) {
    if let Some(word) = edge.old_word {
        words.push(word);
    }
    if let Some(address) = edge.address {
        counts.ram[(address >> 24) as usize] += 1;
    }
    if let Some(family) = window::alu_family(edge.opcode).filter(|_| !edge.destination_is_zero) {
        counts.alu[family] += 1;
    }
    if let Some(call) = edge.call {
        *microsteps += u32::from(call.header.u256_ptrs.is_some());
        calls.push(call);
    }
}

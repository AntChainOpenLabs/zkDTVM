//! Replay windows into final CPU shards and disjoint ALU/RAM spans.

use super::{HintImportRecord, Request};
use crate::{
    backend::{RamEffects, WitnessPayload},
    packet::NativeSink,
};
use aot::{
    runner::{CompletedWindow, WindowRunner, WindowWords},
    window::{
        Output, Replay, ShiftBucketWriter, ShiftTails, WindowBoundary, WindowCounts, ALU_FAMILIES,
        ALU_SHIFT, SHIFT_LANES,
    },
};
use prover_core::engine::working_set::{Payload, WorkingSet};
use rayon::prelude::*;
use rv32::{
    execution::{HostServices, RunOutcome, RunRequest},
    native_record::{AluRecord, CpuRomRecord, CpuStepRecord, KeccakPermRecord, RamEffectRecord},
    precompile_layout::CallRef,
    syscalls::SyscallCode,
};
use rv32_vm::{CallHeader, HintImportObservation, WitnessCapture};
use std::{
    collections::BTreeMap,
    io,
    mem::MaybeUninit,
    sync::{mpsc, Arc, Condvar, Mutex},
    time::Instant,
};

struct ProjectedCall {
    header: CallHeader,
    import: Option<HintImportObservation>,
    hints: Vec<u64>,
    word_offset: usize,
}

impl ProjectedCall {
    fn precompile<'a>(&self, words: &'a [u32]) -> Option<rv32_air::numeric::Event<'a>> {
        let len = self.header.words_len as usize;
        let header_only = self.header.code == SyscallCode::STORE_U32_ZEXT256;
        (len != 0 || header_only).then(|| {
            rv32_air::numeric::Event::from(CallRef::new(
                self.header,
                &words[self.word_offset..self.word_offset + len],
            ))
        })
    }
}

struct Calls {
    headers: Vec<ProjectedCall>,
    words: Vec<u32>,
    permutations: Vec<KeccakPermRecord>,
}

struct Window {
    start: WindowBoundary,
    end: WindowBoundary,
    counts: WindowCounts,
    words: WindowWords,
    calls: Vec<ProjectedCall>,
    precompile_words: Vec<u32>,
    permutations: Vec<KeccakPermRecord>,
}

const REPLAY_WINDOWS: usize = 4;

/// Bound in-progress window buffers while capture writes the next batch.
#[derive(Default)]
struct ReplayAdmission {
    live: Mutex<usize>,
    retired: Condvar,
}

struct ReplayBatch<'a>(&'a ReplayAdmission);

impl ReplayAdmission {
    fn admit(&self) -> ReplayBatch<'_> {
        let mut live = self.live.lock().unwrap();
        while *live == 8 {
            live = self.retired.wait(live).unwrap();
        }
        *live += 1;
        ReplayBatch(self)
    }
}

impl Drop for ReplayBatch<'_> {
    fn drop(&mut self) {
        *self.0.live.lock().unwrap() -= 1;
        self.0.retired.notify_one();
    }
}

struct Group {
    rows: usize,
    windows: Vec<CompletedWindow>,
    dispatch: mpsc::Sender<WindowBatch>,
}

enum WindowBatch {
    Windows(Vec<CompletedWindow>),
    End { last: bool },
}

impl Group {
    fn new(dispatch: mpsc::Sender<WindowBatch>) -> Self {
        Self { rows: 0, windows: Vec::with_capacity(REPLAY_WINDOWS), dispatch }
    }

    fn push(&mut self, window: CompletedWindow) -> Result<(), String> {
        self.rows += window.counts.cpu_rows as usize;
        self.windows.push(window);
        if self.windows.len() == REPLAY_WINDOWS {
            self.dispatch()?;
        }
        Ok(())
    }

    fn dispatch(&mut self) -> Result<(), String> {
        if self.windows.is_empty() {
            return Ok(());
        }
        let batch = std::mem::replace(&mut self.windows, Vec::with_capacity(REPLAY_WINDOWS));
        self.dispatch
            .send(WindowBatch::Windows(batch))
            .map_err(|_| "fixed-window replay stopped".into())
    }

    fn finish(mut self, last: bool) -> Result<(), String> {
        self.dispatch()?;
        self.dispatch
            .send(WindowBatch::End { last })
            .map_err(|_| "fixed-window replay stopped".into())
    }
}

struct Effects {
    calls: Vec<Calls>,
    alu: [Vec<AluRecord>; ALU_FAMILIES],
    alu_payloads: [Payload; ALU_FAMILIES],
    shift_tails: ShiftTails,
}

struct Replayed {
    ordinal: usize,
    cpu: Vec<CpuStepRecord>,
    cpu_payload: Payload,
    start: WindowBoundary,
    end: WindowBoundary,
    split: Option<(usize, WindowBoundary)>,
    effects: Vec<Effects>,
}

enum WindowEvent {
    Halted(Result<RunOutcome, String>),
    Scheduled(Result<usize, String>),
    Replayed(Result<Replayed, String>, Instant),
}

fn split<'a, T, const N: usize>(
    spans: &mut [&'a mut [MaybeUninit<T>]; N],
    sizes: [u32; N],
) -> [&'a mut [MaybeUninit<T>]; N] {
    std::array::from_fn(|i| spans[i].split_off_mut(..sizes[i] as usize).unwrap())
}

fn spare_spans<T, const N: usize>(
    rows: &mut [Vec<T>; N],
    sizes: [usize; N],
) -> [&mut [MaybeUninit<T>]; N] {
    let mut buffers = rows.each_mut().into_iter().zip(sizes);
    std::array::from_fn(|_| {
        let (buffer, rows) = buffers.next().unwrap();
        &mut buffer.spare_capacity_mut()[..rows]
    })
}

impl<W: rv32::witness::Rv32DeviceWitness> Request<'_, W> {
    fn submit_replayed(
        &mut self,
        replayed: Replayed,
        emit: &mut impl NativeSink<Witness = W>,
    ) -> Result<Vec<Effects>, String> {
        let Replayed { ordinal, mut cpu, cpu_payload, start, end, split, mut effects } = replayed;
        if let Some((rows, cut)) = split.filter(|_| self.cpu.device_program_counts().is_some()) {
            let mut tail_payload = Payload::new(self.registry.cpu.working_set.clone());
            tail_payload.ensure((cpu.len() - rows) * size_of::<CpuStepRecord>())?;
            let tail = cpu.split_off(rows);
            self.cpu.submit_window(
                ordinal,
                cpu,
                start,
                cut,
                cpu_payload,
                &mut self.demand.program,
                self.registry,
                emit,
            )?;
            self.cpu.submit_window(
                ordinal + 1,
                tail,
                cut,
                end,
                tail_payload,
                &mut self.demand.program,
                self.registry,
                emit,
            )?;
        } else {
            self.cpu.submit_window(
                ordinal,
                cpu,
                start,
                end,
                cpu_payload,
                &mut self.demand.program,
                self.registry,
                emit,
            )?;
        }
        for Calls { headers, words, permutations } in
            effects.iter_mut().flat_map(|work| std::mem::take(&mut work.calls))
        {
            let mut permutations = permutations.into_iter().peekable();
            for call in headers {
                let precompile = call.precompile(&words);
                let step = call.header.guest_step;
                self.input.push_call(call.header, call.hints.into_iter(), self.registry, emit)?;
                if let Some(import) = call.import {
                    let ram = &mut self.sorted_ram;
                    self.input.push_import(
                        &import,
                        step,
                        |word| {
                            ram.push_import(HintImportRecord {
                                addr_word: word.address >> 2,
                                import_step: step,
                                value: word.value,
                            })
                        },
                        self.registry,
                        emit,
                    )?;
                }
                if let Some(event) = precompile {
                    let perm = permutations.next_if(|record| record.step == event.step);
                    for packet in self.pools.push_admitted(event, perm, |profile, shape| {
                        emit.admits_reader(profile, &[shape])
                    })? {
                        Self::computation(self.registry, self.started, packet, emit)?;
                    }
                }
            }
        }
        Ok(effects)
    }
}

fn project_window(captured: CompletedWindow) -> Result<Window, String> {
    let CompletedWindow { start, end, mut counts, old_words, calls, precompile_words } = captured;
    let mut word_offset = 0;
    let mut permutations = Vec::new();
    let mut replay_calls = Vec::with_capacity(calls.len());
    for call in calls {
        let call = ProjectedCall {
            header: call.header,
            import: call.import,
            hints: call.hints,
            word_offset,
        };
        if let Some(event) = call.precompile(&precompile_words) {
            event.count_ram_sites(&mut counts.ram)?;
            if let Some(perm) = event.keccak_record() {
                permutations.push(perm);
            }
        }
        word_offset += call.header.words_len as usize;
        replay_calls.push(call);
    }
    assert_eq!(word_offset, precompile_words.len(), "captured precompile word count");
    Ok(Window {
        start,
        end,
        counts,
        words: old_words,
        calls: replay_calls,
        precompile_words,
        permutations,
    })
}

impl super::super::packet::Registry {
    pub(crate) fn execute_windows<H, S: NativeSink>(
        &self,
        program: &WindowRunner,
        inputs: &crate::backend::DeviceInputs<S::Witness>,
        request: RunRequest,
        host: H,
        emit: &mut S,
        started: Instant,
    ) -> Result<RunOutcome, String>
    where
        H: HostServices<Error = io::Error> + Send,
    {
        let mut owner =
            Request::new(self, inputs, request.input.iter().map(|frame| frame.len() as u64), emit)?;
        owner.started = started;
        let budget = self.cpu.working_set.clone();
        let capacity = 1usize << self.cpu.log_capacity;
        let rom = self.facts.program.rom_records.as_ref();
        let pc_base = self.facts.program.pc_base;
        let admission = &ReplayAdmission::default();
        let ((outcome, replayed_at, published_at), effects) = emit.stage_replayed_ram(|emit, ram| std::thread::scope(|scope| -> Result<_, String> {
            let (publish, events) = mpsc::channel();
            let (captured, windows) = mpsc::channel();
            let capture_events = publish.clone();
            scope.spawn(move || {
                let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut windows = 0;
                    let (outcome, halt) = program.capture::<WitnessCapture, _>(request, host, |window| {
                        windows += 1;
                        captured.send(window)
                            .map_err(|_| "fixed-window consumer stopped".to_owned())
                    })?;
                    if prover_core::diag_enabled() {
                        tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_HART_GUEST_HALT seconds={:.6} frontend=fixed-window windows={windows}",
                            halt.duration_since(started).as_secs_f64());
                    }
                    Ok(outcome)
                })).unwrap_or_else(|_| Err("fixed-window capture panicked".into()));
                let _ = capture_events.send(WindowEvent::Halted(outcome));
            });
            let work_budget = &budget;
            scope.spawn(move || {
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    let mut group: Option<Group> = None;
                    let mut ordinal = 0;
                    for window in windows {
                        let rows = window.counts.cpu_rows as usize;
                        if rows > capacity { return Err("fixed window exceeds CPU shard capacity".into()); }
                        if group.as_ref().is_some_and(|g| g.rows + rows > capacity) {
                            group.take().unwrap().finish(false)?;
                        }
                        if group.is_none() {
                            let (dispatch, windows) = mpsc::channel();
                            let publish = publish.clone();
                            let ram = ram.clone();
                            let id = ordinal;
                            scope.spawn(move || {
                                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    replay_group(windows, id, capacity, rom, pc_base, work_budget, admission)
                                })).unwrap_or_else(|_| Err("fixed-window replay panicked".into()));
                                let finished = Instant::now();
                                let result = result.and_then(|(group, effects)| {
                                    ram.send((id, effects)).map_err(|_| "RAM staging worker stopped")?;
                                    Ok(group)
                                });
                                let _ = publish.send(WindowEvent::Replayed(result, finished));
                            });
                            group = Some(Group::new(dispatch));
                            ordinal += 1;
                        }
                        group.as_mut().unwrap().push(window)?;
                    }
                    if let Some(group) = group { group.finish(true)?; }
                    Ok(ordinal)
                })).unwrap_or_else(|_| Err("fixed-window dispatch panicked".into()));
                let _ = publish.send(WindowEvent::Scheduled(result));
            });
            let mut submitted = 0;
            let mut groups = None;
            let mut outcome = None;
            let mut ready = BTreeMap::new();
            let mut replayed_at = started;
            while outcome.is_none() || groups != Some(submitted) {
                match events.recv().map_err(|_| "fixed-window workers stopped")? {
                    WindowEvent::Halted(result) => outcome = Some(result?),
                    WindowEvent::Scheduled(result) => groups = Some(result?),
                    WindowEvent::Replayed(result, finished) => {
                        let replayed = result?;
                        replayed_at = replayed_at.max(finished);
                        ready.insert(replayed.ordinal, replayed);
                        while let Some(replayed) = ready.remove(&submitted) {
                            for batch in owner.submit_replayed(replayed, emit)? {
                                owner.alu.append_window(batch.alu, batch.alu_payloads, batch.shift_tails, self, emit)?;
                            }
                            submitted += 1;
                        }
                    }
                }
            }
            Ok((outcome.unwrap(), replayed_at, Instant::now()))
        }))?;
        if prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_HART_AOT_REPLAY_READY seconds={:.6} publication_seconds={:.6} rayon_threads={}",
                replayed_at.duration_since(started).as_secs_f64(), published_at.duration_since(started).as_secs_f64(),
                rayon::current_num_threads());
        }
        owner.sorted_ram.install_window_effects(effects);
        owner.finish(emit)?;
        Ok(outcome)
    }
}

fn replay_group(
    windows: mpsc::Receiver<WindowBatch>,
    ordinal: usize,
    capacity: usize,
    rom: &[CpuRomRecord],
    pc_base: u32,
    budget: &Option<Arc<WorkingSet>>,
    admission: &ReplayAdmission,
) -> Result<(Replayed, Vec<RamEffects>), String> {
    let mut cpu_payload = Payload::new(budget.clone());
    cpu_payload.ensure(capacity * size_of::<CpuStepRecord>())?;
    let mut cpu = Vec::with_capacity(capacity);
    let mut remaining = &mut cpu.spare_capacity_mut()[..capacity];
    let mut start = None;
    let mut end = None;
    let mut last = false;
    let mut cuts = Vec::new();
    let (complete, effects) = mpsc::channel();
    let used = rayon::in_place_scope_fifo(|workers| {
        let mut used = 0;
        for (batch, message) in windows.into_iter().enumerate() {
            let windows = match message {
                WindowBatch::Windows(windows) => windows,
                WindowBatch::End { last: final_group } => {
                    last = final_group;
                    break;
                }
            };
            start.get_or_insert(windows.first().unwrap().start);
            end = Some(windows.last().unwrap().end);
            let mut rows = 0;
            for window in &windows {
                rows += window.counts.cpu_rows as usize;
                cuts.push((used + rows, window.end));
            }
            let cpu = remaining.split_off_mut(..rows).unwrap();
            used += rows;
            let complete = complete.clone();
            let batch_credit = admission.admit();
            workers.spawn_fifo(move |_| {
                let _ = complete.send((batch, replay_windows(windows, cpu, rom, pc_base, budget)));
                drop(batch_credit);
            });
        }
        used
    });
    drop(complete);
    let mut effects = effects
        .into_iter()
        .map(|(batch, result)| result.map(|result| (batch, result)))
        .collect::<Result<Vec<_>, _>>()?;
    effects.sort_unstable_by_key(|(batch, _)| *batch);
    // All disjoint CPU spans were initialized by successful replay jobs.
    unsafe { cpu.set_len(used) };
    // The final Cpu group can be split at a replay cut regardless of shard
    // parity when doing so removes at least a quarter of its padded domain
    // (at h22/h23 scale, where saved padding dominates one extra parent port).
    let padded = used.next_power_of_two();
    let start = start.unwrap();
    let end = end.unwrap();
    let split = (last && padded >= (1 << 22) && !used.is_power_of_two())
        .then(|| {
            let blocks = |rows: usize, first: WindowBoundary, last: WindowBoundary| {
                use rv32_air::cpu::{FULL_WIDTH, WIDTH};
                let width = if crate::core::full_clock_range(rows, first.step, last.step) {
                    FULL_WIDTH
                } else {
                    WIDTH
                };
                let geometry = pcs::whir::paired::CompactGeometry::CORE;
                let lanes = geometry.lanes();
                let h = rows.next_power_of_two().ilog2() as usize;
                let prefix = h.min(geometry.row_bits());
                (width << (h - prefix)).div_ceil(lanes) << (prefix + geometry.prefix_bits())
            };
            cuts.into_iter()
                .filter(|&(rows, _)| rows < used && rows >= used - rows)
                .map(|cut| (cut.0.next_power_of_two() + (used - cut.0).next_power_of_two(), cut))
                .filter(|&(split_padded, _)| split_padded <= padded - padded / 4)
                .min_by_key(|&(split_padded, (rows, at))| {
                    (split_padded, blocks(rows, start, at) + blocks(used - rows, at, end))
                })
                .map(|(_, cut)| cut)
        })
        .flatten();
    let (effects, ram) = effects.into_iter().map(|(_, effects)| effects).unzip();
    Ok((Replayed { ordinal, cpu, cpu_payload, start, end, split, effects }, ram))
}

fn replay_windows(
    windows: Vec<CompletedWindow>,
    mut cpu: &mut [MaybeUninit<CpuStepRecord>],
    rom: &[CpuRomRecord],
    pc_base: u32,
    budget: &Option<Arc<WorkingSet>>,
) -> Result<(Effects, RamEffects), String> {
    let windows = windows.into_par_iter().map(project_window).collect::<Result<Vec<_>, _>>()?;
    let ram_sizes =
        std::array::from_fn(|i| windows.iter().map(|window| window.counts.ram[i] as usize).sum());
    let mut alu_sizes =
        std::array::from_fn(|i| windows.iter().map(|window| window.counts.alu[i] as usize).sum());
    let mut ram_payload = Payload::new(budget.clone());
    ram_payload.ensure(ram_sizes.iter().sum::<usize>() * size_of::<RamEffectRecord>())?;
    let shift_count = std::mem::take(&mut alu_sizes[ALU_SHIFT]);
    let mut alu_payloads = std::array::from_fn(|_| Payload::new(budget.clone()));
    for (i, payload) in alu_payloads.iter_mut().enumerate() {
        let size =
            if i == ALU_SHIFT { shift_count / SHIFT_LANES * SHIFT_LANES } else { alu_sizes[i] };
        payload.ensure(size * size_of::<AluRecord>())?;
    }
    let mut shift = ShiftBucketWriter::new(shift_count);
    let mut all_ram = ram_sizes.map(Vec::with_capacity);
    let mut all_alu = alu_sizes.map(Vec::with_capacity);
    let mut ram = spare_spans(&mut all_ram, ram_sizes);
    let mut alu = spare_spans(&mut all_alu, alu_sizes);
    let mut calls = Vec::new();
    for window in windows {
        let cpu = cpu.split_off_mut(..window.counts.cpu_rows as usize).unwrap();
        let mut sizes = window.counts.alu;
        let shift_count = std::mem::take(&mut sizes[ALU_SHIFT]);
        let alu = split(&mut alu, sizes);
        let ram = split(&mut ram, window.counts.ram);
        let output = Output { cpu, alu, ram, shift: &mut shift, shift_count };
        let headers = window.calls.iter().map(|call| &call.header);
        Replay { start: window.start, end: window.end, old_words: &window.words }.write(
            rom,
            pc_base,
            output,
            headers,
            |index, ram| {
                if let Some(event) = window.calls[index].precompile(&window.precompile_words) {
                    event.for_each_memory_effect(|effect| {
                        let (bucket, record) = effect.compact()?;
                        ram.write(bucket, record)
                    })?;
                }
                Ok(())
            },
        )?;
        calls.push(Calls {
            headers: window.calls,
            words: window.precompile_words,
            permutations: window.permutations,
        });
    }
    // The window counts partition the span and Replay validates each write.
    for (rows, len) in all_ram.iter_mut().zip(ram_sizes) {
        unsafe { rows.set_len(len) };
    }
    for (rows, len) in all_alu.iter_mut().zip(alu_sizes) {
        unsafe { rows.set_len(len) };
    }
    let (complete, shift_tails) = shift.finish();
    all_alu[ALU_SHIFT] = complete;
    Ok((
        Effects { calls, alu: all_alu, alu_payloads, shift_tails },
        RamEffects { buckets: all_ram, payload: WitnessPayload::new(ram_payload) },
    ))
}

#[cfg(test)]
mod tests;

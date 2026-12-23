//! Fixed-window scheduling and ordered handoff to the proof pipeline.

use super::Request;
use crate::packet::{NativeSink, Sealed};
use aot::window::WindowBoundary;
use prover_core::engine::working_set::{Payload, WorkingSet};
use rv64::execution::{HostServices, RunRequest};
use rv64_vm::rv64::CapturedRun;
use std::{
    collections::BTreeMap,
    io,
    mem::MaybeUninit,
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc, Arc, Condvar, Mutex,
    },
    time::Instant,
};

pub(crate) mod wide;

const REPLAY_WINDOWS: usize = 4;

/// Bound in-progress window buffers while capture writes the next batch.
#[derive(Default)]
struct ReplayAdmission {
    live: Mutex<usize>,
    retired: Condvar,
    pending: AtomicUsize,
    peak_pending: AtomicUsize,
    diagnostics: bool,
}

struct ReplayBatch<'a>(&'a ReplayAdmission);

impl ReplayAdmission {
    fn admit(&self) -> ReplayBatch<'_> {
        const MAX_LIVE_BATCHES: usize = 8;
        let mut live = self.live.lock().unwrap();
        while *live == MAX_LIVE_BATCHES {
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

type Window = aot::runner::rv64::Captured<rv64_vm::rv64::Calls>;
use rv64::native_record::CpuStepRecord as Cpu;
use wide::{Batch, Ram};

struct Group {
    rows: usize,
    windows: Vec<Window>,
    dispatch: mpsc::SyncSender<WindowBatch>,
}

enum WindowBatch {
    Windows(Vec<Window>),
    End { last: bool },
}

impl Group {
    fn new(dispatch: mpsc::SyncSender<WindowBatch>) -> Self {
        Self { rows: 0, windows: Vec::with_capacity(REPLAY_WINDOWS), dispatch }
    }

    fn push(&mut self, window: Window) -> Result<(), String> {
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

pub(super) struct Replayed {
    ordinal: usize,
    cpu: rv64::witness::ReplayBuffer<Cpu>,
    cpu_payload: Payload,
    start: WindowBoundary,
    end: WindowBoundary,
    split: Option<(usize, WindowBoundary)>,
    effects: Vec<Batch>,
}

enum WindowEvent {
    Halted(Result<CapturedRun, String>),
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

impl super::super::packet::Registry {
    pub(crate) fn execute_windows<H, S: NativeSink>(
        &self,
        program: &aot::runner::rv64::Program,
        inputs: &crate::backend::DeviceInputs<S::Witness>,
        request: RunRequest,
        host: H,
        emit: &mut S,
        started: Instant,
    ) -> Result<CapturedRun, String>
    where
        H: HostServices<Error = io::Error> + Send,
    {
        let mut owner =
            Request::new(self, inputs, request.input.iter().map(|frame| frame.len() as u64), emit)?;
        owner.started = started;
        let budget = self.cpu.working_set.clone();

        let capacity = 1usize << self.cpu.log_capacity;
        let mut next_ordinal = 0;
        let (outcome, effects) = emit.stage_replayed_ram(|emit, ram| {
            let device_rom = owner.cpu.device.as_ref().map(|(rom, _)| rom.clone());
            dispatch(
                program,
                request,
                host,
                started,
                capacity,
                &budget,
                ram,
                |rows| match &device_rom {
                    Some(rom) => {
                        <S::Witness as rv64::witness::DeviceWitness>::replay_buffer(rom, rows)
                    }
                    None => rv64::witness::ReplayBuffer::new(rows),
                },
                |group| {
                    if owner.cpu.device.is_none() {
                        count_instructions(
                            &mut owner.demand.program,
                            owner.cpu.rom.pc_base,
                            &group.cpu,
                        )?;
                    }
                    let batches = wide::submit_cpu(&owner.cpu, group, &budget, |packet| {
                        let ordinal = packet.ordinal;
                        if ordinal != next_ordinal {
                            return Err("disconnected CPU publication".into());
                        }
                        let ordered_at = started.elapsed();
                        let rows = packet.records.len();
                        emit.submit(self, Sealed::Cpu(packet))?;
                        next_ordinal += 1;
                        if prover_core::diag_enabled() {
                            tracing::debug!(
                                target: "zkdtvm::diagnostics",
                                "CPU_DELIVERY ordinal={ordinal} rows={rows} ordered_ns={} delivered_ns={}",
                                ordered_at.as_nanos(),
                                started.elapsed().as_nanos(),
                            );
                        }
                        Ok(())
                    })?;
                    for batch in batches {
                        owner.alu.wide_high.append_span(batch.high, batch.high_payload, self, emit)?;
                        owner.alu.byte_mem.append_span(batch.byte_mem, batch.byte_payload, self, emit)?;
                        for window in batch.calls {
                            owner.input.push_window(&window.captured, self, emit)?;
                            window.facts.publish(&window.captured, &mut owner, emit)?;
                        }
                        owner.alu.append_window(
                            batch.alu,
                            batch.alu_payloads,
                            batch.tails,
                            self,
                            emit,
                        )?;
                    }
                    Ok(())
                },
            )
        })?;
        owner.sorted_ram.install_window_effects(effects);
        owner.finish(emit)?;
        Ok(outcome)
    }
}

fn count_instructions(
    counts: &mut [u32],
    pc_base: u32,
    rows: &[rv64::native_record::CpuStepRecord],
) -> Result<(), &'static str> {
    for row in rows {
        // The second row of a two-row call does not fetch another instruction.
        if row.pc_and_micro & 1 != 0 {
            continue;
        }
        let offset = row.pc_and_micro.checked_sub(pc_base).ok_or("PC below program base")?;
        if offset & 3 != 0 {
            return Err("misaligned program counter");
        }
        let count = counts.get_mut((offset / 4) as usize).ok_or("PC outside program")?;
        *count = count.checked_add(1).ok_or("program count overflow")?;
    }
    Ok(())
}

// Groups can finish replay out of order. Send their RAM effects directly
// to staging and publish CPU records in group order.
fn dispatch(
    program: &aot::runner::rv64::Program,
    request: RunRequest,
    host: impl HostServices<Error = io::Error> + Send,
    started: Instant,
    capacity: usize,
    budget: &Option<Arc<WorkingSet>>,
    ram: mpsc::Sender<(usize, Vec<Ram>)>,
    allocate: impl Fn(usize) -> rv64::witness::ReplayBuffer<Cpu> + Sync,
    mut submit: impl FnMut(Replayed) -> Result<(), String>,
) -> Result<CapturedRun, String> {
    let admission =
        &ReplayAdmission { diagnostics: prover_core::diag_enabled(), ..Default::default() };
    let allocate = &allocate;
    let (outcome, replayed_at, published_at) = std::thread::scope(|scope| -> Result<_, String> {
        let (publish, events) = mpsc::channel();
        let (captured, captured_windows) = mpsc::sync_channel(REPLAY_WINDOWS);
        let capture_events = publish.clone();
        scope.spawn(move || {
            let capture_start = started.elapsed();
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut windows = 0;
                let mut captured_at = capture_start;
                let (outcome, halt) = program.execute_with_storage(request, host, || {
                    let mut credit = Payload::new(budget.clone());
                    rv64_vm::rv64::CaptureStorage::new(move |bytes| credit.ensure(bytes))
                }, |window| {
                    windows += 1;
                    if admission.diagnostics {
                        let depth = admission.pending.fetch_add(1, Ordering::Relaxed) + 1;
                        admission.peak_pending.fetch_max(depth, Ordering::Relaxed);
                    }
                    captured.send(window)
                        .map_err(|_| "fixed-window consumer stopped".to_owned())?;
                    captured_at = started.elapsed();
                    Ok(())
                })?;
                if prover_core::diag_enabled() {
                    tracing::debug!(
                        target: "zkdtvm::diagnostics",
                        "ZKDTVM_HART_CAPTURE_START seconds={:.9}",
                        capture_start.as_secs_f64(),
                    );
                    tracing::debug!(
                        target: "zkdtvm::diagnostics",
                        "ZKDTVM_HART_CAPTURE_END seconds={:.9}",
                        captured_at.as_secs_f64(),
                    );
                    tracing::debug!(
                        target: "zkdtvm::diagnostics",
                        "ZKDTVM_HART_GUEST_HALT seconds={:.6} frontend=fixed-window windows={windows}",
                        halt.duration_since(started).as_secs_f64(),
                    );
                }
                Ok(outcome)
            })).unwrap_or_else(|_| Err("fixed-window capture panicked".into()));
            let _ = capture_events.send(WindowEvent::Halted(outcome));
        });
        let work_budget = budget;
        scope.spawn(move || {
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let mut group: Option<Group> = None;
                let mut ordinal = 0;
                for window in captured_windows {
                    let rows = window.counts.cpu_rows as usize;
                    if rows > capacity {
                        return Err("fixed window exceeds CPU shard capacity".into());
                    }
                    if group.as_ref().is_some_and(|g| g.rows + rows > capacity) {
                        group.take().unwrap().finish(false)?;
                    }
                    if group.is_none() {
                        let (dispatch, batches) = mpsc::sync_channel(1);
                        let publish = publish.clone();
                        let ram = ram.clone();
                        let group_ordinal = ordinal;
                        scope.spawn(move || {
                            let result =
                                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                    replay_group(
                                        batches,
                                        group_ordinal,
                                        capacity,
                                        allocate,
                                        program.image(),
                                        work_budget,
                                        admission,
                                    )
                                }))
                                .unwrap_or_else(|_| Err("fixed-window replay panicked".into()));
                            let finished = Instant::now();
                            let result = result.and_then(|(group, effects)| {
                                ram.send((group_ordinal, effects))
                                    .map_err(|_| "RAM staging worker stopped")?;
                                Ok(group)
                            });
                            let _ = publish.send(WindowEvent::Replayed(result, finished));
                        });
                        group = Some(Group::new(dispatch));
                        ordinal += 1;
                    }
                    group.as_mut().unwrap().push(window)?;
                }
                if let Some(group) = group {
                    group.finish(true)?;
                }
                Ok(ordinal)
            }))
            .unwrap_or_else(|_| Err("fixed-window dispatch panicked".into()));
            let _ = publish.send(WindowEvent::Scheduled(result));
        });
        let mut submitted = 0;
        let mut groups = None;
        let mut outcome = None;
        let mut ready = BTreeMap::new();
        let mut ready_peak = 0;
        let mut submit_time = std::time::Duration::ZERO;
        let mut replayed_at = started;
        let mut submitted_at = started;
        while outcome.is_none() || groups != Some(submitted) {
            match events.recv().map_err(|_| "fixed-window workers stopped")? {
                WindowEvent::Halted(result) => outcome = Some(result?),
                WindowEvent::Scheduled(result) => groups = Some(result?),
                WindowEvent::Replayed(result, finished) => {
                    let replayed = result?;
                    replayed_at = replayed_at.max(finished);
                    let out_of_order = replayed.ordinal != submitted;
                    ready.insert(replayed.ordinal, replayed);
                    if out_of_order {
                        ready_peak = ready_peak.max(ready.len());
                    }
                    while let Some(replayed) = ready.remove(&submitted) {
                        let before = admission.diagnostics.then(Instant::now);
                        submit(replayed)?;
                        submitted += 1;
                        submitted_at = Instant::now();
                        if let Some(before) = before {
                            submit_time += submitted_at.duration_since(before);
                        }
                    }
                }
            }
        }
        let published_at = Instant::now();
        if prover_core::diag_enabled() {
            tracing::debug!(
                target: "zkdtvm::diagnostics",
                "ZKDTVM_HART_BACKLOG windows_waiting_peak={} groups_reordered_peak={ready_peak} submit_seconds={:.9}",
                admission.peak_pending.load(Ordering::Relaxed),
                submit_time.as_secs_f64(),
            );
            tracing::debug!(
                target: "zkdtvm::diagnostics",
                "ZKDTVM_HART_PUBLISHED seconds={:.9} groups={submitted}",
                submitted_at.duration_since(started).as_secs_f64(),
            );
        }
        Ok((outcome.unwrap(), replayed_at, published_at))
    })?;
    if prover_core::diag_enabled() {
        tracing::debug!(
            target: "zkdtvm::diagnostics",
            "ZKDTVM_HART_AOT_REPLAY_READY seconds={:.6} publication_seconds={:.6} rayon_threads={}",
            replayed_at.duration_since(started).as_secs_f64(),
            published_at.duration_since(started).as_secs_f64(),
            rayon::current_num_threads(),
        );
    }
    Ok(outcome)
}

fn replay_group(
    windows: mpsc::Receiver<WindowBatch>,
    ordinal: usize,
    capacity: usize,
    allocate: &(impl Fn(usize) -> rv64::witness::ReplayBuffer<Cpu> + Sync),
    image: &rv64::Image,
    budget: &Option<Arc<WorkingSet>>,
    admission: &ReplayAdmission,
) -> Result<(Replayed, Vec<Ram>), String> {
    let mut cpu_payload = Payload::new(budget.clone());
    cpu_payload.ensure(capacity * size_of::<Cpu>())?;
    let mut cpu = allocate(capacity);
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
                if admission.diagnostics {
                    admission.pending.fetch_sub(windows.len(), Ordering::Relaxed);
                }
                let _ = complete.send((batch, wide::replay_windows(windows, cpu, image, budget)));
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
                let width = if crate::core::full_clock_range(rows, first.step, last.step) {
                    rv64_air::cpu::FULL_WIDTH
                } else {
                    rv64_air::cpu::WIDTH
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

#[cfg(test)]
mod program_tests {
    use super::count_instructions;
    use rv64::native_record::CpuStepRecord;

    fn row(pc_and_micro: u32) -> CpuStepRecord {
        CpuStepRecord { pc_and_micro, step: 1, lhs: 0, rhs_or_before: 0, old: 0 }
    }

    #[test]
    fn program_counts_accumulate_across_groups_without_continuations() {
        let mut counts = [0; 2];
        count_instructions(&mut counts, 64, &[row(64), row(65), row(68)]).unwrap();
        count_instructions(&mut counts, 64, &[row(64)]).unwrap();
        assert_eq!(counts, [2, 1]);
    }

    #[test]
    fn program_counts_reject_invalid_fetches_and_overflow() {
        for pc in [60, 66, 68] {
            assert!(count_instructions(&mut [0], 64, &[row(pc)]).is_err());
        }
        assert!(count_instructions(&mut [u32::MAX], 64, &[row(64)]).is_err());
    }
}

#[cfg(test)]
mod tests;

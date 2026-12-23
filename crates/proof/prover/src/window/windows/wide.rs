//! RV64 fixed-window batch writer.
use super::{spare_spans, split, Replayed};
use crate::window::precompiles::Facts;
use aot::{
    runner::rv64::Captured,
    window::{
        rv64::{Output, RamWriter, Replay, ShiftBucketWriter, ShiftTails},
        ALU_FAMILIES, ALU_SHIFT, SHIFT_LANES,
    },
};
use prover_core::engine::working_set::{Payload, WorkingSet};
use rayon::prelude::*;
use rv64::{
    native_record::CpuStepRecord as Cpu,
    witness::{AluRecord as Alu, MemoryEffect as Effect, RamRecord},
    Image,
};
use rv64_vm::rv64::{events::Cursor, Calls};
use std::{mem::MaybeUninit, sync::Arc, time::Instant};

pub(crate) type Ram = crate::backend::RamEffects;

pub(crate) struct Batch {
    pub calls: Vec<Events>,
    pub alu: [Vec<Alu>; ALU_FAMILIES],
    pub alu_payloads: [Payload; ALU_FAMILIES],
    pub tails: ShiftTails,
    pub high: Vec<u64>,
    pub high_payload: Payload,
    pub byte_mem: Vec<[u64; 4]>,
    pub byte_payload: Payload,
}

pub(crate) struct Events {
    pub captured: Calls,
    pub facts: Facts,
}

fn write(
    cursor: &mut Cursor,
    calls: &Calls,
    index: usize,
    ram: &mut RamWriter<'_>,
) -> Result<(), &'static str> {
    let h = &calls.headers[index];
    if h.args[0] & 7 != 4
        || rv64::syscalls::SyscallCode::try_from_u32(h.selector)
            != Some(rv64::syscalls::SyscallCode::JUMPDEST_SCAN)
    {
        return cursor.visit(calls, h, |effect| ram.write(effect));
    }
    // Adjacent 32-byte code chunks share a cell. For a stable sort on
    // address and step, emit its site 2 read before its site 6 read.
    let mut pending: Option<Effect> = None;
    cursor.visit(calls, h, |effect| {
        if let Some(last) = pending.take() {
            if effect.site == 2 && effect.address == last.address {
                if effect.before != last.before {
                    return Err("inconsistent jumpdest boundary");
                }
                ram.write(effect)?;
                return ram.write(last);
            }
            ram.write(last)?;
        }
        if effect.site == 6 {
            pending = Some(effect);
            Ok(())
        } else {
            ram.write(effect)
        }
    })?;
    if let Some(last) = pending {
        ram.write(last)?;
    }
    Ok(())
}

pub(super) fn replay_windows(
    windows: Vec<Captured<Calls>>,
    mut cpu: &mut [MaybeUninit<Cpu>],
    image: &Image,
    budget: &Option<Arc<WorkingSet>>,
) -> Result<(Batch, Ram), String> {
    let measure = prover_core::diag_enabled().then(Instant::now);
    let windows = windows
        .into_par_iter()
        .map(|mut w| {
            let facts = Facts::project(&w.calls, &mut w.counts, budget)?;
            Ok((w, facts))
        })
        .collect::<Result<Vec<_>, &'static str>>()?;
    let projected = measure.map(|_| Instant::now());
    let ram_sizes =
        std::array::from_fn(|i| windows.iter().map(|(w, _)| w.counts.ram[i] as usize).sum());
    let mut alu_sizes =
        std::array::from_fn(|i| windows.iter().map(|(w, _)| w.counts.alu[i] as usize).sum());
    let mut payload = Payload::new(budget.clone());
    payload.ensure(ram_sizes.iter().sum::<usize>() * size_of::<RamRecord>())?;
    let shifts = std::mem::take(&mut alu_sizes[ALU_SHIFT]);
    let mut alu_payloads = std::array::from_fn(|_| Payload::new(budget.clone()));
    for (i, lease) in alu_payloads.iter_mut().enumerate() {
        let records =
            if i == ALU_SHIFT { shifts / SHIFT_LANES * SHIFT_LANES } else { alu_sizes[i] };
        let tails = if i == ALU_SHIFT { size_of::<ShiftTails>() } else { 0 };
        lease.ensure(records * size_of::<Alu>() + tails)?;
    }
    let mut shift = ShiftBucketWriter::new(shifts);
    let mut buckets = ram_sizes.map(Vec::with_capacity);
    let mut all_alu = alu_sizes.map(Vec::with_capacity);
    let mut ram = spare_spans(&mut buckets, ram_sizes);
    let mut alu = spare_spans(&mut all_alu, alu_sizes);
    let mut byte_payload = Payload::new(budget.clone());
    let mut byte_mem = Vec::new();
    let mut high_payload = Payload::new(budget.clone());
    high_payload.ensure(cpu.len() * size_of::<u64>())?;
    let mut high = Vec::with_capacity(cpu.len());
    let mut calls = Vec::with_capacity(windows.len());
    let allocated = measure.map(|_| Instant::now());
    for (w, facts) in windows {
        let mut cursor = Cursor::default();
        let span = cpu
            .split_off_mut(..w.counts.cpu_rows as usize)
            .ok_or("RV64 CPU batch exceeds shard")?;
        let mut sizes = w.counts.alu;
        let shift_count = std::mem::take(&mut sizes[ALU_SHIFT]);
        let output = Output {
            cpu: span,
            alu: split(&mut alu, sizes),
            ram: split(&mut ram, w.counts.ram),
            shift: &mut shift,
            shift_count,
        };
        Replay { start: w.start, end: w.end, old_words: &w.old_words }.write_collect(
            image,
            output,
            &w.calls,
            |index, _, writer| write(&mut cursor, &w.calls, index, writer),
            |step, upper| high.push(u64::from(step) | (u64::from(upper) << 32)),
            |event| {
                // Both full and ordinary CPU rows forward these records.
                if byte_mem.len() == byte_mem.capacity() {
                    let n = (byte_mem.len() * 2).max(32768);
                    byte_payload
                        .ensure(n * size_of::<[u64; 4]>())
                        .map_err(|_| "ByteMem working set")?;
                    byte_mem
                        .try_reserve_exact(n - byte_mem.len())
                        .map_err(|_| "ByteMem allocation")?;
                }
                byte_mem.push(event);
                Ok(())
            },
        )?;
        cursor.finish(&w.calls)?;
        calls.push(Events { captured: w.calls, facts });
    }
    if !cpu.is_empty() {
        return Err("RV64 unfilled CPU batch".into());
    }
    // Replay checks exact exhaustion of every disjoint span before returning.
    for (v, n) in buckets.iter_mut().zip(ram_sizes) {
        unsafe { v.set_len(n) };
    }
    for (v, n) in all_alu.iter_mut().zip(alu_sizes) {
        unsafe { v.set_len(n) };
    }
    let (complete, tails) = shift.finish();
    all_alu[ALU_SHIFT] = complete;
    if let (Some(t), Some(p)) = (measure, projected) {
        tracing::debug!(target:"zkdtvm::diagnostics","ZKDTVM_REPLAY_BATCH projection_ns={} fill_ns={} allocate_ns={} ram_events={} alu_records={}",
            p.duration_since(t).as_nanos(), p.elapsed().as_nanos(),
            allocated.unwrap().duration_since(p).as_nanos(), ram_sizes.iter().sum::<usize>(),
            alu_sizes.iter().sum::<usize>() + shifts);
    }
    Ok((
        Batch {
            calls,
            alu: all_alu,
            alu_payloads,
            tails,
            high,
            high_payload,
            byte_mem,
            byte_payload,
        },
        Ram { buckets, payload: crate::backend::WitnessPayload::new(payload) },
    ))
}

pub(super) fn submit_cpu<W: rv64::witness::DeviceWitness>(
    builder: &crate::core::CpuBuilder<W>,
    replayed: Replayed,
    budget: &Option<Arc<WorkingSet>>,
    mut emit: impl FnMut(crate::core::CpuPacket<W>) -> Result<(), String>,
) -> Result<Vec<Batch>, String> {
    let Replayed { ordinal, mut cpu, cpu_payload, start, end, split, mut effects } = replayed;
    // Last-group splitting occurs after replay. Use the actual eligibility of
    // each half, including U256 continuations, before assigning any events.
    let full = crate::core::full_clock_range;
    let (left, right, boundary) = if let Some((rows, cut)) = &split {
        (full(*rows, start.step, cut.step), full(cpu.len() - *rows, cut.step, end.step), cut.step)
    } else {
        (full(cpu.len(), start.step, end.step), false, end.step)
    };
    for batch in &mut effects {
        if !left || !right {
            let k = batch.high.partition_point(|event| (*event as u32) < boundary);
            match (left, right) {
                (true, false) => batch.high.truncate(k),
                (false, true) => {
                    batch.high.drain(..k);
                }
                (false, false) => batch.high.clear(),
                _ => unreachable!(),
            }
        }
    }
    if let Some((rows, cut)) = split {
        let mut tail_payload = Payload::new(budget.clone());
        tail_payload.ensure((cpu.len() - rows) * size_of::<Cpu>())?;
        let tail = cpu.split_off(rows);
        emit(builder.submit_window(ordinal, cpu, start, cut, cpu_payload)?)?;
        emit(builder.submit_window(ordinal + 1, tail, cut, end, tail_payload)?)?;
    } else {
        emit(builder.submit_window(ordinal, cpu, start, end, cpu_payload)?)?;
    }
    Ok(effects)
}

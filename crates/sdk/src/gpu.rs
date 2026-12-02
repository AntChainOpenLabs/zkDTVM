use std::{
    collections::BTreeMap,
    sync::{mpsc, Arc},
    thread,
    time::Instant,
};

use cuda_backend::device::Device;
use prover::application::ApplicationProver;
use prover_core::engine::working_set::WorkingSet;
use rv32::{execution::RunPolicy, Image};
use rv32_vm::ExecutionConfig;

use crate::{
    config::ExecutionLimits, host::seal_receipt, CpuConfig, CudaPhaseError, GpuConfig, OutputHash,
    ProveError, ProverError, Receipt, SealKey,
};

pub(crate) struct Worker {
    commands: Option<mpsc::Sender<Command>>,
    thread: Option<thread::JoinHandle<()>>,
}

pub(crate) struct Slot {
    worker: Arc<Worker>,
    id: u64,
}

enum Command {
    Prepare {
        elf: Vec<u8>,
        elf_sha256: [u8; 32],
        output_hash: OutputHash,
        reply: mpsc::SyncSender<Result<(u64, SealKey), String>>,
    },
    Prove {
        id: u64,
        stdin: Vec<Vec<u8>>,
        started: Instant,
        reply: mpsc::SyncSender<Result<Receipt, ProveError>>,
    },
    Release(u64),
}

impl Worker {
    pub(crate) fn new(config: GpuConfig) -> Result<Self, ProveError> {
        let devices = match config.devices.as_slice() {
            [first] => (*first, None),
            [first, second] if first != second => (*first, Some(*second)),
            _ => {
                return Err(ProveError::InvalidConfig(
                    "CUDA requires one or two distinct devices".into(),
                ))
            }
        };
        let budget = config
            .host_memory_gb
            .unwrap_or_else(|| CpuConfig::default().memory_gb())
            .checked_mul(1 << 30)
            .filter(|&n| n != 0)
            .ok_or_else(|| {
                ProveError::InvalidConfig("CUDA host memory budget is unavailable".into())
            })?;
        let limits = config.limits;
        let (commands, receiver) = mpsc::channel();
        let (init, initialized) = mpsc::sync_channel(1);
        let thread = thread::Builder::new()
            .name("zkdtvm-cuda".into())
            .spawn(move || run(receiver, init, devices, budget, limits))
            .map_err(|error| ProveError::Prepare(error.to_string()))?;
        let worker = Self { commands: Some(commands), thread: Some(thread) };
        initialized
            .recv()
            .map_err(|error| ProveError::Prepare(error.to_string()))?
            .map_err(|error| ProveError::Prepare(error.into()))?;
        Ok(worker)
    }

    pub(crate) fn prepare(
        self: &Arc<Self>,
        elf: &[u8],
        elf_sha256: [u8; 32],
        output_hash: OutputHash,
    ) -> Result<(SealKey, Arc<Slot>), ProveError> {
        let (reply, response) = mpsc::sync_channel(1);
        self.send(Command::Prepare { elf: elf.to_vec(), elf_sha256, output_hash, reply })
            .map_err(|error| ProveError::Prepare(error.into()))?;
        let (id, key) = response
            .recv()
            .map_err(|error| ProveError::Prepare(error.to_string()))?
            .map_err(ProveError::Prepare)?;
        Ok((key, Arc::new(Slot { worker: Arc::clone(self), id })))
    }

    fn send(&self, command: Command) -> Result<(), &'static str> {
        self.commands
            .as_ref()
            .expect("live CUDA worker sender")
            .send(command)
            .map_err(|_| "CUDA worker has stopped")
    }
}

impl Slot {
    pub(crate) fn prove(
        &self,
        stdin: Vec<Vec<u8>>,
        started: Instant,
    ) -> Result<Receipt, ProveError> {
        let (reply, response) = mpsc::sync_channel(1);
        self.worker
            .send(Command::Prove { id: self.id, stdin, started, reply })
            .map_err(|_| ProverError::WorkerUnavailable)?;
        response.recv().map_err(|_| ProverError::WorkerStopped)?
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let _ = self.worker.send(Command::Release(self.id));
    }
}

impl Drop for Worker {
    fn drop(&mut self) {
        drop(self.commands.take());
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

fn run(
    commands: mpsc::Receiver<Command>,
    initialized: mpsc::SyncSender<Result<(), &'static str>>,
    devices: (usize, Option<usize>),
    budget: usize,
    limits: ExecutionLimits,
) {
    let host = WorkingSet::new(budget);
    let opened = match devices {
        (first, Some(second)) => Device::pair(first, second, host.clone()),
        (first, None) => Device::new(first, host.clone()),
    };
    let device = match opened {
        Ok(device) => device,
        Err(error) => {
            let _ = initialized.send(Err(error));
            return;
        }
    };
    if initialized.send(Ok(())).is_err() {
        return;
    }

    let mut apps = BTreeMap::new();
    let mut next_id = 0u64;
    while let Ok(command) = commands.recv() {
        match command {
            Command::Prepare { elf, elf_sha256, output_hash, reply } => {
                let result = (|| {
                    let image = Image::from_elf_bytes_with_max_words(&elf, limits.max_elf_words)
                        .map_err(|err| err.to_string())?;
                    let app = ApplicationProver::prepare_on_with_output_hash(
                        device.clone(),
                        Arc::new(image),
                        elf_sha256,
                        &host,
                        output_hash,
                    )?;
                    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                    let app = {
                        let mut app = app;
                        app.prepare_fixed_windows()?;
                        app
                    };
                    let key = app.seal_key();
                    let id = next_id;
                    next_id = next_id.checked_add(1).ok_or("CUDA application slot overflow")?;
                    apps.insert(id, app);
                    Ok((id, key))
                })();
                if let Err(mpsc::SendError(Ok((id, _)))) = reply.send(result) {
                    apps.remove(&id);
                }
            }
            Command::Prove { id, stdin, started, reply } => {
                let result = (|| {
                    let app = &apps[&id];
                    device
                        .begin_request()
                        .map_err(|source| CudaPhaseError::new("begin request", source))?;
                    let context = ExecutionConfig {
                        max_write_bytes: limits.max_write_bytes,
                        remaining_write_bytes: limits.total_write_bytes,
                    };
                    let policy = RunPolicy { max_cycles: limits.max_cycles };
                    let output = app.prove_seal_from(stdin, context, policy, started).map_err(
                        |message| match device.take_runtime_error() {
                            Some(source) => {
                                ProveError::Cuda(CudaPhaseError::new("proof generation", source))
                            }
                            None => ProveError::Prove(ProverError::Generation(message)),
                        },
                    )?;
                    device.report_pair(started).map_err(ProverError::Resources)?;
                    if prover_core::diag_enabled() {
                        let (live, peak) = host.snapshot();
                        let gpu = device.usage().map_err(ProverError::Resources)?;
                        tracing::debug!(
                            host_live = live,
                            host_peak = peak,
                            cuda_used = gpu.used,
                            cuda_reserved = gpu.reserved,
                            cuda_used_peak = gpu.peak_used,
                            cuda_reserved_peak = gpu.peak_reserved,
                            "CUDA proving resources"
                        );
                    }
                    seal_receipt(app.seal_key(), output)
                })();
                let _ = reply.send(result);
            }
            Command::Release(id) => {
                apps.remove(&id);
            }
        }
    }
}

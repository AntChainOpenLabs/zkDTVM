use std::{fmt, sync::Arc, time::Instant};

use prover::{
    pipeline::{CpuApplication, Output},
    proof::SealProof,
};
use rv64::execution::{HostServices, RunPolicy, RunRequest};
use rv64_vm::{rv64::run_with_host, ExecutionConfig, Image, RunReport};

use crate::{
    config::ExecutionLimits, CpuConfig, ExecutionError, Input, OutputHash, ProveError, ProverError,
    Receipt, SealKey,
};

/// Result of executing a guest without constructing a proof.
#[derive(Clone, Debug)]
pub struct ExecutionReport {
    /// Executed instructions including HALT. This runtime count is unauthenticated.
    pub cycles: u64,
    /// Zero on success. Nonzero HALT returns an execution error.
    pub exit_code: u32,
    /// Bytes written to the program's public output.
    pub public_output: Vec<u8>,
    /// Digest committed by the guest. Compare it to the agreed hash of `public_output`.
    pub committed_digest: [u8; 32],
    /// Interpreter counters grouped by decoded opcode, so ADD includes ADDI,
    /// LUI and basic FENCE. Memory counts final 8-byte RAM cells, including
    /// preloaded cells and imports.
    pub profile: RunReport,
}

/// Interpret an RV64IM ELF and send guest diagnostics to debug-level tracing.
///
/// This uses the default run policy and ELF limits. The machine allows at most
/// 4,294,967,294 instructions including HALT. For stricter instruction, ELF or
/// I/O limits, constrain standalone runs externally or configure a CPU or CUDA
/// prover with `with_cycle_limit`, `with_max_elf_words` and `with_io_limits`.
/// The interpreter reports the guest commitment without choosing a hash.
pub fn execute(elf: &[u8], input: Input) -> Result<ExecutionReport, ProveError> {
    execute_with_host(elf, input, ExecutionConfig::default())
}

/// Interpret with the same limits as [`execute`] and send guest diagnostics to
/// this writer. Both guest streams share one channel. Complete lines are sent
/// during execution and a final fragment at HALT, including nonzero HALT.
/// The guest must flush buffered stdout to deliver text without a newline.
/// Public bytes remain separate in the report.
pub fn execute_with_debug(
    elf: &[u8],
    input: Input,
    writer: impl std::io::Write,
) -> Result<ExecutionReport, ProveError> {
    struct DebugOutput<W>(W);

    impl<W: std::io::Write> HostServices for DebugOutput<W> {
        type Error = std::io::Error;

        fn write_stdout(&mut self, bytes: &[u8]) -> std::io::Result<()> {
            self.0.write_all(bytes)
        }

        fn write_stderr(&mut self, bytes: &[u8]) -> std::io::Result<()> {
            self.0.write_all(bytes)
        }
    }

    execute_with_host(elf, input, DebugOutput(writer))
}

fn execute_with_host(
    elf: &[u8],
    input: Input,
    host: impl HostServices<Error = std::io::Error>,
) -> Result<ExecutionReport, ProveError> {
    let request = RunRequest { input: input.frames, policy: RunPolicy::default() };
    let (image, cells) = Image::from_rv64_elf_bytes(elf, CpuConfig::default().limits.max_elf_words)
        .map_err(ExecutionError::from)?;
    let (outcome, profile) =
        run_with_host(&image, &cells, request, host).map_err(ExecutionError::from)?;
    Ok(ExecutionReport {
        cycles: outcome.cycles,
        exit_code: outcome.status.exit_code,
        committed_digest: outcome.committed_digest_bytes(),
        public_output: outcome.public_output,
        profile,
    })
}

/// Derive the trusted application key from the ELF and the output digest algorithm.
pub fn derive_seal_key(elf: &[u8], output_hash: OutputHash) -> Result<SealKey, ProveError> {
    let (image, cells) = Image::from_rv64_elf_bytes(elf, CpuConfig::default().limits.max_elf_words)
        .map_err(|err| ProveError::Prepare(err.to_string()))?;
    prover::application::derive_seal_key(
        (Arc::new(image), cells.into()),
        OutputHash::Sha256.digest(elf),
        output_hash,
    )
    .map_err(ProveError::Prepare)
}

/// Reusable local proving resources.
#[derive(Clone)]
pub struct Prover {
    backend: Backend,
}

#[derive(Clone)]
enum Backend {
    Cpu(CpuConfig),
    #[cfg(feature = "cuda")]
    Cuda(Arc<crate::gpu::Worker>),
}

impl fmt::Debug for Prover {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.backend {
            Backend::Cpu(config) => f.debug_tuple("Prover::Cpu").field(config).finish(),
            #[cfg(feature = "cuda")]
            Backend::Cuda(_) => f.debug_struct("Prover::Cuda").finish_non_exhaustive(),
        }
    }
}

impl Prover {
    /// Configure a CPU prover and its per-request execution limits.
    pub fn cpu(config: CpuConfig) -> Result<Self, ProveError> {
        Ok(Self { backend: Backend::Cpu(config) })
    }

    /// Start a CUDA worker on the devices selected by the configuration.
    #[cfg(feature = "cuda")]
    pub fn cuda(config: crate::GpuConfig) -> Result<Self, ProveError> {
        Ok(Self { backend: Backend::Cuda(Arc::new(crate::gpu::Worker::new(config)?)) })
    }

    /// Prepare an ELF for repeated proofs with the selected public-output hash.
    pub fn prepare(&self, elf: &[u8], output_hash: OutputHash) -> Result<App, ProveError> {
        let elf_sha256 = OutputHash::Sha256.digest(elf);
        let (key, prepared) = match &self.backend {
            Backend::Cpu(config) => {
                let (image, cells) = Image::from_rv64_elf_bytes(elf, config.limits.max_elf_words)
                    .map_err(|err| ProveError::Prepare(err.to_string()))?;
                let pk = CpuApplication::prepare_with_output_hash(
                    (Arc::new(image), cells.into()),
                    elf_sha256,
                    config.try_memory_gb()?,
                    output_hash,
                )
                .map_err(ProveError::Prepare)?;
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                let pk = {
                    let mut pk = pk;
                    pk.prepare_fixed_windows().map_err(ProveError::Prepare)?;
                    pk
                };
                let key = pk.seal_key();
                (key, Prepared::Cpu { pk: Arc::new(pk), limits: config.limits.clone() })
            }
            #[cfg(feature = "cuda")]
            Backend::Cuda(worker) => {
                let (key, slot) = worker.prepare(elf, elf_sha256, output_hash)?;
                (key, Prepared::Cuda(slot))
            }
        };
        Ok(App { key, elf_sha256, prepared })
    }
}

/// Prepared application identity and request-independent proving material.
#[derive(Clone)]
pub struct App {
    key: SealKey,
    elf_sha256: [u8; 32],
    prepared: Prepared,
}

#[derive(Clone)]
enum Prepared {
    Cpu {
        pk: Arc<CpuApplication>,
        limits: ExecutionLimits,
    },
    #[cfg(feature = "cuda")]
    Cuda(Arc<crate::gpu::Slot>),
}

impl fmt::Debug for App {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("App")
            .field("seal_key", &self.key)
            .field("elf_sha256", &self.elf_sha256)
            .finish_non_exhaustive()
    }
}

impl App {
    /// Return the verifier key for this application and output hash.
    pub fn seal_key(&self) -> SealKey {
        self.key
    }
    /// Return the SHA-256 digest of the original ELF file.
    pub fn elf_sha256(&self) -> [u8; 32] {
        self.elf_sha256
    }

    /// Execute one request and construct its Seal receipt.
    pub fn prove(&self, input: Input) -> Result<Receipt, ProveError> {
        let started = Instant::now();
        let stdin = input.frames;
        match &self.prepared {
            Prepared::Cpu { pk, limits } => {
                let (context, policy) = limits.request();
                let result = pk
                    .prove_seal_from(stdin, context, policy, started)
                    .map_err(ProverError::Generation)?;
                seal_receipt(self.key, result)
            }
            #[cfg(feature = "cuda")]
            Prepared::Cuda(slot) => slot.prove(stdin, started),
        }
    }
}

pub(crate) fn seal_receipt(key: SealKey, output: Output<SealProof>) -> Result<Receipt, ProveError> {
    Receipt::from_parts(key, output.proof.into_bytes(), output.public_values, output.cycles)
        .map_err(Into::into)
}

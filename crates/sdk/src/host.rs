use std::{fmt, sync::Arc, time::Instant};

use prover::{
    pipeline::{CpuApplication, Output},
    proof::SealProof,
};
use rv32::execution::{RunPolicy, RunRequest};
use rv32_vm::{ExecutionConfig, FastInterpreter, Image};

use crate::{
    CpuConfig, ExecutionError, Input, OutputHash, ProveError, ProverError, Receipt, SealKey,
};

/// Result of executing a guest without constructing a proof.
#[derive(Clone, Debug)]
pub struct ExecutionReport {
    /// Guest instruction count reported by the interpreter.
    pub cycles: u64,
    /// Exit code supplied by the guest.
    pub exit_code: u32,
    /// Bytes written to the program's public output.
    pub public_output: Vec<u8>,
    /// Interpreter counters, including syscall counts.
    pub profile: rv32_vm::RunReport,
}

/// Execute an RV32IM ELF with the interpreter's default policy.
pub fn execute(elf: &[u8], input: Input) -> Result<ExecutionReport, ProveError> {
    let image = Image::from_elf_bytes(elf).map_err(ExecutionError::from)?;
    let request = RunRequest { input: input.frames, policy: RunPolicy::default() };
    let session = FastInterpreter::new(image, request, ExecutionConfig::default());
    let (outcome, profile) = session.run().map_err(ExecutionError::from)?;
    Ok(ExecutionReport {
        cycles: outcome.cycles,
        exit_code: outcome.status.exit_code,
        public_output: outcome.public_output,
        profile,
    })
}

/// Derive the trusted application key from the ELF and the output digest algorithm.
pub fn derive_seal_key(elf: &[u8], output_hash: OutputHash) -> Result<SealKey, ProveError> {
    let image =
        Image::from_elf_bytes_with_max_words(elf, CpuConfig::default().limits.max_elf_words)
            .map_err(|err| ProveError::Prepare(err.to_string()))?;
    prover::application::derive_seal_key(image, OutputHash::Sha256.digest(elf), output_hash)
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
                let image = Image::from_elf_bytes_with_max_words(elf, config.limits.max_elf_words)
                    .map_err(|err| ProveError::Prepare(err.to_string()))?;
                let pk = CpuApplication::prepare_with_output_hash(
                    Arc::new(image),
                    elf_sha256,
                    config.memory_gb(),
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
                (key, Prepared::Cpu { pk: Arc::new(pk), config: config.clone() })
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
        config: CpuConfig,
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
            Prepared::Cpu { pk, config } => {
                let context = ExecutionConfig {
                    max_write_bytes: config.limits.max_write_bytes,
                    remaining_write_bytes: config.limits.total_write_bytes,
                };
                let policy = RunPolicy { max_cycles: config.limits.max_cycles };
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

//! The application couples the generic proof backend to its RV32 witness writers.
use prover_core::{
    engine::{
        backend::{CoreBackend as ProofBackend, Cpu},
        raw::BackendTrace,
        working_set::Payload,
    },
    protocol::Val,
};
use rv32::witness::{self, Rv32CoreBackend, Rv32DeviceWitness};

/// Keeps the host allocation charged until the witness writer consumes it.
pub struct WitnessPayload {
    _storage: Payload,
}

impl WitnessPayload {
    pub(crate) fn new(storage: Payload) -> Self {
        Self { _storage: storage }
    }
}

pub(crate) type AluSpan = witness::AluSpan<WitnessPayload>;
pub(crate) type RamEffects = witness::RamEffects<WitnessPayload>;
pub(crate) type RamReplay = witness::RamReplay<WitnessPayload>;
pub(crate) type RamInput<W> =
    witness::RamInput<WitnessPayload, <W as Rv32DeviceWitness>::RamBatches>;

pub(crate) struct DeviceInputs<W: Rv32DeviceWitness> {
    pub rom: Option<W::CpuRom>,
    pub image: Option<W::RamImage>,
}

pub struct HostWitness;

impl Rv32DeviceWitness for HostWitness {
    type CpuRom = ();
    type ProgramCounts = ();
    type ImageCounts = ();
    type ByteCounts = ();
    type RamImage = ();
    type RamBatches = ();
    type RamSource = ();
}

impl Rv32CoreBackend<Val, BackendTrace<std::convert::Infallible>, WitnessPayload> for Cpu {
    type Witness = HostWitness;
}

pub trait CoreBackend:
    ProofBackend + Rv32CoreBackend<Val, BackendTrace<Self::Resident>, WitnessPayload>
{
}
impl<B: ProofBackend + Rv32CoreBackend<Val, BackendTrace<B::Resident>, WitnessPayload>> CoreBackend
    for B
{
}

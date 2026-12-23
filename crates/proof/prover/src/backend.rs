//! Shared backend interface for proof generation and RV64 witness writing.

use prover_core::{
    engine::{
        backend::{CoreBackend as ProofBackend, Cpu},
        raw::BackendTrace,
        working_set::Payload,
    },
    protocol::Val,
};
use rv64::witness::{self, DeviceWitness, MachineBackend};
use std::convert::Infallible;

/// Keeps the host allocation charged until the witness writer consumes it.
pub struct WitnessPayload {
    _storage: Payload,
}

impl WitnessPayload {
    pub(crate) fn new(storage: Payload) -> Self {
        Self { _storage: storage }
    }
}

pub(crate) type AluSpan = witness::AluSpan<WitnessPayload, witness::AluRecord>;
pub(crate) type RamEffects = witness::RamEffects<WitnessPayload>;
pub(crate) type RamReplay = witness::RamReplay<WitnessPayload>;
pub(crate) type RamInput<W> = witness::RamInput<WitnessPayload, <W as DeviceWitness>::RamBatches>;

pub(crate) struct DeviceInputs<W: DeviceWitness> {
    pub rom: Option<W::CpuRom>,
    pub image: Option<W::RamImage>,
}

pub struct HostWitness;

impl DeviceWitness for HostWitness {
    type CpuRom = ();
    type ProgramCounts = ();
    type ImageCounts = ();
    type ByteCounts = ();
    type RamImage = ();
    type RamBatches = ();
    type RamSource = ();
}

impl MachineBackend<Val, BackendTrace<Infallible>, WitnessPayload> for Cpu {
    type Witness = HostWitness;
}

pub trait CoreBackend:
    ProofBackend + MachineBackend<Val, BackendTrace<Self::Resident>, WitnessPayload>
{
}

impl<B> CoreBackend for B where
    B: ProofBackend + MachineBackend<Val, BackendTrace<B::Resident>, WitnessPayload>
{
}

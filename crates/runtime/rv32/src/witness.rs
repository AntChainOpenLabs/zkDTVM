//! RV32 witness geometry and device writers shared by the runtime, prover, and CUDA.
use std::sync::Arc;

pub use crate::native_record::{
    AluRecord, CpuRomRecord, CpuStepRecord, DivRem256Record, Fixed256Record, HintImportRecord,
    KeccakPermRecord, RamCutRecord, RamEffectRecord, RamImageEntry, RAM_BUCKETS,
};

pub trait Rv32DeviceWitness: Send + Sync + 'static {
    type CpuRom: Clone + Send + Sync;
    type ProgramCounts: Clone + Send + Sync;
    type ImageCounts: Clone + Send + Sync;
    type ByteCounts: Clone + Send + Sync;
    type RamImage: Clone + Send + Sync;
    type RamBatches: Clone + Send + Sync;
    type RamSource: Clone + Send + Sync;
}
pub const NATIVE_BYTE_BINS: usize = crate::byte::NUM_BYTE_OPS << 16;

#[derive(Clone, Copy)]
#[repr(C)]
pub struct RamCut {
    pub end: RamCutRecord,
    pub segment: u32,
    pub effect: u32,
}

pub struct RamPlan<W: Rv32DeviceWitness> {
    pub source: W::RamSource,
    pub access: RamStream,
    pub origin: RamStream,
    pub image_used: W::ImageCounts,
}

pub struct RamStream {
    /// The exclusive event offset and the authenticated state at each cut.
    pub cuts: Vec<(usize, RamCut)>,
}

impl RamStream {
    pub fn events(&self) -> usize {
        self.cuts.last().map_or(0, |&(end, _)| end)
    }
}

pub struct RamEffects<P> {
    pub buckets: [Vec<RamEffectRecord>; RAM_BUCKETS],
    pub payload: P,
}

pub type RamReplay<P> = (usize, Vec<RamEffects<P>>);

pub enum RamInput<P, Batches> {
    Host(Vec<RamEffects<P>>),
    Device { batches: Batches, events: usize },
}

impl<P, Batches> RamInput<P, Batches> {
    pub fn collect(replayed: std::sync::mpsc::Receiver<RamReplay<P>>) -> Self {
        let mut groups = replayed.into_iter().collect::<Vec<_>>();
        groups.sort_unstable_by_key(|(ordinal, _)| *ordinal);
        Self::Host(groups.into_iter().flat_map(|(_, groups)| groups).collect())
    }
}

pub struct AluRecords<P> {
    pub records: Vec<AluRecord>,
    pub payload: Option<Arc<P>>,
}

pub struct AluSpan<P> {
    pub source: Arc<AluRecords<P>>,
    pub range: std::ops::Range<usize>,
}

impl<P> AluSpan<P> {
    pub fn records(&self) -> &[AluRecord] {
        &self.source.records[self.range.clone()]
    }
}

#[derive(Clone, Copy)]
#[repr(C)]
pub struct CpuWitnessSpec {
    pub pc_base: u32,
    pub end_pc: u32,
    pub first_step: u32,
    pub end_step: u32,
    pub u256_code: u32,
    pub full: u32,
}

#[derive(Clone, Copy)]
#[repr(u32)]
pub enum AluWitness {
    Bitwise,
    Shift,
    Mul,
}
/// Row offsets and the fixed permutation shared with the device writer.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct KeccakWitnessLayout {
    pub columns: [[u32; 15]; 2],
    pub rotate: [u32; 25],
    pub split_index: [u32; 25],
    pub constants: [u64; 24],
}

/// Witness production over caller-owned row storage and host memory permits.
pub trait Rv32CoreBackend<F, Trace, P>: Sync + Sized {
    type Witness: Rv32DeviceWitness;

    fn ram_owner(&self, _: &<Self::Witness as Rv32DeviceWitness>::RamSource) -> usize {
        0
    }
    fn copy_ram_access_tail(
        &self,
        _: &<Self::Witness as Rv32DeviceWitness>::RamSource,
        _: RamCut,
    ) -> Result<Option<<Self::Witness as Rv32DeviceWitness>::RamSource>, &'static str> {
        Ok(None)
    }
    fn prepare_cpu_rom(
        &self,
        _: &[CpuRomRecord],
    ) -> Result<Option<<Self::Witness as Rv32DeviceWitness>::CpuRom>, &'static str> {
        Ok(None)
    }

    fn allocate_program_counts(
        &self,
        _: usize,
    ) -> Result<<Self::Witness as Rv32DeviceWitness>::ProgramCounts, &'static str> {
        Err("device Program demand unavailable")
    }

    fn program_witness(
        &self,
        _: &<Self::Witness as Rv32DeviceWitness>::ProgramCounts,
        _: usize,
    ) -> Result<Vec<Option<Trace>>, &'static str> {
        Err("device Program demand unavailable")
    }

    fn image_witness(
        &self,
        _: &<Self::Witness as Rv32DeviceWitness>::ImageCounts,
        _: usize,
    ) -> Result<Vec<Option<Trace>>, &'static str> {
        Err("device Image demand unavailable")
    }

    fn allocate_byte_counts(
        &self,
    ) -> Result<Option<<Self::Witness as Rv32DeviceWitness>::ByteCounts>, &'static str> {
        Ok(None)
    }

    fn read_byte_counts(
        &self,
        _: &<Self::Witness as Rv32DeviceWitness>::ByteCounts,
    ) -> Result<Vec<u32>, &'static str> {
        Err("device Byte demand unavailable")
    }

    fn cpu_witness(
        &self,
        _: &<Self::Witness as Rv32DeviceWitness>::CpuRom,
        _: &[CpuStepRecord],
        _: &CpuWitnessSpec,
        _: Vec<u8>,
        _: Vec<F>,
        _: Option<&<Self::Witness as Rv32DeviceWitness>::ProgramCounts>,
        _: Option<&<Self::Witness as Rv32DeviceWitness>::ByteCounts>,
    ) -> Result<Trace, &'static str> {
        Err("device Cpu writer unavailable")
    }

    fn alu_witness(
        &self,
        _: AluWitness,
        _: &Arc<[AluSpan<P>]>,
        _: Vec<u8>,
        _: Option<&<Self::Witness as Rv32DeviceWitness>::ByteCounts>,
    ) -> Result<Option<Trace>, &'static str> {
        Ok(None)
    }

    fn fixed256_witness(
        &self,
        _: u32,
        _: &[&[Fixed256Record]],
        _: Vec<u8>,
        _: Option<&<Self::Witness as Rv32DeviceWitness>::ByteCounts>,
    ) -> Result<Option<Trace>, &'static str> {
        Ok(None)
    }

    fn divrem256_witness(
        &self,
        _: &[&[DivRem256Record]],
        _: Vec<u8>,
        _: Option<&<Self::Witness as Rv32DeviceWitness>::ByteCounts>,
    ) -> Result<Option<Trace>, &'static str> {
        Ok(None)
    }

    fn prepare_ram_image(
        &self,
        _: &[RamImageEntry],
    ) -> Result<Option<<Self::Witness as Rv32DeviceWitness>::RamImage>, &'static str> {
        Ok(None)
    }

    fn stage_ram(
        &self,
        replayed: std::sync::mpsc::Receiver<RamReplay<P>>,
    ) -> Result<RamInput<P, <Self::Witness as Rv32DeviceWitness>::RamBatches>, &'static str> {
        Ok(RamInput::collect(replayed))
    }

    fn prepare_ram(
        &self,
        _: &<Self::Witness as Rv32DeviceWitness>::RamImage,
        _: RamInput<P, <Self::Witness as Rv32DeviceWitness>::RamBatches>,
        _: &[HintImportRecord],
        _: usize,
    ) -> Result<RamPlan<Self::Witness>, &'static str> {
        Err("device RAM scan unavailable")
    }

    fn ram_witness(
        &self,
        _: &<Self::Witness as Rv32DeviceWitness>::RamSource,
        _: bool,
        _: usize,
        _: usize,
        _: Option<RamCut>,
        _: RamCut,
        _: Vec<u8>,
        _: Vec<F>,
        _: Option<&<Self::Witness as Rv32DeviceWitness>::ByteCounts>,
    ) -> Result<Trace, &'static str> {
        Err("device RAM writer unavailable")
    }

    fn keccak_witness(
        &self,
        _records: &[&[KeccakPermRecord]],
        _layout: &KeccakWitnessLayout,
        _widths: Vec<u8>,
        _byte_counts: Option<&<Self::Witness as Rv32DeviceWitness>::ByteCounts>,
    ) -> Result<Option<Trace>, &'static str> {
        Ok(None)
    }
}

use pcs::whir::mlpcs::CpuPcsWork;

use crate::schema::statement::Stage;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecutionTopology {
    pub worker_count: usize,
    pub cooperative_stage: bool,
    /// The host can replay the terminal proof body while the GPU finishes its opening.
    pub streaming_seal: bool,
    pub device_offloaded_codewords: bool,
}

impl ExecutionTopology {
    pub const CPU: Self = Self {
        worker_count: 1,
        cooperative_stage: false,
        streaming_seal: false,
        device_offloaded_codewords: false,
    };

    pub const fn cuda(worker_count: usize, device_offloaded_codewords: bool) -> Self {
        Self {
            worker_count,
            cooperative_stage: worker_count == 2,
            streaming_seal: matches!(worker_count, 1 | 2),
            device_offloaded_codewords,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageKind {
    Manifest,
    NativeClose,
    Bridge,
    DirectBridge,
    Fold,
    Apex,
    Seal,
}

impl From<Stage> for StageKind {
    fn from(stage: Stage) -> Self {
        match stage {
            Stage::Bridge => Self::Bridge,
            Stage::Fold => Self::Fold,
            Stage::Apex => Self::Apex,
            Stage::Seal => Self::Seal,
        }
    }
}

/// Physical counts before scaling for the device or accounting for queues.
#[derive(Clone, Copy, Debug)]
pub struct WorkVector {
    pub kind: StageKind,
    pub encoded_fields: u64,
    pub blake3_compressions: u64,
    pub opening_encoded_fields: u64,
    pub row_ops: u64,
    pub sync_rounds: u32,
    pub host_hash_work: u64,
    pub host_opened: u64,
}

impl WorkVector {
    pub const fn new(kind: StageKind) -> Self {
        Self {
            kind,
            encoded_fields: 0,
            blake3_compressions: 0,
            opening_encoded_fields: 0,
            row_ops: 0,
            sync_rounds: 0,
            host_hash_work: 0,
            host_opened: 0,
        }
    }

    pub fn add_pcs(&mut self, work: &CpuPcsWork) {
        self.encoded_fields += work.encoded_fields as u64;
        self.blake3_compressions += crate::protocol::blake3::writer_compressions(work) as u64;
    }

    pub fn add_opening(&mut self, work: &CpuPcsWork) {
        self.add_pcs(work);
        self.opening_encoded_fields += work.encoded_fields as u64;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StageCost {
    pub host_prep: f64,
    pub host_open_tail: f64,
    pub lane_exec: f64,
    pub coop_exec: f64,
    pub opening: f64,
    pub coop_opening: f64,
}

/// NNLS starting point from the calibration cohort. The calibrated CUDA
/// reference has 170 multiprocessors and the host has 120 Rayon threads.
#[derive(Clone, Copy)]
pub struct DeviceRates {
    multiprocessors: usize,
    host_threads: usize,
}

impl DeviceRates {
    pub fn cpu() -> Self {
        Self { multiprocessors: 0, host_threads: p3_maybe_rayon::prelude::current_num_threads() }
    }

    pub fn cuda(multiprocessors: usize) -> Self {
        Self { multiprocessors, ..Self::cpu() }
    }

    pub fn price(&self, ops: &WorkVector) -> StageCost {
        const MANIFEST_FIELD: f64 = 2.04e-11;
        const CLOSE_FIELD: f64 = 9.318e-11;
        const ROW_OP: f64 = 1.158e-11;
        const ROUND: f64 = 5.951e-5;
        // Single-thread sequential recording throughput (TimelineSimulator models
        // 4 concurrent recorder lanes), so `record` does not scale with `host_threads`.
        const HOST_HASH: f64 = 7.951e-7;
        // 120-thread CPU reference rates (independent from RTX 5090 rates).
        const CPU_FIELD: f64 = 1.0e-9;
        const CPU_ROW_OP: f64 = 1.5e-10;
        // Measured non-P2P dual-GPU cooperative factor for Bridge/Apex/Seal.
        const COOP_COMPUTE_FACTOR: f64 = 0.65;

        let fields = ops.encoded_fields as f64;
        let rows = ops.row_ops as f64;
        let rounds = ops.sync_rounds as f64;
        let record = HOST_HASH * ops.host_hash_work as f64;
        let (lane_exec, coop_exec, opening, coop_opening) = if self.multiprocessors == 0 {
            let threads = self.host_threads.max(1) as f64;
            let parallel_hash = HOST_HASH / threads;
            let cpu_scale = 120.0 / threads;
            let exec = parallel_hash * ops.blake3_compressions as f64
                + (CPU_FIELD * fields + CPU_ROW_OP * rows) * cpu_scale;
            let opening = CPU_FIELD * ops.opening_encoded_fields as f64 * cpu_scale;
            (exec, exec, opening, opening)
        } else {
            let scale = 170.0 / self.multiprocessors.max(1) as f64;
            let encoded = match ops.kind {
                StageKind::Manifest => MANIFEST_FIELD,
                _ => CLOSE_FIELD,
            };
            let compute = scale * (encoded * fields + ROW_OP * rows);
            let latency = ROUND * rounds;
            let opening = scale * encoded * ops.opening_encoded_fields as f64;
            (
                compute + latency,
                compute * COOP_COMPUTE_FACTOR + latency,
                opening,
                opening * COOP_COMPUTE_FACTOR,
            )
        };
        // Original composition records complete openings. Streaming
        // consumers can begin with the published body and finish on the openings.
        let host_open_tail = match ops.kind {
            StageKind::Apex | StageKind::Seal => {
                (HOST_HASH * (ops.host_opened as f64 / 16.0)).min(record)
            }
            _ => 0.0,
        };
        StageCost {
            host_prep: record - host_open_tail,
            host_open_tail,
            lane_exec,
            coop_exec,
            opening,
            coop_opening,
        }
    }
}

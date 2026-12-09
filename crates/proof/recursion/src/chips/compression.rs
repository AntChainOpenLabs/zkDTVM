//! Native-only physical spans over the shared standard wide BLAKE3 relation.
use crate::{
    chips::{transcript::blake3::BlakeAir, RecursionAirRows},
    dsl::system::{RecursionProgram, RecursionRecord},
    seal::config::F,
};
use ::protocol::chip::{ChipIdentity, StaticChip};
use p3_air::BaseAir;
use prover_core::{
    engine::trace::CompressedMatrix,
    ir::air::{AirSchema, NativeAir, NativeAirBuilder},
};

#[derive(Clone, Copy, Debug)]
pub struct NativeBlake {
    pub kind: BlakeAir,
    pub span: usize,
}
impl NativeBlake {
    pub fn new(kind: BlakeAir) -> Self {
        Self { kind, span: 0 }
    }
    pub fn compression_span(span: usize) -> Self {
        Self { kind: BlakeAir::Compression, span }
    }
}
fn seal(r: &RecursionRecord) -> bool {
    r.statement().is_some_and(|s| s.stage == prover_core::schema::statement::Stage::Seal)
}

pub(crate) struct Stage {
    ordinary: Vec<(String, prover_core::engine::raw::HostTrace)>,
    blake: Vec<(String, String)>,
    controller: crate::chips::transcript::blake3::ControllerRows,
    pub main: Vec<p3_matrix::Dimensions>,
    pub raw_bytes: usize,
}

pub(crate) fn prepare<S>(
    machine: &crate::readers::recursive::Verifier<S>,
    record: &RecursionRecord,
    shapes: &[(String, usize)],
) -> Stage
where
    S: prover_core::ProofProtocol,
{
    use crate::chips::machine::VerificationAir;
    use p3_maybe_rayon::prelude::*;
    let mut blake = Vec::new();
    let mut main = Vec::with_capacity(shapes.len());
    let mut ordinary = Vec::new();
    for (name, height) in shapes {
        let chip = machine.chips.iter().find(|c| c.name() == *name).unwrap();
        main.push(p3_matrix::Dimensions {
            width: chip.terminal_program().main_width,
            height: *height,
        });
        if let VerificationAir::NativeBlake(air) = chip.air.unscoped() {
            blake.push((air.name(), name.clone()));
        } else {
            ordinary.push(chip);
        }
    }
    let ordinary = ordinary
        .into_par_iter()
        .map(|chip| {
            (
                chip.name(),
                prover_core::engine::raw::HostTrace::from(chip.air.generate_trace(record)),
            )
        })
        .collect::<Vec<_>>();
    let controller = record.blake.controller_rows(&record.proof_records);
    let raw_bytes = ordinary.iter().map(|(_, rows)| rows.admitted_raw_bytes()).sum::<usize>()
        + controller.owned_bytes();
    Stage { ordinary, blake, controller, main, raw_bytes }
}

impl Stage {
    pub fn finish<B: blake3_air::blake3::NativeWitnessWriter>(
        self,
        record: &RecursionRecord,
        writer: &B,
    ) -> Result<Vec<(String, prover_core::engine::raw::BackendTrace<B::Resident>)>, &'static str>
    {
        let mut blake = record
            .blake
            .stage_native(&record.proof_records, self.controller, seal(record), writer)?
            .into_iter()
            .collect::<std::collections::BTreeMap<_, _>>();
        let mut rows =
            self.ordinary.into_iter().map(|(name, trace)| (name, trace.into())).collect::<Vec<_>>();
        for (local, name) in self.blake {
            rows.push((name, blake.remove(&local).ok_or("missing native BLAKE witness")?));
        }
        Ok(rows)
    }
}
impl BaseAir<F> for NativeBlake {
    fn width(&self) -> usize {
        BaseAir::<F>::width(&self.kind)
    }
}
impl<AB: NativeAirBuilder<F = F>> NativeAir<AB> for NativeBlake {
    fn width(&self) -> usize {
        BaseAir::<F>::width(self)
    }
    fn num_public_values(&self) -> usize {
        NativeAir::<AB>::num_public_values(&self.kind)
    }
    fn finite_lookup_provider(&self) -> Option<prover_core::ir::air::FiniteLookupProvider> {
        NativeAir::<AB>::finite_lookup_provider(&self.kind)
    }
    fn required_max_beta_power(&self) -> usize {
        NativeAir::<AB>::required_max_beta_power(&self.kind)
    }
    fn build(&self, b: &mut AB) {
        self.kind.build(b)
    }
}
impl AirSchema<F> for NativeBlake {
    fn identity(&self) -> ChipIdentity {
        if matches!(self.kind, BlakeAir::Compression) {
            ChipIdentity::Static(
                [
                    StaticChip::Blake3CompressHead,
                    StaticChip::Blake3CompressTail,
                    StaticChip::Blake3CompressRemainder,
                ][self.span],
            )
        } else {
            self.kind.identity()
        }
    }
    fn max_trace_log_height(&self) -> usize {
        if matches!(self.kind, BlakeAir::Compression) {
            prover_core::schema::compression::MAX_LOG_HEIGHT
        } else {
            self.kind.max_trace_log_height()
        }
    }
    fn preprocessed_width(&self) -> usize {
        self.kind.preprocessed_width()
    }
}

impl RecursionAirRows for NativeBlake {
    fn included(&self, r: &RecursionRecord) -> bool {
        !r.blake.is_empty() && self.num_rows(r) != Some(0)
    }

    fn num_rows(&self, r: &RecursionRecord) -> Option<usize> {
        Some(r.blake.hart_rows(self.kind, self.span, &r.proof_records, seal(r)))
    }

    fn generate_trace(&self, r: &RecursionRecord) -> CompressedMatrix<F> {
        let trace = r.blake.take_native_trace(self.kind, self.span, &r.proof_records, seal(r));
        if matches!(self.kind, BlakeAir::Compression) && prover_core::diag_enabled() {
            tracing::debug!(target: "zkdtvm::diagnostics",
                "ZKDTVM_FOLD_BLAKE stage={:?} source={} physical={} padded={}",
                r.statement().map(|s| s.stage),
                self.name(),
                trace.stored_height(),
                trace.total_height
            );
        }
        trace
    }

    fn preprocessed_num_rows(&self, p: &RecursionProgram<F>, n: usize) -> Option<usize> {
        self.kind.preprocessed_num_rows(p, n)
    }

    fn generate_preprocessed_trace(&self, p: &RecursionProgram<F>) -> Option<CompressedMatrix<F>> {
        self.kind.generate_preprocessed_trace(p)
    }
}

/// Staged native BLAKE3 witness builder writing directly into a `NativeWitnessWriter`.
pub struct NativeBlakeStage(Stage);

impl NativeBlakeStage {
    pub fn prepare<S: prover_core::ProofProtocol>(
        machine: &crate::readers::recursive::Verifier<S>,
        record: &RecursionRecord,
        shapes: &[(String, usize)],
    ) -> Self {
        Self(prepare(machine, record, shapes))
    }

    pub fn raw_bytes(&self) -> usize {
        self.0.raw_bytes
    }

    pub fn finish<B: blake3_air::blake3::NativeWitnessWriter>(
        self,
        record: &RecursionRecord,
        writer: &B,
    ) -> Result<Vec<(String, prover_core::engine::raw::BackendTrace<B::Resident>)>, &'static str>
    {
        self.0.finish(record, writer)
    }
}

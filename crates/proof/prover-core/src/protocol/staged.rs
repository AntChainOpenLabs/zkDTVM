//! Canonical transcript ownership for sumcheck based proving.
//!
//! The protocol driver is deliberately independent from trace storage. A CPU
//! backend can retain compressed host matrices while a CUDA backend retains a
//! device lease; only transcript-visible messages cross this boundary.

use p3_field::{AbstractExtensionField, PrimeField64};
use p3_matrix::compressed::CompressedMatrix;
use pcs::whir::{
    mlpcs::MlPCS,
    paired::CompactGeometry,
    transcript::{CanObserve, CanSampleBits, FieldChallenger, GrindingChallenger},
    whir_types::WhirIoppConfig,
};
use serde::Serialize;

use crate::{
    engine::keys::ProvingKey,
    protocol::traits::{Challenger, Commitment, OpeningProof, ProofProtocol},
    Challenge, Val,
};

/// The only owner of the mutable challenger on a production proving route.
pub struct ProtocolDriver<S: ProofProtocol> {
    challenger: Challenger<S>,
}

impl<S: ProofProtocol> ProtocolDriver<S> {
    pub fn from_challenger(challenger: Challenger<S>) -> Self {
        Self { challenger }
    }

    pub fn new(config: &S) -> Self {
        Self { challenger: config.challenger() }
    }

    /// Construct the reusable canonical post-proving-key seed. Product
    /// workers fork this before acquiring a CUDA permit; each fork still owns
    /// its shard-local mutable challenger.
    pub fn seeded(config: &S, key: &ProvingKey<S>) -> Self {
        let mut driver = Self::new(config);
        driver.observe_proving_key(key);
        driver
    }

    pub fn observe_proving_key(&mut self, key: &ProvingKey<S>) {
        key.observe_into(&mut self.challenger);
    }

    pub fn observe_values(&mut self, values: &[Val]) {
        self.challenger.observe_slice(values);
    }

    pub fn observe_commitment(&mut self, commitment: Commitment<S>)
    where
        Commitment<S>: Serialize,
    {
        self.challenger.observe(commitment);
    }

    pub fn observe_challenge(&mut self, value: Challenge) {
        self.observe_values(value.as_base_slice());
    }

    pub fn sample_challenge(&mut self) -> Challenge {
        self.challenger.sample_ext_element::<Challenge>()
    }

    pub(crate) fn open_cpu_whir(
        &mut self,
        pcs: &S::Pcs,
        polynomial_batches: Vec<Vec<std::sync::Arc<CompressedMatrix<Val>>>>,
        prover_data: Vec<crate::protocol::traits::ProverData<S>>,
        opening_point: &[Challenge],
        opened_values: &[Vec<Vec<Challenge>>],
        context: &pcs::whir::MlOpeningContext,
        storage: pcs::whir::mlpcs::OpeningStorage,
    ) -> Result<OpeningProof<S>, <S::Pcs as MlPCS>::Error> {
        pcs.open_tracked(
            polynomial_batches,
            prover_data,
            opening_point,
            opened_values,
            context,
            storage,
            &mut self.challenger,
        )
    }

    pub(crate) fn open_terminal_whir(
        &mut self,
        pcs: &S::Pcs,
        polynomials: Vec<Vec<std::sync::Arc<CompressedMatrix<Val>>>>,
        data: Vec<crate::protocol::traits::ProverData<S>>,
        point: &[Challenge],
        coefficients: &[Vec<Vec<Challenge>>],
        target: Challenge,
        storage: pcs::whir::mlpcs::OpeningStorage,
    ) -> Result<OpeningProof<S>, <S::Pcs as MlPCS>::Error> {
        pcs.open_functional_tracked(
            polynomials,
            data,
            point,
            coefficients,
            target,
            storage,
            &mut self.challenger,
        )
    }

    pub(crate) fn verify_compact_batches(
        &mut self,
        pcs: &S::Pcs,
        roots: Vec<Commitment<S>>,
        dimensions: &[Vec<p3_matrix::Dimensions>],
        point: &[Challenge],
        values: &[Vec<Vec<Challenge>>],
        proof: &OpeningProof<S>,
        context: &pcs::whir::MlOpeningContext,
    ) -> Result<(), <S::Pcs as MlPCS>::Error> {
        pcs.verify(roots, dimensions, point, values, proof, context, &mut self.challenger)
            .map(|_| ())
    }

    /// Borrow the canonical driver for one same-thread PCS opening. Every
    /// typed method validates the next fixed schedule step before mutating the
    /// challenger, so the backend cannot add, skip, or reorder operations.
    pub fn pcs_rounds<'a>(
        &'a mut self,
        schedule: PcsSchedule,
        grind_witness: impl FnMut(&Challenger<S>, usize) -> Result<[Val; 2], &'static str> + 'a,
    ) -> PcsRoundDriver<'a, S>
    where
        Challenger<S>: Clone + GrindingChallenger<Witness = Val> + CanSampleBits<usize>,
        Val: PrimeField64,
    {
        PcsRoundDriver {
            driver: self,
            steps: schedule.steps.into_iter(),
            grind_witness: Box::new(grind_witness),
        }
    }

    fn apply_grinding_witness(
        &mut self,
        grinding_bits: usize,
        value: [Val; 2],
    ) -> Result<(), &'static str>
    where
        Challenger<S>: Clone + GrindingChallenger<Witness = Val>,
    {
        let [nonce, witness] = value;
        self.challenger.observe(nonce);
        if !self.challenger.check_witness(grinding_bits, witness) {
            return Err("PCS backend supplied an invalid grinding witness");
        }
        Ok(())
    }

    pub fn prove_lookup_work(
        &mut self,
        search: impl FnOnce(&Challenger<S>) -> Result<Val, &'static str>,
    ) -> Result<Val, &'static str> {
        let nonce = search(&self.challenger)?;
        self.check_lookup_work(nonce)?;
        Ok(nonce)
    }

    pub fn check_lookup_work(&mut self, nonce: Val) -> Result<(), &'static str> {
        if !self.challenger.check_witness(crate::schema::range::LOCAL_LOOKUP_POW_BITS, nonce) {
            return Err("lookup proof of work");
        }
        Ok(())
    }
}

/// A same-thread, fixed-schedule borrow of the canonical protocol driver.
pub struct PcsRoundDriver<'a, S: ProofProtocol> {
    driver: &'a mut ProtocolDriver<S>,
    steps: std::vec::IntoIter<PcsStep>,
    grind_witness: Box<dyn FnMut(&Challenger<S>, usize) -> Result<[Val; 2], &'static str> + 'a>,
}

impl<S: ProofProtocol> PcsRoundDriver<'_, S>
where
    Challenger<S>: Clone + GrindingChallenger<Witness = Val> + CanSampleBits<usize>,
    Val: PrimeField64,
{
    fn expect(&mut self, expected: PcsStep) {
        let step = self.steps.next().expect("PCS backend continued after the fixed schedule ended");
        debug_assert_eq!(step, expected, "PCS backend operation did not match fixed schedule");
    }

    pub fn observe_extension(&mut self, values: &[Challenge]) {
        self.expect(PcsStep::ObserveExtension);
        for value in values {
            self.driver.challenger.observe_slice(value.as_base_slice());
        }
    }

    pub fn observe_values(&mut self, values: &[Val]) {
        self.expect(PcsStep::ObserveValues);
        self.driver.challenger.observe_slice(values);
    }

    pub fn observe_root(&mut self, root: crate::protocol::traits::Commitment<S>) {
        self.expect(PcsStep::ObserveRoot);
        S::observe_iopp_root(&mut self.driver.challenger, root);
    }

    pub fn sample_challenge(&mut self) -> Challenge {
        self.expect(PcsStep::SampleChallenge);
        self.driver.challenger.sample_ext_element::<Challenge>()
    }

    pub fn grind(&mut self, bits: usize) -> Result<Vec<Val>, &'static str> {
        self.expect(PcsStep::Grind { bits });
        let value = (self.grind_witness)(&self.driver.challenger, bits)?;
        self.driver.apply_grinding_witness(bits, value)?;
        Ok(value.to_vec())
    }

    pub fn sample_queries(&mut self, count: usize, bits: usize) -> Vec<usize> {
        self.expect(PcsStep::SampleQueries { count, bits });
        (0..count).map(|_| self.driver.challenger.sample_bits(bits)).collect::<Vec<_>>()
    }

    pub fn complete(mut self) {
        debug_assert!(self.steps.next().is_none(), "PCS backend ended before fixed schedule ended");
    }
}

/// One authoritative WHIR transcript operation. Instances are created only
/// by [`PcsSchedule`], never by a CUDA/backend worker.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub enum PcsStep {
    ObserveExtension,
    ObserveValues,
    ObserveRoot,
    SampleChallenge,
    Grind { bits: usize },
    SampleQueries { count: usize, bits: usize },
}

pub struct PcsSchedule {
    steps: Vec<PcsStep>,
}

impl PcsSchedule {
    pub fn paired<M>(
        claim_count: usize,
        geometry: CompactGeometry,
        height: usize,
        config: &WhirIoppConfig<M>,
    ) -> Self {
        use pcs::whir::paired::{compact_commit_schedule, compact_folding_pow_bits};

        let events =
            pcs::whir::paired::PairedTranscriptLayout::with_geometry(claim_count, geometry)
                .expect("admitted paired event count");
        let mut steps = vec![PcsStep::ObserveExtension; events.claim_count];
        steps.push(PcsStep::Grind { bits: config.grinding_bits_batching });
        steps.extend(
            (0..geometry.prefix_bits() + pcs::whir::paired::COMPACT_BATCH_EQ_BITS)
                .map(|_| PcsStep::SampleChallenge),
        );
        for group in compact_commit_schedule(height) {
            steps.push(PcsStep::ObserveRoot);
            for offset in 0..group.log_folding {
                steps.push(PcsStep::ObserveExtension);
                if config.grinding_bits_folding != 0 {
                    let bits = compact_folding_pow_bits(
                        config.grinding_bits_folding,
                        group.start_round - offset,
                    );
                    steps.push(PcsStep::Grind { bits });
                }
                steps.push(PcsStep::SampleChallenge);
            }
        }
        steps.push(PcsStep::ObserveExtension);
        for _ in 0..height.min(pcs::whir::paired::CORE_TERMINAL_BITS) {
            steps.push(PcsStep::ObserveExtension);
            steps.push(PcsStep::SampleChallenge);
        }
        steps.push(PcsStep::Grind { bits: config.grinding_bits_query });
        steps.push(PcsStep::SampleQueries {
            count: config.num_queries,
            bits: height + config.log_blowup,
        });
        Self { steps }
    }

    pub fn stacked(
        physical_width: usize,
        stack_log_height: usize,
        rounds: &[pcs::whir::whir_types::WhirRoundSchedule],
        grinding_bits_batching: usize,
        grinding_bits_folding: usize,
        grinding_bits_query: usize,
        round_query_counts: &[usize],
        round_ood_samples: usize,
    ) -> Self {
        let mut steps = Vec::new();
        steps.push(PcsStep::ObserveValues);
        for _ in 0..stack_log_height {
            steps.push(PcsStep::ObserveExtension);
            steps.push(PcsStep::SampleChallenge);
        }
        steps.push(PcsStep::ObserveExtension);
        steps.push(PcsStep::Grind { bits: grinding_bits_batching });
        steps.extend((1..physical_width).map(|_| PcsStep::SampleChallenge));

        assert_eq!(rounds.len(), round_query_counts.len());
        steps.push(PcsStep::ObserveRoot);
        for (round_index, (group, &query_count)) in
            rounds.iter().zip(round_query_counts).enumerate()
        {
            for _ in 0..group.log_folding {
                steps.push(PcsStep::ObserveExtension);
                if grinding_bits_folding > 0 {
                    steps.push(PcsStep::Grind { bits: grinding_bits_folding });
                }
                steps.push(PcsStep::SampleChallenge);
            }
            if round_index + 1 == rounds.len() {
                steps.push(PcsStep::ObserveExtension);
            } else {
                steps.push(PcsStep::ObserveRoot);
                steps.extend((0..round_ood_samples).map(|_| PcsStep::SampleChallenge));
                steps.push(PcsStep::ObserveExtension);
            }
            steps.push(PcsStep::Grind { bits: grinding_bits_query });
            steps.push(PcsStep::SampleQueries { count: query_count, bits: group.codeword_log });
            steps.push(PcsStep::SampleChallenge);
        }
        Self { steps }
    }
}

pub const AIR_TRANSFER_ROWS: usize = 1024;
pub const PACKED_COLUMN_FORMAT_BYTES: usize = 16;

//! Product proof payloads and Seal byte sizing.

use p3_field::{AbstractExtensionField, PrimeField32};
use p3_matrix::Dimensions;
use prover_core::{
    engine::{
        proof::{Proof, VerifyingKey},
        row_protocol::TerminalProof,
    },
    ir::air::AirSchema,
    protocol::SealSuite as TerminalSuite,
    Challenge, Val,
};
use serde::{de::Error as DeError, Deserialize, Deserializer, Serialize};
use zkdtvm_verifier::{
    admit_seal_payload, encode_header, header_bytes, OutputHash, SealMode, SealModeVk,
    SealStatement,
};

use crate::{readers::recursive::Verifier, seal::seal_authority::ModeAuthority};

pub use zkdtvm_verifier::MAX_SEAL_BYTES as MAX_SEAL_PROOF_BYTES;
pub const TARGET_SEAL_PROOF_BYTES: usize = 285_000;
pub(crate) const MAX_RECURSION_CHIPS: usize = 46;
const MAX_LOCAL_VALUES: usize = 4096;

#[derive(Serialize, Deserialize)]
#[serde(remote = "SealMode")]
pub(crate) enum SealModeWire {
    Direct,
    Single,
    Pair,
    Multi,
}

// Compact leaves use the trusted Apex geometry. Include all keyed families and extension
// coefficients in each input batch; queries and geometry come from the suite.
fn apex_decode_limits() -> (usize, usize) {
    let config =
        prover_core::protocol::protocol_config().stage(prover_core::protocol::ConfigClass::Apex);
    let row = MAX_RECURSION_CHIPS
        * MAX_LOCAL_VALUES
        * <crate::seal::config::EF as AbstractExtensionField<crate::seal::config::F>>::D
        * pcs::whir::paired::CompactGeometry::APEX.lanes();
    let elements =
        3 * config.num_queries * (row + 32 * pcs::whir::paired::CORE_PHYSICAL_LOG_HEIGHT) + row;
    (row, elements)
}

fn apex_family_fits(family: &prover_core::schema::composite::AirEntry) -> bool {
    family.fits_height(prover_core::protocol::ConfigClass::Apex.max_original_log_height())
}

#[cfg(test)]
#[test]
fn apex_decoder_accepts_height_22_and_piece_code_23() {
    use prover_core::schema::composite::AirEntry;
    let family = AirEntry { air: 1, log_height: 22, pieces: vec![23, 0] };
    assert!(apex_family_fits(&family));
}

fn invalid_auxiliary_claims(claims: &prover_core::engine::auxiliary::Claims) -> bool {
    claims.values.is_empty()
        || claims.values.len() > 128
        || claims.values.iter().any(|values| values.is_empty() || values.len() > MAX_LOCAL_VALUES)
}

impl<'de> Deserialize<'de> for crate::seal::ladder::CompleteProof {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        use crate::seal::config::{ChildOpeningProof, EF, F};
        use prover_core::{
            engine::{auxiliary::Claims, recursive::CompressedJoint},
            protocol::hash::ByteDigest,
            schema::composite::{AirEntry, Certificate, CertificateBody, MAX_PARTS, VERSION},
        };
        // Stable AIR IDs are full u32 metadata, not field elements. Check
        // canonical limbs only in the field-bearing parts of the certificate.
        #[derive(Deserialize)]
        struct CertificateWire {
            version: u16,
            #[serde(deserialize_with = "prover_core::protocol::canonical::deserialize::<F, _, _>")]
            statement: Vec<F>,
            main: ByteDigest,
            roster: Vec<u16>,
            families: Vec<AirEntry>,
            #[serde(deserialize_with = "prover_core::protocol::canonical::deserialize::<F, _, _>")]
            auxiliary: Option<Claims>,
            #[serde(deserialize_with = "prover_core::protocol::canonical::deserialize::<F, _, _>")]
            joint: CompressedJoint,
            #[serde(deserialize_with = "prover_core::protocol::canonical::deserialize::<F, _, _>")]
            prep: Vec<Vec<Vec<EF>>>,
            #[serde(deserialize_with = "prover_core::protocol::canonical::deserialize::<F, _, _>")]
            main_values: Vec<Vec<EF>>,
            #[serde(deserialize_with = "prover_core::protocol::canonical::deserialize::<F, _, _>")]
            opening: ChildOpeningProof,
        }
        #[derive(Deserialize)]
        struct Wire {
            #[serde(with = "SealModeWire")]
            mode: crate::seal::ladder::SealMode,
            proof: CertificateWire,
        }
        let (collection, elements) = apex_decode_limits();
        let Wire { mode, proof } =
            crate::seal::proof_decode::deserialize_bounded(d, collection, elements)?;
        if proof.version != VERSION
            || proof.statement.len() != prover_core::schema::statement::WIDTH
            || proof.families.is_empty()
            || proof.families.len() > 128
            || proof.families.iter().any(|family| {
                !apex_family_fits(family)
                    || (!family.pieces.is_empty() && family.pieces.len() != proof.roster.len())
            })
            || (proof.roster.is_empty() != mode.frontier_capacity().is_some())
            || (!proof.roster.is_empty() && !(2..=MAX_PARTS).contains(&proof.roster.len()))
        {
            return Err(D::Error::custom("composite complete family or roster shape"));
        }
        if proof.auxiliary.as_ref().is_some_and(invalid_auxiliary_claims)
            || proof.joint.rounds.len()
                != proof.families.iter().map(|f| f.log_height as usize).max().unwrap()
            || proof.joint.rounds.iter().any(Vec::is_empty)
        {
            return Err(D::Error::custom("composite complete auxiliary claims or rounds"));
        }
        // Physical Prep pools concatenate columns from several keyed components.
        // The bounded decoder caps allocations; the trusted directory checks their exact widths.
        if proof.main_values.len() != proof.families.len()
            || proof.prep.len() > pcs::whir::paired::MAX_COMPACT_PREP_ROOTS
            || proof.prep.iter().any(|batch| batch.len() > 128)
            || proof.main_values.iter().any(|v| v.len() > MAX_LOCAL_VALUES)
        {
            return Err(D::Error::custom("composite complete opening values shape"));
        }
        let CertificateWire {
            version,
            statement,
            main,
            roster,
            families,
            auxiliary,
            joint,
            prep,
            main_values,
            opening,
        } = proof;
        Ok(Self {
            mode,
            proof: Certificate {
                body: std::sync::Arc::new(CertificateBody {
                    version,
                    statement,
                    main,
                    roster,
                    families,
                    auxiliary,
                    joint,
                    prep,
                    main_values,
                }),
                opening,
            },
            storage: None,
        })
    }
}

type E = Challenge;

/// Bare terminal proof bytes authenticated by the portable verifier.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(transparent)]
pub struct SealProof(Vec<u8>);

impl SealProof {
    pub fn from_bytes(bytes: &[u8]) -> bincode::Result<Self> {
        Self::from_owned_bytes(bytes.to_vec())
    }

    pub fn from_owned_bytes(bytes: Vec<u8>) -> bincode::Result<Self> {
        admit_seal_payload(&bytes).map_err(|_| decode_error("invalid bare Seal header or size"))?;
        Ok(Self(bytes))
    }

    pub fn as_bytes(&self) -> &[u8] {
        &self.0
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.0
    }
}

pub(crate) fn encode_seal(
    proof: &Proof<TerminalSuite>,
    machine: &Verifier<TerminalSuite>,
    vk: &VerifyingKey<TerminalSuite>,
    author: &ModeAuthority,
    pins: &[[u8; 32]; SealMode::COUNT],
    elf: &[u8; 32],
    output_hash: OutputHash,
) -> bincode::Result<Vec<u8>> {
    use prover_core::{
        protocol::statement::digest_bytes,
        schema::statement::{Stage, Statement},
    };

    let state = Statement::from_fields(&proof.public_values).map_err(decode_error)?;
    if state.stage != Stage::Seal {
        return Err(decode_error("Seal statement role"));
    }
    let statement = SealStatement {
        output_digest: state.output,
        application: digest_bytes(&state.application).map_err(decode_error)?,
        exit_code: state.exit_code,
        output_hash,
    };
    let terminal =
        proof.terminal.as_ref().ok_or_else(|| decode_error("missing terminal payload"))?;
    let active = machine.shard_chips_ordered(&proof.chip_ordering).collect::<Vec<_>>();
    if active.len() != terminal.log_heights.len() || active.len() != proof.chip_ordering.len() {
        return Err(decode_error("Seal active AIR inventory"));
    }
    let mut ids = Vec::with_capacity(active.len());
    let mut main = Vec::with_capacity(active.len());
    for (chip, &height) in active.iter().zip(&terminal.log_heights) {
        let id = *author
            .chips
            .get(&chip.identity())
            .ok_or_else(|| decode_error("Seal active AIR authorization"))?;
        let rows = 1usize << height;
        ids.push((id, height as u8));
        main.push(Dimensions { width: chip.terminal_program().main_width, height: rows });
    }
    let plan = SealSizePlan::for_terminal(vk, &author.vk, &main, terminal).map_err(decode_error)?;
    let algebra = encode_terminal(proof)?;
    if algebra.len() != plan.algebra {
        return Err(decode_error("Seal algebra differs from its wire geometry"));
    }
    let mut bare = encode_header(
        &author.vk,
        pins,
        elf,
        &statement,
        &proof.commitment.main_commit.into(),
        &ids,
    )
    .map_err(|_| decode_error("Seal wire header"))?;
    bare.extend_from_slice(&algebra);
    crate::seal::seal_codec::encode(&mut bare, &proof.opening_proof, plan.opening)
        .map_err(decode_error)?;
    let upper_bound = plan.upper_bound();
    if bare.len() > upper_bound {
        return Err(decode_error("Seal encoding exceeds its geometry bound"));
    }
    if prover_core::diag_enabled() {
        tracing::debug!(target: "zkdtvm::diagnostics", actual_bytes = bare.len(), upper_bound,
            "Seal wire size");
    }
    Ok(bare)
}

#[doc(hidden)]
pub fn encode_terminal(proof: &Proof<TerminalSuite>) -> bincode::Result<Vec<u8>> {
    let t = proof.terminal.as_ref().ok_or_else(|| decode_error("missing terminal payload"))?;
    let mut out = Vec::new();
    put_len(&mut out, t.lookup_nonce as usize)?;
    put_value(&mut out, &t.gkr.root_denominator)?;
    for layer in &t.gkr.layers {
        for r in &layer.rounds {
            put_value(&mut out, &r.0)?;
        }
        put_value(&mut out, &layer.children)?;
    }
    for r in &t.joint.rounds {
        put_value(&mut out, &r[0])?;
        for value in &r[2..] {
            put_value(&mut out, value)?;
        }
    }
    for layer in &t.endpoint.layers {
        put_value(&mut out, &layer.subtotal)?;
        for r in &layer.rounds {
            put_value(&mut out, &r.0)?;
        }
        put_value(&mut out, &layer.children)?;
    }
    Ok(out)
}

pub(crate) struct SealSizePlan {
    header: usize,
    algebra: usize,
    opening: whir_verify::OpeningGeometry,
}

impl SealSizePlan {
    fn new(
        vk: &VerifyingKey<TerminalSuite>,
        mode: &SealModeVk,
        main: &[Dimensions],
        algebra: usize,
    ) -> Result<Self, &'static str> {
        let width = |dims| prover_core::engine::row_protocol::seal_stacked_width([dims]);
        let prep = vk.chip_information.iter().map(|(_, dim)| *dim).collect::<Vec<_>>();
        Self::from_widths(mode, main.len(), [width(&prep)?, width(main)?], algebra)
    }

    fn from_widths(
        mode: &SealModeVk,
        active: usize,
        widths: [usize; 2],
        algebra: usize,
    ) -> Result<Self, &'static str> {
        let opening = crate::seal::seal_codec::geometry(widths)?;
        Ok(Self { header: header_bytes(mode, active), algebra, opening })
    }

    pub(crate) fn for_terminal(
        vk: &VerifyingKey<TerminalSuite>,
        mode: &SealModeVk,
        main: &[Dimensions],
        terminal: &TerminalProof<E>,
    ) -> Result<Self, &'static str> {
        const EXT_BYTES: usize = 20;
        let gkr = terminal
            .gkr
            .layers
            .iter()
            .map(|layer| EXT_BYTES * (2 * layer.rounds.len() + layer.children.len()))
            .sum::<usize>();
        let joint =
            terminal.joint.rounds.iter().map(|round| EXT_BYTES * (round.len() - 1)).sum::<usize>();
        let endpoint = terminal
            .endpoint
            .layers
            .iter()
            .map(|layer| EXT_BYTES * (1 + 3 * layer.rounds.len() + layer.children.len()))
            .sum::<usize>();
        Self::new(vk, mode, main, 4 + EXT_BYTES + gkr + joint + endpoint)
    }

    /// Bound every possible active inventory of this mode before rows exist.
    /// Count every column individually without assuming packing reuse.
    pub(crate) fn for_unmaterialized_mode(
        machine: &Verifier<TerminalSuite>,
        vk: &VerifyingKey<TerminalSuite>,
        mode: &SealModeVk,
    ) -> Option<Self> {
        let prep = vk.chip_information.iter().map(|(_, d)| *d).collect::<Vec<_>>();
        let prep_width =
            prover_core::engine::row_protocol::seal_stacked_width([prep.as_slice()]).ok()?;
        let mut main_width = 0;
        let mut degree = 1;
        let mut layers = Vec::new();
        let chips = machine.chips();
        for chip in chips {
            let program = chip.terminal_program();
            let width = program.main_width;
            main_width += width;
            if prep_width + main_width > usize::from(mode.width_limit) {
                return None;
            }
            degree = degree.max(program.joint_degree());
            let counts = program.multiplication_layers();
            layers.resize(layers.len().max(counts.len()), 0);
            for (total, count) in layers.iter_mut().zip(counts) {
                *total += count;
            }
        }
        let height = prover_core::protocol::ConfigClass::Seal.max_original_log_height();
        let lookup_budget = (Val::ORDER_U32 - 1) as usize;
        let depth = lookup_budget.next_power_of_two().ilog2() as usize;
        let algebra = algebra_upper_bound(depth, height, degree, layers);
        Self::from_widths(mode, chips.len(), [prep_width, main_width], algebra).ok()
    }

    pub(crate) fn upper_bound(&self) -> usize {
        self.header + self.algebra + self.opening.max_bytes()
    }
}

pub(crate) fn predicted_seal_bytes(
    shapes: &[(String, usize)],
    machine: &Verifier<TerminalSuite>,
    vk: &VerifyingKey<TerminalSuite>,
    mode: &SealModeVk,
) -> Result<usize, &'static str> {
    let mut main = Vec::with_capacity(shapes.len());
    let mut height = 0;
    let mut degree = 1;
    let mut layers = Vec::<usize>::new();
    let mut budget = prover_core::LookupBudget::default();
    let chips = machine.chips();
    let mut ordered = shapes.iter().collect::<Vec<_>>();
    ordered.sort_unstable_by(|left, right| right.1.cmp(&left.1).then(left.0.cmp(&right.0)));
    for (name, rows) in ordered {
        let chip = chips.iter().find(|chip| chip.name() == *name).ok_or("Seal forecast AIR")?;
        let program = chip.terminal_program();
        let log_height = rows.ilog2() as usize;
        main.push(Dimensions { width: program.main_width, height: *rows });
        budget.add::<Val>(program.lookups.len(), log_height)?;
        height = height.max(log_height);
        degree = degree.max(program.joint_degree());
        let counts = program.multiplication_layers();
        layers.resize(layers.len().max(counts.len()), 0);
        for (total, count) in layers.iter_mut().zip(counts) {
            *total += count;
        }
    }
    let depth = (budget.total as usize).max(1).next_power_of_two().ilog2() as usize;
    let algebra = algebra_upper_bound(depth, height, degree, layers);
    Ok(SealSizePlan::new(vk, mode, &main, algebra)?.upper_bound())
}

fn algebra_upper_bound(depth: usize, height: usize, degree: usize, layers: Vec<usize>) -> usize {
    const EXT_BYTES: usize = 20;
    // Lookup nonce and root denominator.
    let fixed_algebra = 4 + EXT_BYTES;
    fixed_algebra
        + depth * 4 * EXT_BYTES
        + 2 * EXT_BYTES * depth * depth.saturating_sub(1) / 2
        + height * degree * EXT_BYTES
        + layers
            .into_iter()
            .map(|w| EXT_BYTES * (3 + 3 * w.next_power_of_two().ilog2() as usize))
            .sum::<usize>()
}

fn put_len(out: &mut Vec<u8>, value: usize) -> bincode::Result<()> {
    let value = u32::try_from(value)
        .map_err(|_| Box::new(bincode::ErrorKind::Custom(format!("length {value} exceeds u32"))))?;
    out.extend_from_slice(&value.to_le_bytes());
    Ok(())
}

fn put_value<T: Serialize>(out: &mut Vec<u8>, value: &T) -> bincode::Result<()> {
    bincode::serialize_into(&mut *out, value)
}

fn decode_error(message: &str) -> Box<bincode::ErrorKind> {
    Box::new(bincode::ErrorKind::Custom(message.to_owned()))
}

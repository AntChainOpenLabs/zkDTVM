//! Fixed-shape replay of the native recursive certificate. Main presence,
//! complete key Prep and selected original claims are separate inventories.
use crate::{
    chips::{whir::compact::MerkleExtents, RecursionAirRows},
    dsl::{circuit::Variable as V, system::RecursionProofRecord},
    seal::config::{ChildOpeningProof, EF, F},
};
use p3_field::{AbstractField, PrimeField32};
use p3_matrix::Dimensions;
use pcs::whir::{paired::CompactTranscriptLayout, PairedBatchKind, PairedBatchLayout};
use prover_core::{
    engine::{
        auxiliary::{Claims, SourceLayout},
        cost::{StageKind, WorkVector},
        recursive::{CompressedJoint, CERTIFICATE_VERSION},
    },
    ir::{
        air::{stable_air_id, AirSchema},
        program::Program,
    },
    protocol::{
        self,
        hash::{BlakePurpose, ByteDigest},
        ConfigClass,
    },
    schema::{
        manifest::tree::{Digest, Hasher, NativeHasher},
        statement::{self, Stage},
    },
    AirSet, ProofProtocol,
};

pub use prover_core::engine::recursive::SourceCatalog;

pub type Verifier<S> = AirSet<S, crate::chips::machine::VerificationAir>;

pub(crate) fn composite_reader_machine<S: ProofProtocol>(
    suite: S,
    program: &crate::dsl::circuit::Program,
    contexts: usize,
    known: bool,
) -> Verifier<S> {
    use crate::chips::machine::VerificationAir;
    AirSet::new(
        suite,
        VerificationAir::for_composite(program, contexts, known)
            .into_iter()
            .map(VerificationAir::chip)
            .collect(),
        statement::WIDTH,
    )
}

pub fn scoped_composite_machine<S: ProofProtocol>(
    suite: S,
    program: &crate::dsl::circuit::Program,
    contexts: usize,
) -> Verifier<S> {
    use crate::chips::machine::VerificationAir;
    AirSet::new(
        suite,
        VerificationAir::for_composite(program, contexts, false)
            .into_iter()
            .map(VerificationAir::scope_private)
            .map(VerificationAir::chip)
            .collect(),
        statement::WIDTH,
    )
}

#[derive(Clone)]
pub struct Registry {
    pub(crate) names: Vec<String>,
    pub(crate) programs: Vec<Program<EF>>,
    identity: Digest,
    pub(crate) regional_families: Option<std::collections::BTreeSet<String>>,
    pub(crate) controller_families: Option<std::collections::BTreeSet<String>>,
}

#[derive(Clone)]
pub struct Key {
    pub role: Stage,
    pub arity: usize,
    pub root: ByteDigest,
    pub prep_digest: Digest,
    pub prep: Vec<(String, Dimensions)>,
    pub mandatory: Vec<String>,
}

impl Key {
    pub fn from_vk<S: ProofProtocol>(
        role: Stage,
        arity: usize,
        vk: &prover_core::engine::proof::VerifyingKey<S>,
        program: &crate::dsl::circuit::Program,
    ) -> Result<Self, &'static str>
    where
        S::Pcs: pcs::whir::mlpcs::MlPCS<Commitment = ByteDigest>,
    {
        if vk.pc_start != F::zero() {
            return Err("native recursive key authority");
        }
        vk.paired_preprocessing_layout()?;
        Ok(Self {
            role,
            arity,
            root: vk.commit,
            prep_digest: vk
                .prep_layout_digest
                .ok_or("native recursive key missing Prep identity")?,
            prep: vk
                .chip_information
                .iter()
                .map(|(id, dims)| (id.name().into_owned(), *dims))
                .collect(),
            mandatory: crate::chips::machine::VerificationAir::required(program)
                .into_iter()
                .map(|identity| identity.name().into_owned())
                .collect(),
        })
    }
}

pub struct Recorded {
    pub record: RecursionProofRecord,
    pub fields: [V; statement::WIDTH],
    pub key: Digest<V>,
    pub arity: V,
}

/// Child work available at publication, without building a controller witness.
/// Leaf and node counts include projected aliases and all IOPP commitments.
#[derive(Clone, Copy, Debug, Default)]
pub struct ChildWork {
    pub leaf: usize,
    pub node: usize,
    pub parents: usize,
    pub merkle_results: usize,
    pub transcript_results: usize,
    pub transcript_fields: usize,
    pub transcript_flush_work: usize,
    pub record_bytes: usize,
    pub leaf_units: usize,
    pub auxiliary_leaf_tiles: usize,
    pub preparation_rows: usize,
    pub grouped_rows: usize,
    pub terminal_rows: usize,
    pub opened: usize,
    pub columns: usize,
    pub sources: usize,
    pub flushes: usize,
    pub queries: usize,
    pub rounds: usize,
    pub children: usize,
}
impl ChildWork {
    pub fn hash_work(self) -> usize {
        self.leaf + self.node + self.transcript_flush_work + self.parents
    }
    pub fn add(&mut self, rhs: Self) {
        self.leaf += rhs.leaf;
        self.node += rhs.node;
        self.parents += rhs.parents;
        self.merkle_results += rhs.merkle_results;
        self.transcript_results += rhs.transcript_results;
        self.transcript_fields += rhs.transcript_fields;
        self.transcript_flush_work += rhs.transcript_flush_work;
        self.record_bytes += rhs.record_bytes;
        self.leaf_units += rhs.leaf_units;
        self.auxiliary_leaf_tiles += rhs.auxiliary_leaf_tiles;
        self.preparation_rows += rhs.preparation_rows;
        self.grouped_rows += rhs.grouped_rows;
        self.terminal_rows += rhs.terminal_rows;
        self.opened += rhs.opened;
        self.columns += rhs.columns;
        self.sources += rhs.sources;
        self.flushes += rhs.flushes;
        self.queries += rhs.queries;
        self.rounds += rhs.rounds;
        self.children += rhs.children;
    }
}

impl Registry {
    pub fn identity(&self) -> Digest {
        self.identity
    }

    pub fn new<S, A>(machine: &AirSet<S, A>) -> Result<Self, &'static str>
    where
        S: ProofProtocol,
        A: AirSchema<F>,
    {
        Self::from_chips(machine.chips.iter())
    }

    pub(crate) fn from_chips<'a, A: AirSchema<F> + 'a>(
        chips: impl IntoIterator<Item = &'a prover_core::Chip<A, F>>,
    ) -> Result<Self, &'static str> {
        let mut chips = chips.into_iter().map(|c| (c.name(), c)).collect::<Vec<_>>();
        chips.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let program_identity = |p: &Program<EF>| {
            bincode::serialize(&(
                p.main_width,
                p.prep_width,
                p.public_width,
                p.beta_power_count,
                &p.nodes,
                &p.gates,
                &p.lookups,
            ))
            .map_err(|_| "recursive reader AIR encoding")
        };
        for pair in chips.windows(2) {
            if pair[0].0 == pair[1].0
                && program_identity(pair[0].1.terminal_program())?
                    != program_identity(pair[1].1.terminal_program())?
            {
                tracing::error!("composite AIR name collision: {}", pair[0].0);
                return Err("one stable AIR name has distinct composite constraints");
            }
        }
        chips.dedup_by(|a, b| a.0 == b.0);
        if chips.is_empty()
            || chips.len() > 128
            || chips
                .iter()
                .map(|(name, _)| stable_air_id(name))
                .collect::<std::collections::BTreeSet<_>>()
                .len()
                != chips.len()
        {
            return Err("recursive reader AIR inventory");
        }
        let mut names = Vec::with_capacity(chips.len());
        let mut programs = Vec::with_capacity(chips.len());
        let mut identity = Vec::new();
        for (name, chip) in chips {
            let program = chip.terminal_program();
            if program.public_width > statement::WIDTH {
                return Err("recursive reader public input width");
            }
            bincode::serialize_into(
                &mut identity,
                &(
                    &name,
                    program.main_width,
                    program.prep_width,
                    program.public_width,
                    program.beta_power_count,
                    &program.nodes,
                    &program.gates,
                    &program.lookups,
                ),
            )
            .map_err(|_| "recursive reader AIR encoding")?;
            names.push(name);
            programs.push(program.clone());
        }
        let identity = protocol::hash::digest_limbs(&protocol::statement::hash_bytes(
            BlakePurpose::VerifyingKey,
            &identity,
        ));
        Ok(Self { names, programs, identity, regional_families: None, controller_families: None })
    }

    pub(crate) fn composite(
        regional: &Verifier<protocol::NativeRecursiveSuite>,
        controller: &Verifier<protocol::NativeRecursiveSuite>,
    ) -> Result<Self, &'static str> {
        let mut registry = Self::from_chips(regional.chips.iter().chain(&controller.chips))?;
        registry.regional_families = Some(regional.chips.iter().map(|c| c.name()).collect());
        registry.controller_families = Some(controller.chips.iter().map(|c| c.name()).collect());
        Ok(registry)
    }

    pub(crate) fn key_words<T: AbstractField + Copy>(
        &self,
        class: ConfigClass,
        role: T,
        arity: T,
        root: &[T; 16],
        prep: &[T; 16],
        mandatory: &[T],
    ) -> Vec<T> {
        let prefix = protocol::statement::native_statement_prefix(class);
        let mut words = prefix
            .chunks_exact(2)
            .map(|b| T::from_canonical_u16(u16::from_le_bytes([b[0], b[1]])))
            .collect::<Vec<_>>();
        words.extend([T::from_canonical_u16(CERTIFICATE_VERSION), role, arity]);
        words.extend(self.identity.map(|f| T::from_canonical_u32(f.as_canonical_u32())));
        words.extend_from_slice(root);
        words.extend_from_slice(prep);
        words.extend_from_slice(mandatory);
        words
    }

    pub fn key_identity(&self, key: &Key) -> Result<Digest, &'static str> {
        if key.mandatory.iter().any(|n| !self.names.contains(n))
            || protocol::statement::prep_layout_digest(&key.prep)
                .map(|d| protocol::hash::digest_limbs::<F>(&d))?
                != key.prep_digest
        {
            return Err("recursive prepared key descriptor");
        }
        NativeHasher.hash(
            BlakePurpose::ChildKey,
            &self.key_words(
                key.role.class(),
                F::from_canonical_u16(key.role.tag()),
                F::from_canonical_usize(key.arity),
                &protocol::hash::digest_limbs(key.root.as_ref()),
                &key.prep_digest,
                &self
                    .names
                    .iter()
                    .map(|n| F::from_bool(key.mandatory.contains(n)))
                    .collect::<Vec<_>>(),
            ),
        )
    }

    pub fn composite_work(
        &self,
        authority: &prover_core::schema::composite::Authority,
        proof: &crate::readers::reader::composite::Certificate,
    ) -> Result<ChildWork, String> {
        self.composite_work_and_inputs(authority, proof).map(|(work, _)| work)
    }

    pub(crate) fn composite_work_and_inputs(
        &self,
        authority: &prover_core::schema::composite::Authority,
        proof: &crate::readers::reader::composite::Certificate,
    ) -> Result<(ChildWork, MerkleExtents), String> {
        let role = statement::Statement::from_fields(&proof.statement)?.stage;
        let prep = authority.original_prep(&proof.roster)?.map(|(_, _, sources)| sources);
        self.original_work(
            role,
            pcs::whir::paired::CompactGeometry::RECURSIVE,
            prep,
            proof.families.iter().map(|f| (f.air, f.log_height)),
            proof.prep.iter().flatten().chain(&proof.main_values).map(Vec::len).sum(),
            &proof.opening,
            proof.auxiliary.as_ref(),
            &proof.joint,
        )
    }

    fn original_work<'a>(
        &self,
        role: Stage,
        geometry: pcs::whir::paired::CompactGeometry,
        prep: impl IntoIterator<Item = &'a [(String, Dimensions)]>,
        shape: impl IntoIterator<Item = (u32, u8)>,
        columns: usize,
        opening: &ChildOpeningProof,
        claims: Option<&Claims>,
        joint: &CompressedJoint,
    ) -> Result<(ChildWork, MerkleExtents), String> {
        use crate::{
            chips::transcript::merkle_path::compact::compact_merkle_extent,
            dsl::system::RecursionMerklePathRow,
        };
        use protocol::transcript::{TranscriptCandidate, TranscriptEvent, TranscriptFlush};
        use std::mem::size_of;
        let cfg = protocol::protocol_config().stage(role.class());
        let mut auxiliary = Vec::new();
        let main = shape
            .into_iter()
            .enumerate()
            .map(|(rank, (id, h))| {
                let i = self
                    .names
                    .iter()
                    .position(|name| stable_air_id(name) == id)
                    .ok_or("child work Main source")?;
                auxiliary.extend(SourceLayout::local(0, rank, h as usize, &self.programs[i]));
                Ok(Dimensions { width: self.programs[i].main_width, height: 1 << h })
            })
            .collect::<Result<Vec<_>, &str>>()?;
        let aux_columns = auxiliary.iter().map(SourceLayout::width).sum::<usize>();
        if claims.is_some() == auxiliary.is_empty()
            || claims.is_some_and(|claims| {
                claims.values.len() != auxiliary.len()
                    || claims.values.iter().zip(&auxiliary).any(|(v, s)| v.len() != s.width())
            })
        {
            return Err("child work auxiliary claims".into());
        }
        let dimensions = auxiliary.iter().map(SourceLayout::dimensions).collect::<Vec<_>>();
        let columns = columns + aux_columns;
        let prep = prep
            .into_iter()
            .filter(|p| !p.is_empty())
            .map(|p| p.iter().map(|(_, d)| *d).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let layouts = prep
            .iter()
            .map(|p| (PairedBatchKind::Preprocessed, p))
            .chain(std::iter::once((PairedBatchKind::Main, &main)))
            .chain((!dimensions.is_empty()).then_some((PairedBatchKind::P, &dimensions)))
            .map(|(kind, dims)| {
                PairedBatchLayout::with_geometry(kind, dims, geometry)
                    .map_err(|_| "child work original layout")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let physical_height = layouts
            .iter()
            .flat_map(|l| l.pools())
            .map(|p| p.physical_log_height)
            .max()
            .ok_or("child work original height")?;
        let schedule = CompactTranscriptLayout::with_geometry(
            columns,
            physical_height,
            cfg.num_queries,
            geometry,
            cfg.grinding_bits_folding != 0,
        )
        .map_err(|_| "child work original schedule")?;
        let input = opening.query_openings.pruned.as_ref().ok_or("child work input paths")?;
        let iopp = opening.iopp_pruned.as_ref().ok_or("child work IOPP paths")?;
        let mut leaf = 0;
        let mut node = 0;
        let mut leaf_units = 0;
        let mut auxiliary_leaf_tiles = 0;
        let mut parents = 0;
        let mut merkle_results = 0;
        let mut extent =
            |dims: &[Dimensions], indices: &[u32], auxiliary: bool| -> Result<_, String> {
                let rows = compact_merkle_extent(dims, indices)
                    .map_err(|err| format!("child work Merkle extent: {err:?}"))?;
                leaf += rows.leaf_blocks;
                node += rows.nodes;
                leaf_units += rows.leaf_units;
                if auxiliary {
                    auxiliary_leaf_tiles += rows.extension_tiles;
                }
                parents += rows.parents;
                merkle_results += rows.results;
                Ok(rows)
            };
        let mut physical_inputs = Vec::with_capacity(layouts.len());
        for (layout, paths) in layouts.iter().zip(&input.round_pruned) {
            let mut dimensions = layout.physical_dimensions();
            for dim in &mut dimensions {
                dim.height <<= cfg.log_blowup;
            }
            let work =
                extent(&dimensions, &paths.sorted_indices, layout.kind() == PairedBatchKind::P)?;
            physical_inputs.push((dimensions, work));
        }
        let mut iopp_extents = Vec::with_capacity(schedule.roots.len());
        for (root, paths) in schedule.roots.iter().zip(&iopp.round_pruned_proofs) {
            let height = physical_height + cfg.log_blowup - root.first_round - root.folding_bits;
            iopp_extents.push(extent(
                &[Dimensions { width: 5 << root.folding_bits, height: 1 << height }],
                &paths.sorted_indices,
                false,
            )?);
        }
        let row_rounds = joint.rounds.len();
        let row_fields = joint.rounds.iter().map(Vec::len).sum::<usize>();
        // Base events, excluding the variable number of rejected candidates.
        let transcript_fields = 19
            + 2
            + 19
            + 16
            + 3
            + statement::WIDTH
            + 19
            + 1
            + 4 * main.len()
            + 1
            + 20
            + 2
            + 19 * usize::from(claims.is_some())
            + 4 * auxiliary.len()
            + 15
            + 10 * row_rounds
            + 5 * row_fields
            + schedule.end_offset;
        // Charge framing and squeeze work separately from the number of field
        // observations; two Ext5 observations normally still require two blocks.
        let row_blocks = joint
            .rounds
            .iter()
            .map(|round| {
                // The seeded next flush consumes exactly the independent values.
                // Candidate rejection can cause an additional squeeze.
                (32 + 20 * round.len()).div_ceil(64)
            })
            .sum::<usize>();
        let transcript_flush_work = (transcript_fields - 5 * row_fields - 10 * row_rounds)
            .div_ceil(16)
            + row_blocks
            + 2 * (physical_height + 16 + cfg.num_queries);
        let opened_base =
            input.round_opened_values.iter().flatten().flatten().map(Vec::len).sum::<usize>();
        let opened_ext =
            iopp.round_opened_values.iter().flatten().flatten().map(Vec::len).sum::<usize>();
        let merkle = leaf + node + merkle_results;
        let flushes = row_rounds + physical_height + cfg.num_queries + 7;
        let transcript_parents = (4 * transcript_fields + 32 * flushes) / 1024;
        parents += transcript_parents;
        let transcript_results = transcript_parents.min(flushes);
        let record_bytes = 4
            * (merkle
                * (size_of::<RecursionMerklePathRow>()
                    + size_of::<blake3_air::blake3::CompressionInput>())
                + parents * size_of::<crate::chips::transcript::blake3::MergeSource>()
                + transcript_fields
                    * (size_of::<TranscriptEvent>() + 2 * size_of::<TranscriptCandidate>())
                + transcript_flush_work
                    * (size_of::<TranscriptFlush>()
                        + size_of::<crate::chips::transcript::blake3::BlockSource>())
                + (opened_base + 5 * opened_ext) * size_of::<F>()
                + (columns + opened_ext) * 256);
        let preparation_rows = layouts.iter().map(|layout| layout.preparation_rows()).sum();
        let grouped_rows =
            iopp.round_pruned_proofs.iter().map(|proof| proof.sorted_indices.len()).sum();
        let terminal_rows = 1 + crate::chips::whir::terminal::operation_count(
            schedule.terminal_len.ilog2() as usize,
        );
        Ok((
            ChildWork {
                leaf,
                node,
                parents,
                merkle_results,
                transcript_results,
                transcript_fields,
                transcript_flush_work,
                record_bytes,
                leaf_units,
                auxiliary_leaf_tiles,
                opened: opened_base + 5 * opened_ext,
                columns,
                sources: main.len() + auxiliary.len() + prep.iter().map(Vec::len).sum::<usize>(),
                flushes,
                queries: cfg.num_queries,
                rounds: schedule.roots.len(),
                children: 1,
                preparation_rows,
                grouped_rows,
                terminal_rows,
            },
            MerkleExtents { inputs: physical_inputs, iopp: iopp_extents },
        ))
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ProducerWork {
    pub ops: WorkVector,
    pub overlap_bytes: usize,
    pub workspace: usize,
    pub output_bytes: usize,
    pub predicted_seal_bytes: Option<usize>,
    pub seal_size_upper_bound: Option<usize>,
    pub next: ChildWork,
}

pub fn forecast_compression(input: ChildWork) -> usize {
    input.hash_work() + 32 * (1 + input.children)
}

pub fn compact_terminal_rows(height: usize) -> usize {
    1 + crate::chips::whir::terminal::operation_count(
        height.min(pcs::whir::paired::CORE_TERMINAL_BITS),
    )
}

pub fn forecast_rows(identity: &prover_core::ir::air::ChipIdentity, input: ChildWork) -> usize {
    use ::protocol::chip::{ChipIdentity, StaticChip};
    let identity = match identity {
        ChipIdentity::Scoped(chip) => chip.as_ref(),
        chip => chip,
    };
    let ChipIdentity::Static(chip) = identity else {
        return 0;
    };
    match chip {
        StaticChip::WhirPrefix | StaticChip::WhirChildPrefix | StaticChip::WhirBundlePrefix => {
            input.preparation_rows
        }
        StaticChip::WhirGroupFold | StaticChip::WhirRosterGroupFold => input.grouped_rows,
        StaticChip::WhirTerminal => input.terminal_rows,
        StaticChip::Blake3Merge => input.parents,
        StaticChip::Blake3MerklePath => input.leaf + input.node + input.merkle_results,
        StaticChip::Blake3TranscriptInput => {
            input.transcript_fields.div_ceil(16) + input.flushes + input.transcript_results
        }
        StaticChip::Blake3TranscriptState => input.flushes * 4,
        StaticChip::Blake3Block => 32 * (1 + input.children),
        StaticChip::WhirLeafBase | StaticChip::WhirRosterLeafBase => input.leaf,
        StaticChip::WhirLeafExt | StaticChip::WhirRosterLeafExt => input.auxiliary_leaf_tiles,
        StaticChip::WhirInput | StaticChip::WhirRosterInput => input.leaf + input.leaf_units,
        StaticChip::WhirMerkle => input.leaf_units + input.rounds + 2 * input.children,
        StaticChip::WhirColumn | StaticChip::PrepProjection => input.columns,
        StaticChip::WhirCoefficient => input.columns.div_ceil(4),
        StaticChip::WhirBatchEq => crate::chips::whir::batch_eq::ROWS_PER_PROOF * input.children,
        StaticChip::WhirSource
        | StaticChip::WhirHartSource
        | StaticChip::WhirPool
        | StaticChip::WhirHartPool
        | StaticChip::WhirBundlePool
        | StaticChip::WhirRosterSource
        | StaticChip::WhirRosterPool => input.sources,
        StaticChip::WhirRound | StaticChip::WhirBundleRound | StaticChip::WhirRosterRound => {
            input.rounds * 16 + input.children * 16
        }
        StaticChip::WhirQuery => input.queries,
        StaticChip::Range8 => input.leaf + input.node,
        _ => 0,
    }
}

pub fn auxiliary_leaf_tiles(work: &pcs::whir::mlpcs::CpuPcsWork) -> usize {
    work.reader_leaves.iter().map(|&(bytes, rows)| rows * (bytes / 20).div_ceil(16)).sum()
}

/// Price from the same source catalogue as finishing admission. Future path
/// aliases, transcript rejections and dynamic record packing are forecasts.
pub fn producer_work<S: ProofProtocol>(
    catalog: &SourceCatalog,
    config: &S,
    role: Stage,
    input: ChildWork,
    seal: Option<(
        &Verifier<crate::seal::config::TerminalSuite>,
        &prover_core::engine::proof::VerifyingKey<crate::seal::config::TerminalSuite>,
        &zkdtvm_verifier::SealModeVk,
    )>,
    bounded_host: bool,
) -> Result<ProducerWork, &'static str> {
    use pcs::whir::mlpcs::MlPCS;
    let compression = forecast_compression(input);
    let shapes = catalog
        .forecast_shapes(role == Stage::Seal, compression, |_, chip| forecast_rows(chip, input));
    let source = catalog.inventory(&shapes, role)?;
    let predicted_seal_bytes = seal
        .map(|(machine, key, mode)| {
            crate::seal::proof::predicted_seal_bytes(&shapes, machine, key, mode)
        })
        .transpose()?;
    let compact = role != Stage::Seal;
    let stack = if compact { None } else { config.target_stack_log_height(Some(source.height)) };
    let opts = |kind| config.batch_commit_options(kind, stack);
    let pcs = config.pcs();
    let main = pcs.cpu_batch_work(&source.main, opts(PairedBatchKind::Main))?;
    let prep = pcs.cpu_batch_work(&source.prep, opts(PairedBatchKind::Preprocessed))?;
    let auxiliary = pcs.cpu_batch_work(&source.auxiliary, opts(PairedBatchKind::P))?;
    let height = main.height.max(prep.height).max(auxiliary.height);
    let iopp = pcs.cpu_iopp_work(height, compact)?;
    let columns = source.main.iter().chain(&source.prep).map(|d| d.width).sum::<usize>()
        + source.auxiliary.iter().map(|d| d.width / 5).sum::<usize>();
    let cfg = protocol::protocol_config().stage(role.class());
    let mut next = ChildWork::default();
    if compact {
        let schedule = CompactTranscriptLayout::with_geometry(
            columns,
            height,
            cfg.num_queries,
            S::compact_geometry(),
            cfg.grinding_bits_folding != 0,
        )
        .map_err(|_| "future Compact transcript inventory")?;
        let row_fields = source.phase.auxiliary_degree * source.height;
        let transcript_fields = 19
            + 2
            + 19
            + 16
            + 3
            + statement::WIDTH
            + 19
            + 1
            + 4 * source.main.len()
            + 1
            + 20
            + 2
            + 19
            + 4 * source.auxiliary.len()
            + 15
            + 10 * source.height
            + 5 * row_fields
            + schedule.end_offset;
        let flushes = source.height
            + height
            + cfg.num_queries
            + 7
            + schedule.rounds.iter().filter(|r| r.pow_offset.is_some()).count();
        let (parents, results) = protocol::blake3::tree_work(
            main.reader_leaves
                .iter()
                .chain(&prep.reader_leaves)
                .chain(&auxiliary.reader_leaves)
                .chain(&iopp.reader_leaves)
                .copied(),
        );
        let transcript_parents = (4 * transcript_fields + 32 * flushes) / 1024;
        next = ChildWork {
            parents: parents + transcript_parents,
            merkle_results: results,
            transcript_results: transcript_parents.min(flushes),
            leaf: main.leaf + prep.leaf + auxiliary.leaf + iopp.leaf,
            node: main.nodes + prep.nodes + auxiliary.nodes + iopp.nodes,
            opened: main.opened + prep.opened + auxiliary.opened + iopp.opened,
            columns,
            sources: source.main.len() + source.prep.len() + source.auxiliary.len(),
            leaf_units: main.leaf_units + prep.leaf_units + auxiliary.leaf_units + iopp.leaf_units,
            transcript_fields,
            auxiliary_leaf_tiles: auxiliary_leaf_tiles(&auxiliary),
            transcript_flush_work: transcript_fields.div_ceil(16) + 2 * flushes,
            flushes,
            queries: cfg.num_queries,
            rounds: schedule.roots.len(),
            children: 1,
            preparation_rows: main.preparation_rows
                + prep.preparation_rows
                + auxiliary.preparation_rows,
            grouped_rows: iopp.grouped_rows,
            terminal_rows: compact_terminal_rows(height),
            record_bytes: 0,
        };
    }
    let workspace = source.workspace(config, bounded_host)?[0] + 2 * input.record_bytes;
    let output_bytes = if compact { source.compact_output(config)? } else { 2 << 20 };
    let mut ops = WorkVector::new(StageKind::from(role));
    for work in [&main, &auxiliary] {
        ops.add_pcs(work);
    }
    ops.add_opening(&iopp);
    ops.row_ops = source.phase.row_ops as u64;
    ops.sync_rounds = (source.height + height.saturating_sub(cfg.log_final_poly_len)) as u32;
    ops.host_hash_work = input.hash_work() as u64;
    ops.host_opened = input.opened as u64;
    Ok(ProducerWork {
        ops,
        overlap_bytes: 0,
        workspace,
        output_bytes,
        predicted_seal_bytes,
        seal_size_upper_bound: None,
        next,
    })
}

pub type Discovery = prover_core::engine::working_set::Discovery;

/// The ready reader has recorded once. Install the exact record and every
/// later phase's credit before any trace is materialized.
pub fn finish_admission<S>(
    machine: &Verifier<S>,
    catalog: &SourceCatalog,
    role: Stage,
    record: &mut crate::dsl::system::RecursionRecord,
    discovery: Option<Discovery>,
    bounded_host: bool,
) -> Result<
    (
        Option<prover_core::engine::working_set::Lease>,
        Option<prover_core::engine::working_set::LocalWorkspace>,
        Option<prover_core::engine::working_set::Lease>,
        Vec<(String, usize)>,
    ),
    String,
>
where
    S: ProofProtocol,
{
    let shapes = machine
        .chips
        .iter()
        .filter(|chip| chip.air.included(record))
        .map(|c| {
            c.air
                .num_rows(record)
                .map(|rows| (c.name(), rows))
                .ok_or("recursive trace row authority")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let Some(discovery) = discovery else { return Ok((None, None, None, shapes)) };
    let record_bytes = record.owned_bytes();
    let compact = role != Stage::Seal;
    let sources = catalog.inventory(&shapes, role)?;
    let output = if compact { sources.compact_output(machine.config())? } else { 2 << 20 };
    let [bytes, early, rows, opening, base, device_algebra] =
        sources.workspace(machine.config(), bounded_host)?;
    if prover_core::diag_enabled() {
        tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_FOLD_FINISH role={role:?} record_bytes={record_bytes} workspace={bytes} output={output} heights={shapes:?}");
    }
    let lease = discovery.finish(record_bytes + bytes + output, output)?;
    // Output is the retained floor; only the remaining credit may be counted
    // as a future release while another recorder waits.
    let result = lease.carve(output)?;
    let record = lease.carve(record_bytes)?;
    Ok((
        Some(record),
        Some(
            prover_core::engine::working_set::LocalWorkspace::admitted(
                std::sync::Arc::new(lease),
                early,
                rows,
                opening,
                None,
            )
            .with_limits(base)
            .with_device_algebra(device_algebra),
        ),
        Some(result),
        shapes,
    ))
}

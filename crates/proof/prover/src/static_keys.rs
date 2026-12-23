//! Static packet proving over independent application-authorized P roots.

use p3_field::{AbstractField, PrimeField32};
use p3_matrix::{dense::RowMajorMatrix, Matrix};
use prover_core::{
    engine::{
        proof::{ProvingKey, VerifyingKey},
        raw::{BackendTrace, RowBacking},
        trace::{CompressedMatrix, PaddingRow},
    },
    ir::air::AirSchema,
    protocol::{hash::digest_limbs, HartSuite as S, Val as F},
    schema::{
        manifest::{
            tree::{integer, Digest, NativeHasher},
            MemberDescription, MemberKind, SourceDescription,
        },
        static_provider::{
            catalog_empty, catalog_node, CatalogAuthority, CatalogKind, CatalogWindow,
            PreprocessingSource,
        },
    },
    AirSet, Chip,
};
use rv64::witness::DeviceWitness;
use rv64_air::static_provider::{self as air, StaticAir, StaticRecord};
use std::sync::Arc;

/// This entire authority is setup-owned, before private execution. Block
/// geometry follows the finite Static profile, never a per-block verifier key.
pub struct StaticCatalog {
    pub authority: CatalogAuthority,
    pub blocks: Vec<Arc<PreprocessingSource>>,
    tree: Vec<Vec<Digest>>,
    _working_set: Option<prover_core::engine::working_set::Lease>,
}
impl StaticCatalog {
    pub fn new_with_budget(
        program: &super::window::Program,
        kind: CatalogKind,
        budget: Option<&Arc<prover_core::engine::working_set::WorkingSet>>,
    ) -> Result<Self, String> {
        let log_capacity = air::log_capacity(kind);
        let rows = match kind {
            CatalogKind::Program => {
                if program.rom.len() > 1 << log_capacity {
                    return Err("Program dictionary exceeds 2^23 static instructions".into());
                }
                super::dictionary::rom_dictionary(&program.rom)
            }
            CatalogKind::Image => super::dictionary::image_dictionary(&program.ordered_memory),
        };
        let count = rows.main.height();
        if count == 0 || count > protocol::chip::MAX_STATIC_CATALOG_ROWS {
            return Err("Static catalog domain".into());
        }
        let working_set = budget
            .map(|b| -> Result<_, String> {
                Ok(b.reserve(
                    count
                        .checked_mul(kind.width())
                        .and_then(|n| n.checked_mul(64))
                        .ok_or("Static catalog storage size")?,
                    "Static original P and catalog storage",
                )?)
            })
            .transpose()?;
        let mut blocks = Vec::new();
        let mut leaves = Vec::new();
        use prover_core::ProofProtocol;
        let mut config = S::default();
        if let Some(bank) = budget.and_then(|b| b.cpu_dft()) {
            config.share_cpu_twiddles(bank);
        }
        let mut commit = |matrix: CompressedMatrix<F>| -> Result<(), &'static str> {
            let n = matrix.main.height();
            let height = matrix.total_height.ilog2();
            let original = PreprocessingSource::commit(
                &config,
                vec![prover_core::engine::backend::OriginalMatrix::new(matrix)],
            );
            leaves.push(prover_core::schema::static_provider::leaf(
                &mut NativeHasher,
                kind,
                &integer::<F>(blocks.len() as u64),
                &[F::from_canonical_u16(n as u16), F::from_canonical_usize(n >> 16)],
                F::from_canonical_u32(height),
                &digest_limbs(original.root.as_ref()),
            )?);
            blocks.push(Arc::new(original));
            Ok(())
        };
        if count <= 1 << log_capacity {
            commit(rows)?;
        } else {
            let width = kind.width();
            for values in rows.main.values.chunks(width << log_capacity) {
                let n = values.len() / width;
                commit(CompressedMatrix::new(
                    RowMajorMatrix::new(values.to_vec(), width),
                    PaddingRow::Zero { width },
                    n.next_power_of_two(),
                ))?;
            }
        }
        for i in leaves.len()..leaves.len().next_power_of_two() {
            leaves.push(catalog_empty(&mut NativeHasher, kind, &integer::<F>(i as u64))?);
        }
        let mut tree = vec![leaves];
        while tree.last().unwrap().len() > 1 {
            let level = tree.len() - 1;
            tree.push(
                tree[level]
                    .chunks_exact(2)
                    .map(|pair| catalog_node(&mut NativeHasher, kind, level, &pair[0], &pair[1]))
                    .collect::<Result<_, _>>()?,
            );
        }
        let tree_height = tree.len() - 1;
        let root = prover_core::schema::static_provider::header(
            &mut NativeHasher,
            kind,
            &integer::<F>(count as u64),
            tree_height,
            log_capacity,
            &tree[tree_height][0],
        )?;
        Ok(Self {
            authority: CatalogAuthority { kind, count, tree_height, root },
            blocks,
            tree,
            _working_set: working_set,
        })
    }
    fn window(&self, index: usize) -> CatalogWindow {
        CatalogWindow {
            root: digest_limbs(self.blocks[index].root.as_ref()),
            siblings: (0..self.tree.len() - 1)
                .map(|level| self.tree[level][(index >> level) ^ 1])
                .collect(),
        }
    }
}
pub struct StaticKeys<P = ProvingKey<S>> {
    pub machine: AirSet<S, StaticAir>,
    pub proving: P,
    pub verifying: VerifyingKey<S>,
    pub authority: CatalogAuthority,
}
pub struct Selected {
    pub slot: usize,
    pub height: usize,
    pub root: [F; 16],
}
fn integer_value(limbs: &[F]) -> Result<u64, &'static str> {
    let mut value = 0u64;
    for (i, v) in limbs.iter().enumerate() {
        let n = v.as_canonical_u32();
        if n > 65535 {
            return Err("Static integer limb");
        }
        value |= u64::from(n) << (16 * i);
    }
    Ok(value)
}
impl StaticKeys {
    pub fn setup_with_budget(
        authority: CatalogAuthority,
        budget: Option<std::sync::Arc<prover_core::engine::working_set::WorkingSet>>,
    ) -> Result<Self, String> {
        let mut machine = AirSet::new(
            S::default(),
            vec![Chip::new_terminal(StaticAir { slot: authority.kind.tag() })],
            air::PUBLIC_WIDTH,
        );
        machine.set_working_set(budget)?;
        let (proving, verifying) = machine.setup(Default::default(), vec![])?;
        Ok(Self { machine, proving, verifying, authority })
    }

    pub(super) fn commit_counts<B: crate::backend::CoreBackend>(
        &self,
        catalog: &StaticCatalog,
        index: usize,
        ordinal: u64,
        counts: &[u32],
        backend: &B,
        pass: super::packet::CommitPass,
    ) -> Result<super::unit::Pending<B>, &'static str> {
        self.commit_selected(catalog, index, ordinal, backend, pass, |slot, prep, root| {
            Ok(StaticRecord::new(slot, prep, counts, index as u64, root)?.into_trace().into())
        })
    }

    pub(super) fn commit_resident<B: crate::backend::CoreBackend>(
        &self,
        catalog: &StaticCatalog,
        index: usize,
        ordinal: u64,
        trace: &BackendTrace<B::Resident>,
        backend: &B,
        pass: super::packet::CommitPass,
    ) -> Result<super::unit::Pending<B>, &'static str> {
        self.commit_selected(catalog, index, ordinal, backend, pass, |_, prep, _| {
            let rows = trace.rows();
            let dimensions = rows.dimensions();
            if dimensions.width != air::WIDTH
                || dimensions.height != prep.total_height
                || rows.extent() != (0..prep.main.height())
            {
                return Err("Static provider geometry");
            }
            Ok(trace.clone())
        })
    }

    fn commit_selected<B: crate::backend::CoreBackend>(
        &self,
        catalog: &StaticCatalog,
        index: usize,
        ordinal: u64,
        backend: &B,
        pass: super::packet::CommitPass,
        trace: impl FnOnce(
            usize,
            &CompressedMatrix<F>,
            [F; 16],
        ) -> Result<BackendTrace<B::Resident>, &'static str>,
    ) -> Result<super::unit::Pending<B>, &'static str> {
        if catalog.authority.kind != self.authority.kind
            || catalog.authority.root != self.authority.root
        {
            return Err("Static selection authority");
        }
        let block = catalog.blocks.get(index).ok_or("Static selection index")?;
        let prep = &block.sources()[0];
        let slot = self.authority.kind.tag();
        let name = air::name(slot);
        let profile = super::packing::Profile::DICTIONARIES[slot];
        let root = digest_limbs(block.root.as_ref());
        let public = air::statement(index as u64, prep.main.height(), root);
        let shape = [(name.clone(), prep.total_height.ilog2() as usize)];
        let rows = super::unit::MainRows::materialize(
            profile,
            ordinal,
            &self.machine,
            &self.proving,
            &shape,
            &block.dimensions,
            true,
            |_| Ok((vec![(name.clone(), trace(slot, prep, root)?)], public, None)),
        )?;
        let mut pending = rows.commit(self.machine.config(), backend, pass)?;
        pending.bind_catalog(
            self.machine.chips[0].identity(),
            Arc::clone(block),
            catalog.window(index),
        );
        Ok(pending)
    }
}

impl<P> StaticKeys<P> {
    pub(super) fn selected_geometry(
        &self,
        statement: &[F],
        names: &[String],
        heights: &[usize],
        membership: &[CatalogWindow],
        openings: usize,
    ) -> Result<Vec<Selected>, &'static str> {
        let slot = self.authority.kind.tag();
        if statement.len() != air::PUBLIC_WIDTH
            || names != [air::name(slot)]
            || heights.len() != 1
            || membership.len() != 1
            || openings != 1
        {
            return Err("Static native inventory");
        }
        let index = usize::try_from(integer_value(&statement[..4])?).map_err(|_| "Static index")?;
        let count = integer_value(&statement[4..6])? as usize;
        let authority = &self.authority;
        let log_capacity = air::log_capacity(authority.kind);
        let start = index.checked_mul(1 << log_capacity).ok_or("Static start overflow")?;
        if start >= authority.count || count != (authority.count - start).min(1 << log_capacity) {
            return Err("Static canonical block geometry/order");
        }
        let height = count.next_power_of_two().ilog2() as usize;
        if heights[0] != height {
            return Err("Static original P/Main height");
        }
        let root = statement[air::ROOT..].try_into().unwrap();
        let window = &membership[0];
        if window.root != root || window.siblings.len() != authority.tree_height {
            return Err("Static membership geometry");
        }
        let mut node = prover_core::schema::static_provider::leaf(
            &mut NativeHasher,
            authority.kind,
            &integer::<F>(index as u64),
            &[F::from_canonical_u16(count as u16), F::from_canonical_usize(count >> 16)],
            F::from_canonical_usize(height),
            &root,
        )?;
        for (level, sibling) in window.siblings.iter().enumerate() {
            node = if index >> level & 1 == 0 {
                catalog_node(&mut NativeHasher, authority.kind, level, &node, sibling)?
            } else {
                catalog_node(&mut NativeHasher, authority.kind, level, sibling, &node)?
            };
        }
        let actual = prover_core::schema::static_provider::header(
            &mut NativeHasher,
            authority.kind,
            &integer::<F>(authority.count as u64),
            authority.tree_height,
            log_capacity,
            &node,
        )?;
        if actual != authority.root {
            return Err("Static application authority");
        }
        Ok(vec![Selected { slot, height, root }])
    }
    pub fn description_geometry(&self, names: &[String], heights: &[usize]) -> MemberDescription {
        let root_sources = names
            .iter()
            .zip(heights)
            .map(|(_, &log_height)| SourceDescription {
                identity: self.machine.chips[0].identity(),
                log_height,
                width: air::WIDTH,
            })
            .collect::<Vec<_>>();
        MemberDescription {
            kind: MemberKind::Static,
            sources: Vec::new(),
            source_indices: Vec::new(),
            root_sources,
        }
    }
}

/// Per-row demand for the program and image catalogs.
pub struct Demand<W: DeviceWitness> {
    pub program: Vec<u32>,
    image: Vec<u32>,
    pub(super) device_program: Option<W::ProgramCounts>,
    pub(super) device_image: Option<W::ImageCounts>,
}

impl<W: DeviceWitness> Demand<W> {
    pub fn new(
        catalogs: &[StaticCatalog; 2],
        [program_on_device, image_on_device]: [bool; 2],
    ) -> Self {
        Self {
            program: if program_on_device {
                Vec::new()
            } else {
                vec![0; catalogs[0].authority.count]
            },
            image: if image_on_device { Vec::new() } else { vec![0; catalogs[1].authority.count] },
            device_program: None,
            device_image: None,
        }
    }

    pub(super) fn image(&mut self, row_index: usize) {
        self.image[row_index] = 1;
    }

    pub fn prove<Sink: super::packet::NativeSink<Witness = W>>(
        self,
        registry: &super::packet::Registry,
        emit: &mut Sink,
    ) -> Result<(), String> {
        use super::{packet::Sealed, packing::Profile};
        let catalogs = &registry.facts.catalogs;
        for (kind, counts) in [self.program, self.image].into_iter().enumerate() {
            let mut ordinal = 0u64;
            let profile = Profile::DICTIONARIES[kind];
            let capacity = 1 << air::log_capacity(catalogs[kind].authority.kind);
            let admits = |emit: &Sink, index: usize| {
                let height = catalogs[kind].blocks[index].dimensions[0].height.ilog2() as usize;
                emit.admits_reader(profile, &[&[(air::name(kind), height)]])
                    .then_some(())
                    .ok_or("Static dictionary block exceeds recursive capacity")
            };
            let witness_start = prover_core::witness_diagnostics().then(std::time::Instant::now);
            let blocks = if kind == CatalogKind::Image.tag() {
                self.device_image.as_ref().map(|source| emit.image_witness(source, capacity))
            } else {
                self.device_program.as_ref().map(|source| emit.program_witness(source, capacity))
            }
            .transpose()?;
            if let Some(blocks) = blocks {
                let timing = witness_start.map(|start| (start, start.elapsed().as_nanos()));
                if blocks.len() != catalogs[kind].blocks.len() {
                    return Err("Static device block inventory".into());
                }
                for (index, trace) in blocks.into_iter().enumerate() {
                    let Some(trace) = trace else {
                        continue;
                    };
                    admits(emit, index)?;
                    emit.submit(registry, Sealed::DeviceStatic { ordinal, kind, index, trace })?;
                    ordinal += 1;
                }
                if let Some((start, witness_ns)) = timing {
                    tracing::debug!(
                        target: "zkdtvm::diagnostics", "ZKDTVM_STATIC_DEVICE profile={profile:?} catalog_rows={} blocks={} submitted={ordinal} wait_and_witness_ns={} total_ns={}",
                        catalogs[kind].authority.count,
                        catalogs[kind].blocks.len(),
                        witness_ns,
                        start.elapsed().as_nanos(),
                    );
                }
                continue;
            }
            for (index, counts) in counts.chunks(capacity).enumerate() {
                if counts.iter().all(|&n| n == 0) {
                    continue;
                }
                admits(emit, index)?;
                let mut payload = prover_core::engine::working_set::Payload::new(
                    registry.providers[kind].machine.working_set.clone(),
                );
                payload.ensure(std::mem::size_of_val(counts))?;
                emit.submit(
                    registry,
                    Sealed::Static { ordinal, kind, index, counts: counts.to_vec(), payload },
                )?;
                ordinal = ordinal.checked_add(1).ok_or("Static packet ordinal overflow")?;
            }
        }
        Ok(())
    }
}

impl StaticKeys<()> {
    pub fn from_verifying(verifying: VerifyingKey<S>, authority: CatalogAuthority) -> Self {
        let machine = AirSet::new(
            S::default(),
            vec![Chip::new_terminal(StaticAir { slot: authority.kind.tag() })],
            air::PUBLIC_WIDTH,
        );
        Self { machine, proving: (), verifying, authority }
    }
}

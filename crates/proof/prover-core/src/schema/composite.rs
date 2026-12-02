//! Scoped recursive algebra and same-point authentication of prepared roots.

use crate::{
    engine::{
        auxiliary::{self, Claims, LocalProof, LocalReplay, MemberEndpoint, PreparedLocal},
        backend::{Backend, Batch, Original as CommitmentStorage, OriginalMatrix},
        proof::detach_original,
        raw::{BackendTrace, RowBacking},
        recursive::{bind_statement, CompressedJoint, OriginalDirectory, PrepOriginal},
        rows::PrepRows,
        trace::CompressedMatrix,
        working_set::LocalWorkspace,
    },
    ir::air::AirSchema,
    protocol::{
        hash::{BlakePurpose, ByteDigest},
        staged::ProtocolDriver,
        traits::{OpeningProof, ProverData},
        Challenge as E, Val as F,
    },
    schema::{
        statement::{Stage, Statement},
        virtual_prep::{FamilyPlacement, PlacedRows},
    },
    AirSet, Chip, ProofProtocol,
};
use p3_field::AbstractField;
use p3_matrix::{compressed::PaddingRow, dense::RowMajorMatrix, Dimensions, Matrix};
use p3_maybe_rayon::prelude::*;
use pcs::whir::{mlpcs::MlPCS, paired::CompactGeometry, PairedBatchKind};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub const MAX_PARTS: usize = 64;
/// The Join binds ports, while placement consumes physical readers.
pub const MAX_FRAGMENTS: usize = 128;
pub const JOIN_CAPACITIES: [usize; 14] = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 80, 96, 112, 128];
pub const VERSION: u16 = 1;
pub const MAX_FRONTIER_CHILDREN: usize = 4;
pub const DOMAIN: usize = 0x434f4d; // "COM"

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ComponentRole {
    Common,
    Fragment { profile: u8 },
    SharedFragment { profile: u8, members: u8 },
    Join { fragments: u8, complete: bool },
    Controller { stage: Stage, arity: u8 },
}

impl ComponentRole {
    pub const fn fragment_ports(self) -> usize {
        match self {
            Self::Fragment { .. } => 1,
            Self::SharedFragment { members, .. } => members as usize,
            _ => 0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ComponentKey {
    pub role: ComponentRole,
    pub root: ByteDigest,
    pub prep: Vec<(String, Dimensions)>,
    /// Canonical source ordinals in the common physical origin.
    pub common_prep: Vec<usize>,
    pub required: Vec<String>,
}

pub struct PreparedComponent<P> {
    pub key: ComponentKey,
    matrices: Vec<OriginalMatrix>,
    data: Option<P>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct PrepSlice {
    pub source: usize,
    pub start: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CatalogPrep {
    pub root: ByteDigest,
    pub sources: Vec<(String, Dimensions)>,
    /// Maps each common or fragment Prep source into its height pool.
    pub components: BTreeMap<usize, Vec<PrepSlice>>,
}

// Beyond every component ID, so the optional cold root follows the selected Join.
pub const COLD_PREP_ID: usize = u16::MAX as usize + 1;
pub const COLD_PREP_SLOT: usize = 2;

pub struct PreparedCatalog<P> {
    pub key: CatalogPrep,
    pub matrices: Vec<OriginalMatrix>,
    pub data: P,
}

impl<P> PreparedCatalog<P> {
    pub fn prepare<'a, S>(
        config: &S,
        components: impl Iterator<Item = (usize, &'a Arc<PreparedComponent<P>>)>,
        retain: bool,
    ) -> (CatalogPrep, Option<Self>)
    where
        S: ProofProtocol<ProverData = P>,
        S::Pcs: MlPCS<Commitment = ByteDigest>,
        P: 'a,
    {
        let mut by_height = BTreeMap::new();
        let mut slices = BTreeMap::new();
        for (component, part) in components {
            slices.insert(component, vec![PrepSlice { source: 0, start: 0 }; part.matrices.len()]);
            for (source, matrix) in part.matrices.iter().enumerate() {
                by_height.entry(matrix.total_height).or_insert_with(Vec::new).push((
                    component,
                    source,
                    matrix.as_ref(),
                ));
            }
        }
        let mut sources = Vec::with_capacity(by_height.len());
        let mut matrices = Vec::with_capacity(by_height.len());
        for (source, (height, matrices_at_height)) in by_height.into_iter().rev().enumerate() {
            let mut width = 0;
            let mut stored = 0;
            let mut padding = Vec::new();
            for &(component, index, matrix) in &matrices_at_height {
                slices.get_mut(&component).unwrap()[index] = PrepSlice { source, start: width };
                width += matrix.width();
                let footprint =
                    if matrix.padding_position == p3_matrix::compressed::PaddingPosition::Front {
                        matrix.total_height
                    } else {
                        matrix.main.height()
                    };
                stored = stored.max(footprint);
                padding.extend_from_slice(&matrix.cached_padding_row);
            }
            let mut data = vec![F::zero(); stored * width];
            data.par_chunks_mut(width).enumerate().for_each(|(row, dst)| {
                for &(component, index, matrix) in &matrices_at_height {
                    let start = slices[&component][index].start;
                    let cols = matrix.width();
                    let row = if matrix.is_padding_row(row) {
                        matrix.cached_padding_row.as_slice()
                    } else {
                        let offset = matrix.to_main_index(row) * cols;
                        &matrix.main.values[offset..offset + cols]
                    };
                    dst[start..start + cols].copy_from_slice(row);
                }
            });
            let padding =
                if stored == height { PaddingRow::None } else { PaddingRow::General(padding) };
            matrices.push(OriginalMatrix::new(CompressedMatrix::new(
                RowMajorMatrix::new(data, width),
                padding,
                height,
            )));
            let chip = ::protocol::chip::ChipIdentity::PrepPool(height.ilog2() as u8);
            sources.push((chip.name().into_owned(), Dimensions { width, height }));
        }
        let options = config.batch_commit_options(PairedBatchKind::Preprocessed, None);
        let evaluations = matrices.iter().map(AsRef::as_ref).collect();
        let (root, data) = if retain {
            let (root, data) = config.pcs().commit_with_options(evaluations, options);
            (root, Some(data))
        } else {
            (config.commit_preprocessing_root(evaluations, options), None)
        };
        let key = CatalogPrep { root, sources, components: slices };
        let prepared = data.map(|data| Self { key: key.clone(), matrices, data });
        (key, prepared)
    }
}

impl<P> PreparedComponent<P> {
    pub fn matrix_bytes(&self) -> usize {
        let field = std::mem::size_of::<F>();
        self.matrices
            .iter()
            .map(|m| {
                (m.main.values.capacity() + m.cached_padding_row.capacity()) * field
                    + std::mem::size_of::<CompressedMatrix<F>>()
            })
            .sum::<usize>()
            + self.matrices.capacity() * std::mem::size_of::<OriginalMatrix>()
    }

    pub fn from_key<S>(
        pk: &crate::engine::proof::ProvingKey<S>,
        prep: Vec<(String, Dimensions)>,
        required: Vec<String>,
        role: ComponentRole,
    ) -> Self
    where
        S: ProofProtocol<ProverData = P>,
        S::Pcs: MlPCS<Commitment = ByteDigest>,
        P: Clone,
    {
        let matrices = prep
            .iter()
            .map(|(name, _)| {
                let index = pk
                    .chip_ordering
                    .iter()
                    .find(|(id, _)| id.name().as_ref() == name)
                    .map(|(_, &index)| index)
                    .expect("trusted original preprocessing source");
                pk.traces[index].clone()
            })
            .collect();
        Self {
            key: ComponentKey { role, root: pk.commit, prep, common_prep: Vec::new(), required },
            matrices,
            data: Some(pk.data.clone()),
        }
    }

    pub fn prepare<S>(
        config: &S,
        role: ComponentRole,
        mut matrices: Vec<(String, CompressedMatrix<F>)>,
        required: Vec<String>,
        retain_matrices: bool,
    ) -> Result<Self, &'static str>
    where
        S: ProofProtocol<ProverData = P>,
        S::Pcs: MlPCS<Commitment = ByteDigest>,
    {
        if matrices.is_empty()
            || S::compact_geometry() != CompactGeometry::RECURSIVE
            || matrices.iter().map(|(n, _)| n).collect::<BTreeSet<_>>().len() != matrices.len()
        {
            return Err("composite Prep source inventory");
        }
        matrices
            .sort_unstable_by(|a, b| b.1.total_height.cmp(&a.1.total_height).then(a.0.cmp(&b.0)));
        let (root, data) = match role {
            ComponentRole::Controller { .. } => {
                let (root, data) = config.pcs().commit_with_options(
                    matrices.iter().map(|(_, m)| m).collect(),
                    config.batch_commit_options(PairedBatchKind::Preprocessed, None),
                );
                (root, Some(data))
            }
            ComponentRole::Join { .. } => (
                config.commit_preprocessing_root(
                    matrices.iter().map(|(_, m)| m).collect(),
                    config.batch_commit_options(PairedBatchKind::Preprocessed, None),
                ),
                None,
            ),
            _ => (ByteDigest::from([0; 32]), None),
        };
        let (prep, matrices) = matrices
            .into_iter()
            .map(|(name, m)| {
                (
                    (name, Dimensions { width: m.width(), height: m.total_height }),
                    retain_matrices.then(|| OriginalMatrix::new(m)),
                )
            })
            .unzip::<_, _, Vec<_>, Vec<_>>();
        Ok(Self {
            key: ComponentKey { role, root, prep, common_prep: Vec::new(), required },
            matrices: matrices.into_iter().flatten().collect(),
            data,
        })
    }

    /// Materialize the authenticated opening storage for the selected join.
    /// Setup already bound the root, so the regenerated LDE must match it.
    pub fn prepare_join_opening<S>(&self, config: &S) -> Result<Self, &'static str>
    where
        S: ProofProtocol<ProverData = P>,
        S::Pcs: MlPCS<Commitment = ByteDigest>,
    {
        let options = config.batch_commit_options(PairedBatchKind::Preprocessed, None);
        let (root, data) = config
            .pcs()
            .commit_with_options(self.matrices.iter().map(AsRef::as_ref).collect(), options);
        if root != self.key.root {
            return Err("selected Join Prep root changed");
        }
        Ok(Self { key: self.key.clone(), matrices: self.matrices.clone(), data: Some(data) })
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Authority {
    pub application: [F; 16],
    pub registry: [F; 16],
    pub shared: BTreeSet<u32>,
    pub common: ComponentKey,
    pub catalog: Vec<ComponentKey>,
    pub catalog_prep: Option<[CatalogPrep; 2]>,
}

impl Authority {
    pub fn controller(application: [F; 16], identity: [F; 16], key: ComponentKey) -> Self {
        Self {
            application,
            registry: identity,
            shared: BTreeSet::new(),
            common: key,
            catalog: Vec::new(),
            catalog_prep: None,
        }
    }
    pub fn identity(&self) -> Result<[F; 16], &'static str> {
        if matches!(self.common.role, ComponentRole::Controller { .. }) {
            return Ok(self.registry);
        }
        let words = bincode::serialize(self).map_err(|_| "composite authority encoding")?;
        Ok(crate::protocol::hash::digest_limbs(&crate::protocol::statement::hash_bytes(
            BlakePurpose::VerifyingKey,
            &words,
        )))
    }

    fn key(&self, id: usize) -> &ComponentKey {
        if id == 0 {
            &self.common
        } else {
            &self.catalog[id - 1]
        }
    }

    pub fn original_prep(
        &self,
        roster: &[u16],
    ) -> Result<impl Iterator<Item = (usize, ByteDigest, &[(String, Dimensions)])>, &'static str>
    {
        let inventory = if let Some([hot, cold]) = &self.catalog_prep {
            let id = *roster.last().ok_or("missing CatalogPrep Join")? as usize;
            let key = id
                .checked_sub(1)
                .and_then(|i| self.catalog.get(i))
                .ok_or("CatalogPrep Join index")?;
            if !matches!(key.role, ComponentRole::Join { .. }) {
                return Err("CatalogPrep Join role");
            }
            [
                Some((0, hot.root, hot.sources.as_slice())),
                Some((id, key.root, key.prep.as_slice())),
                roster.iter().any(|&id| cold.components.contains_key(&(id as usize))).then_some((
                    COLD_PREP_ID,
                    cold.root,
                    cold.sources.as_slice(),
                )),
            ]
        } else {
            [Some((0, self.common.root, self.common.prep.as_slice())), None, None]
        };
        Ok(inventory.into_iter().flatten())
    }

    pub fn shares_prep(&self, component: usize, name: &str) -> bool {
        self.key(component).common_prep.iter().any(|&source| self.common.prep[source].0 == name)
    }

    fn location(
        &self,
        original: Original,
    ) -> Result<(usize, usize, std::ops::Range<usize>), &'static str> {
        let (_, dims) = &self.key(original.root).prep[original.source];
        if let Some([hot, cold]) = &self.catalog_prep {
            if !matches!(self.key(original.root).role, ComponentRole::Join { .. }) {
                let (id, catalog) = if hot.components.contains_key(&original.root) {
                    (0, hot)
                } else {
                    (COLD_PREP_ID, cold)
                };
                let slice = catalog
                    .components
                    .get(&original.root)
                    .and_then(|sources| sources.get(original.source))
                    .ok_or("missing CatalogPrep source")?;
                let (_, physical) =
                    catalog.sources.get(slice.source).ok_or("CatalogPrep source index")?;
                let end = slice.start.checked_add(dims.width).ok_or("CatalogPrep width")?;
                if end > physical.width || dims.height != physical.height {
                    return Err("CatalogPrep slice geometry");
                }
                return Ok((id, slice.source, slice.start..end));
            }
        }
        Ok((original.root, original.source, 0..dims.width))
    }

    fn role(&self, roster: &[u16]) -> Result<Stage, &'static str> {
        if let ComponentRole::Controller { stage, arity } = self.common.role {
            return if roster.is_empty()
                && self.catalog.is_empty()
                && matches!(
                    (stage, arity as usize),
                    (Stage::Fold, 2) | (Stage::Apex, 1 | 2 | MAX_FRONTIER_CHILDREN)
                ) {
                Ok(stage)
            } else {
                Err("composite controller roster")
            };
        }
        if self.catalog_prep.is_none()
            || !(2..=MAX_PARTS).contains(&roster.len())
            || roster.iter().any(|&id| id == 0 || id as usize > self.catalog.len())
            || self.common.role != ComponentRole::Common
        {
            return Err("composite roster inventory");
        }
        let (&join, fragments) = roster.split_last().unwrap();
        if fragments.iter().any(|&id| self.key(id as usize).role.fragment_ports() == 0) {
            return Err("composite roster fragment role");
        }
        let ports =
            fragments.iter().map(|&id| self.key(id as usize).role.fragment_ports()).sum::<usize>();
        match self.key(join as usize).role {
            ComponentRole::Join { fragments: n, complete }
                if (1..=n as usize).contains(&ports) && n as usize <= MAX_FRAGMENTS =>
            {
                Ok(if complete { Stage::Apex } else { Stage::Bridge })
            }
            _ => Err("composite join capacity"),
        }
    }
}

/// A zero piece code is absent; nonzero encodes one plus its log height.
/// The regional height and every tag are rederived from this authenticated
/// directory and the setup-owned dimensions.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AirEntry {
    pub air: u32,
    pub log_height: u8,
    pub pieces: Vec<u8>,
}

impl AirEntry {
    pub fn encode_piece_height(height: Option<usize>) -> u8 {
        height.map_or(0, |height| (height + 1) as u8)
    }

    pub fn piece_height(code: u8) -> Option<usize> {
        code.checked_sub(1).map(usize::from)
    }

    pub fn fits_height(&self, limit: usize) -> bool {
        usize::from(self.log_height) <= limit
            && self.pieces.iter().all(|&code| Self::piece_height(code).is_none_or(|h| h <= limit))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CertificateBody {
    pub version: u16,
    pub statement: Vec<F>,
    pub main: ByteDigest,
    pub roster: Vec<u16>,
    pub families: Vec<AirEntry>,
    pub auxiliary: Option<Claims>,
    pub joint: CompressedJoint,
    /// Claims per original Prep root, in catalog order.
    pub prep: Vec<Vec<Vec<E>>>,
    pub main_values: Vec<Vec<E>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Certificate<O> {
    pub body: Arc<CertificateBody>,
    pub opening: O,
}

impl<O> std::ops::Deref for Certificate<O> {
    type Target = CertificateBody;

    fn deref(&self) -> &Self::Target {
        &self.body
    }
}

impl<O> Certificate<O> {
    pub fn into_parts(self) -> (Arc<CertificateBody>, O) {
        (self.body, self.opening)
    }

    pub fn owned_bytes(&self, opening: impl FnOnce(&O) -> usize) -> usize {
        use pcs::whir::whir_types::vector_owned_bytes as bytes;
        bytes(&self.statement, |_| 0)
            + bytes(&self.roster, |_| 0)
            + bytes(&self.families, |family| bytes(&family.pieces, |_| 0))
            + self.auxiliary.as_ref().map_or(0, Claims::owned_bytes)
            + bytes(&self.joint.rounds, |r| bytes(r, |_| 0))
            + bytes(&self.prep, |b| bytes(b, |v| bytes(v, |_| 0)))
            + bytes(&self.main_values, |v| bytes(v, |_| 0))
            + opening(&self.opening)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Original {
    root: usize,
    source: usize,
}

struct Resolved<'a, A: AirSchema<F>>
where
    F: crate::ir::air::QuinticExtendable,
{
    role: Stage,
    chips: Vec<&'a Chip<A, F>>,
    names: Vec<String>,
    heights: Vec<usize>,
    placements: Vec<Option<FamilyPlacement>>,
    originals: Vec<Vec<Option<Original>>>,
    selected: BTreeMap<usize, Vec<usize>>,
    directory: OriginalDirectory,
}

impl<'a, A: AirSchema<F>> Resolved<'a, A>
where
    F: crate::ir::air::QuinticExtendable,
{
    fn new<S: ProofProtocol>(
        machine: &'a AirSet<S, A>,
        authority: &Authority,
        roster: &[u16],
        families: &[AirEntry],
        main: ByteDigest,
        statement: &[F],
    ) -> Result<Self, &'static str> {
        let role = authority.role(roster)?;
        let class = role.class();
        let limit = class.max_original_log_height();
        let public = Statement::from_fields(statement)?;
        if public.application != authority.application
            || public.stage != role
            || S::compact_geometry() != CompactGeometry::RECURSIVE
            || S::compact_source_log_height() != limit
        {
            return Err("composite statement and suite");
        }
        let registry = machine.chip_index()?;
        if families.len() > registry.len() {
            return Err("composite AIR registry");
        }
        let mut seen = BTreeSet::new();
        let mut chips = Vec::new();
        let mut names = Vec::new();
        let mut heights = Vec::new();
        let mut placements = Vec::new();
        let mut originals = Vec::new();
        let mut selected = BTreeMap::<usize, Vec<usize>>::new();
        selected.insert(0, Vec::new());
        for &id in roster {
            selected.entry(id as usize).or_default();
        }
        let scopes = roster
            .iter()
            .scan(1, |next, &id| {
                let start = *next;
                *next += authority.key(id as usize).role.fragment_ports();
                Some(start)
            })
            .collect::<Vec<_>>();
        for family in families {
            let chip = &machine.chips[*registry.get(&family.air).ok_or("unknown composite AIR")?];
            let program = chip.terminal_program();
            let h = family.log_height as usize;
            if !seen.insert(family.air) || h > limit || program.public_width > statement.len() {
                return Err("composite AIR shape");
            }
            let name = chip.name();
            let shared = roster.is_empty() || authority.shared.contains(&family.air);
            let placement = if shared {
                if !family.pieces.is_empty() {
                    return Err("shared family placement");
                }
                None
            } else {
                if family.pieces.len() != roster.len() {
                    return Err("composite family piece count");
                }
                let parts =
                    family.pieces.iter().copied().map(AirEntry::piece_height).collect::<Vec<_>>();
                let placement = FamilyPlacement::new(&parts, limit)?.with_scopes(&scopes);
                if placement.log_height() != h {
                    return Err("composite family height");
                }
                Some(placement)
            };
            let mut sources = Vec::new();
            let mut add = |root, local_h| -> Result<Option<Original>, &'static str> {
                let key = authority.key(root);
                let source = key.prep.iter().position(|(n, _)| n == &name);
                if source.map_or(0, |i| key.prep[i].1.width) != program.prep_width
                    || source.is_some_and(|i| key.prep[i].1.height != 1usize << local_h)
                {
                    return Err("composite keyed family geometry");
                }
                Ok(source.map(|source| {
                    selected.get_mut(&root).unwrap().push(source);
                    Original { root, source }
                }))
            };
            if let Some(p) = &placement {
                sources.resize(roster.len(), None);
                for piece in p.pieces() {
                    let component = roster[piece.slot] as usize;
                    let origin =
                        if authority.shares_prep(component, &name) { 0 } else { component };
                    sources[piece.slot] = add(origin, piece.log_height)?;
                }
            } else {
                sources.push(add(0, h)?);
            }
            chips.push(chip);
            names.push(name);
            heights.push(h);
            placements.push(placement);
            originals.push(sources);
        }
        if roster.is_empty() && authority.common.required.iter().any(|name| !names.contains(name)) {
            return Err("missing required composite controller family");
        }
        for (slot, id) in roster.iter().enumerate() {
            for name in &authority.key(*id as usize).required {
                let i = names
                    .iter()
                    .position(|n| n == name)
                    .ok_or("missing required composite family")?;
                if families[i].pieces.get(slot).copied().unwrap_or(0) == 0 {
                    return Err("missing required composite piece");
                }
            }
        }
        if authority.catalog_prep.is_some() {
            let mut physical = authority
                .original_prep(roster)?
                .map(|(id, _, _)| (id, Vec::new()))
                .collect::<BTreeMap<_, _>>();
            for (root, sources) in selected {
                for source in sources {
                    let (id, position, _) = authority.location(Original { root, source })?;
                    physical.get_mut(&id).ok_or("inactive CatalogPrep root")?.push(position);
                }
            }
            selected = physical;
        }
        for sources in selected.values_mut() {
            sources.sort_unstable();
            sources.dedup();
        }
        let directory = OriginalDirectory::new(
            class,
            S::compact_geometry(),
            authority
                .original_prep(roster)?
                .map(|(id, root, sources)| PrepOriginal {
                    catalog_id: id,
                    root,
                    sources,
                    selected: selected[&id].clone(),
                })
                .collect(),
            main,
            chips
                .iter()
                .zip(&heights)
                .map(|(c, &h)| Dimensions {
                    height: 1 << h,
                    width: c.terminal_program().main_width,
                })
                .collect(),
        )?;
        Ok(Self { role, chips, names, heights, placements, originals, selected, directory })
    }

    fn placement_refs(&self) -> Vec<Option<&FamilyPlacement>> {
        self.placements.iter().map(Option::as_ref).collect()
    }

    fn prep_values(
        &self,
        authority: &Authority,
        point: &[E],
        claims: &[Vec<Vec<E>>],
    ) -> Result<Vec<Vec<E>>, &'static str> {
        let slots = self
            .selected
            .keys()
            .enumerate()
            .map(|(slot, &id)| (id, slot))
            .collect::<BTreeMap<_, _>>();
        let active_sources = &self.directory.context.active_sources;
        if claims.len() != slots.len()
            || claims.iter().zip(active_sources).zip(&self.directory.dimensions).any(
                |((batch, active), dims)| {
                    batch.len() != active.len()
                        || batch.iter().zip(active).any(|(row, &i)| row.len() != dims[i].width)
                },
            )
        {
            return Err("composite original Prep claims");
        }
        let value = |o: Original| -> &[E] {
            let (root, source, columns) =
                authority.location(o).expect("resolved original Prep geometry");
            let slot = slots[&root];
            &claims[slot][self.selected[&root].binary_search(&source).unwrap()][columns]
        };
        Ok(self
            .originals
            .iter()
            .zip(&self.placements)
            .zip(&self.heights)
            .map(|((pieces, p), &h)| {
                let width = pieces.iter().flatten().next().map_or(0, |&o| value(o).len());
                if width == 0 {
                    return Vec::new();
                }
                if let Some(p) = p {
                    if let Some(piece) = p.identity() {
                        return value(pieces[piece.slot].unwrap()).to_vec();
                    }
                    let weights =
                        p.grouped_weights(&point[..h], |piece| pieces[piece.slot].unwrap());
                    let mut projected = vec![E::zero(); width];
                    for (source, weight) in weights {
                        for (out, &opened) in projected.iter_mut().zip(value(source)) {
                            *out += weight * opened;
                        }
                    }
                    projected
                } else {
                    value(pieces[0].unwrap()).to_vec()
                }
            })
            .collect())
    }
}

/// One request's admitted layout and immutable authority, before Main commits.
pub struct AdmittedPlan<'a, S, A>
where
    S: ProofProtocol,
    A: AirSchema<F>,
    F: crate::ir::air::QuinticExtendable,
{
    machine: &'a AirSet<S, A>,
    authority: &'a Authority,
    roster: Vec<u16>,
    families: Vec<AirEntry>,
    statement: Vec<F>,
    resolved: Resolved<'a, A>,
}

impl<'a, S, A> AdmittedPlan<'a, S, A>
where
    S: ProofProtocol,
    A: AirSchema<F>,
    F: crate::ir::air::QuinticExtendable,
{
    pub fn new(
        machine: &'a AirSet<S, A>,
        authority: &'a Authority,
        roster: Vec<u16>,
        families: Vec<AirEntry>,
        statement: Vec<F>,
    ) -> Result<Self, &'static str> {
        let resolved = Resolved::new(
            machine,
            authority,
            &roster,
            &families,
            ByteDigest::from([0; 32]),
            &statement,
        )?;
        Ok(Self { machine, authority, roster, families, statement, resolved })
    }

    pub fn statement(&self) -> &[F] {
        &self.statement
    }

    pub fn prep_dimensions(&self) -> &[Vec<Dimensions>] {
        &self.resolved.directory.dimensions[..self.resolved.selected.len()]
    }
}

fn tape<S: ProofProtocol>(
    suite: &S,
    authority: &Authority,
    role: Stage,
    roster: &[u16],
    families: &[AirEntry],
    statement: &[F],
) -> Result<ProtocolDriver<S>, &'static str> {
    let mut tape = ProtocolDriver::from_challenger(suite.challenger());
    let f = F::from_canonical_usize;
    let mut words = vec![f(DOMAIN), f(VERSION as usize), f(roster.len())];
    words.extend(authority.identity()?);
    words.extend(roster.iter().map(|&x| f(x as usize)));
    words.push(f(families.len()));
    for family in families {
        words.extend([
            f((family.air & 65535) as usize),
            f((family.air >> 16) as usize),
            f(family.log_height as usize),
        ]);
        words.extend(
            (0..roster.len()).map(|slot| f(family.pieces.get(slot).copied().unwrap_or(0) as usize)),
        );
    }
    tape.observe_values(&words);
    bind_statement(role, statement, &mut tape);
    Ok(tape)
}

pub fn prove_with<S, A, B>(
    plan: AdmittedPlan<'_, S, A>,
    prepared: impl Fn(usize) -> Arc<PreparedComponent<ProverData<S>>>,
    catalog: Option<&[PreparedCatalog<ProverData<S>>; 2]>,
    storage: crate::engine::proof::UnitMainData<S, BackendTrace<B::Resident>, B::Data>,
    workspace: Option<&LocalWorkspace>,
    backend: &B,
    publish_rows: impl FnOnce(&Arc<CertificateBody>),
) -> Result<Certificate<OpeningProof<S>>, &'static str>
where
    S: ProofProtocol,
    S::Pcs: MlPCS<Commitment = ByteDigest>,
    A: AirSchema<F>,
    F: crate::ir::air::QuinticExtendable,
    B: Backend<S>,
{
    let rows_started = std::time::Instant::now();
    let AdmittedPlan { machine, authority, roster, families, statement, mut resolved } = plan;
    let config = machine.config();
    if storage.public_values != statement
        || storage
            .compressed_traces
            .iter()
            .map(|(n, rows)| (n.name(), rows.rows().height().ilog2() as usize))
            .ne(resolved
                .names
                .iter()
                .map(|name| name.as_str().into())
                .zip(resolved.heights.iter().copied()))
    {
        return Err("composite Main differs from its admitted plan");
    }
    *resolved.directory.roots.last_mut().unwrap() = storage.main_commit;
    let components =
        std::iter::once(0).chain(roster.iter().map(|&id| id as usize)).collect::<BTreeSet<_>>();
    let prepared = components.into_iter().map(|id| (id, prepared(id))).collect::<BTreeMap<_, _>>();
    let matrix = |o: Original| &prepared[&o.root].matrices[o.source];
    let physical_matrix = |root: usize, source: usize| match (catalog, root) {
        (Some([hot, _]), 0) => hot.matrices[source].as_ref(),
        (Some([_, cold]), COLD_PREP_ID) => cold.matrices[source].as_ref(),
        _ => matrix(Original { root, source }).as_ref(),
    };
    let prep_sources = resolved
        .originals
        .iter()
        .map(|pieces| pieces.iter().map(|o| o.map(matrix)).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let zeros = prep_sources
        .iter()
        .map(|p| vec![F::zero(); p.iter().flatten().next().map_or(0, |m| m.width())])
        .collect::<Vec<_>>();
    let placed_sources = prep_sources
        .iter()
        .map(|pieces| pieces.iter().map(|piece| piece.map(AsRef::as_ref)).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let placements = resolved.placement_refs();
    let prep = resolved
        .names
        .iter()
        .zip(&prep_sources)
        .zip(&placements)
        .zip(&zeros)
        .zip(&placed_sources)
        .filter_map(|((((name, p), placement), zero), placed)| {
            if zero.is_empty() {
                None
            } else if let Some(placement) = placement {
                if let Some(piece) = placement.identity() {
                    Some(Ok((name.as_str(), PrepRows::Original(p[piece.slot].unwrap().view()))))
                } else {
                    Some(
                        PlacedRows::new(placement, placed, zero)
                            .map(|m| (name.as_str(), PrepRows::Virtual(m))),
                    )
                }
            } else {
                Some(Ok((name.as_str(), PrepRows::Original(p[0].unwrap().view()))))
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut tape =
        tape(config, authority, resolved.role, &roster, &families, &storage.public_values)?;
    let (data, main_data) = detach_original(storage);
    let member = PreparedLocal::new::<S, A, _>(
        0,
        &resolved.chips,
        &prep,
        &data,
        &mut tape,
        placements,
        backend,
    )?;
    if member.heights != resolved.heights {
        return Err("composite Main heights");
    }
    let (mut local, committed) = auxiliary::prove_local_group(
        config,
        backend,
        std::slice::from_ref(&member),
        &mut tape,
        workspace,
    )?;
    let local = local.pop().unwrap();
    let point = local.point;
    let main_values = local.main;
    let identity_values = resolved
        .originals
        .iter()
        .zip(&resolved.placements)
        .zip(&local.prep)
        .filter_map(|((pieces, placement), values)| {
            let original = match placement {
                None => pieces[0],
                Some(placement) => placement.identity().and_then(|piece| pieces[piece.slot]),
            };
            let (root, source, columns) = authority.location(original?).ok()?;
            (columns.start == 0 && columns.len() == physical_matrix(root, source).width())
                .then_some(((root, source), values))
        })
        .collect::<BTreeMap<_, _>>();
    let original = resolved
        .selected
        .iter()
        .map(|(&root, active)| {
            active
                .iter()
                .map(|&source| {
                    if let Some(values) = identity_values.get(&(root, source)) {
                        return Ok((*values).clone());
                    }
                    let m = physical_matrix(root, source);
                    let h = m.total_height.ilog2() as usize;
                    backend.evaluate(m, &point[..h])
                })
                .collect::<Result<Vec<_>, _>>()
        })
        .collect::<Result<Vec<_>, _>>()?;
    let auxiliary =
        committed.as_ref().map(|(root, _)| Claims { root: *root, values: local.proof.inverses });
    let rows_ms = rows_started.elapsed().as_secs_f64() * 1000.0;
    let sources = member.layout.sources;
    if let Some(workspace) = workspace {
        workspace.after_rows()?;
    }
    let dims = resolved.directory.dimensions.last().unwrap();
    let options = config.batch_commit_options(PairedBatchKind::Main, None);
    let storage = workspace
        .map(|w| w.opening_storage(config.pcs(), dims, options))
        .transpose()?
        .unwrap_or_default();
    let mut batches = resolved
        .selected
        .keys()
        .map(|&root| match (catalog, root) {
            (Some([hot, _]), 0) => Ok(Batch::prepared(hot.matrices.clone(), &hot.data)),
            (Some([_, cold]), COLD_PREP_ID) => {
                Ok(Batch::prepared(cold.matrices.clone(), &cold.data))
            }
            _ => {
                let component = &prepared[&root];
                let data =
                    component.data.as_ref().ok_or("missing original composite Prep storage")?;
                Ok(Batch::prepared(component.matrices.clone(), data))
            }
        })
        .collect::<Result<Vec<_>, &'static str>>()?;
    batches.push(Batch {
        raw: data.compressed_traces.into_iter().map(|(_, m)| m).collect(),
        original: CommitmentStorage::Request(main_data),
    });
    let mut claims = original.clone();
    claims.push(main_values.clone());
    if let Some(((root, batch), aux)) = committed.zip(auxiliary.as_ref()) {
        resolved.directory.push_auxiliary::<S>(root, &sources)?;
        batches.push(batch);
        claims.push(aux.values.clone());
    }
    let layouts = &resolved.directory.context.layouts;
    let compact = config.pcs();
    let phase = crate::protocol::protocol_config().stage(resolved.role.class());
    let height = layouts
        .iter()
        .flat_map(|layout| layout.pools())
        .map(|p| p.physical_log_height)
        .max()
        .unwrap();
    let encoded = |layout: &pcs::whir::PairedBatchLayout| {
        layout
            .physical_dimensions()
            .iter()
            .map(|d| d.width * (d.height << phase.log_blowup))
            .sum::<usize>()
    };
    let main_fields = layouts
        .iter()
        .filter(|layout| layout.kind() == PairedBatchKind::Main)
        .map(encoded)
        .sum::<usize>();
    let prep_fields = layouts
        .iter()
        .filter(|layout| layout.kind() == PairedBatchKind::Preprocessed)
        .map(encoded)
        .sum::<usize>();
    let aux_fields = layouts
        .iter()
        .filter(|layout| layout.kind() == PairedBatchKind::P)
        .map(encoded)
        .sum::<usize>();
    let blocks = layouts.iter().flat_map(|layout| layout.pools()).map(|p| p.blocks).sum::<usize>();
    let iopp_fields = compact.cpu_iopp_work(height, true)?.encoded_fields;
    if crate::diag_enabled() {
        tracing::debug!(target: "zkdtvm::diagnostics","ZKDTVM_SEAL_COMPACT role={:?} roots={} physical_height={height} main_fields={main_fields} prep_fields={prep_fields} aux_fields={aux_fields} blocks={blocks} iopp_fields={iopp_fields}",
        resolved.role, layouts.len());
    }
    let body = Arc::new(CertificateBody {
        version: VERSION,
        statement: data.public_values,
        main: data.main_commit,
        roster,
        families,
        auxiliary,
        joint: CompressedJoint {
            lookup_nonce: local.proof.lookup_nonce,
            rounds: local.proof.joint.rounds,
        },
        prep: original,
        main_values,
    });
    publish_rows(&body);
    let open_started = std::time::Instant::now();
    let opening = backend
        .open(config, &mut tape, batches, &point, &claims, &resolved.directory.context, storage)
        .map_err(|_| "composite original opening")?;
    if crate::diag_enabled() {
        tracing::debug!(target: "zkdtvm::diagnostics",
            "ZKDTVM_BRIDGE_COMPOSITE_PHASES role={:?} rows_ms={rows_ms:.3} open_ms={:.3}",
            resolved.role,
            open_started.elapsed().as_secs_f64() * 1000.0
        );
    }
    Ok(Certificate { body, opening })
}

pub fn verify<S, A>(
    machine: &AirSet<S, A>,
    authority: &Authority,
    proof: &Certificate<OpeningProof<S>>,
) -> Result<(), &'static str>
where
    S: ProofProtocol,
    S::Pcs: MlPCS<Commitment = ByteDigest>,
    A: AirSchema<F>,
    F: crate::ir::air::QuinticExtendable,
{
    if proof.version != VERSION {
        return Err("composite certificate version");
    }
    let mut resolved = Resolved::new(
        machine,
        authority,
        &proof.roster,
        &proof.families,
        proof.main,
        &proof.statement,
    )?;
    let config = machine.config();
    let mut tape =
        tape(config, authority, resolved.role, &proof.roster, &proof.families, &proof.statement)?;
    let local = LocalProof {
        lookup_nonce: proof.joint.lookup_nonce,
        log_heights: resolved.heights.clone(),
        joint: crate::engine::rows::JointProof { rounds: proof.joint.rounds.clone() },
        inverses: proof.auxiliary.as_ref().map_or_else(Vec::new, |aux| aux.values.clone()),
    };
    let member = LocalReplay::new::<S, A>(
        0,
        &resolved.chips,
        &resolved.names,
        &local,
        proof.main,
        &mut tape,
    )?;
    let root = proof.auxiliary.as_ref().map(|aux| aux.root);
    let mut points =
        auxiliary::replay_local_group(&[(&member, &local, &proof.statement)], root, &mut tape)?;
    let (u, claim, mix, count_weight) = points.pop().unwrap();
    let values = resolved.prep_values(authority, &u, &proof.prep)?;
    MemberEndpoint {
        layout: &member.layout,
        programs: &member.programs,
        heights: &resolved.heights,
        placements: &resolved.placement_refs(),
        prep: &values.iter().map(Vec::as_slice).collect::<Vec<_>>(),
        main: &proof.main_values,
        auxiliary: &local.inverses,
        public: &proof.statement,
        fingerprints: member.fingerprints,
        count_weight,
    }
    .verify(&mix, &u, claim)?;
    let mut claims = proof.prep.clone();
    claims.push(proof.main_values.clone());
    if let Some(root) = root {
        resolved.directory.push_auxiliary::<S>(root, &member.layout.sources)?;
        claims.push(local.inverses);
    }
    tape.verify_compact_batches(
        config.pcs(),
        resolved.directory.roots,
        &resolved.directory.dimensions,
        &u,
        &claims,
        &proof.opening,
        &resolved.directory.context,
    )
    .map_err(|_| "composite original authentication")
}

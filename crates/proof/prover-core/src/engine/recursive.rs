//! Same-point original certificate for native Bridge, Fold and Apex.
use crate::{
    engine::{
        auxiliary::{self, SourceLayout},
        keys::VerifyingKey,
    },
    ir::air::{stable_air_id, AirSchema, ChipIdentity, QuinticExtendable},
    protocol::{
        check_compact_batching_bound, hash::ByteDigest, staged::ProtocolDriver, Challenge as E,
        ConfigClass, Val as F,
    },
    schema::statement::Stage,
    AirSet, ProofProtocol,
};
use p3_field::AbstractField;
use p3_matrix::Dimensions;
use pcs::whir::{
    mlpcs::MlPCS,
    paired::{CompactGeometry, MAX_COMPACT_PREP_ROOTS},
    MlOpeningContext, PairedBatchKind, PairedBatchLayout,
};
use serde::{Deserialize, Serialize};
use std::collections::{btree_map::Entry, BTreeMap, HashMap};

pub const CERTIFICATE_VERSION: u16 = 1;
pub const CERTIFICATE_DOMAIN: u32 = 0x52474331;

/// Keyed source catalogue shared by concrete records and future producers.
pub struct SourceCatalog {
    entries: Vec<CatalogSource>,
    by_tag: HashMap<u32, usize>,
    pub fixed: Vec<(String, usize)>,
    pub prep: Vec<Dimensions>,
}
struct CatalogSource {
    width: usize,
    work: crate::engine::working_set::SourceWork,
    identity: ChipIdentity,
}
pub struct SourceInventory {
    pub main: Vec<Dimensions>,
    pub prep: Vec<Dimensions>,
    pub auxiliary: Vec<Dimensions>,
    pub phase: crate::engine::working_set::PhaseInventory,
    pub height: usize,
}
impl SourceCatalog {
    pub fn new<S, A>(machine: &AirSet<S, A>, key: &VerifyingKey<S>) -> Self
    where
        S: ProofProtocol,
        A: AirSchema<F>,
        F: QuinticExtendable,
    {
        let prep = key.chip_information.iter().map(|(_, dimensions)| *dimensions).collect();
        let fixed = key
            .chip_information
            .iter()
            .map(|(name, dimensions)| (name.name().into_owned(), dimensions.height))
            .collect();
        Self::for_machine(machine, fixed, prep)
    }
    pub fn for_machine<S, A>(
        machine: &AirSet<S, A>,
        mut fixed: Vec<(String, usize)>,
        prep: Vec<Dimensions>,
    ) -> Self
    where
        S: ProofProtocol,
        A: AirSchema<F>,
        F: QuinticExtendable,
    {
        let mut entries = machine
            .chips
            .iter()
            .map(|chip| {
                let program = chip.terminal_program();
                CatalogSource {
                    width: program.main_width,
                    work: crate::engine::working_set::SourceWork::new::<F, _>(program),
                    identity: chip.identity(),
                }
            })
            .collect::<Vec<_>>();
        entries.sort_by_cached_key(|entry| entry.identity.name().into_owned());
        let by_tag = entries
            .iter()
            .enumerate()
            .map(|(index, entry)| (stable_air_id(entry.identity.name().as_ref()), index))
            .collect::<HashMap<_, _>>();
        assert_eq!(by_tag.len(), entries.len(), "trusted recursive source tags");
        fixed.sort_unstable();
        Self { entries, by_tag, fixed, prep }
    }

    fn source(&self, name: &str) -> Option<&CatalogSource> {
        let entry = &self.entries[*self.by_tag.get(&stable_air_id(name))?];
        (entry.identity.name().as_ref() == name).then_some(entry)
    }

    pub fn identity(&self, name: &str) -> Option<&ChipIdentity> {
        self.source(name).map(|entry| &entry.identity)
    }
    /// The trusted sources and frozen height policy bound every Seal shape.
    /// The power-batching security bound can further restrict their combined width.
    pub fn seal_width_limit(&self) -> Result<usize, &'static str> {
        use crate::protocol::SEAL_MAX_STACKED_WIDTH;
        let original_rows = 1 << ConfigClass::Seal.max_original_log_height();
        let max_main = self
            .entries
            .iter()
            .map(|entry| {
                let name = entry.identity.name();
                let height = self
                    .fixed
                    .binary_search_by(|(key, _)| key.as_str().cmp(name.as_ref()))
                    .ok()
                    .map_or(original_rows, |i| self.fixed[i].1);
                Dimensions { width: entry.width, height }
            })
            .collect::<Vec<_>>();
        let width =
            crate::engine::row_protocol::seal_stacked_width([self.prep.as_slice(), &max_main])?;
        Ok(width.min(SEAL_MAX_STACKED_WIDTH))
    }

    pub fn inventory(
        &self,
        shapes: &[(String, usize)],
        role: Stage,
    ) -> Result<SourceInventory, &'static str> {
        let class = role.class();
        let include_auxiliary = role != Stage::Seal;
        use p3_field::PrimeField32;
        let mut phase = crate::engine::working_set::PhaseInventory::default();
        let mut main = Vec::with_capacity(shapes.len());
        let mut auxiliary = Vec::new();
        let mut height = 0;
        for (name, &h) in shapes.iter().map(|(n, h)| (n, h)) {
            let CatalogSource { width, work, identity } =
                self.source(name).ok_or("recursive trace source")?;
            let cap = if matches!(identity, ChipIdentity::Static(chip) if chip.compression_index().is_some())
            {
                class.max_original_log_height().min(crate::schema::compression::MAX_LOG_HEIGHT)
            } else {
                class.max_original_log_height()
            };
            if !h.is_power_of_two() || h.ilog2() as usize > cap {
                return Err("recursive trace admission height");
            }
            height = height.max(h.ilog2() as usize);
            work.add::<F, E>(&mut phase, h);
            if include_auxiliary {
                auxiliary.extend(work.auxiliary_dimensions(h));
            }
            main.push(Dimensions { width: *width, height: h });
        }
        if phase.lookups == 0 || phase.lookups >= u128::from(F::ORDER_U32) {
            return Err("recursive trace lookup budget");
        }
        Ok(SourceInventory { main, prep: self.prep.clone(), auxiliary, phase, height })
    }
    pub fn forecast_shapes(
        &self,
        seal: bool,
        compression_rows: usize,
        dynamic: impl Fn(&str, &ChipIdentity) -> usize,
    ) -> Vec<(String, usize)> {
        let compression = crate::schema::compression::Layout::envelope(compression_rows, seal);
        self.forecast_shapes_with_compression(compression, dynamic)
    }
    pub fn forecast_shapes_with_compression(
        &self,
        compression: [usize; crate::schema::compression::NAMES.len()],
        dynamic: impl Fn(&str, &ChipIdentity) -> usize,
    ) -> Vec<(String, usize)> {
        self.entries
            .iter()
            .filter_map(|entry| {
                let name = entry.identity.name();
                let keyed = self
                    .fixed
                    .binary_search_by(|(n, _)| n.as_str().cmp(name.as_ref()))
                    .ok()
                    .map_or(0, |i| self.fixed[i].1);
                let rows = keyed.max(match &entry.identity {
                    ChipIdentity::Static(chip) if chip.compression_index().is_some() => {
                        compression[chip.compression_index().unwrap()]
                    }
                    _ => dynamic(name.as_ref(), &entry.identity),
                });
                (rows != 0).then(|| (name.into_owned(), rows.max(2).next_power_of_two()))
            })
            .collect()
    }
}

impl SourceInventory {
    /// Additional workspace beyond the admitted controller record and immutable Prep.
    /// Returns `[peak, early, rows, opening, base, device_algebra]`.
    pub fn workspace<S: ProofProtocol>(
        &self,
        config: &S,
        bounded_host: bool,
    ) -> Result<[usize; 6], &'static str> {
        self.workspace_for(config, &[self.prep.as_slice()], bounded_host)
    }
    pub fn workspace_for<S: ProofProtocol>(
        &self,
        config: &S,
        prep: &[&[Dimensions]],
        bounded_host: bool,
    ) -> Result<[usize; 6], &'static str> {
        let pcs = config.pcs();
        let stack = config
            .commit_options()
            .stacking
            .and_then(|_| config.target_stack_log_height(Some(self.height)));
        let main_options = config.batch_commit_options(PairedBatchKind::Main, stack);
        let prep_options = config.batch_commit_options(PairedBatchKind::Preprocessed, stack);
        let aux_options = config.batch_commit_options(PairedBatchKind::P, None);
        let raw = self.main.iter().map(|d| d.width as u128 * d.height as u128 * 4).sum::<u128>();
        if bounded_host {
            // The GPU streams encoded columns and retains codewords on device.
            // Host storage covers packed Main (including GPU-written BLAKE3 spill),
            // parked authentication digests, auxiliary coefficient spill, opening
            // generations, and (for terminal Seal) GKR host generation spill.
            // Device-side algebra scratch is returned separately so ReadyEncoding
            // keeps its VRAM reserve without billing CPU-only row tracks to host RAM.
            let main = pcs.cpu_batch_work(&self.main, main_options)?;
            let auxiliary = pcs.cpu_batch_work(&self.auxiliary, aux_options)?;
            let prep_height = prep.iter().try_fold(0, |height, &dims| {
                pcs.cpu_batch_work(dims, prep_options).map(|work| height.max(work.height))
            })?;
            let height = main.height.max(auxiliary.height).max(prep_height);
            let rounds = pcs.cpu_iopp_work(height, !S::SEAL_TERMINAL_GKR)?;
            let heap = |work: &pcs::whir::mlpcs::CpuPcsWork| {
                64 * work.writer_leaves.iter().map(|&(_, leaves)| leaves as u128).max().unwrap_or(0)
            };
            let base = raw + heap(&main) + (16 << 20);
            let coefficients =
                self.auxiliary.iter().map(|d| d.width as u128 * d.height as u128 * 4).sum::<u128>();
            let opening = heap(&auxiliary)
                + rounds.encoded_fields as u128 * 4
                + rounds.writer_nodes as u128 * 64;
            let device_algebra = if S::SEAL_TERMINAL_GKR {
                self.phase.gkr::<E>() + self.phase.row_workspace()
            } else {
                self.phase.auxiliary_rows()
            };
            let open = base + coefficients + opening;
            let host_early = if S::SEAL_TERMINAL_GKR {
                base + coefficients + opening.max(self.phase.gkr::<E>() + (256 << 20))
            } else {
                open + (256 << 20)
            };
            return [host_early, host_early, host_early, open, base, device_algebra]
                .map(|bytes| usize::try_from(bytes).map_err(|_| "GPU recursive workspace size"))
                .into_iter()
                .collect::<Result<Vec<_>, _>>()
                .map(|bytes| bytes.try_into().unwrap());
        }
        let commit = pcs.cpu_commit_memory_need(&self.main, main_options)? as u128;
        let live = pcs.retained_memory_need(&self.main, main_options)? as u128;
        let batches = prep
            .iter()
            .map(|&dims| (dims, prep_options))
            .chain(std::iter::once((self.main.as_slice(), main_options)))
            .chain((!self.auxiliary.is_empty()).then_some((self.auxiliary.as_slice(), aux_options)))
            .collect::<Vec<_>>();
        let opening = pcs.cpu_open_memory_need(&batches)? as u128;
        let base = raw + live + (16 << 20);
        let (algebra, retained, rows) = if S::SEAL_TERMINAL_GKR {
            (self.phase.gkr::<E>(), 0, self.phase.row_workspace())
        } else if self.auxiliary.is_empty() {
            (0, 0, self.phase.auxiliary_rows())
        } else {
            let raw_aux =
                self.auxiliary.iter().map(|d| (d.width * d.height * 4) as u128).sum::<u128>();
            (
                pcs.cpu_commit_memory_need(&self.auxiliary, aux_options)? as u128 + raw_aux,
                pcs.retained_memory_need(&self.auxiliary, aux_options)? as u128 + raw_aux,
                self.phase.auxiliary_rows(),
            )
        };
        let early = base + algebra.max(retained + rows.max(opening));
        let row_bound = base + retained + rows.max(opening);
        let device_algebra = early.max(row_bound).saturating_sub(base);
        [
            early.max(raw + commit + (16 << 20)),
            early,
            row_bound,
            base + retained + opening,
            base,
            device_algebra,
        ]
        .map(|bytes| usize::try_from(bytes).map_err(|_| "recursive workspace size"))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()
        .map(|bytes| bytes.try_into().unwrap())
    }
    pub fn compact_output<S: ProofProtocol>(&self, config: &S) -> Result<usize, &'static str> {
        self.compact_output_for(config, &[self.prep.as_slice()])
    }
    pub fn compact_output_for<S: ProofProtocol>(
        &self,
        config: &S,
        prep: &[&[Dimensions]],
    ) -> Result<usize, &'static str> {
        let mut bytes = (2 << 20)
            + 64 * self
                .main
                .iter()
                .chain(prep.iter().flat_map(|&d| d))
                .chain(&self.auxiliary)
                .map(|d| d.width)
                .sum::<usize>();
        let batches = prep
            .iter()
            .map(|&dims| (dims, PairedBatchKind::Preprocessed))
            .chain([
                (self.main.as_slice(), PairedBatchKind::Main),
                (self.auxiliary.as_slice(), PairedBatchKind::P),
            ])
            .filter(|(dims, _)| !dims.is_empty())
            .map(|(dims, kind)| (dims, config.batch_commit_options(kind, None)))
            .collect::<Vec<_>>();
        bytes += config.pcs().compact_group_output_need(&batches)?;
        Ok(bytes)
    }
}

/// One message omits the dependent evaluation at x=1.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct CompressedJoint {
    pub lookup_nonce: F,
    pub rounds: Vec<Vec<E>>,
}

pub(crate) fn bind_statement<S: ProofProtocol>(
    role: Stage,
    statement: &[F],
    tape: &mut ProtocolDriver<S>,
) {
    tape.observe_values(&[
        F::from_canonical_u32(CERTIFICATE_DOMAIN),
        F::from_canonical_u16(CERTIFICATE_VERSION),
        F::from_canonical_u16(role.tag()),
    ]);
    tape.observe_values(statement);
}

/// A setup-owned original root and the claims selected from its full layout.
/// Catalog identity is separate from the root slot assigned by the directory.
pub(crate) struct PrepOriginal<'a> {
    pub catalog_id: usize,
    pub root: ByteDigest,
    pub sources: &'a [(String, Dimensions)],
    pub selected: Vec<usize>,
}

pub(crate) struct OriginalDirectory {
    pub(crate) roots: Vec<ByteDigest>,
    pub(crate) dimensions: Vec<Vec<Dimensions>>,
    pub(crate) context: MlOpeningContext,
}

impl OriginalDirectory {
    pub(crate) fn push_auxiliary<S: ProofProtocol>(
        &mut self,
        root: ByteDigest,
        sources: &[SourceLayout],
    ) -> Result<(), &'static str> {
        auxiliary::append_compact::<S>(&mut self.context, sources, false)?;
        self.roots.push(root);
        self.dimensions.push(sources.iter().map(SourceLayout::dimensions).collect());
        Ok(())
    }

    pub fn new(
        class: ConfigClass,
        geometry: CompactGeometry,
        prep: Vec<PrepOriginal<'_>>,
        main_root: ByteDigest,
        main: Vec<Dimensions>,
    ) -> Result<Self, &'static str> {
        Self::with_mains(class, geometry, prep, [(main_root, main)])
    }

    pub(crate) fn with_mains(
        class: ConfigClass,
        geometry: CompactGeometry,
        prep: Vec<PrepOriginal<'_>>,
        mains: impl IntoIterator<Item = (ByteDigest, Vec<Dimensions>)>,
    ) -> Result<Self, &'static str> {
        let mut selected = BTreeMap::<usize, PrepOriginal<'_>>::new();
        for mut original in prep {
            match selected.entry(original.catalog_id) {
                Entry::Vacant(entry) => {
                    entry.insert(original);
                }
                Entry::Occupied(mut entry) => {
                    let previous = entry.get_mut();
                    if original.root != previous.root || original.sources != previous.sources {
                        return Err("recursive Prep catalog identity mismatch");
                    }
                    previous.selected.append(&mut original.selected);
                }
            }
        }
        if selected.len() > MAX_COMPACT_PREP_ROOTS {
            return Err("recursive Prep root count");
        }
        let mut roots = Vec::with_capacity(selected.len() + 1);
        let mut dimensions = Vec::with_capacity(roots.capacity());
        let mut layouts = Vec::with_capacity(roots.capacity());
        let mut active_sources = Vec::with_capacity(roots.capacity());
        let mut push = |root, kind, dims: Vec<Dimensions>, active: Vec<usize>| {
            if dims.is_empty()
                || dims.iter().any(|d| {
                    d.width == 0
                        || !d.height.is_power_of_two()
                        || d.height.ilog2() as usize > class.max_original_log_height()
                })
                || active.iter().any(|&i| i >= dims.len())
                || active.windows(2).any(|w| w[0] >= w[1])
            {
                return Err("recursive Compact root dimensions or source claims");
            }
            let layout = PairedBatchLayout::with_geometry(kind, &dims, geometry)
                .map_err(|_| "recursive original Compact layout")?;
            roots.push(root);
            layouts.push(layout);
            dimensions.push(dims);
            active_sources.push(active);
            Ok(())
        };
        for mut entry in selected.into_values() {
            entry.selected.sort_unstable();
            entry.selected.dedup();
            push(
                entry.root,
                PairedBatchKind::Preprocessed,
                entry.sources.iter().map(|(_, d)| *d).collect(),
                entry.selected,
            )?;
        }
        for (root, main) in mains {
            let active = (0..main.len()).collect();
            push(root, PairedBatchKind::Main, main, active)?;
        }
        let blocks = layouts.iter().flat_map(|layout| layout.pools()).map(|p| p.blocks).sum();
        check_compact_batching_bound(blocks)?;
        Ok(Self { roots, dimensions, context: MlOpeningContext { layouts, active_sources } })
    }
}

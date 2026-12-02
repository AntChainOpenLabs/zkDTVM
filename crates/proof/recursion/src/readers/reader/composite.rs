//! Bounded reader for a certificate over a trusted catalogue of original roots.
use crate::{
    chips::{
        interaction_registry::{
            COMPOSITE_PROJECTION_COLUMN_SCHEMA, COMPOSITE_PROJECTION_SOURCE_SCHEMA,
            COMPOSITE_SOURCE_CATALOGUE_SCHEMA, WHIR_OPENED_EVAL_SCHEMA,
        },
        whir::compact::COMPOSITE_MAIN_SLOT,
    },
    dsl::{
        bounded::{is_zero, IntegerRecorder, Prefix},
        circuit::{bind_when, bind_whole, Input, Variable as V},
        hash::HashRecorder,
    },
    readers::{
        forest::OpeningCompletion,
        local::{self, BoundedTranscript, ScatteredObservation},
        local_geometry as geometry,
        opening::{self, BoundedSource, PrepClaim},
        reader::projection::Contribution,
        recursive::{Key, Recorded, Registry},
    },
    seal::config::{ChildOpeningProof, EF, F},
};
use p3_field::{AbstractExtensionField, AbstractField, Field, PrimeField32};
use pcs::whir::PairedBatchKind;
use prover_core::{
    engine::{
        recursive::{CERTIFICATE_DOMAIN, CERTIFICATE_VERSION},
        working_set::RecordCredit,
    },
    ir::{
        air::stable_air_id,
        program::{Known, Node},
    },
    protocol::{
        hash::{digest_limbs, BlakePurpose, ByteDigest},
        NativeCompositeApexSuite, NativeRecursiveSuite,
    },
    schema::{
        composite::{
            AirEntry, Authority, CertificateBody, ComponentKey, ComponentRole, PrepSlice,
            COLD_PREP_SLOT, DOMAIN, MAX_FRAGMENTS, MAX_PARTS, VERSION,
        },
        statement::{self, Stage},
    },
    ProofProtocol,
};
use std::{collections::BTreeMap, sync::Arc};

pub type Certificate = prover_core::schema::composite::Certificate<ChildOpeningProof>;

fn n(i: usize) -> V {
    V::from_canonical_usize(i)
}
fn base(f: F) -> V {
    V::constant(EF::from_base(f))
}
fn private(x: EF) -> V {
    V::input(x, Input::Private)
}
fn bit(x: bool) -> V {
    let v = V::input_base(F::from_bool(x));
    (v * (v - V::one())).assert_zero();
    v
}
fn record_public_statement(
    role: Stage,
    controller_role: Stage,
    enabled: V,
    regional_enabled: V,
    controller_enabled: V,
    trusted_application: [F; 16],
    statement: Option<&[F]>,
    integers: &mut IntegerRecorder,
) -> Result<([V; statement::WIDTH], V), String> {
    let public: [V; statement::WIDTH] =
        std::array::from_fn(|i| V::input_base(statement.map_or(F::zero(), |words| words[i])));
    for value in public {
        integers.range(value, 16)?;
    }
    (public[statement::VERSION_COLUMN] - enabled * n(statement::VERSION as usize)).assert_zero();
    let stage = regional_enabled * n(role.tag() as usize)
        + controller_enabled * n(controller_role.tag() as usize);
    (public[statement::STAGE_COLUMN] - stage).assert_zero();
    for (&wire, v) in
        public[statement::APPLICATION..statement::APPLICATION + 16].iter().zip(trusted_application)
    {
        (wire - enabled * base(v)).assert_zero();
    }
    (public[statement::COMPLETE] - enabled * n(usize::from(role.complete()))).assert_zero();
    Ok((public, stage))
}

fn literal(v: V) -> usize {
    let value = v.value();
    let limbs: &[F] = value.as_base_slice();
    limbs[0].as_canonical_u32() as usize
}
pub(crate) fn unsigned(value: V, width: usize) -> Vec<V> {
    let x = literal(value);
    let bits = (0..width).map(|i| bit(x >> i & 1 == 1)).collect::<Vec<_>>();
    (value - bits.iter().enumerate().map(|(i, &b)| n(1 << i) * b).sum::<V>()).assert_zero();
    bits
}
fn or(flags: impl IntoIterator<Item = V>) -> V {
    V::one() - flags.into_iter().map(|v| V::one() - v).product::<V>()
}

struct Piece {
    active: V,
    height: V,
    thresholds: Vec<V>,
    offset: Vec<V>,
}

#[derive(Default)]
struct Placement {
    levels: Vec<usize>,
    pieces: Vec<Piece>,
}

struct ComponentFamily {
    id: usize,
    required: bool,
    shared: bool,
    prep_height: Option<usize>,
}

fn placement(
    region: &Prefix,
    active: V,
    roster: &Prefix,
    codes: [u8; MAX_PARTS],
    levels: Vec<usize>,
) -> Result<Placement, &'static str> {
    let cap = region.enabled.len();
    let flags = codes
        .into_iter()
        .map(|code| {
            let rank = match AirEntry::piece_height(code) {
                None => 0,
                Some(h) => 1 + levels.binary_search(&h).map_err(|_| "unauthorized piece height")?,
            };
            Ok(Prefix::new(rank, levels.len())?.enabled)
        })
        .collect::<Result<Vec<_>, &'static str>>()?;
    let mut starts = [V::zero(); MAX_PARTS];
    let mut cursor = V::zero();
    // Each present slot appears once in the decreasing-height, increasing-slot cover.
    for (level, &height) in levels.iter().enumerate().rev() {
        for (i, thresholds) in flags.iter().enumerate() {
            let here =
                thresholds[level] - thresholds.get(level + 1).copied().unwrap_or_else(V::zero);
            starts[i] += here * cursor;
            cursor += here * n(1 << height);
        }
    }
    // At most MAX_PARTS spans of length 2^cap fit without field wrap.
    // These bounds give the minimal family height and bound every piece.
    // The order above makes every start an integer multiple of its span.
    let span = geometry::span(region);
    let half =
        (span - V::one() + region.enabled[0]) * V::constant(EF::from_canonical_u32(2).inverse());
    unsigned(active * span - cursor, cap + 1);
    unsigned(cursor - active * (half + V::one()), cap + 1);

    let first_bit = levels.first().copied().unwrap_or(cap);
    let unscale = V::constant(EF::from_canonical_usize(1 << first_bit).inverse());
    let mut previous = 0;
    let height_steps = levels
        .iter()
        .map(|&height| {
            let step = n(height - previous);
            previous = height;
            step
        })
        .collect::<Vec<_>>();
    let mut pieces = Vec::with_capacity(MAX_PARTS);
    for (i, thresholds) in flags.into_iter().enumerate() {
        let present = thresholds.first().copied().unwrap_or_else(V::zero);
        (present * (V::one() - active * roster.enabled[i])).assert_zero();
        let height = thresholds.iter().zip(&height_steps).map(|(&flag, &step)| flag * step).sum();
        let offset = unsigned(starts[i] * unscale, cap - first_bit);
        pieces.push(Piece { active: present, height, thresholds, offset });
    }
    Ok(Placement { levels, pieces })
}

impl Piece {
    fn weight(&self, levels: &[usize], regional: &Prefix, point: &[V]) -> V {
        // Every present piece shares the first local bits. Their factors are one.
        let first_bit = regional.enabled.len() - self.offset.len();
        let mut level = 0;
        self.active
            * point
                .iter()
                .enumerate()
                .skip(first_bit)
                .zip(&self.offset)
                .map(|((j, &u), &offset)| {
                    while levels.get(level).is_some_and(|&h| h <= j) {
                        level += 1;
                    }
                    let inside = self.thresholds.get(level).copied().unwrap_or_else(V::zero);
                    let outer = regional.enabled[j] - inside;
                    V::one() - offset + (offset.double() - outer) * u
                })
                .product::<V>()
    }
}

/// Row positions for each height at the common row challenge.
struct RowPositions(Vec<[V; 3]>);

impl RowPositions {
    fn new(point: &[V]) -> Self {
        let one = V::one();
        let mut positions = vec![[one, one, V::zero()]];
        for &r in point {
            let [first, last, index] = *positions.last().unwrap();
            positions.push([first * (one - r), last * r, index.double() + r]);
        }
        Self(positions)
    }

    fn evaluate(&self, height: &Prefix, needed: [bool; 3]) -> [V; 3] {
        self.evaluate_thresholds(1..self.0.len(), &height.enabled, needed)
    }

    fn evaluate_thresholds(
        &self,
        levels: impl IntoIterator<Item = usize>,
        thresholds: &[V],
        needed: [bool; 3],
    ) -> [V; 3] {
        let mut result = self.0[0];
        let mut previous = 0;
        for (height, &enabled) in levels.into_iter().zip(thresholds) {
            let height = height.min(self.0.len() - 1);
            for i in 0..result.len() {
                if needed[i] {
                    result[i] += enabled * (self.0[height][i] - self.0[previous][i]);
                }
            }
            previous = height;
        }
        result
    }
}

struct OriginalSlot<'a> {
    root: [V; 16],
    registry: Vec<(String, usize)>,
    sources: Vec<BoundedSource>,
    claims: Vec<PrepClaim<'a>>,
}

struct LogicalPrep<'a> {
    root: usize,
    rank: V,
    first_column: usize,
    active: V,
    weight: V,
    opened: Option<&'a [EF]>,
}

pub(crate) enum ControllerReader<'a> {
    Regional,
    Dynamic(Option<&'a Key>, &'a mut HashRecorder),
    Known(&'a Key, [F; 16]),
}

/// Catalog selection carries only descriptors into the bounded circuit.
/// The verifier algebra is compiled once per AIR family by the registry.
impl Registry {
    pub(crate) fn source_catalogue(
        &self,
        authority: &Authority,
    ) -> Result<Vec<[F; 5]>, &'static str> {
        std::iter::once(&authority.common)
            .chain(&authority.catalog)
            .enumerate()
            .filter(|(_, key)| matches!(key.role, ComponentRole::Join { .. }))
            .flat_map(|(id, key)| {
                key.prep.iter().enumerate().map(move |(ordinal, (name, dim))| {
                    let family =
                        self.names.iter().position(|n| n == name).ok_or("catalogue source AIR")?;
                    Ok([id, ordinal, family, dim.height.ilog2() as usize, dim.width]
                        .map(F::from_canonical_usize))
                })
            })
            .collect()
    }

    pub fn read_composite(
        &self,
        authority: &Authority,
        role: Stage,
        proof_id: usize,
        enabled: V,
        proof: Option<Certificate>,
        integers: &mut IntegerRecorder,
    ) -> Result<Recorded, String> {
        if authority.registry != self.identity() {
            return Err("composite regional reader registry".into());
        }
        self.read_modes(
            authority,
            role,
            proof_id,
            enabled,
            proof,
            None,
            ControllerReader::Regional,
            integers,
        )
    }

    pub(crate) fn read_modes(
        &self,
        authority: &Authority,
        role: Stage,
        proof_id: usize,
        enabled: V,
        proof: Option<Certificate>,
        paths: Option<crate::chips::whir::compact::PreparedInputPaths>,
        controller: ControllerReader<'_>,
        integers: &mut IntegerRecorder,
    ) -> Result<Recorded, String> {
        let (body, opening) = proof.map(Certificate::into_parts).unzip();
        self.read_body(
            authority,
            role,
            proof_id,
            enabled,
            body,
            || Ok(OpeningCompletion { opening, paths, storage: None }),
            controller,
            integers,
            None,
        )
    }

    pub(crate) fn read_body(
        &self,
        authority: &Authority,
        role: Stage,
        proof_id: usize,
        enabled: V,
        proof: Option<Arc<CertificateBody>>,
        finish: impl FnOnce() -> Result<OpeningCompletion, String>,
        controller: ControllerReader<'_>,
        integers: &mut IntegerRecorder,
        credit: Option<Arc<RecordCredit>>,
    ) -> Result<Recorded, String> {
        let (controller_key, controller_enabled, known, dynamic) = match controller {
            ControllerReader::Regional => (None, V::zero(), None, None),
            ControllerReader::Dynamic(key, hash) => (key, bit(key.is_some()), None, Some(hash)),
            ControllerReader::Known(key, pin) => (Some(key), enabled, Some(pin), None),
        };
        (controller_enabled * (V::one() - enabled)).assert_zero();
        let regional_enabled = enabled - controller_enabled;
        let controller_role = if role == Stage::Apex { Stage::Apex } else { Stage::Fold };
        if !matches!(role, Stage::Bridge | Stage::Apex)
            || proof.is_some() == enabled.value().is_zero()
            || controller_key.is_some_and(|key| key.role != controller_role)
            || proof.as_ref().is_some_and(|p| {
                p.version != VERSION
                    || p.statement.len() != statement::WIDTH
                    || p.main_values.len() != p.families.len()
                    || (p.roster.is_empty() != controller_key.is_some())
                    || (!p.roster.is_empty() && !(2..=MAX_PARTS).contains(&p.roster.len()))
            })
        {
            return Err("composite recursive envelope".into());
        }
        (enabled * (enabled - V::one())).assert_zero();
        let class = role.class();
        let cap = class.max_original_log_height();
        let p = proof.as_ref();
        let (public, stage) = record_public_statement(
            role,
            controller_role,
            enabled,
            regional_enabled,
            controller_enabled,
            authority.application,
            p.map(|proof| proof.statement.as_slice()),
            integers,
        )?;
        let main_root = local::digest_variables(p.map_or(ByteDigest::from([0; 32]), |p| p.main));
        for &limb in &main_root {
            integers.range(limb, 16)?;
        }
        let keys = if known.is_some() {
            Vec::new()
        } else {
            std::iter::once(&authority.common).chain(&authority.catalog).collect::<Vec<_>>()
        };
        let prep_roots = if known.is_some() { 1 } else { COMPOSITE_MAIN_SLOT };
        let catalog = if known.is_some() {
            None
        } else {
            Some(authority.catalog_prep.as_ref().ok_or("missing trusted CatalogPrep")?)
        };
        let actual_roster = p.map_or(&[][..], |p| p.roster.as_slice());
        let roster = if known.is_some() {
            Prefix { enabled: vec![V::zero(); MAX_PARTS], length: V::zero() }
        } else {
            Prefix::new(actual_roster.len(), MAX_PARTS)?
        };
        (roster.enabled[0] - regional_enabled).assert_zero();
        (roster.enabled[1] - regional_enabled).assert_zero();
        let possible: Vec<bool> =
            keys.iter()
                .enumerate()
                .map(|(id, key)| {
                    id == 0
                        || match key.role {
                            ComponentRole::Fragment { .. }
                            | ComponentRole::SharedFragment { .. } => true,
                            ComponentRole::Join { fragments, complete } => {
                                (fragments as usize) <= MAX_FRAGMENTS
                                    && complete == (role == Stage::Apex)
                            }
                            _ => false,
                        }
                })
                .collect();
        let actual_join = actual_roster.last().map(|&id| id as usize);
        // Select the one Join once. Its placement is the last occupied slot;
        // the chosen capacity bounds the sum of the physical readers' ports.
        let join_selected = keys
            .iter()
            .enumerate()
            .map(|(id, key)| {
                if possible[id] && matches!(key.role, ComponentRole::Join { .. }) {
                    bit(actual_join == Some(id))
                } else {
                    V::zero()
                }
            })
            .collect::<Vec<_>>();
        (join_selected.iter().copied().sum::<V>() - regional_enabled).assert_zero();
        let join_id =
            join_selected.iter().enumerate().map(|(id, &selected)| n(id) * selected).sum::<V>();
        let fragment_slot =
            |slot: usize| roster.enabled.get(slot + 1).copied().unwrap_or_else(V::zero);
        let join_at = (0..MAX_PARTS)
            .map(|slot| roster.enabled[slot] - fragment_slot(slot))
            .collect::<Vec<_>>();
        let use_entry = (0..MAX_PARTS)
            .map(|slot| {
                let actual_id = actual_roster.get(slot).copied();
                let choices = keys
                    .iter()
                    .enumerate()
                    .map(|(id, key)| {
                        let valid = slot < MAX_PARTS - 1 && key.role.fragment_ports() != 0;
                        valid.then(|| bit(actual_id == Some(id as u16)))
                    })
                    .collect::<Vec<_>>();
                (choices.iter().copied().flatten().sum::<V>() - fragment_slot(slot)).assert_zero();
                choices
            })
            .collect::<Vec<_>>();
        let ids = use_entry
            .iter()
            .zip(&join_at)
            .map(|(row, &join)| {
                let fragment =
                    row.iter().enumerate().filter_map(|(id, &a)| a.map(|a| n(id) * a)).sum::<V>();
                fragment + join * join_id
            })
            .collect::<Vec<_>>();
        let prep_count =
            if actual_join.is_some() { authority.original_prep(actual_roster)?.count() } else { 1 };
        if p.is_some_and(|p| p.prep.len() != prep_count) {
            return Err("composite original roots".into());
        }
        let mut ports = V::zero();
        let scopes = use_entry
            .iter()
            .map(|row| {
                let start = V::one() + ports;
                ports += row
                    .iter()
                    .zip(&keys)
                    .map(|(bit, key)| bit.unwrap_or_else(V::zero) * n(key.role.fragment_ports()))
                    .sum::<V>();
                start
            })
            .collect::<Vec<_>>();
        let capacity = keys
            .iter()
            .zip(&join_selected)
            .filter_map(|(key, &chosen)| {
                if let ComponentRole::Join { fragments, .. } = key.role {
                    Some(chosen * n(fragments as usize))
                } else {
                    None
                }
            })
            .sum::<V>();
        // Scoped port lookups balance active Join leaves against every reader
        // port. The roster only needs to prove that those ports fit the Join.
        integers.range(capacity - ports, 8)?;
        let programs = self.programs.iter().map(|p| p.map(V::constant)).collect::<Vec<_>>();
        let descriptor = |key: &ComponentKey, i: usize| {
            key.prep
                .iter()
                .enumerate()
                .find(|(_, (name, _))| name == &self.names[i])
                .map(|(j, (_, dims))| (j, *dims))
        };
        let mut active = Vec::new();
        let mut heights = Vec::new();
        let mut placements = Vec::new();
        let mut component_families = Vec::new();
        let mut values = Vec::new();
        let mut positions = Vec::new();
        let mut seen = 0;
        for (i, (name, program)) in self.names.iter().zip(&programs).enumerate() {
            let id = stable_air_id(name);
            let main = p.and_then(|p| p.families.iter().position(|f| f.air == id));
            positions.push(main);
            let f = main.map(|i| &p.unwrap().families[i]);
            let a = bit(f.is_some());
            (a * (V::one() - enabled)).assert_zero();
            seen += usize::from(f.is_some());
            let height = Prefix::new(f.map_or(0, |f| f.log_height as usize), cap)?;
            ((V::one() - a) * height.length).assert_zero();
            let scoped = known.is_none() && name.starts_with("Bridge:");
            if self.regional_families.as_ref().is_some_and(|set| !set.contains(name)) {
                (a * regional_enabled).assert_zero();
            }
            if self.controller_families.as_ref().is_some_and(|set| !set.contains(name)) {
                (a * controller_enabled).assert_zero();
            }
            // One controller record uses scope zero and its original Prep.
            // Region-only piece metadata is constrained to zero in this mode.
            if f.is_some_and(|f| f.pieces.len() != if scoped { actual_roster.len() } else { 0 }) {
                return Err("composite family piece count".into());
            }
            let mut metadata = Vec::new();
            let placement = if scoped {
                for (id, key) in keys.iter().enumerate().skip(1) {
                    if !possible[id] {
                        continue;
                    }
                    let shared = authority.shares_prep(id, name);
                    let prep =
                        descriptor(if shared { keys[0] } else { key }, i).map(|(_, dims)| dims);
                    if prep.is_some_and(|d| {
                        d.width != program.prep_width || !d.height.is_power_of_two()
                    }) {
                        return Err("composite authority Prep descriptor".into());
                    }
                    let required = key.required.contains(name);
                    if required || prep.is_some() {
                        metadata.push(ComponentFamily {
                            id,
                            required,
                            shared,
                            prep_height: prep.map(|d| d.height.ilog2() as usize),
                        });
                    }
                }
                let levels = if program.prep_width != 0 {
                    let mut levels = metadata
                        .iter()
                        .filter_map(|m| m.prep_height)
                        .filter(|&h| h <= cap)
                        .collect::<Vec<_>>();
                    levels.sort_unstable();
                    levels.dedup();
                    levels
                } else {
                    (0..=cap).collect()
                };
                let codes = std::array::from_fn(|slot| {
                    f.and_then(|f| f.pieces.get(slot)).copied().unwrap_or(0)
                });
                placement(&height, a * regional_enabled, &roster, codes, levels)?
            } else {
                Placement::default()
            };
            if main.is_some_and(|i| p.unwrap().main_values[i].len() != program.main_width) {
                return Err("composite original Main columns".into());
            }
            values.push(
                (0..program.main_width)
                    .map(|c| private(main.map_or(EF::zero(), |i| p.unwrap().main_values[i][c])))
                    .collect::<Vec<_>>(),
            );
            active.push(a);
            heights.push(height);
            placements.push(placement);
            component_families.push(metadata);
        }
        if p.is_some_and(|p| seen != p.families.len()) {
            return Err("composite family directory".into());
        }
        let order = geometry::SourceOrder::new(&self.names, &heights, &active)?;
        let ranks = order.offsets(|_| V::one());
        let prep_ids = programs
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p.prep_width != 0).then_some(i))
            .collect::<Vec<_>>();
        let mut claim_at_key = vec![vec![V::zero(); self.names.len()]; keys.len()];
        let common_piece_prep = self
            .names
            .iter()
            .map(|name| {
                name.starts_with("Bridge:")
                    && keys.first().is_some_and(|k| k.prep.iter().any(|(n, _)| n == name))
            })
            .collect::<Vec<_>>();
        for (i, placement) in placements.iter().enumerate() {
            if known.is_some() {
                break;
            }
            let pieces = &placement.pieces;
            if pieces.is_empty() {
                claim_at_key[0][i] = active[i];
                if programs[i].prep_width != 0 {
                    if let Some((_, dim)) = descriptor(keys[0], i) {
                        (active[i]
                            * regional_enabled
                            * (heights[i].length - n(dim.height.ilog2() as usize)))
                        .assert_zero();
                    } else {
                        (active[i] * regional_enabled).assert_zero();
                    }
                }
                continue;
            }
            let has_prep = programs[i].prep_width != 0;
            let mut claims = vec![Vec::new(); keys.len()];
            let join_present =
                pieces.iter().zip(&join_at).map(|(piece, &at)| at * piece.active).sum::<V>();
            let (mut join_required, mut join_authorized, mut join_height) =
                (V::zero(), V::zero(), V::zero());
            let mut readers = Vec::new();
            for &ComponentFamily { id, required, shared, prep_height } in &component_families[i] {
                if !matches!(keys[id].role, ComponentRole::Join { .. }) {
                    readers.push(ComponentFamily { id, required, shared, prep_height });
                    continue;
                }
                let selected = join_selected[id];
                if required {
                    join_required += selected;
                }
                if let Some(height) = prep_height {
                    join_authorized += selected;
                    join_height += n(height) * selected;
                    if !shared {
                        claims[id].push(if required { selected } else { join_present * selected });
                    }
                }
            }
            for ((piece, row), &join) in pieces.iter().zip(&use_entry).zip(&join_at) {
                let mut required = join * join_required;
                let mut authorized = join * join_authorized;
                let mut height = join * join_height;
                // The roster selects at most one component in the slot,
                // so a single assertion suffices for each metadata field.
                for &ComponentFamily { id, required: mandatory, shared, prep_height } in &readers {
                    let Some(chosen) = row[id] else {
                        continue;
                    };
                    if mandatory {
                        required += chosen;
                    }
                    if let Some(log_height) = prep_height {
                        authorized += chosen;
                        height += n(log_height) * chosen;
                        if !shared {
                            claims[id].push(if mandatory { chosen } else { piece.active * chosen });
                        }
                    }
                }
                (required * (V::one() - piece.active)).assert_zero();
                if has_prep {
                    (piece.active * (V::one() - authorized)).assert_zero();
                    (piece.active * (piece.height - height)).assert_zero();
                }
            }
            for (id, claims) in claims.into_iter().enumerate() {
                claim_at_key[id][i] = or(claims);
            }
            if common_piece_prep[i] {
                claim_at_key[0][i] = or(pieces.iter().map(|p| p.active));
            }
        }

        let mut catalog_uses = vec![Vec::<(usize, usize, PrepSlice, V)>::new(); self.names.len()];
        let mut pool_needed = [Vec::new(), Vec::new()];
        let mut cold_active = V::zero();
        if let Some([hot, cold]) = catalog {
            cold_active = or(use_entry
                .iter()
                .map(|choices| cold.components.keys().filter_map(|&id| choices[id]).sum::<V>()));
            for (directory, catalog) in [hot, cold].into_iter().enumerate() {
                let slot = directory * COLD_PREP_SLOT;
                let mut needs = vec![Vec::<V>::new(); catalog.sources.len()];
                for (&id, slices) in &catalog.components {
                    let key = keys.get(id).ok_or("CatalogPrep component index")?;
                    if slices.len() != key.prep.len()
                        || matches!(key.role, ComponentRole::Join { .. })
                    {
                        return Err("CatalogPrep component geometry".into());
                    }
                    for ((name, dims), &slice) in key.prep.iter().zip(slices) {
                        let family =
                            self.names.iter().position(|n| n == name).ok_or("CatalogPrep AIR")?;
                        let (_, physical) =
                            catalog.sources.get(slice.source).ok_or("CatalogPrep pool index")?;
                        if dims.height != physical.height
                            || dims.width > physical.width.saturating_sub(slice.start)
                        {
                            return Err("CatalogPrep slice geometry".into());
                        }
                        let active = regional_enabled * claim_at_key[id][family];
                        needs[slice.source].push(active);
                        catalog_uses[family].push((slot, id, slice, active));
                    }
                }
                pool_needed[directory] = needs.into_iter().map(or).collect();
            }
        }

        // Controller originals use one ordinary Prep root, authenticated by
        // the finite Fold pin vector or the already prepared Apex pin.
        let mut claim_rank = vec![vec![V::zero(); self.names.len()]; keys.len()];
        for (id, key) in keys.iter().enumerate() {
            if !matches!(key.role, ComponentRole::Join { .. }) || !possible[id] {
                continue;
            }
            let mut cursor = V::zero();
            for (name, _) in &key.prep {
                let i = self.names.iter().position(|n| n == name).ok_or("catalogue Prep AIR")?;
                claim_rank[id][i] = cursor;
                cursor += claim_at_key[id][i];
            }
        }
        let mut controller_positions = vec![V::zero(); prep_ids.len()];
        let mut controller_claims = vec![V::zero(); prep_ids.len()];
        let mut controller_heights =
            vec![Prefix { enabled: vec![V::zero(); cap], length: V::zero() }; prep_ids.len()];
        let mut controller_sources = vec![V::zero(); prep_ids.len()];
        let mut controller_root = [V::zero(); 16];
        let mut controller_id = [V::zero(); 16];
        let mut controller_arity = V::zero();
        if let Some(hash) = dynamic {
            for (j, &i) in prep_ids.iter().enumerate() {
                let dim = controller_key.and_then(|key| {
                    key.prep.iter().find(|(name, _)| name == &self.names[i]).map(|(_, d)| *d)
                });
                let physical = bit(dim.is_some());
                (physical * (V::one() - controller_enabled)).assert_zero();
                let h = Prefix::new(dim.map_or(0, |d| d.height.ilog2() as usize), cap)?;
                ((V::one() - physical) * h.length).assert_zero();
                let claimed = active[i] * controller_enabled;
                (claimed * (V::one() - physical)).assert_zero();
                (claimed * (h.length - heights[i].length)).assert_zero();
                controller_heights[j] = h;
                controller_sources[j] = physical;
            }
            if !prep_ids.is_empty() {
                controller_positions =
                    geometry::height_ranks(&controller_heights, &controller_sources);
                let claims = prep_ids
                    .iter()
                    .zip(&controller_sources)
                    .map(|(&i, &physical)| active[i] * physical)
                    .collect::<Vec<_>>();
                controller_claims = geometry::height_ranks(&controller_heights, &claims);
            }
            let prep_count = controller_sources.iter().copied().sum::<V>();
            let mut words = vec![V::one(), V::zero(), prep_count, V::zero()];
            for index in 0..prep_ids.len() {
                let mut row = [V::zero(); 8];
                for (j, &i) in prep_ids.iter().enumerate() {
                    let select =
                        controller_sources[j] * is_zero(controller_positions[j] - n(index));
                    let id = stable_air_id(&self.names[i]);
                    let width = programs[i].prep_width;
                    let entry = [
                        n(index),
                        V::zero(),
                        n(id as u16 as usize),
                        n((id >> 16) as usize),
                        controller_heights[j].length,
                        V::zero(),
                        n(width & 65535),
                        n(width >> 16),
                    ];
                    for (dst, v) in row.iter_mut().zip(entry) {
                        *dst += select * v;
                    }
                }
                words.extend(row);
            }
            let length =
                Prefix::new(4 + 8 * controller_key.map_or(0, |key| key.prep.len()), words.len())?;
            length.bind_length(n(4) + n(8) * prep_count);
            let prep_digest = hash.hash_bounded(
                BlakePurpose::CompactPrepLayout,
                controller_enabled,
                &words,
                &length,
            )?;
            controller_root = local::digest_variables(
                controller_key.map_or(ByteDigest::from([0; 32]), |key| key.root),
            );
            for &v in &controller_root {
                integers.range(v, 16)?;
            }
            controller_arity =
                private(EF::from_canonical_usize(controller_key.map_or(0, |key| key.arity)));
            integers.range(controller_arity, 4)?;
            let mandatory = self
                .names
                .iter()
                .enumerate()
                .map(|(i, name)| {
                    let b = bit(controller_key.is_some_and(|key| key.mandatory.contains(name)));
                    (b * (V::one() - active[i])).assert_zero();
                    b
                })
                .collect::<Vec<_>>();
            let words = self.key_words(
                class,
                controller_enabled * n(controller_role.tag() as usize),
                controller_arity,
                &controller_root,
                &prep_digest,
                &mandatory,
            );
            controller_id = hash.hash_bounded(
                BlakePurpose::ChildKey,
                controller_enabled,
                &words,
                &Prefix { enabled: vec![V::one(); words.len()], length: n(words.len()) },
            )?;
        } else if let Some(pin) = known {
            let key = controller_key.unwrap();
            controller_root = digest_limbs::<F>(key.root.as_ref()).map(base);
            controller_id = pin.map(base);
            controller_arity = enabled * n(key.arity);
            let mut in_order = key
                .prep
                .iter()
                .enumerate()
                .map(|(position, (name, dim))| {
                    let i =
                        self.names.iter().position(|n| n == name).ok_or("known Prep registry")?;
                    let j = prep_ids.binary_search(&i).map_err(|_| "known Prep family width")?;
                    Ok((i, j, position, dim.height.ilog2() as usize))
                })
                .collect::<Result<Vec<_>, &'static str>>()?;
            let mut cursor = V::zero();
            for (i, j, position, height) in in_order.drain(..) {
                controller_sources[j] = enabled;
                controller_positions[j] = enabled * n(position);
                controller_heights[j].length = enabled * n(height);
                controller_claims[j] = cursor;
                (active[i] * (heights[i].length - n(height))).assert_zero();
                cursor += active[i];
            }
            for (i, name) in self.names.iter().enumerate() {
                if key.mandatory.contains(name) {
                    (active[i] - enabled).assert_zero();
                }
                if let Ok(j) = prep_ids.binary_search(&i) {
                    (active[i] * (V::one() - controller_sources[j])).assert_zero();
                }
            }
        }
        let mut offsets = vec![0];
        for key in &keys {
            let len =
                if matches!(key.role, ComponentRole::Join { .. }) { key.prep.len() } else { 0 };
            offsets.push(offsets.last().unwrap() + len);
        }
        let mut catalogue_sources = Vec::new();
        let mut originals = Vec::with_capacity(prep_roots);
        let prep_registry =
            prep_ids.iter().map(|&i| (self.names[i].clone(), i)).collect::<Vec<_>>();
        for slot in 0..prep_roots {
            let cold_slot = slot == COLD_PREP_SLOT;
            let pooled = catalog.and_then(|[hot, cold]| match slot {
                0 => Some((hot, regional_enabled, &pool_needed[0])),
                COLD_PREP_SLOT => Some((cold, cold_active, &pool_needed[1])),
                _ => None,
            });
            let root = if slot == 0 {
                let region = pooled.map_or([V::zero(); 16], |(catalog, _, _)| {
                    digest_limbs::<F>(catalog.root.as_ref()).map(base)
                });
                std::array::from_fn(|i| {
                    regional_enabled * region[i] + controller_enabled * controller_root[i]
                })
            } else if let Some((catalog, on, _)) = pooled {
                digest_limbs::<F>(catalog.root.as_ref()).map(|limb| on * base(limb))
            } else {
                std::array::from_fn(|limb| {
                    keys.iter()
                        .zip(&join_selected)
                        .map(|(key, &selected)| {
                            selected * base(digest_limbs::<F>(key.root.as_ref())[limb])
                        })
                        .sum::<V>()
                })
            };
            let actual = if slot == 1 { actual_join } else { None };
            let mut sources = Vec::new();
            let mut claims = Vec::new();
            let root_id = if slot == 1 { join_id } else { V::zero() };
            let source_total = if slot != 1 {
                V::zero()
            } else {
                keys.iter()
                    .zip(&join_selected)
                    .map(|(key, &selected)| n(key.prep.len()) * selected)
                    .sum::<V>()
            };
            let mut enumerated = V::zero();
            for (j, &i) in prep_ids.iter().enumerate().filter(|_| !cold_slot) {
                let width = programs[i].prep_width;
                let real = actual.and_then(|id| descriptor(keys[id], i));
                let controller_prep = if slot == 0 {
                    controller_key.and_then(|key| {
                        key.prep.iter().position(|(name, _)| name == &self.names[i])
                    })
                } else {
                    None
                };
                let literal_height = real.map_or_else(
                    || {
                        controller_prep.filter(|_| p.is_some()).map_or(0, |j| {
                            controller_key.unwrap().prep[j].1.height.ilog2() as usize
                        })
                    },
                    |(_, dim)| dim.height.ilog2() as usize,
                );
                let h = Prefix::new(literal_height, cap)?;
                let mut source = if slot == 0 { V::zero() } else { bit(real.is_some()) };
                let mut position = if slot == 0 {
                    V::zero()
                } else {
                    V::input_base(F::from_canonical_usize(real.map_or(0, |(j, _)| j)))
                };
                let mut height = if slot == 0 {
                    V::zero()
                } else {
                    V::input_base(F::from_canonical_usize(
                        real.map_or(0, |(_, d)| d.height.ilog2() as usize),
                    ))
                };
                if slot == 1 {
                    (source * (V::one() - regional_enabled)).assert_zero();
                    enumerated += source;
                    bind_when(
                        COMPOSITE_SOURCE_CATALOGUE_SCHEMA,
                        false,
                        source,
                        [root_id, position, n(i), height, n(width)],
                    );
                    if let Some((ordinal, _)) = real {
                        catalogue_sources.push(offsets[actual.unwrap()] + ordinal);
                    }
                }
                let mut claim = V::zero();
                let mut rank = V::zero();
                if slot == 1 {
                    for (id, key) in keys.iter().enumerate().filter(|(id, key)| {
                        possible[*id] && matches!(key.role, ComponentRole::Join { .. })
                    }) {
                        if descriptor(key, i).is_some() {
                            claim += claim_at_key[id][i];
                            rank += claim_rank[id][i];
                        }
                    }
                }
                if slot == 0 {
                    source += controller_sources[j];
                    position += controller_positions[j];
                    height += controller_heights[j].length;
                    claim += controller_enabled * active[i];
                    rank += controller_claims[j];
                }
                h.bind_length(height);
                (claim * (V::one() - source)).assert_zero();
                let actual_values = if let Some(index) =
                    controller_prep.filter(|_| literal(active[i]) != 0)
                {
                    let key = controller_key.unwrap();
                    let rank = key.prep[..index]
                        .iter()
                        .filter(|(name, _)| {
                            let k = self.names.iter().position(|n| n == name).unwrap();
                            literal(active[k]) != 0
                        })
                        .count();
                    let v = p.unwrap().prep[0].get(rank).ok_or("missing controller Prep claim")?;
                    if v.len() != width {
                        return Err("controller original Prep columns".into());
                    }
                    Some(v)
                } else if let Some((j, _)) = real {
                    let id = actual.unwrap();
                    if literal(claim_at_key[id][i]) != 0 {
                        let rank = keys[id].prep[..j]
                            .iter()
                            .filter(|(name, _)| {
                                let k = self.names.iter().position(|n| n == name).unwrap();
                                literal(claim_at_key[id][k]) != 0
                            })
                            .count();
                        let v = p.unwrap().prep[slot]
                            .get(rank)
                            .ok_or("missing composite Prep claim")?;
                        if v.len() != width {
                            return Err("composite original Prep columns".into());
                        }
                        Some(v)
                    } else {
                        None
                    }
                } else {
                    None
                };
                sources.push(BoundedSource {
                    active: source,
                    position,
                    height: h,
                    columns: Vec::new(),
                });
                claims.push(PrepClaim {
                    active: claim,
                    position: claim * rank,
                    chip: claim * rank,
                    original: Some((width, actual_values.map(Vec::as_slice))),
                });
            }
            // An authorized root fixes the complete source count. Each
            // family above can consume at most one catalogue entry, so an
            // omitted source cannot be replaced by a duplicate family.
            (enumerated - source_total).assert_zero();
            let mut registry = if cold_slot { Vec::new() } else { prep_registry.clone() };
            if let Some((catalog, directory_active, needed)) = pooled {
                let mut rank = V::zero();
                let present = literal(directory_active) != 0;
                for (position, ((name, dims), &on)) in
                    catalog.sources.iter().zip(needed).enumerate()
                {
                    let log_height = dims.height.ilog2() as usize;
                    let h = Prefix::new(if present { log_height } else { 0 }, cap)?;
                    h.bind_length(directory_active * n(log_height));
                    let values = if literal(on) != 0 {
                        let values = p
                            .unwrap()
                            .prep
                            .get(slot)
                            .and_then(|v| v.get(literal(rank)))
                            .ok_or("missing CatalogPrep pool claim")?;
                        if values.len() != dims.width {
                            return Err("CatalogPrep opened width".into());
                        }
                        Some(values.as_slice())
                    } else {
                        None
                    };
                    registry.push((name.clone(), position));
                    sources.push(BoundedSource {
                        active: directory_active,
                        position: directory_active * n(position),
                        height: h,
                        columns: Vec::new(),
                    });
                    claims.push(PrepClaim {
                        active: on,
                        position: on * rank,
                        chip: on * rank,
                        original: Some((dims.width, values)),
                    });
                    rank += on;
                }
                if present && p.unwrap().prep.get(slot).map(Vec::len) != Some(literal(rank)) {
                    return Err("CatalogPrep pool claim inventory".into());
                }
            }
            originals.push(OriginalSlot { root, registry, sources, claims });
        }
        let suite_id = if role == Stage::Apex {
            NativeCompositeApexSuite::suite_identity()
        } else {
            NativeRecursiveSuite::suite_identity()
        };
        let authority_id =
            if known.is_some() { [V::zero(); 16] } else { authority.identity()?.map(base) };
        let identity: [V; 16] = std::array::from_fn(|i| {
            regional_enabled * authority_id[i] + controller_enabled * controller_id[i]
        });
        let mut tape = BoundedTranscript::for_suite(proof_id, enabled, suite_id, credit)?;
        for v in [n(DOMAIN), n(VERSION as usize), roster.length] {
            tape.observe_base(V::one(), v);
        }
        for limb in identity {
            tape.observe_base(V::one(), limb);
        }
        for (&a, &id) in roster.enabled.iter().zip(&ids) {
            tape.observe_base(a, id);
        }
        let fields_per_family = n(3) + roster.length;
        let mut words = Vec::new();
        let family_count = active.iter().copied().sum::<V>();
        tape.observe_base(V::one(), family_count);
        for (i, name) in self.names.iter().enumerate() {
            let id = stable_air_id(name);
            for (j, value) in [n(id as u16 as usize), n((id >> 16) as usize), heights[i].length]
                .into_iter()
                .enumerate()
            {
                words.push(ScatteredObservation {
                    enabled: active[i],
                    offset: ranks[i] * fields_per_family + n(j),
                    value,
                });
            }
            for (slot, &present) in roster.enabled.iter().enumerate() {
                let value =
                    placements[i].pieces.get(slot).map_or(V::zero(), |p| p.active + p.height);
                words.push(ScatteredObservation {
                    enabled: active[i] * present,
                    offset: ranks[i] * fields_per_family + n(3 + slot),
                    value,
                });
            }
        }
        tape.observe_scattered(&words, fields_per_family * family_count)?;
        for value in [n(CERTIFICATE_DOMAIN as usize), n(CERTIFICATE_VERSION as usize), stage] {
            tape.observe_base(V::one(), value);
        }
        for value in public {
            tape.observe_base(V::one(), value);
        }
        tape.digest(&main_root);
        geometry::observe_registry_shape(
            &mut tape,
            &self.names,
            &programs,
            &heights,
            &active,
            &ranks,
        )?;
        let auxiliary = geometry::ScopedAuxiliary::record(
            &mut tape,
            integers,
            enabled,
            &self.names,
            &programs,
            &heights,
            &active,
            &order,
            &ranks,
            &positions,
            &public,
            p.and_then(|p| p.auxiliary.as_ref()),
            p.map_or(&[], |p| p.joint.rounds.as_slice()),
            p.map_or(F::zero(), |p| p.joint.lookup_nonce),
            cap,
        )?;
        let point = &auxiliary.point;
        let row_positions = RowPositions::new(point);
        let mut expected = V::zero();
        let mut projection = Vec::new();
        let mut catalog_demands = BTreeMap::<(usize, usize, usize), u32>::new();
        for (i, program) in programs.iter().enumerate() {
            let h = &heights[i];
            let mut needed = [false; 3];
            for node in &program.nodes {
                match node {
                    Node::Known(Known::First) => needed[0] = true,
                    Node::Known(Known::Last) => needed[1] = true,
                    Node::Known(Known::Index) => needed[2] = true,
                    _ => (),
                }
            }
            let mut prep = vec![V::zero(); program.prep_width];
            let prep_pos =
                if prep.is_empty() { None } else { Some(prep_ids.binary_search(&i).unwrap()) };
            let Placement { levels, pieces } = &placements[i];
            let shared = pieces.is_empty();
            let mut scope = V::zero();
            let mut pos = row_positions.evaluate(h, needed).map(|x| {
                if shared {
                    x
                } else {
                    controller_enabled * x
                }
            });
            let mut weights = Vec::with_capacity(pieces.len());
            for (slot, piece) in pieces.iter().enumerate() {
                let weight = piece.weight(levels, h, point);
                scope += scopes[slot] * weight;
                let position = row_positions.evaluate_thresholds(
                    levels.iter().copied(),
                    &piece.thresholds,
                    needed,
                );
                for (dst, value) in pos.iter_mut().zip(position) {
                    *dst += weight * value;
                }
                weights.push(weight);
            }
            if let Some(j) = prep_pos {
                let identity = if shared {
                    V::one()
                } else {
                    is_zero(pieces.iter().map(|p| p.active).sum::<V>() - V::one())
                };
                let projected = regional_enabled * active[i] * (V::one() - identity);
                let mut sources = Vec::new();
                for &(root, id, slice, active) in &catalog_uses[i] {
                    let offset = if root == 0 { prep_ids.len() } else { 0 };
                    let claim = originals[root].claims[offset + slice.source];
                    let weight = if shared {
                        V::one()
                    } else if id == 0 {
                        weights.iter().copied().sum::<V>()
                    } else {
                        weights
                            .iter()
                            .zip(&use_entry)
                            .filter_map(|(&weight, slots)| Some(weight * slots[id]?))
                            .sum()
                    };
                    let opened = if literal(active) != 0 {
                        let (_, values) = claim.original.unwrap();
                        Some(
                            &values.ok_or("missing CatalogPrep family opening")?
                                [slice.start..slice.start + prep.len()],
                        )
                    } else {
                        None
                    };
                    sources.push(LogicalPrep {
                        root,
                        rank: claim.position,
                        first_column: slice.start,
                        active,
                        weight,
                        opened,
                    });
                }
                if catalog.is_some() {
                    let claim = originals[1].claims[j];
                    let weight = weights
                        .iter()
                        .zip(&join_at)
                        .map(|(&weight, &selected)| weight * selected)
                        .sum();
                    sources.push(LogicalPrep {
                        root: 1,
                        rank: claim.position,
                        first_column: 0,
                        active: claim.active,
                        weight,
                        opened: claim.original.unwrap().1,
                    });
                }
                let controller_claim = originals[0].claims[j];
                let mut next = vec![EF::zero(); prep.len()];
                if let Some(opened) = controller_claim.original.unwrap().1 {
                    next.copy_from_slice(opened);
                }
                let count = sources.iter().map(|s| s.active).sum::<V>();
                let mut actual_count = 0;
                for source in &sources {
                    let routed = source.active * (V::one() - identity);
                    for (send, column) in [(true, 0), (false, prep.len())] {
                        bind_whole(
                            COMPOSITE_PROJECTION_SOURCE_SCHEMA,
                            send,
                            routed,
                            [
                                n(proof_id),
                                n(source.root),
                                source.rank,
                                n(i),
                                n(source.first_column),
                                n(column),
                            ],
                            source.weight,
                        );
                    }
                    let Some(opened) = source.opened else {
                        continue;
                    };
                    let rank = literal(source.rank);
                    if matches!(source.root, 0 | COLD_PREP_SLOT) {
                        for column in source.first_column..source.first_column + prep.len() {
                            *catalog_demands.entry((source.root, rank, column)).or_default() += 1;
                        }
                    }
                    if literal(identity) != 0 {
                        next.copy_from_slice(opened);
                    } else {
                        let weight = source.weight.value();
                        for (column, (&opened, acc)) in opened.iter().zip(&mut next).enumerate() {
                            let before = *acc;
                            *acc += weight * opened;
                            projection.push(Contribution {
                                family: i,
                                root: source.root,
                                rank,
                                column,
                                first_column: source.first_column,
                                index: actual_count,
                                weight,
                                opened,
                                before,
                                after: *acc,
                            });
                        }
                        actual_count += 1;
                    }
                }
                for (column, (dst, value)) in prep.iter_mut().zip(next).enumerate() {
                    *dst = private(value);
                    bind_whole(
                        WHIR_OPENED_EVAL_SCHEMA,
                        false,
                        controller_claim.active,
                        [
                            n(proof_id),
                            V::zero(),
                            controller_claim.position,
                            controller_claim.chip,
                            n(column),
                        ],
                        *dst,
                    );
                    for source in &sources {
                        bind_whole(
                            WHIR_OPENED_EVAL_SCHEMA,
                            false,
                            identity * source.active,
                            [
                                n(proof_id),
                                n(source.root),
                                source.rank,
                                source.rank,
                                n(source.first_column + column),
                            ],
                            *dst,
                        );
                    }
                    if catalog.is_some() {
                        bind_whole(
                            COMPOSITE_PROJECTION_COLUMN_SCHEMA,
                            true,
                            projected,
                            [n(proof_id), n(i), n(column), V::zero()],
                            V::zero(),
                        );
                        bind_whole(
                            COMPOSITE_PROJECTION_COLUMN_SCHEMA,
                            false,
                            projected,
                            [n(proof_id), n(i), n(column), count],
                            *dst,
                        );
                    }
                }
            }
            let [first, last, index] = pos;
            expected += auxiliary.contribution(
                i,
                program,
                h,
                active[i],
                &prep,
                &values[i],
                &public,
                scope,
                [first, last, index],
            );
        }
        (auxiliary.target - expected).assert_zero();
        let main_registry =
            self.names.iter().cloned().enumerate().map(|(i, name)| (name, i)).collect::<Vec<_>>();
        let main_sources = values
            .into_iter()
            .enumerate()
            .map(|(i, columns)| BoundedSource {
                active: active[i],
                position: ranks[i],
                height: heights[i].clone(),
                columns,
            })
            .collect::<Vec<_>>();
        let mut batches = originals
            .iter()
            .map(|s| {
                (
                    PairedBatchKind::Preprocessed,
                    s.registry.as_slice(),
                    &s.root,
                    s.sources.as_slice(),
                    Some(s.claims.as_slice()),
                )
            })
            .collect::<Vec<_>>();
        batches.push((PairedBatchKind::Main, &main_registry, &main_root, &main_sources, None));
        let aux_registry =
            auxiliary.sources.iter().map(|s| (s.name.clone(), s.static_id)).collect::<Vec<_>>();
        let aux_sources = auxiliary.sources.into_iter().map(|s| s.source).collect::<Vec<_>>();
        if !aux_registry.is_empty() {
            batches.push((PairedBatchKind::P, &aux_registry, &auxiliary.root, &aux_sources, None));
        }
        use crate::chips::whir::compact::OriginalSlots;
        let slots = OriginalSlots::Composite;
        let OpeningCompletion { opening: pcs_opening, paths, storage: _storage } = finish()?;
        let mut record = opening::record_bounded_originals(
            proof_id,
            enabled,
            class,
            &batches,
            point,
            &auxiliary.domain,
            pcs_opening.map(std::sync::Arc::new),
            tape,
            slots,
            pcs::whir::paired::CompactGeometry::RECURSIVE,
            paths,
        )?
        .record;
        if actual_join.is_some() {
            record
                .whir
                .compact
                .as_mut()
                .ok_or("missing CatalogPrep opening record")?
                .opened_eval_demands
                .retain_mut(|demand| {
                    if !matches!(demand.batch_id, 0 | COLD_PREP_SLOT) {
                        return true;
                    }
                    demand.multiplicity = catalog_demands
                        .get(&(demand.batch_id, demand.batch_pos, demand.value_idx))
                        .copied()
                        .unwrap_or(0);
                    demand.multiplicity != 0
                });
        }
        record.prep_projection = projection;
        record.catalogue_sources = catalogue_sources;
        record.catalogue_len = *offsets.last().unwrap();
        Ok(Recorded {
            record,
            fields: public,
            key: identity,
            arity: roster.length - regional_enabled + controller_arity,
        })
    }
}

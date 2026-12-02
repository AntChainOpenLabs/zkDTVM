//! Trace ownership for a regional certificate. Exact readers keep their
//! local trace provenance until private rows have been materialized.
use crate::chips::RecursionAirRows;

use crate::{
    chips::{
        air::SharedAir,
        machine::{ArithmeticAir, VerificationAir, VerifierProgram, VerifierRecord},
        transcript::blake3::{BlakeAir, ControllerRows, RegionalBlake},
    },
    readers::recursive::Verifier,
    seal::config::F,
};
use p3_maybe_rayon::prelude::*;
use pcs::whir::mlpcs::MlPCS;
use prover_core::{
    engine::{
        raw::{BackendTrace, HostTrace},
        trace::CompressedMatrix,
    },
    ir::air::{stable_air_id, AirSchema},
    protocol::{hash::ByteDigest, traits::ProverData},
    schema::{
        composite::{AirEntry, ComponentKey, ComponentRole, PreparedComponent, MAX_PARTS},
        statement::{self, Stage},
        virtual_prep::{FamilyPlacement, PlacedRows},
    },
    AirSet, ProofProtocol,
};
use std::collections::{BTreeMap, BTreeSet};

pub const CONTEXTS: usize =
    crate::readers::hart_rows::GROUP_ROW_PROOF_ID + pcs::whir::paired::MAX_COMPACT_MAIN_ROOTS;
pub use blake3_air::blake3::NativeWitnessWriter;

pub fn machine<S: ProofProtocol>(suite: S, contexts: usize) -> Verifier<S> {
    AirSet::new(
        suite,
        VerificationAir::regional(contexts).into_iter().map(VerificationAir::chip).collect(),
        statement::WIDTH,
    )
}

pub fn shared<S: ProofProtocol>(machine: &Verifier<S>) -> BTreeSet<u32> {
    machine
        .chips
        .iter()
        .filter(|c| c.air.shared_region_provider())
        .map(|c| stable_air_id(&c.name()))
        .collect()
}

pub fn prepare_component<S>(
    machine: &Verifier<S>,
    role: ComponentRole,
    program: &VerifierProgram,
    common: Option<&ComponentKey>,
    retain_matrices: bool,
) -> Result<PreparedComponent<ProverData<S>>, &'static str>
where
    S: ProofProtocol,
    S::Pcs: MlPCS<Commitment = ByteDigest>,
{
    let required = if role == ComponentRole::Common {
        Vec::new()
    } else {
        VerificationAir::required(program.arithmetic())
            .iter()
            .map(|identity| VerificationAir::scoped_name(identity.name().as_ref()))
            .collect()
    };
    let immutable_core = |air: &VerificationAir| {
        matches!(
            air.unscoped(),
            VerificationAir::WhirPrelude(_) | VerificationAir::Round(_) | VerificationAir::Query(_)
        )
    };
    let proof = match role {
        ComponentRole::Fragment { profile }
            if profile == prover_core::schema::manifest::profile::Profile::TailBundle as u8 =>
        {
            crate::readers::hart_rows::BUNDLE_PROOF_ID
        }
        _ => 0,
    };
    let matching_geometry = |air: &VerificationAir| match air.unscoped() {
        VerificationAir::WhirPrelude(air) => air.proof_start() == proof,
        VerificationAir::Round(air) => air.proof_start() == proof,
        _ => true,
    };
    let prep = machine
        .chips
        .iter()
        .filter(|chip| {
            if role == ComponentRole::Common {
                return chip.air.shared_region_provider() || immutable_core(&chip.air);
            }
            if chip.air.shared_region_provider()
                || immutable_core(&chip.air)
                || !matching_geometry(&chip.air)
            {
                return false;
            }
            match chip.air.unscoped() {
                VerificationAir::Arithmetic(_)
                | VerificationAir::Binding(_)
                | VerificationAir::Public(_) => required.contains(&chip.name()),
                _ => role.fragment_ports() != 0,
            }
        })
        .filter_map(|chip| {
            chip.air.generate_preprocessed_trace(program).map(|trace| (chip.name(), trace))
        })
        .collect();
    let mut component =
        PreparedComponent::prepare(machine.config(), role, prep, required, retain_matrices)?;
    if role.fragment_ports() != 0 {
        let common = common.ok_or("native fragment common Prep")?;
        component.key.common_prep = common
            .prep
            .iter()
            .enumerate()
            .filter_map(|(i, (name, _))| {
                machine
                    .chips
                    .iter()
                    .any(|c| {
                        c.name() == *name && immutable_core(&c.air) && matching_geometry(&c.air)
                    })
                    .then_some(i)
            })
            .collect();
    }
    Ok(component)
}

type Source = (String, AirEntry, HostTrace);

pub type PrivateRows = BTreeMap<String, CompressedMatrix<F>>;

fn private_air(air: &VerificationAir) -> bool {
    !air.shared_region_provider()
        && !matches!(
            air.unscoped(),
            VerificationAir::NativeBlake(_) | VerificationAir::Arithmetic(ArithmeticAir::Affine)
        )
}

pub fn fragment_private_bytes<S: ProofProtocol>(
    machine: &Verifier<S>,
    record: &VerifierRecord,
) -> usize {
    machine
        .chips
        .iter()
        .filter(|chip| private_air(&chip.air) && chip.air.included(record))
        .map(|chip| {
            (chip.air.num_rows(record).unwrap_or(0) + 1)
                * chip.terminal_program().main_width
                * size_of::<F>()
        })
        .sum()
}

pub fn fragment_private_rows<S>(machine: &Verifier<S>, record: &VerifierRecord) -> PrivateRows
where
    S: ProofProtocol,
{
    machine
        .chips
        .par_iter()
        .filter(|chip| private_air(&chip.air) && chip.air.included(record))
        .map(|chip| {
            let rows = chip.air.generate_trace(record);
            (chip.name(), rows)
        })
        .collect()
}

fn compose(
    name: String,
    mut pieces: Vec<Option<CompressedMatrix<F>>>,
    pad: &[F],
    limit: usize,
) -> Result<Source, &'static str> {
    let heights = pieces
        .iter()
        .map(|m| m.as_ref().map(|m| m.total_height.ilog2() as usize))
        .collect::<Vec<_>>();
    let (family, placement) = place(&name, &heights, limit)?;
    let rows = materialize(&placement, &mut pieces, pad)?;
    Ok((name, family, rows.into()))
}

fn place(
    name: &str,
    heights: &[Option<usize>],
    limit: usize,
) -> Result<(AirEntry, FamilyPlacement), &'static str> {
    let placement = FamilyPlacement::new(heights, limit)?;
    let codes = heights.iter().copied().map(AirEntry::encode_piece_height).collect();
    let family = AirEntry {
        air: stable_air_id(name),
        log_height: placement.log_height() as u8,
        pieces: codes,
    };
    Ok((family, placement))
}

fn materialize(
    placement: &FamilyPlacement,
    pieces: &mut [Option<CompressedMatrix<F>>],
    pad: &[F],
) -> Result<CompressedMatrix<F>, &'static str> {
    let rows = if let [piece] = placement.pieces() {
        // A lone piece covers the entire family; its own padding and scope
        // are still owned by the original piece.
        pieces[piece.slot].take().unwrap()
    } else {
        let pieces = pieces.iter().map(Option::as_ref).collect::<Vec<_>>();
        PlacedRows::new(placement, &pieces, pad)?.materialize_main()
    };
    Ok(rows)
}

fn shared_source(name: String, rows: CompressedMatrix<F>) -> Source {
    let family = AirEntry {
        air: stable_air_id(&name),
        log_height: rows.total_height.ilog2() as u8,
        pieces: Vec::new(),
    };
    (name, family, rows.into())
}

struct ControllerPlan {
    name: String,
    index: usize,
    placement: FamilyPlacement,
}

struct AffinePlan {
    name: String,
    placement: FamilyPlacement,
    stored: usize,
    width: usize,
}

struct MerklePlan {
    name: String,
    placement: FamilyPlacement,
    pieces: Vec<Option<CompressedMatrix<F>>>,
    padding: Vec<F>,
}

/// CPU sources are produced before acquiring the ready CUDA scope. BLAKE
/// sources enter it as compact records and exact placements.
pub struct PreparedRegion {
    records: Vec<VerifierRecord>,
    controller_rows: Vec<ControllerRows>,
    blake: RegionalBlake,
    sources: Vec<Source>,
    controllers: Vec<ControllerPlan>,
    affine: Option<AffinePlan>,
    merkle: Option<MerklePlan>,
    pub families: Vec<AirEntry>,
    pub shapes: Vec<(String, usize)>,
    pub statement: Vec<F>,
    pub record_bytes: usize,
    pub raw_bytes: usize,
}

impl PreparedRegion {
    pub fn write<B: NativeWitnessWriter>(
        self,
        writer: &B,
    ) -> Result<Vec<(String, BackendTrace<B::Resident>)>, &'static str> {
        let Self {
            records, controller_rows, mut blake, sources, controllers, affine, merkle, ..
        } = self;
        let mut traces = sources
            .into_iter()
            .map(|(name, _, trace)| (name, BackendTrace::from(trace)))
            .collect::<Vec<_>>();
        if let Some(plan) = affine {
            let pieces =
                records.iter().map(|r| r.arithmetic.affine.as_flattened()).collect::<Vec<_>>();
            let rows = writer.placed_quintic(blake3_air::blake3::PlacedQuintic {
                placement: &plan.placement,
                pieces: &pieces,
                width: plan.width,
                stored: plan.stored,
            })?;
            traces.push((plan.name, rows));
        }
        let placement = std::array::from_fn(|i| {
            &controllers.iter().find(|plan| plan.index == i).unwrap().placement
        });
        let mut private =
            blake.private_with(&records, controller_rows, placement, writer)?.map(Some);
        drop(records);
        for plan in controllers {
            traces.push((plan.name, private[plan.index].take().unwrap()));
        }
        traces.extend(blake.finish_with(writer)?);
        if let Some(plan) = merkle {
            let pieces = plan.pieces.iter().map(Option::as_ref).collect::<Vec<_>>();
            let source = PlacedRows::new(&plan.placement, &pieces, &plan.padding)?;
            traces.push((plan.name, writer.placed_merkle_path(source)?));
        }
        Ok(traces)
    }
}

pub fn prepare<S>(
    machine: &Verifier<S>,
    mut records: Vec<VerifierRecord>,
    mut private_rows: Vec<PrivateRows>,
    credit: Option<&crate::readers::recursive::Discovery>,
) -> Result<PreparedRegion, &'static str>
where
    S: ProofProtocol,
{
    if !(2..=MAX_PARTS).contains(&records.len()) {
        return Err("regional record roster");
    }
    let statement = records.last().unwrap().statement().ok_or("missing regional join statement")?;
    if !matches!(statement.stage, Stage::Bridge | Stage::Apex)
        || records[..records.len() - 1].iter().any(|r| r.statement().is_some())
    {
        return Err("regional statement ownership");
    }
    let public = statement.fields().to_vec();
    let stage = statement.stage;
    let limit = stage.class().max_original_log_height();
    if let Some(credit) = credit {
        let record = records.iter().map(VerifierRecord::owned_bytes).sum::<usize>();
        credit.ensure(2 * record + (64 << 20)).map_err(|_| "regional dependency admission")?;
    }
    let mut sources = Vec::new();
    let mut provider = VerifierRecord::default();
    for record in &mut records {
        for (total, count) in provider
            .regional_terminal_demand
            .iter_mut()
            .zip(crate::chips::whir::terminal::terminal_size_demand(record))
        {
            *total += count;
        }
        provider.range.append(&mut record.range);
        for proof in &mut record.proof_records {
            if !proof.whir.twiddle_mults.is_empty() {
                let mut shared = crate::dsl::system::RecursionProofRecord::default();
                shared.whir.twiddle_mults = core::mem::take(&mut proof.whir.twiddle_mults);
                provider.proof_records.push(shared);
            }
        }
    }
    let mut blake = RegionalBlake::new(&records);
    if let Some(credit) = credit {
        let record = records.iter().map(VerifierRecord::owned_bytes).sum::<usize>();
        let raw = machine
            .chips
            .iter()
            .map(|chip| {
                let air = chip.air.unscoped();
                let rows = if let VerificationAir::NativeBlake(native) = air {
                    match &native.kind {
                        BlakeAir::Compression => blake.compression_rows(native.span),
                        BlakeAir::Block
                        | BlakeAir::TranscriptState
                        | BlakeAir::TranscriptInput
                        | BlakeAir::Merge => records
                            .iter()
                            .map(|r| RegionalBlake::private_rows(r, native.kind))
                            .sum::<usize>()
                            .next_power_of_two(),
                        _ => native.kind.fixed_num_rows().expect("regional fixed BLAKE provider"),
                    }
                } else if chip.air.shared_region_provider() {
                    if air.included(&provider) {
                        air.num_rows(&provider).unwrap_or(0)
                    } else {
                        0
                    }
                } else {
                    let total = records
                        .iter()
                        .filter(|r| air.included(r))
                        .map(|r| air.num_rows(r).unwrap_or(0))
                        .sum::<usize>();
                    if total == 0 {
                        0
                    } else {
                        total.next_power_of_two()
                    }
                };
                rows * chip.terminal_program().main_width * std::mem::size_of::<F>()
            })
            .sum::<usize>();
        credit
            .ensure(2 * raw + 2 * record + (64 << 20))
            .map_err(|_| "regional trace staging admission")?;
    }
    let mut controllers = Vec::new();
    private_rows.push(fragment_private_rows(machine, records.last().unwrap()));
    let mut planned = Vec::new();
    let mut affine = None;
    for chip in &machine.chips {
        let name = chip.name();
        let air = &chip.air;
        let base = air.unscoped();
        if let VerificationAir::NativeBlake(native) = base {
            let kind = &native.kind;
            let index = match kind {
                BlakeAir::Block => 0,
                BlakeAir::TranscriptState => 1,
                BlakeAir::TranscriptInput => 2,
                BlakeAir::Merge => 3,
                _ => {
                    let height = match kind {
                        BlakeAir::Compression => blake.compression_rows(native.span),
                        _ => kind.fixed_num_rows().unwrap(),
                    };
                    if height != 0 {
                        planned.push((
                            name.clone(),
                            AirEntry {
                                air: stable_air_id(&name),
                                log_height: height.ilog2() as u8,
                                pieces: Vec::new(),
                            },
                        ));
                    }
                    continue;
                }
            };
            let heights = records
                .iter()
                .map(|r| Some(RegionalBlake::private_rows(r, *kind).ilog2() as usize))
                .collect::<Vec<_>>();
            let (family, placement) = place(&name, &heights, limit)?;
            let occupied = heights.iter().flatten().map(|h| 1usize << h).sum::<usize>();
            blake.padding(*kind, (1usize << family.log_height) - occupied);
            planned.push((name.clone(), family));
            controllers.push(ControllerPlan { name, index, placement });
        } else if let VerificationAir::Arithmetic(ArithmeticAir::Affine) = base {
            let counts = records.iter().map(|r| r.arithmetic.affine.len()).collect::<Vec<_>>();
            let rows = counts
                .iter()
                .map(|&n| n.div_ceil(ArithmeticAir::Affine.lanes()))
                .collect::<Vec<_>>();
            let heights = counts
                .iter()
                .map(|&n| (n != 0).then(|| ArithmeticAir::Affine.height(n).ilog2() as usize))
                .collect::<Vec<_>>();
            match heights.iter().filter(|h| h.is_some()).count() {
                0 => continue,
                1 => {
                    let slot = heights.iter().position(Option::is_some).unwrap();
                    let mut pieces = (0..records.len()).map(|_| None).collect::<Vec<_>>();
                    pieces[slot] = Some(air.generate_trace(&records[slot]));
                    sources.push(compose(name, pieces, &air.padding_row(), limit)?);
                }
                _ => {
                    let (family, placement) = place(&name, &heights, limit)?;
                    let stored = placement
                        .pieces()
                        .iter()
                        .map(|piece| piece.row(rows[piece.slot] - 1) + 1)
                        .max()
                        .unwrap();
                    planned.push((name.clone(), family));
                    affine = Some(AffinePlan {
                        name,
                        placement,
                        stored,
                        width: chip.terminal_program().main_width,
                    });
                }
            }
        } else if air.shared_region_provider() && air.included(&provider) {
            sources.push(shared_source(name, air.generate_trace(&provider)));
        }
    }
    let mut by_family = BTreeMap::new();
    for (slot, private) in private_rows.into_iter().enumerate() {
        for (name, rows) in private {
            by_family
                .entry(name)
                .or_insert_with(|| (0..records.len()).map(|_| None).collect::<Vec<_>>())[slot] =
                Some(rows);
        }
    }
    let merkle_name = machine
        .chips
        .iter()
        .find(|chip| {
            matches!(chip.air.unscoped(), VerificationAir::Shared(SharedAir::MerklePath(_)))
        })
        .map(|chip| chip.name());
    let mut merkle_raw_bytes = 0;
    let mut merkle_piece_bytes = 0;
    let merkle = if let Some((name, pieces)) =
        merkle_name.and_then(|name| by_family.remove(&name).map(|pieces| (name, pieces)))
    {
        let heights = pieces
            .iter()
            .map(|m| m.as_ref().map(|m| m.total_height.ilog2() as usize))
            .collect::<Vec<_>>();
        let (family, placement) = place(&name, &heights, limit)?;
        let occupied = pieces.iter().flatten().map(|m| m.total_height).sum::<usize>();
        blake.merkle_padding((1 << family.log_height) - occupied);
        let padding = crate::chips::transcript::merkle_path::trace::padding_row();
        let views = pieces.iter().map(Option::as_ref).collect::<Vec<_>>();
        let placed = PlacedRows::new(&placement, &views, &padding)?;
        merkle_raw_bytes = (placed.stored_rows() + 1) * placed.width() * size_of::<F>();
        merkle_piece_bytes = pieces
            .iter()
            .flatten()
            .map(|m| (m.main.values.capacity() + m.cached_padding_row.capacity()) * size_of::<F>())
            .sum();
        planned.push((name.clone(), family));
        Some(MerklePlan { name, placement, pieces, padding })
    } else {
        None
    };
    let private = by_family
        .into_par_iter()
        .map(|(name, pieces)| {
            let air = &machine.chips.iter().find(|chip| chip.name() == name).unwrap().air;
            compose(name, pieces, &air.padding_row(), limit)
        })
        .collect::<Result<Vec<_>, &'static str>>()?;
    sources.extend(private);
    planned.extend(sources.iter().map(|(name, family, _)| (name.clone(), family.clone())));
    planned.sort_unstable_by(|a, b| b.1.log_height.cmp(&a.1.log_height).then(a.0.cmp(&b.0)));
    let mut budget = prover_core::LookupBudget::default();
    for (name, family) in &planned {
        let chip = machine.chips.iter().find(|chip| chip.name() == *name).unwrap();
        budget.add::<F>(chip.terminal_program().lookups.len(), family.log_height as usize)?;
    }
    let (families, shapes) = planned
        .into_iter()
        .map(|(name, family)| {
            let height = 1usize << family.log_height;
            (family, (name, height))
        })
        .unzip();
    let controller_rows =
        records.par_iter().map(|r| r.blake.controller_rows(&r.proof_records)).collect::<Vec<_>>();
    let record_bytes = records.iter().map(VerifierRecord::owned_bytes).sum::<usize>()
        + blake.owned_bytes()
        + controller_rows.iter().map(ControllerRows::owned_bytes).sum::<usize>()
        + merkle_piece_bytes;
    let raw_bytes = sources.iter().map(|(_, _, rows)| rows.admitted_raw_bytes()).sum::<usize>()
        + affine.as_ref().map_or(0, |plan| (plan.stored + 1) * plan.width * size_of::<F>())
        + merkle_raw_bytes;
    Ok(PreparedRegion {
        records,
        controller_rows,
        blake,
        sources,
        controllers,
        affine,
        merkle,
        families,
        shapes,
        statement: public,
        record_bytes,
        raw_bytes,
    })
}

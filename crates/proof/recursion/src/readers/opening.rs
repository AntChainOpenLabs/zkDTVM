//! Compact original-root authentication, independent of a relation-proof wire.
use crate::{
    chips::{
        interaction_registry::*,
        whir::compact::{
            materialize_original, produce_original_compact_transcript, CompactInventory,
            CorePrepSource, OriginalCompactSource, OriginalSlots,
        },
    },
    dsl::{
        circuit::{bind_whole, Variable as V},
        system::{
            RecursionProofRecord, RecursionProofShapeChip, RecursionWhirOpenedEvalPublication,
        },
    },
    seal::config::{ChildOpeningProof, EF, F},
};
use p3_field::{AbstractExtensionField, AbstractField, Field, PrimeField32};
use p3_matrix::Dimensions;
use pcs::whir::{PairedBatchKind, PairedBatchLayout};
use prover_core::{
    ir::air::stable_air_id,
    protocol::{protocol_config, ConfigClass},
};
use std::sync::Arc;

/// Trusted original source geometry, with physical position bound by the root.
#[derive(Clone)]
pub struct BoundedSource {
    pub active: V,
    pub position: V,
    pub height: crate::dsl::bounded::Prefix,
    pub columns: Vec<V>,
}

struct Source {
    name: String,
    static_id: usize,
    dimensions: Dimensions,
}

pub struct RecordedRoot {
    pub record: RecursionProofRecord,
}

#[derive(Clone, Copy)]
pub(crate) struct PrepClaim<'a> {
    pub active: V,
    pub position: V,
    pub chip: V,
    pub original: Option<(usize, Option<&'a [EF]>)>,
}
impl PrepClaim<'_> {
    fn width(self, source: &BoundedSource) -> usize {
        self.original.map_or(source.columns.len(), |(width, _)| width)
    }
    fn opened(self, source: &BoundedSource) -> Result<Vec<EF>, &'static str> {
        match self.original {
            Some((width, Some(values))) if width == values.len() => Ok(values.to_vec()),
            Some(_) => Err("missing original Compact columns"),
            None => Ok(source.columns.iter().map(|v| v.value()).collect()),
        }
    }
}

pub(crate) type BoundedBatch<'a> = (
    PairedBatchKind,
    &'a [(String, usize)],
    &'a [V; 16],
    &'a [BoundedSource],
    Option<&'a [PrepClaim<'a>]>,
);

pub(crate) fn record_bounded_originals(
    proof_id: usize,
    enabled: V,
    class: ConfigClass,
    batches: &[BoundedBatch<'_>],
    point: &[V],
    point_length: &crate::dsl::bounded::Prefix,
    opening: Option<Arc<ChildOpeningProof>>,
    tape: crate::readers::local::BoundedTranscript,
    slots: OriginalSlots,
    geometry: pcs::whir::paired::CompactGeometry,
    paths: Option<crate::chips::whir::compact::PreparedInputPaths>,
) -> Result<RecordedRoot, String> {
    use crate::dsl::circuit::{bind_when, Input};
    tape.challenger.check_recording()?;
    let native = slots == OriginalSlots::Native;
    let roles = batches
        .iter()
        .enumerate()
        .map(|(i, batch)| {
            slots.slot(batch.0, batches[..i].iter().filter(|b| b.0 == batch.0).count())
        })
        .collect::<Vec<_>>();
    let fact = |schema, send, proof, values: Vec<V>| {
        bind_when(schema, send, enabled, core::iter::once(n(proof)).chain(values));
    };
    (enabled * (enabled - V::one())).assert_zero();
    let present = if tape.materializes() { opening.is_some() } else { !enabled.value().is_zero() };
    (enabled - V::input(EF::from_bool(present), Input::Private)).assert_zero();
    if batches.is_empty()
        || roles.windows(2).any(|w| w[0] >= w[1])
        || roles.iter().any(|&slot| slot >= slots.count())
        || batches.iter().zip(&roles).any(|(batch, &role)| match batch.0 {
            PairedBatchKind::Preprocessed => role >= slots.slot(PairedBatchKind::Main, 0),
            PairedBatchKind::Main => role >= slots.slot(PairedBatchKind::P, 0),
            PairedBatchKind::P => false,
        })
        || point.len() != point_length.enabled.len()
        || batches.iter().any(|(_, registry, _, sources, selection)| {
            registry.len() != sources.len()
                || registry.len() > 128
                || sources.iter().any(|s| s.height.enabled.len() != point.len())
                || selection.is_some_and(|s| s.len() != sources.len())
        })
    {
        return Err("bounded Compact registry/point capacity".into());
    }
    let id_base = batches.iter().flat_map(|b| b.1).next().ok_or("empty Compact source registry")?.1
        / 128
        * 128;
    if batches.iter().flat_map(|b| b.1).any(|(_, id)| *id < id_base || *id >= id_base + 128) {
        return Err("bounded Compact static ID range".into());
    }
    let actual_height = point_length.enabled.iter().filter(|v| !v.value().is_zero()).count();
    let mut native_batches = Vec::new();
    let mut claim_maps = Vec::new();
    let mut batch_values = Vec::new();
    let mut count = V::zero();
    let mut claims = V::zero();
    let index = |v: V| {
        let literal = v.value();
        let limbs: &[F] = literal.as_base_slice();
        limbs[0].as_canonical_u32() as usize
    };
    for (&(kind, registry, _, sources, selection), &role) in batches.iter().zip(&roles) {
        let mut native_sources = Vec::new();
        let mut values = Vec::new();
        let mut map = Vec::new();
        for (i, source) in sources.iter().enumerate() {
            (source.active * (source.active - V::one())).assert_zero();
            ((V::one() - source.active) * source.height.length).assert_zero();
            if kind == PairedBatchKind::Main {
                count += source.active;
            }
            let claim = claim_for(selection, i, source);
            claims += claim.active * n(claim.width(source));
        }
        if !tape.materializes() {
            continue;
        }
        let mut ordered = sources
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.active.value().is_zero())
            .map(|(i, s)| {
                let value = s.position.value();
                let limbs: &[F] = value.as_base_slice();
                (limbs[0].as_canonical_u32() as usize, i)
            })
            .collect::<Vec<_>>();
        ordered.sort_unstable();
        for (position, (actual, i)) in ordered.into_iter().enumerate() {
            if position != actual {
                return Err("bounded Compact source positions".into());
            }
            let source = &sources[i];
            let (name, static_id) = &registry[i];
            let h = source.height.enabled.iter().filter(|v| !v.value().is_zero()).count();
            let claim = claim_for(selection, i, source);
            native_sources.push(Source {
                name: name.clone(),
                static_id: *static_id,
                dimensions: Dimensions {
                    height: 1 << h,
                    width: claim.width(source) * coefficient_width(kind),
                },
            });
            if !claim.active.value().is_zero() {
                if index(claim.position) != map.len() {
                    return Err("bounded Compact Prep claim order".into());
                }
                map.push((position, index(claim.chip)));
                values.push(claim.opened(source)?);
            }
        }
        if !native_sources.is_empty() {
            native_batches.push((role, kind, native_sources));
            batch_values.push(values);
            claim_maps.push(map);
        }
    }
    // A real F root has mandatory sources. Absence of a W is represented by
    // absence of that manifest member, not by an empty/fictitious PCS proof.
    let source_count = batches.iter().flat_map(|b| b.3).map(|s| s.active).sum::<V>();
    (source_count
        * V::input(source_count.value().try_inverse().unwrap_or(EF::zero()), Input::Private)
        - enabled)
        .assert_zero();
    let (record, info) = if let Some(opening) = opening {
        let directories = native_batches
            .iter()
            .map(|(slot, kind, s)| (*slot, *kind, s.as_slice()))
            .collect::<Vec<_>>();
        let record = materialize_batches(
            proof_id,
            class,
            &directories,
            &claim_maps,
            &point[..actual_height],
            &batch_values,
            opening,
            tape.challenger,
            slots,
            geometry,
            paths,
        )?;
        let info =
            crate::chips::whir::prelude::info(&record, record.whir.compact.as_ref().unwrap());
        (record, info)
    } else {
        (RecursionProofRecord { proof_idx: proof_id, ..Default::default() }, [F::zero(); 11])
    };
    let info = info.into_iter().enumerate().map(|(i, literal)| match i {
        0 => point_length.length,
        2 => count,
        3 => V::zero(),
        6 => claims,
        7 => tape.cursor,
        8..=10 => V::zero(),
        _ => V::input(EF::from_base(literal), Input::Private),
    });
    let info = info.collect::<Vec<_>>();
    let max = pcs::whir::paired::COMPACT_BATCH_BLOCKS;
    crate::readers::reader::composite::unsigned(enabled * (n(max) - info[5]), 17);
    fact(CORE_LAYOUT_INFO_SCHEMA, false, proof_id, info);
    fact(
        PROOF_SHAPE_SUMMARY_SCHEMA,
        true,
        proof_id,
        vec![point_length.length, count, n(18), n(id_base)],
    );
    for (i, &coordinate) in point.iter().enumerate() {
        bind_whole(
            BATCH_OPENING_POINT_SCHEMA,
            true,
            enabled * point_length.enabled[i],
            [n(proof_id), n(i)],
            coordinate,
        );
    }
    let mut cursor = V::zero();
    let mut next = batches.iter().zip(roles).peekable();
    for role in 0..slots.count() {
        let empty = |present: V, cursor: V| {
            for (send, slot) in [(false, role), (true, role + 1)] {
                bind_when(
                    CORE_CLAIMS_CURSOR_SCHEMA,
                    send,
                    enabled * (V::one() - present),
                    [n(proof_id), n(slot), n(0), cursor],
                );
            }
        };
        if next.peek().is_none_or(|(_, slot)| *slot != role) {
            empty(V::zero(), cursor);
            continue;
        }
        let (&(kind, registry, root, sources, selection), _) = next.next().unwrap();
        let is_prep = kind == PairedBatchKind::Preprocessed;
        let source_count = sources.iter().map(|source| source.active).sum::<V>();
        let present = V::one() - sources.iter().map(|s| V::one() - s.active).product::<V>();
        empty(present, cursor);
        cursor += sources
            .iter()
            .enumerate()
            .map(|(i, source)| {
                let claim = claim_for(selection, i, source);
                claim.active * n(claim.width(source))
            })
            .sum::<V>();
        bind_when(
            MERKLE_COMMITMENT_ROOT_SCHEMA,
            true,
            enabled * present,
            [n(proof_id), n(role)].into_iter().chain(root.iter().copied()),
        );
        for (i, ((_name, static_id), source)) in registry.iter().zip(sources).enumerate() {
            let position = source.position;
            let claim = claim_for(selection, i, source);
            let width = claim.width(source);
            let bind = |schema, send, selected: V, values: Vec<V>| {
                bind_when(
                    schema,
                    send,
                    enabled * selected,
                    core::iter::once(n(proof_id)).chain(values),
                )
            };
            bind(
                PROOF_SHAPE_BATCH_DIM_SCHEMA,
                true,
                claim.active,
                vec![
                    n(role),
                    claim.position,
                    claim.chip,
                    n(*static_id),
                    n(width * coefficient_width(kind)),
                    source.height.length,
                ],
            );
            if kind == PairedBatchKind::P || is_prep || native {
                bind(
                    COMPOSITE_PREP_SOURCE_SCHEMA,
                    true,
                    source.active,
                    vec![
                        n(role),
                        position,
                        source.height.length,
                        n(width),
                        source_count,
                        claim.active,
                        claim.position,
                        n(*static_id),
                    ],
                );
            } else {
                bind(
                    CORE_ACTIVE_CHIP_SCHEMA,
                    false,
                    source.active,
                    vec![n(*static_id), position, source.height.length],
                );
            }
            for (column, &value) in source.columns.iter().enumerate() {
                bind_whole(
                    WHIR_OPENED_EVAL_SCHEMA,
                    false,
                    enabled * claim.active,
                    [n(proof_id), n(role), claim.position, claim.chip, n(column)],
                    value,
                );
            }
        }
    }
    Ok(RecordedRoot { record })
}
fn n(i: usize) -> V {
    V::from_canonical_usize(i)
}
fn claim_for<'a>(
    selection: Option<&[PrepClaim<'a>]>,
    i: usize,
    source: &BoundedSource,
) -> PrepClaim<'a> {
    selection.map_or(
        PrepClaim {
            active: source.active,
            chip: source.position,
            position: source.position,
            original: None,
        },
        |s| s[i],
    )
}

fn coefficient_width(kind: PairedBatchKind) -> usize {
    if kind == PairedBatchKind::P {
        prover_core::engine::auxiliary::COEFFICIENTS
    } else {
        1
    }
}

fn materialize_batches(
    proof_id: usize,
    class: ConfigClass,
    batches: &[(usize, PairedBatchKind, &[Source])],
    claims: &[Vec<(usize, usize)>],
    point: &[V],
    values: &[Vec<Vec<EF>>],
    opening: Arc<ChildOpeningProof>,
    mut challenger: prover_core::protocol::transcript::RecordingBlakeChallenger,
    slots: OriginalSlots,
    geometry: pcs::whir::paired::CompactGeometry,
    prepared_inputs: Option<crate::chips::whir::compact::PreparedInputPaths>,
) -> Result<RecursionProofRecord, String> {
    let layouts = batches
        .iter()
        .map(|(_, kind, sources)| {
            PairedBatchLayout::with_geometry(
                *kind,
                &sources.iter().map(|s| s.dimensions).collect::<Vec<_>>(),
                geometry,
            )
            .map_err(|_| "compact original layout")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let physical_height = layouts
        .iter()
        .flat_map(|l| l.pools())
        .map(|p| p.physical_log_height)
        .max()
        .ok_or("empty original layouts")?;
    let prep = batches
        .iter()
        .filter(|b| b.1 == PairedBatchKind::Preprocessed)
        .flat_map(|&(batch, _, sources)| {
            sources.iter().enumerate().map(move |(source, s)| CorePrepSource {
                batch,
                source,
                static_chip_id: s.static_id,
                stable_air_id: stable_air_id(&s.name),
            })
        })
        .collect();
    let inventory = CompactInventory {
        slots,
        prep,
        auxiliary: batches
            .iter()
            .filter(|b| b.1 == PairedBatchKind::P)
            .flat_map(|b| b.2)
            .map(|s| (s.static_id, stable_air_id(&s.name)))
            .collect(),
        layout_slots: batches.iter().map(|b| b.0).collect(),
        layouts,
        source_chips: claims.iter().map(|s| s.iter().map(|&(_, chip)| chip).collect()).collect(),
        active_sources: claims
            .iter()
            .map(|s| s.iter().map(|&(source, _)| source).collect())
            .collect(),
        physical_height,
        claim_count: values.iter().flatten().map(Vec::len).sum(),
    };
    let cfg = protocol_config().stage(class);
    challenger.check_recording()?;
    let cursor = challenger.record().events.len();
    produce_original_compact_transcript(
        &mut challenger,
        &inventory,
        values,
        &opening,
        cfg.num_queries,
        cfg.log_blowup,
        cfg.grinding_bits_batching,
        cfg.grinding_bits_folding,
        cfg.grinding_bits_query,
    )?;
    let mut record = RecursionProofRecord {
        proof_idx: proof_id,
        transcript: challenger.into_record()?,
        ..Default::default()
    };
    let main = batches
        .iter()
        .filter(|b| b.1 == PairedBatchKind::Main)
        .flat_map(|b| b.2)
        .collect::<Vec<_>>();
    record.proof_shape.chips = main
        .iter()
        .map(|s| RecursionProofShapeChip {
            static_chip_id: s.static_id,
            stable_air_id: stable_air_id(&s.name),
        })
        .collect();
    let slot_ids = (0..inventory.layouts.len()).map(|i| inventory.slot(i)).collect::<Vec<_>>();
    let publications = values
        .iter()
        .enumerate()
        .flat_map(|(batch, values)| {
            let batch_id = slot_ids[batch];
            values.iter().enumerate().flat_map(move |(source, v)| {
                (0..v.len()).map(move |column| RecursionWhirOpenedEvalPublication {
                    batch_id,
                    batch_pos: source,
                    chip_idx: claims[batch][source].1,
                    value_idx: column,
                    multiplicity: 1,
                })
            })
        })
        .collect();
    materialize_original(
        &mut record,
        OriginalCompactSource {
            num_queries: cfg.num_queries,
            query_bits: physical_height + cfg.log_blowup,
            log_blowup: cfg.log_blowup,
            transcript_start: cursor,
            prepared_inputs,
            inventory,
            opening,
            original_point: point.iter().map(|v| v.value()).collect(),
            values: values.to_vec(),
            opened_eval_publications: publications,
        },
    )
    .map_err(|e| format!("Compact witness {proof_id}: {e:?}"))?;
    Ok(record)
}

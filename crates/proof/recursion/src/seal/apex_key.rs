//! Indexed transport for the trusted Apex authorities.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use bincode::Options;
use p3_matrix::Dimensions;
use prover_core::{
    protocol::{hash::ByteDigest, protocol_id},
    schema::{
        composite::{Authority, CatalogPrep, ComponentKey, ComponentRole, PrepSlice, COLD_PREP_ID},
        manifest::tree::Digest,
    },
};
use serde::{Deserialize, Serialize};

use crate::seal::ladder::CompleteKey;

const MAGIC: &[u8; 8] = b"DT_APEX\0";
const VERSION: u16 = 1;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
struct SourceShape {
    chip_id: u16,
    width: u32,
    log_height: u8,
}

#[derive(Serialize, Deserialize)]
struct Component {
    role: ComponentRole,
    root: ByteDigest,
    prep: Vec<u16>,
    common_prep: Vec<u16>,
    required: Vec<u16>,
}

#[derive(Serialize, Deserialize)]
struct Slice {
    source_index: u16,
    start: u32,
}

#[derive(Serialize, Deserialize)]
struct Pool {
    prep_source_id: u32,
    root: ByteDigest,
    sources: Vec<u16>,
    components: BTreeMap<u16, Vec<Slice>>,
}

#[derive(Serialize, Deserialize)]
struct IndexedAuthority {
    application: Digest,
    registry: Digest,
    shared: BTreeSet<u32>,
    common: Component,
    catalog: Vec<Component>,
    pools: Option<[Pool; 2]>,
}

#[derive(Serialize, Deserialize)]
struct Wire {
    names: Vec<String>,
    shapes: Vec<SourceShape>,
    regional: IndexedAuthority,
    frontier: [IndexedAuthority; 3],
}

#[derive(Default)]
struct Index {
    names: Vec<String>,
    chip_ids: BTreeMap<String, u16>,
    shapes: Vec<SourceShape>,
    shape_ids: BTreeMap<SourceShape, u16>,
}

impl Index {
    fn chip(&mut self, name: &str) -> Result<u16, &'static str> {
        if let Some(&id) = self.chip_ids.get(name) {
            return Ok(id);
        }
        let id = u16::try_from(self.names.len()).map_err(|_| "Apex chip ID")?;
        self.names.push(name.to_owned());
        self.chip_ids.insert(name.to_owned(), id);
        Ok(id)
    }

    fn sources(&mut self, sources: &[(String, Dimensions)]) -> Result<Vec<u16>, &'static str> {
        sources
            .iter()
            .map(|(name, dimensions)| {
                if !dimensions.height.is_power_of_two() || dimensions.width == 0 {
                    return Err("Apex source dimensions");
                }
                let shape = SourceShape {
                    chip_id: self.chip(name)?,
                    width: dimensions.width.try_into().map_err(|_| "Apex source width")?,
                    log_height: dimensions.height.ilog2() as u8,
                };
                if let Some(&id) = self.shape_ids.get(&shape) {
                    return Ok(id);
                }
                let id = u16::try_from(self.shapes.len()).map_err(|_| "Apex source shape ID")?;
                self.shapes.push(shape);
                self.shape_ids.insert(shape, id);
                Ok(id)
            })
            .collect()
    }

    fn component(&mut self, key: &ComponentKey) -> Result<Component, &'static str> {
        Ok(Component {
            role: key.role,
            root: key.root,
            prep: self.sources(&key.prep)?,
            common_prep: key
                .common_prep
                .iter()
                .map(|i| u16::try_from(*i).map_err(|_| "common Prep index"))
                .collect::<Result<_, _>>()?,
            required: key.required.iter().map(|name| self.chip(name)).collect::<Result<_, _>>()?,
        })
    }

    fn pool(&mut self, prep_source_id: u32, key: &CatalogPrep) -> Result<Pool, &'static str> {
        let components = key
            .components
            .iter()
            .map(|(&index, slices)| {
                let index = u16::try_from(index).map_err(|_| "Apex component index")?;
                let slices = slices
                    .iter()
                    .map(|slice| {
                        Ok(Slice {
                            source_index: slice
                                .source
                                .try_into()
                                .map_err(|_| "Apex pool source index")?,
                            start: slice.start.try_into().map_err(|_| "Apex pool slice offset")?,
                        })
                    })
                    .collect::<Result<_, &'static str>>()?;
                Ok((index, slices))
            })
            .collect::<Result<_, &'static str>>()?;
        Ok(Pool {
            prep_source_id,
            root: key.root,
            sources: self.sources(&key.sources)?,
            components,
        })
    }

    fn authority(&mut self, key: &Authority) -> Result<IndexedAuthority, &'static str> {
        let common = self.component(&key.common)?;
        let catalog = key
            .catalog
            .iter()
            .map(|component| self.component(component))
            .collect::<Result<_, _>>()?;
        let pools = key
            .catalog_prep
            .as_ref()
            .map(|[hot, cold]| Ok([self.pool(0, hot)?, self.pool(COLD_PREP_ID as u32, cold)?]))
            .transpose()?;
        Ok(IndexedAuthority {
            application: key.application,
            registry: key.registry,
            shared: key.shared.clone(),
            common,
            catalog,
            pools,
        })
    }
}

struct Directory {
    names: Vec<String>,
    shapes: Vec<SourceShape>,
}

impl Directory {
    fn name(&self, chip: u16) -> Result<String, &'static str> {
        self.names.get(usize::from(chip)).cloned().ok_or("Apex chip ID")
    }

    fn sources(&self, indices: Vec<u16>) -> Result<Vec<(String, Dimensions)>, &'static str> {
        indices
            .into_iter()
            .map(|i| {
                let shape = self.shapes.get(usize::from(i)).ok_or("Apex source shape ID")?;
                let height =
                    1usize.checked_shl(u32::from(shape.log_height)).ok_or("Apex source height")?;
                if shape.width == 0 {
                    return Err("Apex source width");
                }
                Ok((self.name(shape.chip_id)?, Dimensions { width: shape.width as usize, height }))
            })
            .collect()
    }

    fn component(&self, component: Component) -> Result<ComponentKey, &'static str> {
        Ok(ComponentKey {
            role: component.role,
            root: component.root,
            prep: self.sources(component.prep)?,
            common_prep: component.common_prep.into_iter().map(usize::from).collect(),
            required: component
                .required
                .into_iter()
                .map(|id| self.name(id))
                .collect::<Result<_, _>>()?,
        })
    }

    fn pool(&self, id: u32, pool: Pool) -> Result<CatalogPrep, &'static str> {
        if pool.prep_source_id != id {
            return Err("Apex Prep source ID");
        }
        let components = pool
            .components
            .into_iter()
            .map(|(index, slices)| {
                let slices = slices
                    .into_iter()
                    .map(|slice| PrepSlice {
                        source: usize::from(slice.source_index),
                        start: slice.start as usize,
                    })
                    .collect();
                (usize::from(index), slices)
            })
            .collect();
        Ok(CatalogPrep { root: pool.root, sources: self.sources(pool.sources)?, components })
    }

    fn authority(&self, key: IndexedAuthority) -> Result<Authority, &'static str> {
        let common = self.component(key.common)?;
        let catalog = key
            .catalog
            .into_iter()
            .map(|component| self.component(component))
            .collect::<Result<_, _>>()?;
        let catalog_prep = key
            .pools
            .map(|[hot, cold]| Ok([self.pool(0, hot)?, self.pool(COLD_PREP_ID as u32, cold)?]))
            .transpose()?;
        Ok(Authority {
            application: key.application,
            registry: key.registry,
            shared: key.shared,
            common,
            catalog,
            catalog_prep,
        })
    }
}

pub(crate) fn encode(key: &CompleteKey) -> Result<Vec<u8>, String> {
    let mut index = Index::default();
    let regional = index.authority(&key.regional)?;
    let [close, pair, many] = &key.frontier;
    let frontier = [index.authority(close)?, index.authority(pair)?, index.authority(many)?];
    let wire = Wire { names: index.names, shapes: index.shapes, regional, frontier };
    let mut bytes = Vec::from(MAGIC.as_slice());
    bytes.extend(VERSION.to_le_bytes());
    bytes.extend(protocol_id());
    bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .serialize_into(&mut bytes, &wire)
        .map_err(|error| error.to_string())?;
    Ok(bytes)
}

pub(crate) fn decode(bytes: &[u8]) -> Result<CompleteKey, String> {
    let payload = bytes
        .strip_prefix(MAGIC)
        .and_then(|bytes| bytes.strip_prefix(&VERSION.to_le_bytes()))
        .and_then(|bytes| bytes.strip_prefix(&protocol_id()))
        .ok_or("Apex authority protocol identity")?;
    let wire: Wire = bincode::DefaultOptions::new()
        .with_fixint_encoding()
        .reject_trailing_bytes()
        .with_limit(payload.len() as u64)
        .deserialize(payload)
        .map_err(|error| error.to_string())?;
    let directory = Directory { names: wire.names, shapes: wire.shapes };
    let regional = Arc::new(directory.authority(wire.regional)?);
    let [close, pair, many] = wire.frontier;
    let frontier =
        [directory.authority(close)?, directory.authority(pair)?, directory.authority(many)?];
    Ok(CompleteKey::new(regional, frontier))
}

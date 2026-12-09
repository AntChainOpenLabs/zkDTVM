//! Controller-only Compact WHIR certificate reader and `PqRegistry` for PQ signature recursion.
//!
//! Uses `OriginalSlots::Native` (Prep = slot 0, Main = slot 1, Auxiliary = slot `NATIVE_BATCHES - 1`)
//! matching `recursion::chips::machine::VerificationAir::for_original(..., Recursive)` with zero
//! RV32 roster, projection, or catalog overhead.

use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use p3_field::{AbstractExtensionField, AbstractField, Field, PrimeField32};
use p3_matrix::Dimensions;
use p3_maybe_rayon::prelude::*;
use pcs::whir::{
    paired::{
        CompactGeometry, CompactTranscriptLayout, COMPACT_BATCH_BLOCKS, COMPACT_BATCH_EQ_BITS,
    },
    transcript::{CanObserve, FieldChallenger},
    MlOpeningContext, PairedBatchKind, PairedBatchLayout,
};
use prover_core::{
    engine::{
        auxiliary::{
            local_endpoint, RowMix, SourceLayout, AUXILIARY_DOMAIN, LOCAL_DOMAIN,
            LOCAL_FINGERPRINTS,
        },
        multilinear::eq,
        recursive::{CERTIFICATE_DOMAIN, CERTIFICATE_VERSION},
        sumcheck::evaluate as eval_univariate,
    },
    ir::{
        air::{stable_air_id, AirSchema, ACTIVE_SHAPE_TAG, ACTIVE_SHAPE_VERSION},
        program::{Known, Node, Program, Source as ProgSource},
    },
    protocol::{
        hash::{digest_limbs, BlakePurpose, ByteDigest},
        protocol_config,
        transcript::RecordingBlakeChallenger,
        ConfigClass, NativeRecursiveSuite,
    },
    schema::{
        composite::{Authority, CertificateBody, DOMAIN, VERSION},
        manifest::tree::{Digest, Hasher, NativeHasher},
        range::LOCAL_LOOKUP_POW_BITS,
        statement::{self, Stage},
    },
    Chip, ProofProtocol,
};
use recursion::{
    chips::{
        interaction_registry::*,
        transcript::merkle_path::compact::compact_merkle_rows,
        whir::{
            compact::{
                CompactInventory, CompactRecord, CoreGroupedRow, CoreInputPoolRow, CoreMessages,
                CorePrepSource, OriginalSlots, WhirTerminal,
            },
            group::twiddle_exponent,
            prelude,
        },
    },
    dsl::{
        bounded::{is_zero, select, Counter, IntegerRecorder, Prefix},
        circuit::{bind_when, bind_whole, Input, Variable as V},
        hash::HashRecorder,
        system::{
            RecursionProofRecord, RecursionProofShapeChip, RecursionTranscriptEvent,
            RecursionTranscriptEventKind, RecursionWhirOpenedEvalPublication,
        },
    },
    readers::{
        local::{self, BoundedTranscript, ScatteredObservation},
        opening::BoundedSource,
        recursive::{Key, Recorded},
    },
    seal::config::{ChildOpeningProof, D_EF, EF, F},
};

pub type PqCertificate = prover_core::schema::composite::Certificate<ChildOpeningProof>;

/// Unified AIR program registry covering both `PqLeafAir` and `PqFold`'s `VerificationAir`.
#[derive(Clone)]
pub struct PqRegistry {
    pub names: Vec<String>,
    pub programs: Vec<Program<EF>>,
    identity: Digest,
}

impl PqRegistry {
    /// Build a deduplicated, canonically sorted registry from heterogeneous `(name, program)` pairs.
    pub fn from_programs<'a>(
        entries: impl IntoIterator<Item = (String, &'a Program<EF>)>,
    ) -> Result<Self, &'static str> {
        let mut chips: Vec<(String, &Program<EF>)> = entries.into_iter().collect();
        chips.sort_unstable_by(|a, b| a.0.cmp(&b.0));

        let encode_prog = |p: &Program<EF>| {
            bincode::serialize(&(
                p.main_width,
                p.prep_width,
                p.public_width,
                p.beta_power_count,
                &p.nodes,
                &p.gates,
                &p.lookups,
            ))
            .map_err(|_| "PQ recursive registry AIR encoding")
        };
        for pair in chips.windows(2) {
            if pair[0].0 == pair[1].0 && encode_prog(pair[0].1)? != encode_prog(pair[1].1)? {
                return Err("PQ recursive registry AIR name collision with distinct program");
            }
        }
        chips.dedup_by(|a, b| a.0 == b.0);
        if chips.is_empty()
            || chips.len() > 128
            || chips.iter().map(|(n, _)| stable_air_id(n)).collect::<BTreeSet<_>>().len()
                != chips.len()
        {
            return Err("PQ recursive registry AIR inventory");
        }

        let mut names = Vec::with_capacity(chips.len());
        let mut programs = Vec::with_capacity(chips.len());
        let mut identity_bytes = Vec::new();
        for (name, program) in chips {
            if program.public_width > statement::WIDTH {
                return Err("PQ recursive registry public input width");
            }
            bincode::serialize_into(
                &mut identity_bytes,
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
            .map_err(|_| "PQ recursive registry identity encoding")?;
            names.push(name);
            programs.push(program.clone());
        }
        let identity = digest_limbs(&prover_core::protocol::statement::hash_bytes(
            BlakePurpose::VerifyingKey,
            &identity_bytes,
        ));
        Ok(Self { names, programs, identity })
    }

    /// Convenience builder covering a single `AirSet` (`PqLeaf` only or `PqFold` only).
    pub fn from_machine<A: AirSchema<F>>(chips: &[Chip<A, F>]) -> Result<Self, &'static str> {
        Self::from_programs(chips.iter().map(|c| (c.name(), c.terminal_program())))
    }

    pub fn key_words<T: AbstractField + Copy>(
        &self,
        class: ConfigClass,
        role: T,
        arity: T,
        root: &[T; 16],
        prep: &[T; 16],
        mandatory: &[T],
    ) -> Vec<T> {
        let prefix = prover_core::protocol::statement::native_statement_prefix(class);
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

    /// Compute the deterministic 32-byte (`[F; 16]`) `ChildKey` digest for a controller `Key`.
    pub fn key_identity(&self, key: &Key) -> Result<Digest, &'static str> {
        if key.mandatory.iter().any(|n| !self.names.contains(n))
            || prover_core::protocol::statement::prep_layout_digest(&key.prep)
                .map(|d| digest_limbs::<F>(&d))?
                != key.prep_digest
        {
            return Err("PQ recursive prepared key descriptor");
        }
        NativeHasher.hash(
            BlakePurpose::ChildKey,
            &self.key_words(
                key.role.class(),
                F::from_canonical_u16(key.role.tag()),
                F::from_canonical_usize(key.arity),
                &digest_limbs(key.root.as_ref()),
                &key.prep_digest,
                &self
                    .names
                    .iter()
                    .map(|n| F::from_bool(key.mandatory.contains(n)))
                    .collect::<Vec<_>>(),
            ),
        )
    }

    /// In-circuit bounded reader for ONE controller-only `Stage::Fold` `PqCertificate`.
    ///
    /// Authenticates:
    /// - The child's `Key` (Prep layout digest, Prep commitment root, mandatory AIRs, `ChildKey` digest)
    /// - The child's `Statement` (all 101 u16-range-checked limbs)
    /// - The child's local lookup/gate sumcheck & endpoint polynomial identity
    /// - The child's Compact WHIR opening over `OriginalSlots::Native` (Prep, Main, Auxiliary).
    pub fn read_controller_certificate(
        &self,
        proof_id: usize,
        enabled: V,
        trusted_application: [F; 16],
        child_key: Option<&Key>,
        proof: Option<PqCertificate>,
        hash: &mut HashRecorder,
        integers: &mut IntegerRecorder,
    ) -> Result<Recorded, String> {
        let (body, opening) = proof.map(PqCertificate::into_parts).unzip();
        self.read_controller_body(
            proof_id,
            enabled,
            trusted_application,
            child_key,
            body,
            opening,
            hash,
            integers,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn read_controller_body(
        &self,
        proof_id: usize,
        enabled: V,
        trusted_application: [F; 16],
        child_key: Option<&Key>,
        body: Option<Arc<CertificateBody>>,
        opening: Option<ChildOpeningProof>,
        hash: &mut HashRecorder,
        integers: &mut IntegerRecorder,
    ) -> Result<Recorded, String> {
        let role = Stage::Fold;
        let class = role.class(); // ConfigClass::Recursive
        let cap = class.max_original_log_height(); // 22

        (enabled * (enabled - V::one())).assert_zero();
        if body.is_some() == enabled.value().is_zero()
            || child_key.is_some() == enabled.value().is_zero()
            || child_key.is_some_and(|k| k.role != role)
            || body.as_ref().is_some_and(|p| {
                p.version != VERSION
                    || !p.roster.is_empty()
                    || p.statement.len() != statement::WIDTH
                    || p.main_values.len() != p.families.len()
                    || p.prep.len() != 1
            })
        {
            return Err("PQ controller certificate envelope".into());
        }

        let p = body.as_deref();

        // 1. Read & range-check the child's 101-word public statement.
        let public: [V; statement::WIDTH] =
            std::array::from_fn(|i| V::input_base(p.map_or(F::zero(), |proof| proof.statement[i])));
        for value in public {
            integers.range(value, 16)?;
        }
        (public[statement::VERSION_COLUMN] - enabled * n(statement::VERSION as usize))
            .assert_zero();
        let stage = enabled * n(role.tag() as usize);
        (public[statement::STAGE_COLUMN] - stage).assert_zero();
        for (&wire, v) in public[statement::APPLICATION..statement::APPLICATION + 16]
            .iter()
            .zip(trusted_application)
        {
            (wire - enabled * base(v)).assert_zero();
        }
        public[statement::COMPLETE].assert_zero();

        // 2. Main commitment root (16 x u16 limbs).
        let main_root = local::digest_variables(p.map_or(ByteDigest::from([0; 32]), |p| p.main));
        for &limb in &main_root {
            integers.range(limb, 16)?;
        }

        // 3. Family active flags, log-heights, and opened Main column values.
        let programs: Vec<Program<V>> = self.programs.iter().map(|p| p.map(V::constant)).collect();
        let mut active = Vec::with_capacity(self.names.len());
        let mut heights = Vec::with_capacity(self.names.len());
        let mut values = Vec::with_capacity(self.names.len());
        let mut positions = Vec::with_capacity(self.names.len());
        let mut seen = 0usize;
        for (i, (name, program)) in self.names.iter().zip(&programs).enumerate() {
            let id = stable_air_id(name);
            let main = p.and_then(|p| p.families.iter().position(|f| f.air == id));
            positions.push(main);
            let f = main.map(|idx| &p.unwrap().families[idx]);
            let a = bit(f.is_some());
            (a * (V::one() - enabled)).assert_zero();
            seen += usize::from(f.is_some());
            let height = Prefix::new(f.map_or(0, |f| f.log_height as usize), cap)?;
            ((V::one() - a) * height.length).assert_zero();
            if f.is_some_and(|f| !f.pieces.is_empty()) {
                return Err("PQ controller family must not carry regional pieces".into());
            }
            if main.is_some_and(|idx| p.unwrap().main_values[idx].len() != program.main_width) {
                return Err("PQ controller original Main columns mismatch".into());
            }
            values.push(
                (0..program.main_width)
                    .map(|c| private(main.map_or(EF::zero(), |idx| p.unwrap().main_values[idx][c])))
                    .collect::<Vec<_>>(),
            );
            active.push(a);
            heights.push(height);
            let _ = i;
        }
        if p.is_some_and(|p| seen != p.families.len()) {
            return Err("PQ controller family directory contains unknown AIR".into());
        }

        let order = SourceOrder::new(&self.names, &heights, &active)?;
        let ranks = order.offsets(|_| V::one());

        // 4. Dynamic controller key authentication (Prep layout digest + ChildKey digest).
        let prep_ids: Vec<usize> = programs
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p.prep_width != 0).then_some(i))
            .collect();
        let mut controller_heights = Vec::with_capacity(prep_ids.len());
        let mut controller_sources = Vec::with_capacity(prep_ids.len());
        for &i in &prep_ids {
            let dim = child_key.and_then(|key| {
                key.prep.iter().find(|(name, _)| name == &self.names[i]).map(|(_, d)| *d)
            });
            let physical = bit(dim.is_some());
            (physical * (V::one() - enabled)).assert_zero();
            let h = Prefix::new(dim.map_or(0, |d| d.height.ilog2() as usize), cap)?;
            ((V::one() - physical) * h.length).assert_zero();
            let claimed = active[i] * enabled;
            (claimed * (V::one() - physical)).assert_zero();
            (claimed * (h.length - heights[i].length)).assert_zero();
            controller_heights.push(h);
            controller_sources.push(physical);
        }
        let (controller_positions, controller_claims) = if prep_ids.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            let pos = height_ranks(&controller_heights, &controller_sources);
            let claim_flags: Vec<V> = prep_ids
                .iter()
                .zip(&controller_sources)
                .map(|(&i, &physical)| active[i] * physical)
                .collect();
            let clm = height_ranks(&controller_heights, &claim_flags);
            (pos, clm)
        };

        let prep_count = controller_sources.iter().copied().sum::<V>();
        let mut prep_layout_words = vec![V::one(), V::zero(), prep_count, V::zero()];
        for index in 0..prep_ids.len() {
            let mut row = [V::zero(); 8];
            for (j, &i) in prep_ids.iter().enumerate() {
                let select_row =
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
                    *dst += select_row * v;
                }
            }
            prep_layout_words.extend(row);
        }
        let prep_layout_len = Prefix::new(
            4 + 8 * child_key.map_or(0, |key| key.prep.len()),
            prep_layout_words.len(),
        )?;
        prep_layout_len.bind_length(n(4) + n(8) * prep_count);
        let prep_digest = hash.hash_bounded(
            BlakePurpose::CompactPrepLayout,
            enabled,
            &prep_layout_words,
            &prep_layout_len,
        )?;

        let controller_root =
            local::digest_variables(child_key.map_or(ByteDigest::from([0; 32]), |key| key.root));
        for &v in &controller_root {
            integers.range(v, 16)?;
        }
        let controller_arity =
            private(EF::from_canonical_usize(child_key.map_or(0, |key| key.arity)));
        integers.range(controller_arity, 4)?;
        let mandatory: Vec<V> = self
            .names
            .iter()
            .enumerate()
            .map(|(i, name)| {
                let b = bit(child_key.is_some_and(|key| key.mandatory.contains(name)));
                (b * (V::one() - active[i])).assert_zero();
                b
            })
            .collect();
        let key_words = self.key_words(
            class,
            enabled * n(role.tag() as usize),
            controller_arity,
            &controller_root,
            &prep_digest,
            &mandatory,
        );
        let controller_id = hash.hash_bounded(
            BlakePurpose::ChildKey,
            enabled,
            &key_words,
            &Prefix { enabled: vec![V::one(); key_words.len()], length: n(key_words.len()) },
        )?;

        // 5. Build Prep original claims (slot 0).
        let prep_registry: Vec<(String, usize)> =
            prep_ids.iter().map(|&i| (self.names[i].clone(), i)).collect();
        let mut prep_sources = Vec::with_capacity(prep_ids.len());
        let mut prep_claims = Vec::with_capacity(prep_ids.len());
        for (j, &i) in prep_ids.iter().enumerate() {
            let width = programs[i].prep_width;
            let controller_prep = child_key
                .and_then(|key| key.prep.iter().position(|(name, _)| name == &self.names[i]));
            let actual_values = if let Some(index) =
                controller_prep.filter(|_| p.is_some() && literal(active[i]) != 0)
            {
                let key = child_key.unwrap();
                let rank = key.prep[..index]
                    .iter()
                    .filter(|(name, _)| {
                        let k = self.names.iter().position(|n| n == name).unwrap();
                        literal(active[k]) != 0
                    })
                    .count();
                let v = p.unwrap().prep[0].get(rank).ok_or("missing controller Prep claim")?;
                if v.len() != width {
                    return Err("controller original Prep columns width".into());
                }
                Some(v.as_slice())
            } else {
                None
            };
            let claim = enabled * active[i];
            prep_sources.push(BoundedSource {
                active: controller_sources[j],
                position: controller_positions[j],
                height: controller_heights[j].clone(),
                columns: Vec::new(),
            });
            prep_claims.push(PrepClaim {
                active: claim,
                position: claim * controller_claims[j],
                chip: claim * controller_claims[j],
                original: Some((width, actual_values)),
            });
        }

        self.finish_certificate_reading(
            proof_id,
            enabled,
            class,
            cap,
            stage,
            public,
            main_root,
            &programs,
            &active,
            &heights,
            values,
            &positions,
            &order,
            &ranks,
            controller_root,
            controller_id,
            controller_arity,
            &prep_ids,
            &prep_registry,
            &prep_sources,
            &prep_claims,
            p,
            opening,
            integers,
        )
    }

    /// Specialized `LeafOnly` static-Prep in-circuit reader for ONE `PqLeaf` `PqCertificate`.
    ///
    /// Exploits the compile-time fixed structure of `PqLeaf`:
    /// - Registry contains ONLY `PqLeafAir` chips (~11-15 chips vs ~50);
    /// - Prep is statically the single `Blake3Xor` chip with compile-time `static_leaf_key.root`
    ///   and `static_leaf_key_id`, removing all dynamic `prep_ids` selection, `CompactPrepLayout`
    ///   BLAKE3 hashing, `ChildKey` BLAKE3 hashing, and `mandatory` witness bits;
    /// - Constant/zero slots of the 101-word `Statement` (`VERSION`, `STAGE`, `COMPLETE`,
    ///   `APPLICATION`, `FOLD_KEY`, `NODE[1..16]`, `EXIT[1]`) are bound directly as constants.
    #[allow(clippy::too_many_arguments)]
    pub fn read_static_leaf_certificate(
        &self,
        proof_id: usize,
        enabled: V,
        trusted_application: [F; 16],
        static_leaf_key: &Key,
        static_leaf_key_id: Digest,
        proof: Option<PqCertificate>,
        integers: &mut IntegerRecorder,
    ) -> Result<Recorded, String> {
        let (body, opening) = proof.map(PqCertificate::into_parts).unzip();
        let role = Stage::Fold;
        let class = role.class();
        let cap = class.max_original_log_height();

        (enabled * (enabled - V::one())).assert_zero();
        if body.is_some() == enabled.value().is_zero()
            || static_leaf_key.role != role
            || static_leaf_key.prep.len() != 1
            || body.as_ref().is_some_and(|p| {
                p.version != VERSION
                    || !p.roster.is_empty()
                    || p.statement.len() != statement::WIDTH
                    || p.main_values.len() != p.families.len()
                    || p.prep.len() != 1
            })
        {
            return Err("PQ static leaf certificate envelope".into());
        }
        let p = body.as_deref();

        // 1. Fold constant/zero slots of the 101-word Statement; only range-check active variables.
        let mut public = [V::zero(); statement::WIDTH];
        let stage = enabled * n(role.tag() as usize);
        public[statement::VERSION_COLUMN] = enabled * n(statement::VERSION as usize);
        public[statement::STAGE_COLUMN] = stage;
        public[statement::COMPLETE] = V::zero();
        for i in 0..16 {
            let v =
                V::input_base(p.map_or(F::zero(), |proof| proof.statement[statement::OUTPUT + i]));
            integers.range(v, 16)?;
            public[statement::OUTPUT + i] = v;
        }
        for i in 0..16 {
            public[statement::APPLICATION + i] = enabled * base(trusted_application[i]);
        }
        // FOLD_KEY[0..16] == 0 for every PqLeaf.
        for i in 0..16 {
            let v =
                V::input_base(p.map_or(F::zero(), |proof| proof.statement[statement::CONTEXT + i]));
            integers.range(v, 16)?;
            public[statement::CONTEXT + i] = v;
        }
        // NODE[0] = common_msg_flag (boolean); NODE[1..16] == 0 (is_fold == 0 for PqLeaf).
        let common_flag =
            V::input_base(p.map_or(F::zero(), |proof| proof.statement[statement::NODE]));
        (common_flag * (common_flag - V::one())).assert_zero();
        (common_flag * (V::one() - enabled)).assert_zero();
        public[statement::NODE] = common_flag;
        // EXIT[0] = sig_count (<= 2^16 - 1 for single leaf); EXIT[1] == 0.
        let sig_count_lo =
            V::input_base(p.map_or(F::zero(), |proof| proof.statement[statement::EXIT]));
        integers.range(sig_count_lo, 16)?;
        public[statement::EXIT] = sig_count_lo;
        // DIGEST[0..16]: observed on transcript verbatim.
        for i in 0..16 {
            let v =
                V::input_base(p.map_or(F::zero(), |proof| proof.statement[statement::DIGEST + i]));
            integers.range(v, 16)?;
            public[statement::DIGEST + i] = v;
        }
        if let Some(proof) = p {
            for (i, &w) in public.iter().enumerate() {
                let val = w.value();
                let base_slice: &[F] = val.as_base_slice();
                if base_slice[0] != proof.statement[i] {
                    return Err(format!("PQ static leaf statement mismatch at slot {i}"));
                }
            }
        }

        // 2. Main commitment root (16 x u16 limbs).
        let main_root = local::digest_variables(p.map_or(ByteDigest::from([0; 32]), |p| p.main));
        for &limb in &main_root {
            integers.range(limb, 16)?;
        }

        // 3. Family active flags, log-heights, and opened Main columns (LeafOnly registry).
        let programs: Vec<Program<V>> = self.programs.iter().map(|p| p.map(V::constant)).collect();
        let (prep_name, prep_dim) = &static_leaf_key.prep[0];
        let prep_chip_idx = self
            .names
            .iter()
            .position(|name| name == prep_name)
            .ok_or("static leaf Prep chip missing from LeafOnly registry")?;
        let prep_log_h = prep_dim.height.ilog2() as usize;
        let prep_width = programs[prep_chip_idx].prep_width;
        if prep_width == 0 {
            return Err("static leaf Prep chip has zero prep_width".into());
        }
        let prep_height = Prefix {
            enabled: (0..cap).map(|k| if k < prep_log_h { enabled } else { V::zero() }).collect(),
            length: enabled * n(prep_log_h),
        };

        let mut active = Vec::with_capacity(self.names.len());
        let mut heights = Vec::with_capacity(self.names.len());
        let mut values = Vec::with_capacity(self.names.len());
        let mut positions = Vec::with_capacity(self.names.len());
        let mut seen = 0usize;
        for (i, (name, program)) in self.names.iter().zip(&programs).enumerate() {
            let id = stable_air_id(name);
            let main = p.and_then(|p| p.families.iter().position(|f| f.air == id));
            positions.push(main);
            let f = main.map(|idx| &p.unwrap().families[idx]);
            let is_mandatory = static_leaf_key.mandatory.contains(name);
            let a = if is_mandatory {
                if p.is_some() && f.is_none() {
                    return Err(format!("missing mandatory PqLeaf chip {name}"));
                }
                enabled
            } else {
                let flag = bit(f.is_some());
                (flag * (V::one() - enabled)).assert_zero();
                flag
            };
            seen += usize::from(f.is_some());
            let height = if i == prep_chip_idx {
                if f.is_some_and(|f| f.log_height as usize != prep_log_h) {
                    return Err("static leaf Prep chip height mismatch".into());
                }
                prep_height.clone()
            } else {
                let h = Prefix::new(f.map_or(0, |f| f.log_height as usize), cap)?;
                ((V::one() - a) * h.length).assert_zero();
                h
            };
            if f.is_some_and(|f| !f.pieces.is_empty()) {
                return Err("PQ static leaf family must not carry regional pieces".into());
            }
            if main.is_some_and(|idx| p.unwrap().main_values[idx].len() != program.main_width) {
                return Err("PQ static leaf Main columns mismatch".into());
            }
            values.push(
                (0..program.main_width)
                    .map(|c| private(main.map_or(EF::zero(), |idx| p.unwrap().main_values[idx][c])))
                    .collect::<Vec<_>>(),
            );
            active.push(a);
            heights.push(height);
        }
        if p.is_some_and(|p| seen != p.families.len()) {
            return Err("PQ static leaf family directory contains unknown AIR".into());
        }

        let order = SourceOrder::new(&self.names, &heights, &active)?;
        let ranks = order.offsets(|_| V::one());

        // 4. Static Prep & compile-time folded `leaf_key_id` (zero in-circuit key/prep hashing).
        let controller_root: [V; 16] =
            digest_limbs(static_leaf_key.root.as_ref()).map(|f| enabled * base(f));
        let controller_id: [V; 16] = static_leaf_key_id.map(|f| enabled * base(f));
        let controller_arity = enabled * n(static_leaf_key.arity);

        let actual_prep_values = if let Some(proof) = p {
            let v = proof.prep[0].first().ok_or("missing static leaf Prep claim")?;
            if v.len() != prep_width {
                return Err("static leaf Prep columns width mismatch".into());
            }
            Some(v.as_slice())
        } else {
            None
        };
        let prep_registry = vec![(prep_name.clone(), prep_chip_idx)];
        let prep_sources = vec![BoundedSource {
            active: enabled,
            position: V::zero(),
            height: prep_height,
            columns: Vec::new(),
        }];
        let prep_claim = PrepClaim {
            active: enabled,
            position: V::zero(),
            chip: V::zero(),
            original: Some((prep_width, actual_prep_values)),
        };
        let prep_claims = vec![prep_claim];

        let prep_ids = [prep_chip_idx];
        self.finish_certificate_reading(
            proof_id,
            enabled,
            class,
            cap,
            stage,
            public,
            main_root,
            &programs,
            &active,
            &heights,
            values,
            &positions,
            &order,
            &ranks,
            controller_root,
            controller_id,
            controller_arity,
            &prep_ids,
            &prep_registry,
            &prep_sources,
            &prep_claims,
            p,
            opening,
            integers,
        )
    }

    /// Shared tail for both dynamic-controller and static-leaf readers: replays the child's
    /// Fiat-Shamir transcript, checks local lookup + gate sumcheck (`ScopedAuxiliary`), and binds
    /// Prep/Main/Auxiliary openings to Compact WHIR.
    #[allow(clippy::too_many_arguments)]
    fn finish_certificate_reading(
        &self,
        proof_id: usize,
        enabled: V,
        class: ConfigClass,
        cap: usize,
        stage: V,
        public: [V; statement::WIDTH],
        main_root: [V; 16],
        programs: &[Program<V>],
        active: &[V],
        heights: &[Prefix],
        values: Vec<Vec<V>>,
        positions: &[Option<usize>],
        order: &SourceOrder,
        ranks: &[V],
        controller_root: [V; 16],
        controller_id: [V; 16],
        controller_arity: V,
        prep_ids: &[usize],
        prep_registry: &[(String, usize)],
        prep_sources: &[BoundedSource],
        prep_claims: &[PrepClaim<'_>],
        p: Option<&CertificateBody>,
        opening: Option<ChildOpeningProof>,
        integers: &mut IntegerRecorder,
    ) -> Result<Recorded, String> {
        // Replay Fiat-Shamir transcript up to the local auxiliary sumcheck.
        let suite_id = NativeRecursiveSuite::suite_identity();
        let mut tape = BoundedTranscript::for_suite(proof_id, enabled, suite_id, None)
            .map_err(|e| format!("{e:?}"))?;
        for v in [n(DOMAIN), n(VERSION as usize), V::zero()] {
            tape.observe_base(V::one(), v);
        }
        for limb in controller_id {
            tape.observe_base(V::one(), limb);
        }
        let family_count = active.iter().copied().sum::<V>();
        tape.observe_base(V::one(), family_count);
        let mut family_words = Vec::with_capacity(self.names.len() * 3);
        for (i, name) in self.names.iter().enumerate() {
            let id = stable_air_id(name);
            for (j, value) in [n(id as u16 as usize), n((id >> 16) as usize), heights[i].length]
                .into_iter()
                .enumerate()
            {
                family_words.push(ScatteredObservation {
                    enabled: active[i],
                    offset: ranks[i] * n(3) + n(j),
                    value,
                });
            }
        }
        tape.observe_scattered(&family_words, n(3) * family_count)?;
        for value in [n(CERTIFICATE_DOMAIN as usize), n(CERTIFICATE_VERSION as usize), stage] {
            tape.observe_base(V::one(), value);
        }
        for value in public {
            tape.observe_base(V::one(), value);
        }
        tape.digest(&main_root);
        observe_registry_shape(&mut tape, &self.names, programs, heights, active, ranks)?;

        // Local lookup + gate sumcheck (`ScopedAuxiliary`) & endpoint identity.
        let auxiliary = ScopedAuxiliary::record(
            &mut tape,
            integers,
            enabled,
            &self.names,
            programs,
            heights,
            active,
            order,
            ranks,
            positions,
            &public,
            p.and_then(|p| p.auxiliary.as_ref()),
            p.map_or(&[], |p| p.joint.rounds.as_slice()),
            p.map_or(F::zero(), |p| p.joint.lookup_nonce),
            cap,
        )?;

        let point = &auxiliary.point;
        let row_positions = RowPositions::new(point);
        let mut expected = V::zero();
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
            let pos = row_positions.evaluate(h, needed);
            let mut prep_vals = vec![V::zero(); program.prep_width];
            if !prep_vals.is_empty() {
                let j = prep_ids.binary_search(&i).unwrap();
                let claim = prep_claims[j];
                let opened = claim.original.unwrap().1;
                for (column, dst) in prep_vals.iter_mut().enumerate() {
                    let lit = opened.map_or(EF::zero(), |slice| slice[column]);
                    *dst = private(lit);
                    bind_whole(
                        WHIR_OPENED_EVAL_SCHEMA,
                        false,
                        claim.active,
                        [n(proof_id), V::zero(), claim.position, claim.chip, n(column)],
                        *dst,
                    );
                }
            }
            expected += auxiliary.contribution(
                i,
                program,
                h,
                active[i],
                &prep_vals,
                &values[i],
                &public,
                V::zero(),
                pos,
            );
        }
        (auxiliary.target - expected).assert_zero();

        // Bind Prep (slot 0), Main (slot 1), and Auxiliary (slot NATIVE_BATCHES - 1) to Compact WHIR.
        let main_registry: Vec<(String, usize)> =
            self.names.iter().cloned().enumerate().map(|(i, name)| (name, i)).collect();
        let main_sources: Vec<BoundedSource> = values
            .into_iter()
            .enumerate()
            .map(|(i, columns)| BoundedSource {
                active: active[i],
                position: ranks[i],
                height: heights[i].clone(),
                columns,
            })
            .collect();
        let aux_registry: Vec<(String, usize)> =
            auxiliary.sources.iter().map(|s| (s.name.clone(), s.static_id)).collect();
        let aux_sources: Vec<BoundedSource> =
            auxiliary.sources.into_iter().map(|s| s.source).collect();

        let mut batches: Vec<BoundedBatch<'_>> = vec![
            (
                PairedBatchKind::Preprocessed,
                prep_registry,
                &controller_root,
                prep_sources,
                Some(prep_claims),
            ),
            (
                PairedBatchKind::Main,
                main_registry.as_slice(),
                &main_root,
                main_sources.as_slice(),
                None,
            ),
        ];
        if !aux_registry.is_empty() {
            batches.push((
                PairedBatchKind::P,
                aux_registry.as_slice(),
                &auxiliary.root,
                aux_sources.as_slice(),
                None,
            ));
        }

        let record = record_bounded_originals(
            proof_id,
            enabled,
            class,
            &batches,
            point,
            &auxiliary.domain,
            opening.map(Arc::new),
            tape,
            OriginalSlots::Native,
            CompactGeometry::RECURSIVE,
        )?;

        Ok(Recorded { record, fields: public, key: controller_id, arity: controller_arity })
    }
}

/// Build a `Key` for any controller (`PqLeaf` or `PqFold`) from its `VerifyingKey` and mandatory AIR names.
pub fn controller_key_from_vk<S: ProofProtocol>(
    role: Stage,
    arity: usize,
    vk: &prover_core::engine::proof::VerifyingKey<S>,
    mandatory: Vec<String>,
) -> Result<Key, &'static str>
where
    S::Pcs: pcs::whir::mlpcs::MlPCS<Commitment = ByteDigest>,
{
    vk.paired_preprocessing_layout()?;
    Ok(Key {
        role,
        arity,
        root: vk.commit,
        prep_digest: vk.prep_layout_digest.ok_or("controller VK missing prep_layout_digest")?,
        prep: vk
            .chip_information
            .iter()
            .map(|(id, dims)| (id.name().into_owned(), *dims))
            .collect(),
        mandatory,
    })
}

/// Helper to build an `Authority::controller` matching `PqRegistry::key_identity`.
pub fn controller_authority(application: [F; 16], key_id: [F; 16], key: &Key) -> Authority {
    use prover_core::schema::composite::{ComponentKey, ComponentRole};
    let facts = ComponentKey {
        role: ComponentRole::Controller { stage: key.role, arity: key.arity as u8 },
        root: key.root,
        prep: key.prep.clone(),
        common_prep: Vec::new(),
        required: key.mandatory.clone(),
    };
    Authority::controller(application, key_id, facts)
}

// ================================================================================================
// Internal bounded-circuit & Compact WHIR materialization helpers
// (adapted from `recursion/src/readers/{local_geometry,opening}.rs` and `chips/whir/compact.rs`)
// ================================================================================================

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
fn literal(v: V) -> usize {
    let value = v.value();
    let limbs: &[F] = value.as_base_slice();
    limbs[0].as_canonical_u32() as usize
}
fn unsigned(value: V, width: usize) -> Vec<V> {
    let x = literal(value);
    let bits: Vec<V> = (0..width).map(|i| bit((x >> i) & 1 == 1)).collect();
    (value - bits.iter().enumerate().map(|(i, &b)| n(1 << i) * b).sum::<V>()).assert_zero();
    bits
}

fn selector(height: &Prefix, h: usize) -> V {
    if h == 0 {
        V::one() - height.enabled.first().copied().unwrap_or_else(V::zero)
    } else if h == height.enabled.len() {
        height.enabled[h - 1]
    } else {
        height.enabled[h - 1] - height.enabled[h]
    }
}

struct SourceOrder {
    count: usize,
    slots: Vec<(usize, V, V)>,
}

impl SourceOrder {
    fn new(names: &[String], heights: &[Prefix], active: &[V]) -> Result<Self, &'static str> {
        let mut ids: Vec<usize> = (0..names.len()).collect();
        ids.sort_unstable_by_key(|&i| &names[i]);
        if ids.is_empty()
            || ids.len() > 128
            || ids.len() != heights.len()
            || ids.len() != active.len()
            || ids.windows(2).any(|pair| names[pair[0]] == names[pair[1]])
        {
            return Err("PQ bounded registry order");
        }
        for (h, &a) in heights.iter().zip(active) {
            (a * (a - V::one())).assert_zero();
            ((V::one() - a) * h.length).assert_zero();
        }
        Ok(Self::by_height(heights, active, &ids))
    }

    fn fixed(active: &[V]) -> Self {
        Self {
            count: active.len(),
            slots: active.iter().enumerate().map(|(id, &chosen)| (id, V::one(), chosen)).collect(),
        }
    }

    fn by_height(heights: &[Prefix], active: &[V], ids: &[usize]) -> Self {
        if ids.len() <= 1 {
            return Self::fixed(active);
        }
        let cap = heights.iter().map(|h| h.enabled.len()).max().unwrap();
        let mut slots = Vec::with_capacity(ids.len() * (cap + 1));
        for h in (0..=cap).rev() {
            for &i in ids {
                if h <= heights[i].enabled.len() {
                    let chosen = active[i] * selector(&heights[i], h);
                    slots.push((i, chosen, chosen));
                }
            }
        }
        Self { count: ids.len(), slots }
    }

    fn offsets(&self, weight: impl Fn(usize) -> V) -> Vec<V> {
        let weights: Vec<V> = (0..self.count).map(weight).collect();
        let mut offsets = vec![V::zero(); self.count];
        let mut cursor = V::zero();
        for &(id, read, advance) in &self.slots {
            offsets[id] += read * cursor;
            cursor += advance * weights[id];
        }
        offsets
    }

    fn prefix_products(&self, weight: impl Fn(usize) -> V) -> (Vec<V>, V) {
        let one = V::one();
        let deltas: Vec<V> = (0..self.count).map(|i| weight(i) - one).collect();
        let mut products = vec![one; self.count];
        let mut cursor = one;
        for &(id, read, advance) in &self.slots {
            products[id] += read * (cursor - one);
            cursor *= one + advance * deltas[id];
        }
        (products, cursor)
    }
}

fn height_ranks(heights: &[Prefix], active: &[V]) -> Vec<V> {
    let ids: Vec<usize> = (0..heights.len()).collect();
    SourceOrder::by_height(heights, active, &ids).offsets(|_| V::one())
}

fn observe_registry_shape(
    tape: &mut BoundedTranscript,
    names: &[String],
    programs: &[Program<V>],
    heights: &[Prefix],
    active: &[V],
    ranks: &[V],
) -> Result<(), &'static str> {
    let count = active.iter().copied().sum::<V>();
    for value in [ACTIVE_SHAPE_TAG, ACTIVE_SHAPE_VERSION] {
        tape.observe_base(V::one(), V::from_canonical_u32(value));
    }
    tape.observe_base(V::one(), count);
    let mut fields = Vec::new();
    for (i, (name, p)) in names.iter().zip(programs).enumerate() {
        let id = stable_air_id(name);
        for (j, value) in [
            V::from_canonical_u16(id as u16),
            V::from_canonical_u16((id >> 16) as u16),
            heights[i].length,
            V::from_canonical_usize(p.main_width),
            ranks[i],
        ]
        .into_iter()
        .enumerate()
        {
            fields.push(ScatteredObservation {
                enabled: active[i],
                offset: ranks[i] * n(5) + n(j),
                value,
            });
        }
    }
    tape.observe_scattered(&fields, count * n(5))
}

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
        let mut result = self.0[0];
        let mut previous = 0;
        for (h, &enabled) in (1..self.0.len()).zip(&height.enabled) {
            let h = h.min(self.0.len() - 1);
            for i in 0..3 {
                if needed[i] {
                    result[i] += enabled * (self.0[h][i] - self.0[previous][i]);
                }
            }
            previous = h;
        }
        result
    }
}

struct AuxiliarySource {
    name: String,
    static_id: usize,
    member: usize,
    rank: V,
    layout: SourceLayout,
    source: BoundedSource,
}

struct ScopedAuxiliary {
    root: [V; 16],
    sources: Vec<AuxiliarySource>,
    domain: Prefix,
    point: Vec<V>,
    target: V,
    fingerprints: [(V, V); LOCAL_FINGERPRINTS],
    mix: RowMix<V>,
    count_weight: V,
}

impl ScopedAuxiliary {
    #[allow(clippy::too_many_arguments)]
    fn record(
        tape: &mut BoundedTranscript,
        integers: &mut IntegerRecorder,
        enabled: V,
        names: &[String],
        programs: &[Program<V>],
        heights: &[Prefix],
        active: &[V],
        order: &SourceOrder,
        ranks: &[V],
        positions: &[Option<usize>],
        public: &[V],
        claims: Option<&prover_core::engine::auxiliary::Claims>,
        rounds: &[Vec<EF>],
        nonce: F,
        capacity: usize,
    ) -> Result<Self, &'static str> {
        tape.observe_base(V::one(), V::from_canonical_u32(LOCAL_DOMAIN));
        tape.check_lookup_work(V::input_base(nonce), LOCAL_LOOKUP_POW_BITS);
        let fingerprints = [(tape.sample_ext(V::one()), tape.sample_ext(V::one()))];

        let layouts: Vec<Option<SourceLayout>> =
            programs.iter().enumerate().map(|(i, p)| SourceLayout::local(0, i, 0, p)).collect();
        let mut actual: Vec<(usize, usize)> = positions
            .iter()
            .enumerate()
            .filter_map(|(i, &pos)| layouts[i].as_ref().and_then(|_| pos.map(|p| (p, i))))
            .collect();
        actual.sort_unstable();
        let mut rows = vec![None; layouts.len()];
        let inverse_values = claims.map_or(&[][..], |c| c.values.as_slice());
        if !enabled.value().is_zero() {
            if inverse_values.len() != actual.len() {
                return Err("PQ auxiliary source inventory");
            }
            for ((_, i), vals) in actual.into_iter().zip(inverse_values) {
                rows[i] = Some(vals);
            }
        }
        let offsets = order.offsets(|i| V::from_bool(layouts[i].is_some()));
        let mut sources = Vec::new();
        for (i, layout) in layouts.iter().enumerate() {
            let Some(layout) = layout else { continue };
            let vals = rows[i];
            if vals.is_some_and(|v| v.len() != layout.width()) {
                return Err("PQ auxiliary width mismatch");
            }
            let columns = (0..layout.width())
                .map(|c| private(vals.map_or(EF::zero(), |v| v[c])) * active[i])
                .collect();
            sources.push(AuxiliarySource {
                name: names[i].clone(),
                static_id: i,
                member: 0,
                rank: ranks[i],
                layout: layout.clone(),
                source: BoundedSource {
                    active: active[i],
                    height: heights[i].padded(capacity)?,
                    position: offsets[i],
                    columns,
                },
            });
        }

        let root = local::digest_variables(claims.map_or([0; 32].into(), |c| c.root));
        let aux_count = sources.iter().map(|s| s.source.active).sum::<V>();
        let aux_present =
            V::one() - sources.iter().map(|s| V::one() - s.source.active).product::<V>();
        let committed = private(EF::from_bool(claims.is_some()));
        (enabled * (aux_present - committed)).assert_zero();
        tape.observe_base(enabled, n(AUXILIARY_DOMAIN as usize));
        tape.observe_base(enabled, aux_count);
        tape.digest_when(enabled * aux_present, &root);
        let aux_fields: Vec<ScatteredObservation> = sources
            .iter()
            .flat_map(|s| {
                [n(s.member), s.rank, s.source.height.length, n(s.layout.width())]
                    .into_iter()
                    .enumerate()
                    .map(move |(j, value)| ScatteredObservation {
                        enabled: enabled * s.source.active,
                        offset: n(4) * s.source.position + n(j),
                        value,
                    })
            })
            .collect();
        tape.observe_scattered(&aux_fields, enabled * n(4) * aux_count)?;

        // Lookup budget check: sum_i (2^{h_i} * lookups_i) < p.
        let mut poles = Counter::constant(0);
        for ((program, height), &on) in programs.iter().zip(heights).zip(active) {
            if program.fingerprint_degree() > ::protocol::interaction::NATIVE_LOOKUP_DEGREE_LIMIT {
                return Err("lookup beta degree exceeds bound");
            }
            if !program.lookups.is_empty() {
                let size = integers.power_of_two(height)?;
                let on_size = Counter::select(on, &size, &Counter::constant(0));
                let contrib = integers.multiply_small(&on_size, program.lookups.len())?;
                poles = integers.add(&poles, &contrib)?;
            }
        }
        integers.difference(&Counter::constant(u64::from(F::ORDER_U32) - 1), &poles)?;

        let domain = Prefix::new(rounds.len(), capacity)?;
        for (b, &present) in domain.enabled.iter().enumerate() {
            let absent = heights
                .iter()
                .zip(active)
                .map(|(h, &a)| V::one() - a * h.enabled.get(b).copied().unwrap_or_else(V::zero))
                .product::<V>();
            (present + absent - V::one()).assert_zero();
        }

        let degrees: Vec<usize> = programs
            .iter()
            .enumerate()
            .map(|(i, p)| {
                (p.gate_degree() + 1).max(sources.iter().find(|s| s.static_id == i).map_or(
                    1,
                    |s| {
                        s.layout
                            .batches
                            .iter()
                            .map(prover_core::engine::auxiliary::Batch::row_degree)
                            .max()
                            .unwrap()
                    },
                ))
            })
            .collect();
        let limit = degrees.iter().copied().max().ok_or("empty registry")?.max(1) + 1;
        let actual_deg = active
            .iter()
            .zip(&degrees)
            .filter_map(|(&a, &d)| (!a.value().is_zero()).then_some(d))
            .max()
            .unwrap_or(1)
            .max(1)
            + 1;
        let degree = Prefix::new(actual_deg, limit)?;
        for (i, &b) in degree.enabled.iter().enumerate() {
            if i <= 1 {
                (b - V::one()).assert_zero();
                continue;
            }
            let absent = active
                .iter()
                .zip(&degrees)
                .filter_map(|(&a, &d)| (d >= i).then_some(V::one() - a))
                .product::<V>();
            (b + absent - V::one()).assert_zero();
        }

        // Row mix challenges.
        let alpha = tape.sample_ext(enabled);
        let widths: Vec<usize> = programs.iter().map(|p| p.gates.len()).collect();
        let max_pow = widths
            .iter()
            .copied()
            .chain(sources.iter().map(|s| s.layout.width()))
            .max()
            .unwrap_or(0);
        let mut powers = vec![V::one()];
        for _ in 0..max_pow {
            powers.push(*powers.last().unwrap() * alpha);
        }
        let (gate_start, gate_end) = order.prefix_products(|i| powers[widths[i]]);
        let gates = widths
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                let start = gate_start[i];
                powers[..w].iter().map(|&p| p * start).collect()
            })
            .collect();
        let mut inv_by_rank = vec![0; programs.len()];
        for s in &sources {
            inv_by_rank[s.static_id] = s.layout.width();
        }
        let (inv_start, _) = order.prefix_products(|i| powers[inv_by_rank[i]]);
        let inverses = sources
            .iter()
            .map(|s| {
                let start = gate_end * inv_start[s.static_id];
                powers[..s.layout.width()].iter().map(|&p| p * start).collect()
            })
            .collect();
        let sums = (0..LOCAL_FINGERPRINTS).map(|_| tape.sample_ext(enabled)).collect();
        let mix_point = domain.enabled.iter().map(|&on| tape.sample_ext(enabled * on)).collect();
        let mix = RowMix { point: mix_point, gates, inverses, sums };

        // Step-count population (none for PQ chips, kept general for protocol parity).
        let mut absent_sc = V::one();
        let mut population = V::zero();
        for (program, &present) in programs.iter().zip(active) {
            if let Some((field, _)) = &program.step_count {
                population += absent_sc * present * public[*field];
                absent_sc *= V::one() - present;
            }
        }
        let count_weight = tape.sample_ext(V::one() - absent_sc);
        let mut claim = count_weight * population;

        // Joint auxiliary sumcheck replay.
        let coeff_count = degree.enabled.iter().filter(|v| !v.value().is_zero()).count();
        if coeff_count < 2
            || (!enabled.value().is_zero() && rounds.iter().any(|r| r.len() + 1 != coeff_count))
        {
            return Err("PQ joint sumcheck coefficient inventory");
        }
        let actual_height = rounds.len();
        let mut samples = vec![V::zero(); capacity];
        for b in (0..capacity).rev() {
            let bit_on = domain.enabled[b];
            let round = actual_height.checked_sub(b + 1).and_then(|idx| rounds.get(idx));
            let mut vals = Vec::with_capacity(degree.enabled.len());
            for (j, &deg_on) in degree.enabled.iter().enumerate() {
                if j == 1 {
                    vals.push(claim - vals[0]);
                } else {
                    let offset = j - usize::from(j > 1);
                    let value =
                        private(round.and_then(|r| r.get(offset)).copied().unwrap_or(EF::zero()));
                    tape.observe_ext(bit_on * deg_on, value);
                    vals.push(value);
                }
            }
            let r = tape.sample_ext(bit_on);
            samples[b] = r;
            let evaluated: V = (1..=degree.enabled.len())
                .map(|len| selector(&degree, len) * eval_univariate(&vals[..len], r))
                .sum();
            claim = select(bit_on, evaluated, claim);
        }
        let point: Vec<V> = domain.enabled.iter().zip(&samples).map(|(&on, &r)| on * r).collect();

        Ok(Self { root, sources, domain, point, target: claim, fingerprints, mix, count_weight })
    }

    #[allow(clippy::too_many_arguments)]
    fn contribution(
        &self,
        i: usize,
        program: &Program<V>,
        height: &Prefix,
        active: V,
        prep: &[V],
        main: &[V],
        public: &[V],
        scope: V,
        [first, last, index]: [V; 3],
    ) -> V {
        let source =
            self.sources.iter().enumerate().find(|(_, s)| s.static_id == i).map(|(slot, s)| {
                (
                    &s.layout,
                    s.source.columns.as_slice(),
                    self.mix.inverses[slot].as_slice(),
                    self.mix.sums.as_slice(),
                )
            });
        let (r, total) = local_endpoint(
            program,
            &self.mix.gates[i],
            self.count_weight,
            source,
            |c| match c {
                ProgSource::Main(j) => main[j],
                ProgSource::Prep(j) => prep[j],
            },
            |f, k| match k {
                Known::Public(idx) => public[idx],
                Known::Alpha => self.fingerprints[f].0,
                Known::BetaPower(p) => self.fingerprints[f].1.exp_u64(p as u64),
                Known::First => first,
                Known::Last => last,
                Known::Index => index,
                Known::IndexLimb { .. } => V::zero(),
                Known::Scope => scope,
            },
        );
        let half = V::constant(EF::two().inverse());
        let eq_w: V = self
            .domain
            .enabled
            .iter()
            .zip(self.mix.point.iter().zip(&self.point))
            .map(|(&on, (&t, &r))| V::one() + on * (eq(&[t], &[r]) - V::one()))
            .product();
        let norm: V = self
            .domain
            .enabled
            .iter()
            .zip(&height.enabled)
            .map(|(&sc, &src)| V::one() - half * (sc - src))
            .product();
        active * (eq_w * r + norm * total)
    }
}

#[derive(Clone, Copy)]
struct PrepClaim<'a> {
    active: V,
    position: V,
    chip: V,
    original: Option<(usize, Option<&'a [EF]>)>,
}

impl PrepClaim<'_> {
    fn width(self, source: &BoundedSource) -> usize {
        self.original.map_or(source.columns.len(), |(w, _)| w)
    }
    fn opened(self, source: &BoundedSource) -> Result<Vec<EF>, &'static str> {
        match self.original {
            Some((w, Some(vals))) if w == vals.len() => Ok(vals.to_vec()),
            Some(_) => Err("missing original Compact columns"),
            None => Ok(source.columns.iter().map(|v| v.value()).collect()),
        }
    }
}

type BoundedBatch<'a> = (
    PairedBatchKind,
    &'a [(String, usize)],
    &'a [V; 16],
    &'a [BoundedSource],
    Option<&'a [PrepClaim<'a>]>,
);

struct OriginalSource {
    name: String,
    static_id: usize,
    dimensions: Dimensions,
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

fn coeff_width(kind: PairedBatchKind) -> usize {
    if kind == PairedBatchKind::P {
        prover_core::engine::auxiliary::COEFFICIENTS
    } else {
        1
    }
}

#[allow(clippy::too_many_arguments)]
fn record_bounded_originals(
    proof_id: usize,
    enabled: V,
    class: ConfigClass,
    batches: &[BoundedBatch<'_>],
    point: &[V],
    point_length: &Prefix,
    opening: Option<Arc<ChildOpeningProof>>,
    tape: BoundedTranscript,
    slots: OriginalSlots,
    geometry: CompactGeometry,
) -> Result<RecursionProofRecord, String> {
    tape.challenger.check_recording().map_err(|e| format!("{e:?}"))?;
    let roles: Vec<usize> = batches
        .iter()
        .enumerate()
        .map(|(i, b)| slots.slot(b.0, batches[..i].iter().filter(|x| x.0 == b.0).count()))
        .collect();
    let fact = |schema, send, proof, values: Vec<V>| {
        bind_when(schema, send, enabled, core::iter::once(n(proof)).chain(values));
    };
    (enabled * (enabled - V::one())).assert_zero();
    let present = if tape.materializes() { opening.is_some() } else { !enabled.value().is_zero() };
    (enabled - private(EF::from_bool(present))).assert_zero();

    let id_base =
        batches.iter().flat_map(|b| b.1).next().ok_or("empty Compact registry")?.1 / 128 * 128;
    let actual_height = point_length.enabled.iter().filter(|v| !v.value().is_zero()).count();
    let mut native_batches = Vec::new();
    let mut claim_maps = Vec::new();
    let mut batch_values = Vec::new();
    let mut count = V::zero();
    let mut claims = V::zero();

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
        let mut ordered: Vec<(usize, usize)> = sources
            .iter()
            .enumerate()
            .filter(|(_, s)| !s.active.value().is_zero())
            .map(|(i, s)| (literal(s.position), i))
            .collect();
        ordered.sort_unstable();
        for (position, (actual, i)) in ordered.into_iter().enumerate() {
            if position != actual {
                return Err("bounded Compact source positions".into());
            }
            let source = &sources[i];
            let (name, static_id) = &registry[i];
            let h = source.height.enabled.iter().filter(|v| !v.value().is_zero()).count();
            let claim = claim_for(selection, i, source);
            native_sources.push(OriginalSource {
                name: name.clone(),
                static_id: *static_id,
                dimensions: Dimensions {
                    height: 1 << h,
                    width: claim.width(source) * coeff_width(kind),
                },
            });
            if !claim.active.value().is_zero() {
                if literal(claim.position) != map.len() {
                    return Err("bounded Compact Prep claim order".into());
                }
                map.push((position, literal(claim.chip)));
                values.push(claim.opened(source)?);
            }
        }
        if !native_sources.is_empty() {
            native_batches.push((role, kind, native_sources));
            batch_values.push(values);
            claim_maps.push(map);
        }
    }

    let source_count: V = batches.iter().flat_map(|b| b.3).map(|s| s.active).sum();
    (source_count * private(source_count.value().try_inverse().unwrap_or(EF::zero())) - enabled)
        .assert_zero();

    let (record, info) = if let Some(opening) = opening {
        let dirs: Vec<(usize, PairedBatchKind, &[OriginalSource])> =
            native_batches.iter().map(|(slot, kind, s)| (*slot, *kind, s.as_slice())).collect();
        let record = materialize_batches(
            proof_id,
            class,
            &dirs,
            &claim_maps,
            &point[..actual_height],
            &batch_values,
            opening,
            tape.challenger,
            slots,
            geometry,
        )?;
        let info = prelude::info(&record, record.whir.compact.as_ref().unwrap());
        (record, info)
    } else {
        (RecursionProofRecord { proof_idx: proof_id, ..Default::default() }, [F::zero(); 11])
    };

    let info_vars: Vec<V> = info
        .into_iter()
        .enumerate()
        .map(|(i, lit)| match i {
            0 => point_length.length,
            2 => count,
            3 => V::zero(),
            6 => claims,
            7 => tape.cursor,
            8..=10 => V::zero(),
            _ => private(EF::from_base(lit)),
        })
        .collect();
    unsigned(enabled * (n(COMPACT_BATCH_BLOCKS) - info_vars[5]), 17);
    fact(CORE_LAYOUT_INFO_SCHEMA, false, proof_id, info_vars);
    fact(
        PROOF_SHAPE_SUMMARY_SCHEMA,
        true,
        proof_id,
        vec![point_length.length, count, n(18), n(id_base)],
    );
    for (i, &coord) in point.iter().enumerate() {
        bind_whole(
            BATCH_OPENING_POINT_SCHEMA,
            true,
            enabled * point_length.enabled[i],
            [n(proof_id), n(i)],
            coord,
        );
    }

    let mut cursor = V::zero();
    let mut next = batches.iter().zip(roles).peekable();
    for role in 0..slots.count() {
        let bridge_empty = |present: V, cursor: V| {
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
            bridge_empty(V::zero(), cursor);
            continue;
        }
        let (&(kind, registry, root, sources, selection), _) = next.next().unwrap();
        let src_count: V = sources.iter().map(|s| s.active).sum();
        let present = V::one() - sources.iter().map(|s| V::one() - s.active).product::<V>();
        bridge_empty(present, cursor);
        cursor += sources
            .iter()
            .enumerate()
            .map(|(i, s)| {
                let cl = claim_for(selection, i, s);
                cl.active * n(cl.width(s))
            })
            .sum::<V>();
        bind_when(
            MERKLE_COMMITMENT_ROOT_SCHEMA,
            true,
            enabled * present,
            [n(proof_id), n(role)].into_iter().chain(root.iter().copied()),
        );
        for (i, ((_name, static_id), source)) in registry.iter().zip(sources).enumerate() {
            let claim = claim_for(selection, i, source);
            let width = claim.width(source);
            let bind_local = |schema, send, selected: V, values: Vec<V>| {
                bind_when(
                    schema,
                    send,
                    enabled * selected,
                    core::iter::once(n(proof_id)).chain(values),
                );
            };
            bind_local(
                PROOF_SHAPE_BATCH_DIM_SCHEMA,
                true,
                claim.active,
                vec![
                    n(role),
                    claim.position,
                    claim.chip,
                    n(*static_id),
                    n(width * coeff_width(kind)),
                    source.height.length,
                ],
            );
            // `OriginalSlots::Native` (`CoreSourceAir<NATIVE_BATCHES, 2>`) uses
            // `COMPOSITE_PREP_SOURCE_SCHEMA` uniformly across Prep, Main, and Auxiliary slots.
            bind_local(
                COMPOSITE_PREP_SOURCE_SCHEMA,
                true,
                source.active,
                vec![
                    n(role),
                    source.position,
                    source.height.length,
                    n(width),
                    src_count,
                    claim.active,
                    claim.position,
                    n(*static_id),
                ],
            );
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

    Ok(record)
}

#[allow(clippy::too_many_arguments)]
fn materialize_batches(
    proof_id: usize,
    class: ConfigClass,
    batches: &[(usize, PairedBatchKind, &[OriginalSource])],
    claims: &[Vec<(usize, usize)>],
    point: &[V],
    values: &[Vec<Vec<EF>>],
    opening: Arc<ChildOpeningProof>,
    mut challenger: RecordingBlakeChallenger,
    slots: OriginalSlots,
    geometry: CompactGeometry,
) -> Result<RecursionProofRecord, String> {
    let layouts: Vec<PairedBatchLayout> = batches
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
    challenger.check_recording().map_err(|e| format!("{e:?}"))?;
    let cursor = challenger.record().events.len();
    produce_compact_transcript(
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
        transcript: challenger.into_record().map_err(|e| format!("{e:?}"))?,
        ..Default::default()
    };
    let main: Vec<&OriginalSource> =
        batches.iter().filter(|b| b.1 == PairedBatchKind::Main).flat_map(|b| b.2).collect();
    record.proof_shape.chips = main
        .iter()
        .map(|s| RecursionProofShapeChip {
            static_chip_id: s.static_id,
            stable_air_id: stable_air_id(&s.name),
        })
        .collect();
    let slot_ids: Vec<usize> = (0..inventory.layouts.len()).map(|i| inventory.slot(i)).collect();
    let publications: Vec<RecursionWhirOpenedEvalPublication> = values
        .iter()
        .enumerate()
        .flat_map(|(batch, vals)| {
            let batch_id = slot_ids[batch];
            vals.iter().enumerate().flat_map(move |(source, v)| {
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

    materialize_compact_record(
        &mut record,
        cfg.num_queries,
        physical_height + cfg.log_blowup,
        cfg.log_blowup,
        cursor,
        inventory,
        &opening,
        point.iter().map(|v| v.value()).collect(),
        values,
        publications,
    )
    .map_err(|e| format!("PQ Compact witness {proof_id}: {e:?}"))?;

    Ok(record)
}

#[allow(clippy::too_many_arguments)]
fn produce_compact_transcript(
    challenger: &mut (impl FieldChallenger<F> + CanObserve<ByteDigest>),
    inventory: &CompactInventory,
    values: &[Vec<Vec<EF>>],
    proof: &ChildOpeningProof,
    num_queries: usize,
    log_blowup: usize,
    grinding_bits_batching: usize,
    grinding_bits_folding: usize,
    grinding_bits_query: usize,
) -> Result<(), String> {
    let events = inventory.transcript(num_queries);
    admit_compact_proof(proof, inventory, num_queries)
        .map_err(|e| format!("Compact PCS shape: {e:?}"))?;
    for batch in values {
        for source in batch {
            for &value in source {
                challenger.observe_ext_element(value);
            }
        }
    }
    challenger.observe(proof.grinding_batching_witness[0]);
    challenger.observe(proof.grinding_batching_witness[1]);
    let _ = challenger.sample_bits(grinding_bits_batching);
    for _ in 0..inventory.layouts[0].geometry().prefix_bits() + COMPACT_BATCH_EQ_BITS {
        let _: EF = challenger.sample_ext_element();
    }
    let mut round = 0;
    for (root, event) in proof.iopp_oracles.iter().zip(&events.roots) {
        challenger.observe(*root);
        for _ in 0..event.folding_bits {
            for &c in &proof.sumcheck_transcript.uni_polys[round].coeffs {
                challenger.observe_ext_element(c);
            }
            if grinding_bits_folding != 0 {
                challenger.observe(proof.compact_folding_witnesses[2 * round]);
                challenger.observe(proof.compact_folding_witnesses[2 * round + 1]);
                let bits = pcs::whir::paired::compact_folding_pow_bits(
                    grinding_bits_folding,
                    inventory.physical_height - round,
                );
                let _ = challenger.sample_bits(bits);
            }
            let _: EF = challenger.sample_ext_element();
            round += 1;
        }
    }
    for &value in &proof.final_poly {
        challenger.observe_ext_element(value);
    }
    for poly in &proof.sumcheck_transcript.uni_polys[round..] {
        for &c in &poly.coeffs {
            challenger.observe_ext_element(c);
        }
        let _: EF = challenger.sample_ext_element();
    }
    challenger.observe(proof.grinding_query_witness[0]);
    challenger.observe(proof.grinding_query_witness[1]);
    let _ = challenger.sample_bits(grinding_bits_query);
    for _ in 0..num_queries {
        let _ = challenger.sample_bits(inventory.physical_height + log_blowup);
    }
    Ok(())
}

fn admit_compact_proof(
    proof: &ChildOpeningProof,
    inventory: &CompactInventory,
    queries: usize,
) -> Result<(), String> {
    let invalid = |relation: &str| format!("invalid compact proof: {relation}");
    let events = inventory.transcript(queries);
    let input = proof
        .query_openings
        .pruned
        .as_ref()
        .ok_or_else(|| invalid("compact input multiproof missing"))?;
    let iopp =
        proof.iopp_pruned.as_ref().ok_or_else(|| invalid("compact IOPP multiproof missing"))?;
    if proof.stack_log_height.is_some()
        || proof.stacking_reduction.is_some()
        || proof.round_iopp.is_some()
        || !proof.ood_values.is_empty()
        || proof.iopp_oracles.len() != events.roots.len()
        || proof.final_poly.len() != events.terminal_len
        || proof.sumcheck_transcript.uni_polys.len() != inventory.physical_height
        || proof.sumcheck_transcript.uni_polys.iter().any(|p| p.coeffs.len() != 3)
        || proof.grinding_batching_witness.len() != 2
        || proof.compact_folding_witnesses.len()
            != 2 * events.rounds.iter().filter(|r| r.pow_offset.is_some()).count()
        || proof.grinding_query_witness.len() != 2
        || input.round_pruned.len() != inventory.layouts.len()
        || input.round_opened_values.len() != inventory.layouts.len()
        || input.query_to_unique_slot.len() != inventory.layouts.len()
        || input.query_to_unique_slot.iter().any(|s| s.len() != queries)
        || iopp.round_pruned_proofs.len() != events.roots.len()
        || iopp.round_opened_values.len() != events.roots.len()
        || iopp.query_to_unique_slot.len() != events.roots.len()
        || iopp.query_to_unique_slot.iter().any(|s| s.len() != queries)
    {
        return Err(invalid("compact PCS containers/schedule"));
    }
    Ok(())
}

fn expect_transcript_event(
    events: &[RecursionTranscriptEvent],
    tidx: usize,
    kind: RecursionTranscriptEventKind,
) -> Result<F, String> {
    let event = events.get(tidx).ok_or_else(|| format!("missing transcript event {tidx}"))?;
    if event.kind() != kind {
        return Err(format!(
            "transcript event {tidx} kind mismatch: expected {kind:?}, got {:?}",
            event.kind()
        ));
    }
    Ok(event.value())
}

fn read_ext_events(
    events: &[RecursionTranscriptEvent],
    tidx: usize,
    kind: RecursionTranscriptEventKind,
) -> Result<[F; D_EF], String> {
    let mut values = [F::zero(); D_EF];
    for (idx, value) in values.iter_mut().enumerate() {
        *value = expect_transcript_event(events, tidx + idx, kind)?;
    }
    Ok(values)
}

fn exact_slots(indices: &[usize], embedded: &[u32], slots: &[u32]) -> Result<(), String> {
    let mut unique = indices.to_vec();
    unique.sort_unstable();
    unique.dedup();
    if unique.iter().copied().ne(embedded.iter().map(|&i| i as usize))
        || slots.len() != indices.len()
        || indices
            .iter()
            .zip(slots)
            .any(|(i, &slot)| unique.binary_search(i).unwrap() != slot as usize)
    {
        return Err("transcript query slots/indices mismatch".into());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn materialize_compact_record(
    p: &mut RecursionProofRecord,
    num_queries: usize,
    query_bits: usize,
    log_blowup: usize,
    transcript_start: usize,
    inventory: CompactInventory,
    proof: &ChildOpeningProof,
    air_point: Vec<EF>,
    values: &[Vec<Vec<EF>>],
    opened_eval_demands: Vec<RecursionWhirOpenedEvalPublication>,
) -> Result<(), String> {
    use RecursionTranscriptEventKind as Kind;
    let proof_idx = p.proof_idx;
    admit_compact_proof(proof, &inventory, num_queries)?;
    let events = &p.transcript.events;
    let schedule: CompactTranscriptLayout = inventory.transcript(num_queries);
    let base = transcript_start;
    let rho: Vec<EF> = (0..inventory.layouts[0].geometry().prefix_bits())
        .map(|i| {
            read_ext_events(events, base + schedule.preparation.rho_offset + 5 * i, Kind::Field)
                .map(|limbs| EF::from_base_slice(&limbs))
        })
        .collect::<Result<_, _>>()?;
    let batch_point: Vec<EF> = (0..COMPACT_BATCH_EQ_BITS)
        .map(|i| {
            read_ext_events(events, base + schedule.preparation.batch_offset + 5 * i, Kind::Field)
                .map(|limbs| EF::from_base_slice(&limbs))
        })
        .collect::<Result<_, _>>()?;
    let mut preparation = pcs::whir::paired::paired_preparation_witness::<F, EF>(
        &MlOpeningContext {
            layouts: inventory.layouts.clone(),
            active_sources: inventory.active_sources.clone(),
        },
        &inventory.layouts.iter().map(|l| l.source_dimensions()).collect::<Vec<_>>(),
        &air_point,
        values,
        rho,
        batch_point,
    )
    .map_err(|_| "Core preparation witness".to_owned())?;

    let messages = CoreMessages {
        polynomials: proof
            .sumcheck_transcript
            .uni_polys
            .iter()
            .map(|p| p.coeffs.as_slice().try_into().unwrap())
            .collect(),
        roots: proof.iopp_oracles.iter().map(|root| digest_limbs(root.as_ref())).collect(),
        batching_pow: proof.grinding_batching_witness.as_slice().try_into().unwrap(),
        folding_pow: proof
            .compact_folding_witnesses
            .chunks_exact(2)
            .map(|pair| [pair[0], pair[1]])
            .collect(),
        query_pow: proof.grinding_query_witness.as_slice().try_into().unwrap(),
    };
    let challenges: Vec<EF> = schedule
        .rounds
        .iter()
        .map(|r| {
            read_ext_events(events, base + r.challenge_offset, Kind::Field)
                .map(|limbs| EF::from_base_slice(&limbs))
        })
        .collect::<Result<_, _>>()?;
    let queries: Vec<usize> = (0..num_queries)
        .map(|q| {
            expect_transcript_event(
                events,
                base + schedule.queries_offset + q,
                Kind::Bits(query_bits as u8),
            )
            .map(|v| v.as_canonical_u32() as usize)
        })
        .collect::<Result<_, _>>()?;

    let physical = inventory.physical_dimensions(log_blowup);
    let input = proof.query_openings.pruned.as_ref().unwrap();
    let iopp = proof.iopp_pruned.as_ref().unwrap();

    let input_parts: Vec<_> = physical
        .par_iter()
        .enumerate()
        .map(|(batch, dimensions)| {
            let depth = dimensions.iter().map(|d| d.height.ilog2() as usize).max().unwrap();
            let indices: Vec<usize> = queries.iter().map(|&q| q >> (query_bits - depth)).collect();
            let pruned = &input.round_pruned[batch];
            exact_slots(&indices, &pruned.sorted_indices, &input.query_to_unique_slot[batch])?;
            let slot = inventory.slot(batch);
            let (rows, merges) = compact_merkle_rows(
                proof_idx,
                slot,
                slot,
                dimensions,
                &pruned.sorted_indices,
                &pruned.siblings,
                &pruned.layer_widths,
                &input.round_opened_values[batch],
            )?;
            Ok::<_, String>((rows, merges, Vec::new()))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let group_parts: Vec<_> = schedule
        .roots
        .par_iter()
        .enumerate()
        .map(|(group, root)| {
            let consumed = root.first_round;
            let row_height = inventory.physical_height + log_blowup - consumed - root.folding_bits;
            let indices: Vec<usize> =
                queries.iter().map(|&q| q >> (consumed + root.folding_bits)).collect();
            let pruned = &iopp.round_pruned_proofs[group];
            exact_slots(&indices, &pruned.sorted_indices, &iopp.query_to_unique_slot[group])?;
            let opened = &iopp.round_opened_values[group];
            if opened.iter().any(|r| r.len() != 1 || r[0].len() != 1 << root.folding_bits) {
                return Err("grouped authenticated row width".to_owned());
            }
            let base_rows: Vec<Vec<Vec<F>>> = opened
                .iter()
                .map(|row| {
                    vec![row[0].iter().flat_map(|v| v.as_base_slice().iter().copied()).collect()]
                })
                .collect();
            let (rows, merges) = compact_merkle_rows(
                proof_idx,
                group + inventory.iopp_base(),
                group + inventory.iopp_base(),
                &[Dimensions { width: 5 << root.folding_bits, height: 1 << row_height }],
                &pruned.sorted_indices,
                &pruned.siblings,
                &pruned.layer_widths,
                &base_rows,
            )?;
            let mut grouped_rows = Vec::with_capacity(opened.len());
            for (slot, (&index, row)) in pruned.sorted_indices.iter().zip(opened).enumerate() {
                let vals = &row[0];
                grouped_rows.push(CoreGroupedRow::new(
                    group,
                    index as usize,
                    row_height,
                    vals.clone(),
                    &challenges[consumed..consumed + root.folding_bits],
                    iopp.query_to_unique_slot[group].iter().enumerate().filter_map(
                        |(q, &q_slot)| {
                            (q_slot as usize == slot)
                                .then_some((queries[q] >> consumed) & (vals.len() - 1))
                        },
                    ),
                ));
            }
            Ok((rows, merges, grouped_rows))
        })
        .collect::<Result<Vec<_>, _>>()?;

    let mut all_rows = Vec::new();
    let mut all_merges = Vec::new();
    let mut grouped_rows = Vec::new();
    for (rows, merges, groups) in input_parts.into_iter().chain(group_parts) {
        all_rows.extend(rows);
        all_merges.extend(merges);
        grouped_rows.extend(groups);
    }
    p.merkle_path.install_rows(all_rows, all_merges);

    let consumed = schedule.roots.last().map_or(0, |r| r.first_round + r.folding_bits);
    let terminal = WhirTerminal::new(&proof.final_poly, &challenges[consumed..]);

    let mut pool_rows = Vec::new();
    let mut row_by_key = BTreeMap::new();
    let mut weighted = Vec::new();
    for (batch, layout) in inventory.layouts.iter().enumerate() {
        let depth = physical[batch].iter().map(|d| d.height.ilog2() as usize).max().unwrap();
        for (slot, &tall_index) in input.round_pruned[batch].sorted_indices.iter().enumerate() {
            for (matrix, pool) in layout.pools().iter().enumerate() {
                let n = pool.physical_log_height;
                let index = (tall_index as usize) >> (depth - n - log_blowup);
                if row_by_key.contains_key(&(batch, matrix, index)) {
                    continue;
                }
                let vals = &input.round_opened_values[batch][slot][matrix];
                let coeffs = &preparation.coefficients[&n]
                    .iter()
                    .find(|((b, m), _)| *b == batch && *m == matrix)
                    .unwrap()
                    .1;
                let value = if layout.kind() == PairedBatchKind::P {
                    vals.chunks_exact(5)
                        .zip(coeffs)
                        .map(|(limbs, &q)| EF::from_base_fn(|i| limbs[i]) * q)
                        .sum::<EF>()
                } else {
                    vals.iter().zip(coeffs).map(|(&v, &q)| EF::from_base(v) * q).sum::<EF>()
                };
                row_by_key.insert((batch, matrix, index), pool_rows.len());
                pool_rows.push(CoreInputPoolRow {
                    batch: inventory.slot(batch),
                    matrix,
                    index,
                    log_height: n,
                    values: vals.clone(),
                });
                weighted.push(value);
            }
        }
    }

    let input_values: Vec<EF> = queries
        .iter()
        .map(|&query| {
            let mut value = EF::zero();
            for (batch, layout) in inventory.layouts.iter().enumerate() {
                for (matrix, pool) in layout.pools().iter().enumerate() {
                    let index = query >> (inventory.physical_height - pool.physical_log_height);
                    value += weighted[row_by_key[&(batch, matrix, index)]];
                }
            }
            value
        })
        .collect();

    let mut twiddle_mults = vec![[0u32; 3]; 256];
    for group in &grouped_rows {
        let s = group.values.len().ilog2() as usize;
        let e = twiddle_exponent(group.index, group.row_height, s, 0);
        for table in 0..3 {
            twiddle_mults[(e >> (8 * table)) & 255][table] += 1;
        }
    }
    p.whir.twiddle_mults = twiddle_mults;

    for block in &mut preparation.blocks {
        block.batch_idx = inventory.slot(block.batch_idx);
    }
    for obs in &mut preparation.observations {
        obs.batch_idx = inventory.slot(obs.batch_idx);
    }
    for coeffs in preparation.coefficients.values_mut() {
        for ((batch, _), _) in coeffs {
            *batch = inventory.slot(*batch);
        }
    }

    p.whir.compact = Some(CompactRecord {
        inventory,
        original_point: air_point,
        claims_tidx: base,
        preparation,
        messages,
        challenges,
        opened_eval_demands,
        queries,
        pool_rows,
        input_values,
        grouped_rows,
        terminal,
    });
    Ok(())
}

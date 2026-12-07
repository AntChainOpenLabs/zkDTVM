use std::cmp::Reverse;

use crate::ir::symbolic::SymbolicAirBuilder;
use hashbrown::HashMap;
use p3_air::BaseAir;
use p3_field::Field;
use p3_matrix::{compressed::CompressedMatrix, dense::RowMajorMatrix};
use p3_maybe_rayon::prelude::*;
use pcs::whir::mlpcs::MlPCS;
use prover_core::{
    engine::keys::{ProvingKey, SetupMetadata, VerifyingKey},
    ir::air::{AirSchema, NativeAir, QuinticExtendable},
    protocol::traits::ProofProtocol,
    Challenge, Val,
};

#[derive(Clone)]
pub struct Chip<A, F: Field + QuinticExtendable> {
    pub air: A,
    compiled: std::sync::Arc<CompiledAir<F>>,
    /// Maximum constraint degree, including the configured degree floor.
    pub degree: usize,
    perm_width: usize,
}

pub struct CompiledAir<F: Field + QuinticExtendable> {
    symbolic: SymbolicAirBuilder<F>,
    program: std::sync::OnceLock<crate::ir::program::Program<F::EF>>,
}

impl<F: Field + QuinticExtendable> CompiledAir<F> {
    pub fn new<A: NativeAir<SymbolicAirBuilder<F>> + AirSchema<F>>(air: &A, scoped: bool) -> Self {
        Self {
            symbolic: SymbolicAirBuilder::build(air, scoped),
            program: std::sync::OnceLock::new(),
        }
    }
}

impl<A, F: Field + QuinticExtendable> Chip<A, F> {
    pub fn new_terminal(air: A) -> Self
    where
        A: NativeAir<SymbolicAirBuilder<F>> + AirSchema<F>,
    {
        let compiled = std::sync::Arc::new(CompiledAir::new(&air, false));
        Self::from_compiled(air, compiled, None)
    }

    pub fn from_compiled(
        air: A,
        compiled: std::sync::Arc<CompiledAir<F>>,
        recursive_degree_floor: Option<usize>,
    ) -> Self {
        let symbolic = &compiled.symbolic;
        let gate_degree = symbolic.get_max_degree();
        let (degree, perm_width) = if let Some(min_degree) = recursive_degree_floor {
            let degree = gate_degree
                .max(if symbolic.lookup_infos.is_empty() { 0 } else { 3 })
                .max(min_degree);
            let batch = degree - 1;
            (degree, symbolic.lookup_infos.len().div_ceil(batch))
        } else {
            (gate_degree, 0)
        };
        Self { air, compiled, degree, perm_width }
    }

    pub fn symbolic_builder(&self) -> &SymbolicAirBuilder<F> {
        &self.compiled.symbolic
    }

    pub fn terminal_program(&self) -> &crate::ir::program::Program<F::EF>
    where
        A: AirSchema<F>,
    {
        self.compiled.program.get_or_init(|| {
            let mut program = crate::ir::program::compile(self.symbolic_builder())
                .unwrap_or_else(|error| panic!("trusted terminal AIR {}: {error}", self.name()));
            program.step_count = self.air.terminal_step_count();
            program.kernel_hints = self.air.kernel_hints();
            program
        })
    }
    #[inline]
    pub fn beta_power_count(&self) -> usize {
        self.symbolic_builder().beta_powers.len()
    }

    pub fn num_lookup(&self) -> usize {
        self.symbolic_builder().lookup_infos.len()
    }

    pub fn perm_width(&self) -> usize {
        self.perm_width
    }
}

impl<A, F: Field + QuinticExtendable> BaseAir<F> for Chip<A, F>
where
    A: BaseAir<F>,
{
    fn width(&self) -> usize {
        self.air.width()
    }

    fn preprocessed_trace(&self) -> Option<RowMajorMatrix<F>> {
        panic!("Chip should not use the `BaseAir` method, but the `AirSchema` method.")
    }
}

impl<A: AirSchema<F>, F: Field + QuinticExtendable> AirSchema<F> for Chip<A, F> {
    fn identity(&self) -> crate::ir::air::ChipIdentity {
        self.air.identity()
    }

    fn max_trace_log_height(&self) -> usize {
        self.air.max_trace_log_height()
    }

    fn terminal_step_count(&self) -> Option<(usize, Vec<usize>)> {
        self.air.terminal_step_count()
    }

    fn kernel_hints(&self) -> crate::ir::program::KernelHints {
        self.air.kernel_hints()
    }

    fn native_lookup_keys(&self) -> bool {
        self.air.native_lookup_keys()
    }

    fn allows_weighted_member_send(&self) -> bool {
        self.air.allows_weighted_member_send()
    }

    fn padding_row(&self) -> Vec<F> {
        self.air.padding_row()
    }

    fn preprocessed_width(&self) -> usize {
        <A as AirSchema<F>>::preprocessed_width(&self.air)
    }

    fn external_preprocessed(&self) -> bool {
        self.air.external_preprocessed()
    }
}

pub struct PrepSource<'a, F> {
    pub identity: crate::ir::air::ChipIdentity,
    pub dimensions: p3_matrix::Dimensions,
    pub generate: Box<dyn FnOnce() -> CompressedMatrix<F> + Send + 'a>,
}

pub struct AirSet<S: ProofProtocol, A: AirSchema<Val>>
where
    Val: QuinticExtendable,
{
    pub config: S,
    pub chips: Vec<Chip<A, Val>>,
    pub num_pv_elts: usize,
    pub working_set: Option<std::sync::Arc<crate::engine::working_set::WorkingSet>>,
    host_storage: Option<std::sync::Arc<dyn Send + Sync>>,
    chip_index: std::sync::OnceLock<Option<HashMap<u32, usize>>>,
}

impl<S: ProofProtocol, A: AirSchema<Val>> AirSet<S, A>
where
    Val: QuinticExtendable,
{
    pub const fn new(config: S, chips: Vec<Chip<A, Val>>, num_pv_elts: usize) -> Self {
        Self {
            config,
            chips,
            num_pv_elts,
            host_storage: None,
            working_set: None,
            chip_index: std::sync::OnceLock::new(),
        }
    }
}

impl<S: ProofProtocol, A: AirSchema<Val>> AirSet<S, A>
where
    Val: QuinticExtendable,
{
    pub fn set_working_set(
        &mut self,
        budget: Option<std::sync::Arc<crate::engine::working_set::WorkingSet>>,
    ) -> Result<(), String> {
        if let Some(budget) = &budget {
            if let Some(bank) = budget.cpu_dft() {
                self.config.share_cpu_twiddles(bank);
            }
            assert!(self.host_storage.is_none());
            self.host_storage = Some(std::sync::Arc::new(
                budget.reserve(self.host_storage_bytes(), "machine metadata")?,
            ));
        }
        self.working_set = budget;
        Ok(())
    }
    pub fn reserve_native(
        &self,
        names: &[String],
        heights: &[usize],
        key: &ProvingKey<S>,
        external_preprocessing: &[p3_matrix::Dimensions],
        late: impl Fn(&str) -> bool,
        bounded_host: bool,
    ) -> Result<Option<crate::engine::working_set::NativeAllocation>, String> {
        let Some(budget) = &self.working_set else { return Ok(None) };
        let mut source_inventory = crate::engine::working_set::PhaseInventory::default();
        let mut wide = Vec::new();
        let mut interface = Vec::new();
        let mut auxiliary = Vec::new();
        let mut sources = names.iter().zip(heights).collect::<Vec<_>>();
        sources.sort_unstable_by_key(|&(name, height)| (std::cmp::Reverse(*height), name));
        for (name, &height) in sources {
            let chip =
                self.chips.iter().find(|c| c.name() == *name).ok_or("native workspace source")?;
            let program = chip.terminal_program();
            let rows = 1usize << height;
            let work = crate::engine::working_set::SourceWork::new::<Val, _>(program);
            work.add::<Val, Challenge>(&mut source_inventory, rows);
            auxiliary.extend(work.auxiliary_dimensions(rows));
            let dimensions = p3_matrix::Dimensions { width: program.main_width, height: rows };
            if late(name) {
                interface.push(dimensions);
            } else {
                wide.push(dimensions);
            }
        }
        let mut prep = key
            .traces
            .iter()
            .map(|m| p3_matrix::Dimensions { width: m.main.width, height: m.total_height })
            .collect::<Vec<_>>();
        let mut inventory = key
            .chip_ordering
            .iter()
            .map(|(name, &index)| (index, (name.clone(), prep[index])))
            .collect::<Vec<_>>();
        inventory.sort_by_key(|&(index, _)| index);
        crate::engine::fixed::directory(
            &inventory.into_iter().map(|(_, s)| s).collect::<Vec<_>>(),
        )?
        .ok_or("native workspace fixed P inventory")?;
        prep.extend_from_slice(external_preprocessing);
        let memory = crate::engine::working_set::native_memory(
            self.config.pcs(),
            &wide,
            &interface,
            &prep,
            &auxiliary,
            external_preprocessing,
            source_inventory.row_scratch(),
            Some(source_inventory),
        )?;
        tracing::debug!("ZKDTVM_HART_ADMISSION {memory:?}");
        let (reserve_peak, retained) = if bounded_host {
            // On GPU backends, RS encoding and row sumchecks stream in VRAM.
            // Host credit only needs to cover packed Main raw storage, worst-case
            // parked authentication digests, staging headroom, and output proof bytes.
            use pcs::whir::{mlpcs::MlCommitOptions, MlPCS, PairedBatchKind};
            let main_dims = wide.iter().chain(&interface).copied().collect::<Vec<_>>();
            let raw_padded = main_dims
                .iter()
                .map(|d| d.width * (d.height + 2) * std::mem::size_of::<Val>())
                .sum::<usize>();
            let heap_bound = if main_dims.is_empty() {
                0
            } else {
                let work = self
                    .config
                    .pcs()
                    .cpu_batch_work(&main_dims, MlCommitOptions::paired(PairedBatchKind::Main))?;
                64 * work.writer_leaves.iter().map(|&(_, leaves)| leaves).max().unwrap_or(0)
            };
            let host_peak = raw_padded + heap_bound + (64 << 20) + memory.output;
            let host_retained = (interface
                .iter()
                .map(|d| d.width * (d.height + 2) * std::mem::size_of::<Val>())
                .sum::<usize>()
                + memory.output)
                .min(host_peak);
            (host_peak, host_retained)
        } else {
            let retained = interface.iter().map(|d| d.width * d.height * 4).sum::<usize>()
                + memory.f_live
                + memory.output;
            (memory.peak.max(memory.raw), retained)
        };
        let lease = std::sync::Arc::new(budget.reserve_finisher(reserve_peak, retained)?);
        Ok(Some(crate::engine::working_set::NativeAllocation {
            lease,
            early_bytes: memory.early,
            row_bytes: memory.raw
                + memory.a_live
                + memory.f_live
                + memory.row_fold.max(memory.opening)
                + (16 << 20),
            opening_bytes: memory.raw + memory.a_live + memory.f_live + memory.opening + (16 << 20),
            base_bytes: memory.raw + memory.a_live + memory.f_live + (16 << 20),
        }))
    }

    pub fn host_storage_bytes(&self) -> usize {
        self.chips
            .iter()
            .map(|chip| {
                let b = chip.symbolic_builder();
                let nodes = b.owned_nodes()
                    + b.preprocessed.capacity()
                    + b.main.capacity()
                    + b.public.capacity();
                nodes
                    .checked_mul(1024)
                    .and_then(|bytes| bytes.checked_add(65536))
                    .expect("machine metadata bound overflow")
            })
            .sum::<usize>()
    }

    /// Select machine chips named by `chip_ordering` and sort by its assigned indices.
    /// Unknown map names have no machine chip and are not yielded.
    pub fn shard_chips_ordered<'a>(
        &'a self,
        chip_ordering: &HashMap<crate::ir::air::ChipIdentity, usize>,
    ) -> impl Iterator<Item = &'a Chip<A, Val>> {
        let mut chips = self
            .chips
            .iter()
            .filter_map(|chip| chip_ordering.get(&chip.identity()).map(|&index| (index, chip)))
            .collect::<Vec<_>>();
        chips.sort_unstable_by_key(|&(index, _)| index);
        chips.into_iter().map(|(_, chip)| chip)
    }

    /// Returns the config of the machine.
    pub const fn config(&self) -> &S {
        &self.config
    }

    /// Return the machine's AIR chips.
    pub fn chips(&self) -> &[Chip<A, Val>] {
        &self.chips
    }

    pub(crate) fn chip_index(&self) -> Result<&HashMap<u32, usize>, &'static str> {
        self.chip_index
            .get_or_init(|| {
                let index = self
                    .chips
                    .iter()
                    .enumerate()
                    .map(|(i, chip)| (crate::ir::air::stable_air_id(&chip.name()), i))
                    .collect::<HashMap<_, _>>();
                (index.len() == self.chips.len()).then_some(index)
            })
            .as_ref()
            .ok_or("duplicate composite AIR identity")
    }

    /// Returns the number of public values elements.
    pub const fn num_pv_elts(&self) -> usize {
        self.num_pv_elts
    }
}

impl<S: ProofProtocol, A: AirSchema<Val>> AirSet<S, A>
where
    Val: QuinticExtendable,
{
    /// Admit complete named preprocessing dimensions without generating matrices or
    /// committing them. AirSet and program owners supply all non-payload facts.
    pub fn prepare_setup_metadata(
        &self,
        inventory: &[(crate::ir::air::ChipIdentity, p3_matrix::Dimensions)],
        pc_start: Val,
    ) -> Result<SetupMetadata, &'static str> {
        use crate::protocol::traits::PcsLayoutPolicy;
        let mut supplied = HashMap::new();
        for (index, (identity, dims)) in inventory.iter().enumerate() {
            if supplied.insert(identity, index).is_some() {
                return Err("duplicate preprocessing chip");
            }
            if dims.width == 0 || !dims.height.is_power_of_two() {
                return Err("preprocessing requires positive width and power-of-two height");
            }
        }
        for chip in self.chips() {
            let actual = supplied.get(&chip.identity()).map(|&i| inventory[i].1.width).unwrap_or(0);
            if actual != if chip.external_preprocessed() { 0 } else { chip.preprocessed_width() } {
                return Err("incomplete preprocessing inventory or incorrect width");
            }
        }
        if inventory
            .iter()
            .any(|(identity, _)| !self.chips().iter().any(|chip| chip.identity() == *identity))
        {
            return Err("preprocessing chip is not in the machine");
        }
        let mut permutation = (0..inventory.len()).collect::<Vec<_>>();
        permutation
            .sort_by_cached_key(|&i| (Reverse(inventory[i].1.height), inventory[i].0.name()));
        let chip_information =
            permutation.iter().map(|&i| inventory[i].clone()).collect::<Vec<_>>();
        let chip_ordering =
            chip_information.iter().enumerate().map(|(i, (name, _))| (name.clone(), i)).collect();
        let policy = self.config.pcs_layout_policy();
        let (prep_layout_digest, preprocessing_layout) = if policy == PcsLayoutPolicy::Compact {
            let main_perm = self
                .chips()
                .iter()
                .map(|chip| (BaseAir::<Val>::width(chip), chip.perm_width()))
                .collect::<Vec<_>>();
            let labels = chip_information
                .iter()
                .map(|(chip, dims)| (chip.name(), *dims))
                .collect::<Vec<_>>();
            self.config.validate_compact_inventory(&chip_information, &main_perm)?;
            let digest = crate::protocol::hash::digest_limbs(
                &crate::protocol::statement::prep_layout_digest(&labels)?,
            );
            let dimensions = chip_information.iter().map(|(_, d)| *d).collect::<Vec<_>>();
            let layout = pcs::whir::PairedBatchLayout::with_geometry(
                pcs::whir::PairedBatchKind::Preprocessed,
                &dimensions,
                S::compact_geometry(),
            )
            .map_err(|_| "invalid compact preprocessing layout")?;
            (Some(digest), Some(layout))
        } else {
            (None, None)
        };
        let preprocessed_pcs_stack_log_height = if policy == PcsLayoutPolicy::GenericStacked {
            let max_height = chip_information
                .iter()
                .filter(|(_, d)| d.width > 0)
                .map(|(_, d)| d.height.ilog2() as usize)
                .max();
            self.config.target_stack_log_height(max_height)
        } else {
            None
        };
        Ok(SetupMetadata {
            permutation,
            chip_information,
            chip_ordering,
            pc_start,
            prep_layout_digest,
            preprocessed_pcs_stack_log_height,
            preprocessing_layout,
        })
    }

    /// Commit the trusted stage's prep inventory at its explicit entry PC.
    pub fn setup(
        &self,
        pc_start: Val,
        sources: Vec<PrepSource<'_, Val>>,
    ) -> Result<(ProvingKey<S>, VerifyingKey<S>), String> {
        self.setup_keys(pc_start, sources, true)
            .map(|(pk, vk)| (pk.expect("retained proving key"), vk))
    }

    pub fn setup_verifier_key(
        &self,
        pc_start: Val,
        sources: Vec<PrepSource<'_, Val>>,
    ) -> Result<VerifyingKey<S>, String> {
        self.setup_keys(pc_start, sources, false).map(|(_, vk)| vk)
    }

    fn setup_keys(
        &self,
        pc_start: Val,
        sources: Vec<PrepSource<'_, Val>>,
        retain: bool,
    ) -> Result<(Option<ProvingKey<S>>, VerifyingKey<S>), String> {
        let inventory = sources
            .iter()
            .map(|source| (source.identity.clone(), source.dimensions))
            .collect::<Vec<_>>();
        let metadata = self.prepare_setup_metadata(&inventory, pc_start).map_err(str::to_owned)?;
        let options = self.config.batch_commit_options(
            pcs::whir::PairedBatchKind::Preprocessed,
            metadata.preprocessed_pcs_stack_log_height,
        );
        let dimensions = inventory.iter().map(|(_, dims)| *dims).collect::<Vec<_>>();
        let lease = self
            .working_set
            .as_ref()
            .map(|budget| -> Result<_, String> {
                let bytes = self
                    .config
                    .pcs()
                    .cpu_commit_memory_need(&dimensions, options)
                    .map_err(str::to_owned)?;
                budget
                    .reserve(bytes, "preprocessing")
                    .map(std::sync::Arc::new)
                    .map_err(|error| error.to_string())
            })
            .transpose()?;
        let payloads = sources
            .into_par_iter()
            .enumerate()
            .map(|(index, source)| {
                let trace = (source.generate)();
                if trace.dimensions() != source.dimensions {
                    return Err(format!("setup dimensions differ for {}", source.identity.name()));
                }
                Ok((inventory[index].0.clone(), trace))
            })
            .collect::<Result<Vec<_>, String>>()?;
        let traces = metadata
            .order_payloads(payloads)
            .into_iter()
            .map(|(name, trace)| {
                tracing::debug!(
                    "{:<40}: width = {:?}, total_height = {}, stored_height = {}",
                    name.name(),
                    trace.width(),
                    trace.total_height,
                    trace.stored_height()
                );
                crate::engine::backend::OriginalMatrix::new(trace)
            })
            .collect::<Vec<_>>();
        if !retain {
            let root = if traces.is_empty() {
                use p3_field::AbstractField;
                let marker = CompressedMatrix::from_full_matrix_no_padding(
                    p3_matrix::dense::RowMajorMatrix::new(vec![Val::zero()], 1),
                );
                self.config.pcs().commit(vec![&marker]).0
            } else {
                self.config.commit_preprocessing_root(
                    traces.iter().map(|trace| trace.as_ref()).collect(),
                    options,
                )
            };
            return Ok((None, metadata.verifying_key(root)));
        }
        let (commit, data) = tracing::info_span!("commit to preprocessed traces").in_scope(|| {
            let pcs = self.config.pcs();
            if traces.is_empty() {
                use p3_field::AbstractField;
                // The key binds an empty source inventory. Its commitment
                // field carries a fixed marker and has no opening batch.
                let marker = CompressedMatrix::from_full_matrix_no_padding(
                    p3_matrix::dense::RowMajorMatrix::new(vec![Val::zero()], 1),
                );
                pcs.commit(vec![&marker])
            } else {
                pcs.commit_with_options(
                    traces.iter().map(|trace| trace.as_ref()).collect(),
                    options,
                )
            }
        });
        if let Some(lease) = lease.as_ref() {
            let dimensions = metadata.chip_information.iter().map(|(_, d)| *d).collect::<Vec<_>>();
            let originals = traces
                .iter()
                .map(|t| {
                    let padding = match &t.padding_row {
                        p3_matrix::compressed::PaddingRow::General(v) => v.capacity(),
                        _ => 0,
                    };
                    (t.main.values.capacity() + t.cached_padding_row.capacity() + padding)
                        * std::mem::size_of::<Val>()
                })
                .sum::<usize>();
            lease.shrink(
                self.config
                    .pcs()
                    .retained_memory_need(&dimensions, options)
                    .map_err(str::to_owned)?
                    + originals,
            )?;
        }
        let vk = metadata.verifying_key(commit.clone());
        let pk = ProvingKey {
            host_allocation: lease,
            suite_identity: Default::default(),
            commit,
            data,
            traces,
            pc_start: metadata.pc_start,
            prep_layout_digest: metadata.prep_layout_digest,
            chip_ordering: metadata.chip_ordering,
            preprocessed_pcs_stack_log_height: metadata.preprocessed_pcs_stack_log_height,
        };
        Ok((Some(pk), vk))
    }
}

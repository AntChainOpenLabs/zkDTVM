//! Placement and storage of first-layer proof inputs.

use super::*;
use cuda_kernels::matrix::PackedBacking;

impl CoreBackend for Device {
    fn worker(&self, index: usize) -> &Self {
        match index {
            0 => self,
            1 => self.peer.as_deref().unwrap(),
            _ => unreachable!(),
        }
    }

    fn original_owner(&self, source: &BackendTrace<crate::device::CudaResident>) -> Option<usize> {
        let BackendTrace::Resident(row) = source else { return None };
        let matrix = Terminal::original(row);
        let PackedBacking::Device(allocation) = &matrix.backing else {
            return None;
        };
        Some(
            (0..self.worker_count())
                .find(|&rank| Some(self.worker(rank).session.device_id()) == allocation.device_id())
                .expect("CUDA original belongs to a worker"),
        )
    }

    fn original_portable(&self, original: &CudaOriginal) -> bool {
        !original.tree.merkle.has_device_storage()
            && original.compact().sources.iter().all(|source| match source {
                CompactSource::Packed(matrix) => matches!(&matrix.backing, PackedBacking::Host(_)),
                CompactSource::Compressed(_)
                | CompactSource::Host(_)
                | CompactSource::HostExt(_) => true,
                CompactSource::Device(_) => false,
            })
    }

    fn record_ram_events(&self, additional: usize) {
        self.live_ram_events.fetch_add(additional, Ordering::Relaxed);
    }

    fn set_native_cpu_group_width(&self, width: usize) {
        self.native_cpu_group_width.store(width, Ordering::Relaxed);
    }

    fn prefetch_originals(
        &self,
        originals: &mut [&mut CudaOriginal],
        headroom: usize,
    ) -> Result<bool, &'static str> {
        if originals.iter().any(|original| !original.prefetched.is_empty()) {
            return Ok(true);
        }
        let parked = |source: &CompactSource| match source {
            CompactSource::Packed(matrix) => match &matrix.backing {
                PackedBacking::Host(bytes @ PackedBytes::Parked(_)) => Some(bytes.clone()),
                _ => None,
            },
            _ => None,
        };
        let mut selected = Vec::new();
        for (index, original) in originals.iter().enumerate() {
            for (rank, source) in original.compact().sources.iter().enumerate() {
                if let Some(host) = parked(source) {
                    selected.push((index, rank, host));
                }
            }
        }
        if selected.is_empty() {
            return Ok(false);
        }
        let _scope = CudaDeviceScope::new(self.session.device_id())
            .map_err(|_| "CUDA Main prefetch device")?;
        let pool = self.session.pool();
        let capacity = pool.fast_available_bytes().map_err(|_| "CUDA Main prefetch capacity")?;
        let requested_bytes = selected.iter().map(|(_, _, host)| host.len()).sum::<usize>();
        // Reserve whole matrices in consumer order. Leave oversized entries on
        // the usual upload path, without blocking smaller ones later in the group.
        let reservation = self.reserve_prefetch(capacity / PREFETCH_SHARE, true, |limit| {
            let budget = limit.min(headroom);
            let mut remaining = budget;
            selected.retain(|(_, _, host)| {
                if host.len() > remaining {
                    return false;
                }
                remaining -= host.len();
                true
            });
            budget - remaining
        });
        if prover_core::diag_enabled() {
            let accepted = reservation.as_ref().map_or(0, |r| r.bytes);
            tracing::debug!(target: "zkdtvm::diagnostics",
                "ZKDTVM_CUDA_MAIN_PREFETCH_PLAN need={requested_bytes} accepted={accepted} free={capacity} headroom={headroom}");
        }
        let Some(reservation) = reservation else {
            return Ok(false);
        };
        let reserved_bytes = reservation.bytes;
        let reservation = Arc::new(reservation);
        let stream = self.session.transfer_stream();
        let defer = originals.len() > 1 && !self.role.in_pair();
        let mut prefetched = Vec::with_capacity(selected.len());
        for (index, rank, bytes) in selected {
            let allocation =
                DeviceAllocation::alloc_async_from_pool(bytes.len(), stream.clone(), pool)
                    .map_err(|_| "CUDA Main prefetch allocation")?;
            let upload = Upload {
                host: None,
                allocation,
                _reservation: reservation.clone(),
                recorded: false,
                source: Some((bytes, stream.clone(), pool.clone())),
            };
            prefetched.push((index, rank, Arc::new(Mutex::new(Some(upload)))));
        }
        let queued = defer
            && self.pending_main.queue.lock().unwrap().as_mut().is_some_and(|queue| {
                queue.extend(prefetched.iter().map(|(_, _, upload)| Arc::downgrade(upload)));
                true
            });
        for (index, rank, upload) in prefetched {
            if !queued {
                upload.lock().unwrap().as_mut().unwrap().submit("direct")?;
            }
            originals[index].prefetched.insert(rank, upload);
        }
        if prover_core::diag_enabled() {
            tracing::debug!(
                target: "zkdtvm::diagnostics",
                "ZKDTVM_CUDA_MAIN_PREFETCH bytes={reserved_bytes} free_before={capacity}",
            );
        }
        Ok(true)
    }

    fn resident_group_capacity(&self) -> Result<usize, &'static str> {
        self.run(|d| {
            if let Some(done) = self.park_completion.lock().unwrap().take() {
                done.synchronize().map_err(|_| "native Main park completion")?;
            }
            let capacity =
                d.pool.available_bytes().map_err(|_| "native group device capacity")?.min(d.bytes);
            Ok(if self.role.in_pair() { capacity } else { capacity - capacity / PREFETCH_SHARE })
        })
    }

    fn resident_group_row_bytes(
        &self,
        members: &[NativeGroupRows<'_, crate::device::CudaResident>],
        capacity: usize,
        tree_bytes: usize,
    ) -> Result<usize, &'static str> {
        crate::row_eval::basis::native_group_row_bytes(&self.gates, members, capacity, tree_bytes)
    }

    fn prepare_original_preprocessing(
        &mut self,
        matrices: &[prover_core::engine::backend::OriginalMatrix],
    ) -> Result<(), &'static str> {
        if let Some(peer) = &mut self.peer {
            peer.prepare_original_preprocessing(matrices)?;
        }
        let prepared = self.run(|d| {
            matrices
                .iter()
                .map(|matrix| {
                    let columns = crate::row_eval::basis::upload_compressed_col_major(&d, matrix)?;
                    Ok((matrix.id(), Arc::new(columns)))
                })
                .collect::<Result<PreparedPreprocessing, &'static str>>()
        })?;
        self.prepared = Some(Arc::new(prepared));
        Ok(())
    }

    fn uses_packed_originals(&self) -> bool {
        true
    }

    fn prepare_programs(
        &self,
        programs: &[(&prover_core::ir::program::Program<E>, bool)],
    ) -> Result<(), &'static str> {
        if let Some(peer) = &self.peer {
            peer.prepare_programs(programs)?;
        }
        let _scope = CudaDeviceScope::new(self.session.device_id())
            .map_err(|_| "select native CUDA preparation device")?;
        cuda_kernels::ntt_mle::ensure_ntt_set_up().map_err(|_| "CUDA NTT setup")?;
        self.gates.prepare(programs)
    }

    fn parked_bytes(
        &self,
        suite: &HartSuite,
        dims: &[p3_matrix::Dimensions],
        geometry: CompactGeometry,
    ) -> Result<usize, &'static str> {
        let layout = pcs::whir::PairedBatchLayout::with_geometry(
            pcs::whir::PairedBatchKind::Main,
            dims,
            geometry,
        )
        .map_err(|_| "native parked Compact layout")?;
        let height = layout
            .physical_dimensions()
            .iter()
            .map(|d| d.height)
            .max()
            .ok_or("native parked commitment has no rows")?;
        let encoded_log = height.ilog2() as usize + suite.pcs().config.fri.log_blowup;
        Ok(64 << encoded_log.saturating_sub(cuda_kernels::pcs_commit::COMPACT_PARK_BOTTOM_LAYERS))
    }

    fn commit_original_traces(
        &self,
        suite: &HartSuite,
        raw: &[BackendTrace<crate::device::CudaResident>],
        host: Option<&Arc<WorkingSet>>,
        usage: OriginalUse,
        native: Option<CompactGeometry>,
    ) -> Result<(ByteDigest, CudaOriginal), &'static str> {
        let storage = match usage {
            OriginalUse::DigestOnly => OriginalStorage::DigestOnly,
            OriginalUse::Late => OriginalStorage::Parked,
            OriginalUse::Early { workspace } => OriginalStorage::Early { workspace },
        };
        self.run_phase(host.is_some(), |d| {
            reduction::commit_original_sources(
                suite,
                compact_sources(&d, raw),
                host.unwrap_or(d.host),
                d.bytes,
                d.stream,
                d.companion,
                d.pool,
                storage,
                native,
            )
        })
    }

    fn park_original_traces(
        &self,
        raw: &mut [BackendTrace<crate::device::CudaResident>],
        original: &mut CudaOriginal,
        profile: Profile,
    ) -> Result<(), &'static str> {
        // Radix sort holds two generations of effects and their address keys.
        const SORT_EVENT_BYTES: usize =
            2 * (size_of::<rv64::witness::RamRecord>() + size_of::<u64>());

        if !raw.iter().any(|t| matches!(t, BackendTrace::Resident(_))) {
            return Ok(());
        }
        let staged = self.staged_ram_events.load(Ordering::Acquire);
        let sort_reserve = (1usize << 30)
            + self
                .live_ram_events
                .load(Ordering::Relaxed)
                .saturating_mul(SORT_EVENT_BYTES)
                .saturating_sub(staged.saturating_mul(size_of::<rv64::witness::RamRecord>()));
        // Keep most of the pool available for the simultaneous extension-field folds
        // of a shared group. Park originals while their transfer overlaps execution.
        // A height-23 CPU member holds its quarter-folded basis, inverse
        // columns and equality layers at the group peak. Leave shared space
        // for the P tree, the next fold and (on single GPU) Main prefetch.
        let width = self.native_cpu_group_width.load(Ordering::Relaxed);
        let cpu_rows = width * (3 << 30);
        let late_ram = self.role.in_pair() && profile == Profile::SortedRam;
        // A single GPU can retain another CPU packet while the row planner
        // still sizes each group from actual free memory. Keep the separate
        // prefetch margin, RAM sort floor and pair budgets intact.
        let single_cpu = !self.role.in_pair() && profile == Profile::Cpu && width == 5;
        let row_reserve = cpu_rows + if late_ram || single_cpu { 1 << 30 } else { 2 << 30 };
        let group_reserve = if !self.role.in_pair() {
            row_reserve + row_reserve / (PREFETCH_SHARE - 1)
        } else {
            row_reserve
        };
        let reserve = if self.ram_sort_pending.load(Ordering::Acquire) {
            group_reserve.max(sort_reserve)
        } else {
            group_reserve
        }
        .min(self.bytes);
        self.run_phase(true, |d| {
            let free = d.pool.available_bytes().map_err(|_| "CUDA pool availability")?;
            if free >= reserve {
                return Ok(());
            }
            use prover_core::engine::raw::{Packed, PackedBytes};
            // RAM replay and Main prefetch use the upload stream. Parking
            // reads the opposite PCIe direction and can overlap those copies.
            let transfer = self.session.download_stream();
            let committed = CudaEvent::new().map_err(|_| "CUDA native Main commit event")?;
            committed.record(d.stream).map_err(|_| "CUDA native Main commit completion")?;
            transfer.wait_event(&committed).map_err(|_| "CUDA native Main park dependency")?;
            let mut parked_bytes = 0usize;
            for (trace, source) in raw.iter_mut().zip(&mut original.tree.compact.as_mut().unwrap().sources) {
                // Retire only enough complete matrices to cover the shortfall.
                if !self.role.in_pair() && parked_bytes >= reserve - free {
                    break;
                }
                let BackendTrace::Resident(resident) = trace else { continue };
                let CompactSource::Packed(matrix) = source else { continue };
                // Program and Image packets can retain a separate trace handle.
                // Their device readers remain valid until that owner retires.
                if Arc::strong_count(resident) != 1 || Arc::strong_count(matrix) != 2 {
                    continue;
                }
                let PackedBacking::Device(dev) = &matrix.backing else { continue };
                let slot = self.main_park.checkout(dev.len())?;
                let download = Arc::new(unsafe { HostUpload::download(slot, dev, transfer, d.pool) }
                    .map_err(|_| "CUDA original host park")?);
                let bytes = PackedBytes::Parked(download.clone());
                parked_bytes += dev.len();
                let packed = Packed {
                    id: MatrixId::fresh(),
                    bytes: bytes.clone(),
                    widths: matrix.element_bytes.clone(),
                    offsets: matrix.offsets.clone(),
                    stored: matrix.rows,
                    height: matrix.total_height,
                    lease: None,
                    decode: prover_core::engine::raw::val_from_raw,
                };
                *trace = BackendTrace::Packed(Arc::new(packed));
                let Some(matrix) = Arc::get_mut(matrix) else {
                    download.wait().map_err(|_| "CUDA shared original park completion")?;
                    return Err("CUDA native Main retained another device owner");
                };
                let PackedBacking::Device(dev) = &mut matrix.backing else { unreachable!() };
                dev.rebind_drop_stream(transfer);
                dev.try_free_async(transfer).map_err(|_| "CUDA parked original device retirement")?;
                matrix.backing = PackedBacking::Host(bytes);
            }
            if parked_bytes != 0 {
                let done = CudaEvent::new().map_err(|_| "native Main park retirement event")?;
                done.record(transfer).map_err(|_| "native Main park retirement")?;
                *self.park_completion.lock().unwrap() = Some(done);
                if prover_core::diag_enabled() {
                    tracing::debug!(
                        target: "zkdtvm::diagnostics",
                        "ZKDTVM_CUDA_ORIGINAL_HOST_PARK bytes={parked_bytes} free_before={free} profile={profile:?}",
                    );
                }
            }
            Ok(())
        })
    }

    fn evaluate_columns(
        &self,
        raw: &CompressedMatrix<F>,
        point: &[E],
        columns: &[usize],
    ) -> Result<Vec<E>, &'static str> {
        self.run(|d| d.dot_selected(RowSources::new(raw, None), columns, false, point))
    }
}

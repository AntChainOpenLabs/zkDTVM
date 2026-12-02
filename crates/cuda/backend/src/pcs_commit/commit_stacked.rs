//! Commit stacked matrices in bounded column batches. Materialize each batch
//! from the original columns, encode it, and feed the BLAKE3 rows into
//! `MerkleTree::from_row_hasher`.

use std::sync::Arc;

use cuda_kernels::{
    cudart::{allocation::DeviceAllocation, memory_pool::CudaMemPool, stream::CudaStream},
    matrix::DeviceCompressedMatrixRef_,
    ops::stacking::StackedSourceCuda,
    pcs_commit::MerkleTree,
    KoalaBear,
};
use pcs::whir::whir_helpers::StackedBatchLayout;

impl crate::staged_backend::StackedMatrix<KoalaBear> {
    pub(crate) fn single_column_workspace(&self) -> Vec<usize> {
        use super::compact::OriginalColumn;
        if self.values.is_some() {
            return vec![0; self.layout.width];
        }
        let output = size_of::<KoalaBear>() << self.layout.log_height;
        let mut bytes = vec![output; self.layout.width];
        for source in &self.layout.sources {
            bytes[source.stacked_col] += size_of::<OriginalColumn>()
                + size_of::<StackedSourceCuda>()
                + self.originals[source.matrix_idx].single_column_upload_bytes(source.base_col);
        }
        bytes
    }

    pub fn from_originals(
        originals: Vec<super::compact::CompactSource>,
        log_height: usize,
        alignment: usize,
        log_blowup: usize,
    ) -> Result<Self, &'static str> {
        let dims =
            originals.iter().map(super::compact::CompactSource::dimensions).collect::<Vec<_>>();
        let layout = StackedBatchLayout::from_dimensions(&dims, log_height, alignment)
            .map_err(|_| "invalid canonical stacked sources")?;
        Ok(Self {
            values: None,
            originals,
            log_blowup,
            column_batch: 1,
            layout,
            branch: cuda_kernels::ntt_mle::NttBranch::FULL,
        })
    }

    /// A cache hit lends the original device columns to the complete consumer.
    pub fn with_columns<R>(
        &self,
        first: usize,
        count: usize,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
        consume: impl FnOnce(*const KoalaBear) -> Result<R, &'static str>,
    ) -> Result<R, &'static str> {
        let n = 1usize << self.layout.log_height;
        assert!(first + count <= self.layout.width);
        if let Some(cache) = &self.values {
            return consume(unsafe { cache.as_ptr().add(first * n) });
        }
        let out =
            DeviceAllocation::<KoalaBear>::alloc_async_from_pool(n * count, stream.clone(), pool)
                .map_err(|_| "stacked column allocation")?;
        self.materialize_columns(first, count, out.as_mut_ptr(), stream, pool)?;
        consume(out.as_ptr())
    }

    pub fn for_base_columns(
        &self,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
        mut consume: impl FnMut(usize, usize, *const KoalaBear) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        let batch = if self.values.is_some() { self.layout.width } else { self.column_batch };
        for first in (0..self.layout.width).step_by(batch) {
            let count = batch.min(self.layout.width - first);
            self.with_columns(first, count, stream, pool, |ptr| consume(first, count, ptr))?;
        }
        Ok(())
    }

    pub fn retain_base(
        &mut self,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Result<(), &'static str> {
        let n = 1usize << self.layout.log_height;
        let out = DeviceAllocation::<KoalaBear>::alloc_async_from_pool(
            n * self.layout.width,
            stream.clone(),
            pool,
        )
        .map_err(|_| "stacked base retention")?;
        for first in (0..self.layout.width).step_by(self.column_batch) {
            self.materialize_columns(
                first,
                self.column_batch.min(self.layout.width - first),
                unsafe { out.as_mut_ptr().add(first * n) },
                stream,
                pool,
            )?;
        }
        stream.synchronize().map_err(|_| "stacked base retention completion")?;
        self.values = Some(out);
        Ok(())
    }

    fn materialize_columns(
        &self,
        first: usize,
        count: usize,
        out: *mut KoalaBear,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Result<(), &'static str> {
        use super::compact::OriginalColumns;
        use cuda_kernels::cudart::error::cuda_check;
        let selected = self
            .layout
            .sources
            .iter()
            .filter(|s| (first..first + count).contains(&s.stacked_col))
            .collect::<Vec<_>>();
        let references = selected.iter().map(|s| (s.matrix_idx, s.base_col)).collect::<Vec<_>>();
        let originals = OriginalColumns::new(&self.originals, &references, stream, pool)?;
        let specs = selected
            .iter()
            .map(|s| StackedSourceCuda {
                stacked_col: (s.stacked_col - first) as u32,
                selector_bits: s.selector_bits as u32,
                slot: s.slot as u32,
            })
            .collect::<Vec<_>>();
        let views = DeviceAllocation::from_host_staged(&originals.views, stream, pool)
            .map_err(|_| "stacked original view upload")?;
        let specs = DeviceAllocation::from_host_staged(&specs, stream, pool)
            .map_err(|_| "stacked layout upload")?;
        // The pointer arrays and source uploads retire on this same stream.
        unsafe {
            cuda_check(cuda_kernels::ops::stacking::stacked_original_columns_cuda(
                views.as_ptr().cast(),
                specs.as_ptr().cast(),
                references.len() as u32,
                self.layout.log_height as u32,
                count as u32,
                out.cast(),
                stream.as_raw(),
            ))
            .map_err(|_| "stacked original column reader")
        }
    }

    pub fn encoded_columns(
        &self,
        queries: Option<&[u32]>,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
        mut consume: impl FnMut(
            usize,
            usize,
            super::compact::EncodedTile<'_>,
        ) -> Result<(), &'static str>,
    ) -> Result<(), &'static str> {
        use cuda_kernels::ntt_mle::{NttOutput, NttQueries};
        let n = 1usize << self.layout.log_height;
        let query_plan = queries
            .map(|q| {
                NttQueries::new(
                    self.layout.log_height as u32,
                    self.log_blowup as u32,
                    self.branch,
                    q,
                    cuda_kernels::ntt_mle::stage_split(
                        self.branch
                            .rows(self.layout.log_height as u32, self.log_blowup as u32, 0)
                            .len()
                            .ilog2(),
                    )
                    .is_some(),
                    stream,
                    pool,
                )
                .map_err(|_| "stacked query layout upload")
            })
            .transpose()?;
        let stride = query_plan.as_ref().map_or(
            self.branch.rows(self.layout.log_height as u32, self.log_blowup as u32, 0).len(),
            |q| q.column_stride,
        );
        for first in (0..self.layout.width).step_by(self.column_batch) {
            let count = self.column_batch.min(self.layout.width - first);
            self.with_columns(first, count, stream, pool, |base| {
                let encoded = DeviceAllocation::<KoalaBear>::alloc_async_from_pool(
                    stride * count,
                    stream.clone(),
                    pool,
                )
                .map_err(|_| "stacked bounded encoding allocation")?;
                cuda_kernels::ntt_mle::ntt_mle(
                    DeviceCompressedMatrixRef_ {
                        ptr: base.cast_mut().cast(),
                        log_n: self.layout.log_height as u32,
                        num_poly: count as u32,
                        truly_height: n as u32,
                        gpu_mem_height: n as u32,
                        no_pad: true,
                    },
                    encoded.as_mut_ptr().cast(),
                    self.log_blowup as u32,
                    self.branch,
                    query_plan.as_ref().map_or(NttOutput::Full, NttQueries::output),
                    stream.as_raw(),
                )
                .map_err(|_| "CUDA NTT launch")?;
                let result = consume(
                    first,
                    count,
                    super::compact::EncodedTile {
                        values: encoded,
                        column_stride: stride,
                        queries: query_plan.as_ref().map(|q| &q.mapped),
                    },
                );
                let completion =
                    stream.synchronize().map_err(|_| "stacked encoded reader completion");
                completion?;
                result
            })?;
        }
        Ok(())
    }

    pub fn commit(
        &self,
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Result<MerkleTree<KoalaBear>, &'static str> {
        use prover_core::protocol::blake3::Purpose;
        let height = self
            .branch
            .rows(self.layout.log_height as u32, self.log_blowup as u32, 0)
            .len()
            .ilog2() as usize;
        let mut rows = cuda_kernels::blake3::Blake3Rows::new(
            height,
            self.layout.width as u64,
            Purpose::Leaf,
            stream.clone(),
            pool,
        );
        MerkleTree::from_row_hasher(&[height], stream, pool, |_, digests, stride| {
            self.encoded_columns(None, stream, pool, |_, count, tile| unsafe {
                rows.absorb(tile.values.as_ptr().cast(), count, digests, stride)
                    .map_err(|_| "stacked BLAKE3 row hashing")
            })
        })
    }

    pub fn query_rows(
        &self,
        points: &[usize],
        stream: &Arc<CudaStream>,
        pool: &CudaMemPool,
    ) -> Result<Vec<Vec<KoalaBear>>, &'static str> {
        use cuda_kernels::cudart::error::cuda_check;
        if points.is_empty() {
            return Ok(Vec::new());
        }
        let indices = points.iter().map(|&p| p as u32).collect::<Vec<_>>();
        let rows = DeviceAllocation::<KoalaBear>::alloc_async_from_pool(
            points.len() * self.layout.width,
            stream.clone(),
            pool,
        )
        .map_err(|_| "stacked query rows allocation")?;
        self.encoded_columns(Some(&indices), stream, pool, |col, count, tile| unsafe {
            cuda_check(cuda_kernels::ops::compact::compact_gather_columns(
                tile.values.as_ptr().cast(),
                tile.queries.expect("stacked query mapping").as_ptr(),
                rows.as_mut_ptr().cast(),
                tile.column_stride,
                count as u32,
                points.len() as u32,
                self.layout.width as u32,
                col as u32,
                stream.as_raw(),
            ))
            .map_err(|_| "stacked query regeneration")
        })?;
        let rows = rows.to_host_vec_on(stream).map_err(|_| "stacked query rows download")?;
        Ok(rows.chunks(self.layout.width).map(<[_]>::to_vec).collect())
    }
}

#[cfg(test)]
mod bounded_tests {
    use super::*;
    use crate::pcs_commit::compact::{CompactDeviceSource, CompactSource};
    use cuda_kernels::matrix::{
        DeviceCompressedMatrixConcrete, HostMatrix, PackedBacking, PackedMatrix,
    };
    use p3_field::{AbstractField, PrimeField32};
    use p3_matrix::{
        compressed::{CompressedMatrix, PaddingRow},
        dense::RowMajorMatrix,
        Dimensions, Matrix,
    };
    use pcs::whir::{
        mlpcs::{MlCommitOptions, MlPCS},
        whir_helpers::build_stacked_evaluations,
    };
    use prover_core::{protocol::SealSuite, ProofProtocol};

    #[test]
    fn bounded_stacked_blake3_originals_match_cpu_commit_and_queries() {
        cuda_kernels::ntt_mle::ensure_ntt_set_up().unwrap();
        let stream = Arc::new(CudaStream::new().unwrap());
        let pool = CudaMemPool::create_perf().unwrap();
        let config = SealSuite::default();
        for stack_log in [5usize, 9] {
            let matrices = [(stack_log, 21), (stack_log - 2, 6), (stack_log - 3, 3)]
                .into_iter()
                .enumerate()
                .map(|(i, (h, w))| {
                    CompressedMatrix::new(
                        RowMajorMatrix::new(
                            (0..((1 << h) - 2) * w)
                                .map(|j| {
                                    KoalaBear::from_canonical_usize(1 + (i * 19 + j * 7) % 251)
                                })
                                .collect(),
                            w,
                        ),
                        PaddingRow::General(
                            (0..w).map(|c| KoalaBear::from_canonical_usize(17 + c)).collect(),
                        ),
                        1 << h,
                    )
                })
                .collect::<Vec<_>>();
            let (root, _) = config.pcs().commit_with_options(
                matrices.iter().collect(),
                MlCommitOptions::stacking_log_height(stack_log),
            );
            let resident =
                DeviceCompressedMatrixConcrete::from_host(&matrices[0], stream.clone(), &pool);
            for device_packed in [false, true] {
                let m = &matrices[1];
                let bytes = (0..m.width())
                    .flat_map(|c| {
                        (0..=m.stored_height()).map(move |r| m.get(r, c).as_canonical_u32() as u8)
                    })
                    .collect::<Vec<_>>();
                let backing = if device_packed {
                    let allocation =
                        DeviceAllocation::alloc_async_from_pool(bytes.len(), stream.clone(), &pool)
                            .unwrap();
                    allocation.copy_from_host_owned(bytes).unwrap();
                    PackedBacking::Device(allocation)
                } else {
                    PackedBacking::Host(prover_core::engine::raw::PackedBytes::Owned(Arc::new(
                        bytes,
                    )))
                };
                let packed = Arc::new(PackedMatrix::new(
                    backing,
                    m.height(),
                    m.stored_height(),
                    vec![1; m.width()],
                    &stream,
                    &pool,
                ));
                let mut source = crate::staged_backend::StackedMatrix::from_originals(
                    vec![
                        CompactSource::Device(CompactDeviceSource::base(resident.as_ref())),
                        CompactSource::Packed(packed),
                        CompactSource::Host(Arc::new(HostMatrix::from_cpu(&matrices[2]))),
                    ],
                    stack_log,
                    prover_core::protocol::SEAL_COLUMN_ALIGNMENT,
                    4,
                )
                .unwrap();
                let dense =
                    build_stacked_evaluations(&matrices.iter().collect::<Vec<_>>(), &source.layout);
                for col in 0..source.layout.width {
                    let actual = source.with_columns(col, 1, &stream, &pool, |ptr| {
                    let copy = DeviceAllocation::<KoalaBear>::alloc_async_from_pool(1 << stack_log, stream.clone(), &pool).unwrap();
                    unsafe { cuda_kernels::cudart::error::cuda_check(cuda_kernels::cudart::binding::cudaMemcpyAsync(
                        copy.as_mut_ptr().cast(), ptr.cast(), 4 << stack_log,
                        cuda_kernels::cudart::binding::cudaMemcpyKind_cudaMemcpyDeviceToDevice, stream.as_raw())).unwrap(); }
                    Ok(copy.to_host_vec_on(&stream).unwrap())
                }).unwrap();
                    assert_eq!(
                        actual,
                        (0..(1 << stack_log)).map(|r| dense.get(r, col)).collect::<Vec<_>>()
                    );
                }
                source.column_batch = 16;
                assert!(source.layout.width > 16 && source.layout.width % 16 != 0);
                if device_packed {
                    source.retain_base(&stream, &pool).unwrap();
                }
                let tree = source.commit(&stream, &pool).unwrap();
                let bytes = prover_core::protocol::blake3::bytes(tree.merkle_root);
                assert_eq!(bytes.as_slice(), root.as_ref());
                let points = [0usize, 3, (1 << (stack_log + 4)) - 1, 3];
                let rows = source.query_rows(&points, &stream, &pool).unwrap();
                let paths = cuda_kernels::ops::iopp::get_merkle_paths(
                    &[&tree],
                    (stack_log + 4) as u32,
                    &points.map(|q| q as u32),
                    &stream,
                    &pool,
                )
                .unwrap();
                use pcs::merkle::Mmcs;
                let mmcs =
                    prover_core::protocol::SealValMmcs::new(Default::default(), Default::default());
                for (i, &point) in points.iter().enumerate() {
                    let path = paths[i][0]
                        .iter()
                        .map(|&words| prover_core::protocol::blake3::bytes(words))
                        .collect::<Vec<_>>();
                    mmcs.verify_batch(
                        &root,
                        &[Dimensions { width: source.layout.width, height: 1 << (stack_log + 4) }],
                        point,
                        &[rows[i].clone()],
                        &path,
                    )
                    .unwrap();
                }
            }
        }
    }
}

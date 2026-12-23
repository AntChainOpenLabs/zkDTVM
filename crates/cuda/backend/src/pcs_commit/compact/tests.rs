use super::*;
use cuda_kernels::{matrix::DeviceCompressedMatrixConcrete, ops::compact::compact_pack_columns};
use p3_field::{AbstractExtensionField, AbstractField, PrimeField32};
use p3_matrix::{compressed::PaddingRow, dense::RowMajorMatrix};
use pcs::{
    merkle::Mmcs,
    whir::mlpcs::{MlCommitOptions, MlPCS},
};
use prover_core::{
    protocol::{ByteValMmcs, HartSuite},
    ProofProtocol,
};

#[test]
fn host_p_stages_original_columns_once_and_keeps_compressed_padding() {
    let stream = Arc::new(CudaStream::new().unwrap());
    let allocator = CudaMemPool::create_perf().unwrap();
    let width = 9;
    let rows = 3;
    let matrix = Arc::new(CompressedMatrix::new(
        RowMajorMatrix::new(
            (0..rows * width)
                .map(|i| {
                    BackendChallenge::from_base_fn(|limb| {
                        BackendVal::from_canonical_usize(1 + i * 19 + limb)
                    })
                })
                .collect(),
            width,
        ),
        PaddingRow::General(vec![BackendChallenge::one(); width]),
        1 << 20,
    ));
    let dimensions = Dimensions { width: width * 5, height: matrix.height() };
    let layout = PairedBatchLayout::new(PairedBatchKind::P, &[dimensions]).unwrap();
    let tail = 1 << layout.pools()[0].tail_log_height;
    let data = CompactCommitData::new(
        layout,
        vec![CompactSource::HostExt(Arc::new(cuda_kernels::matrix::HostMatrix::from_cpu(&matrix)))],
        2,
        1,
    )
    .unwrap();
    let (columns, staging) = data.columns(0, 0, tail * 5, &stream, &allocator).unwrap();
    assert_eq!(staging.len(), 1);
    assert_eq!(staging[0].byte_len(), 8 * (rows + 1) * 20);
    for (index, column) in columns.iter().enumerate() {
        assert_eq!(&column.row_stride[..8], &[5; 8]);
        assert!(column.lane[8..].iter().all(|p| p.is_null()));
        assert_eq!(&column.true_height[..8], &[rows as u32; 8]);
        for lane in 0..8 {
            assert_eq!(column.lane[lane], unsafe {
                staging[0].as_ptr().add(4 * (lane * (rows + 1) * 5 + index % 5)).cast()
            });
        }
    }
}

#[test]
fn compact_original_row_suffix_and_cap_pack_without_wide_storage() {
    let stream = Arc::new(CudaStream::new().unwrap());
    let allocator = CudaMemPool::create_perf().unwrap();
    for (compact, h) in [
        (pcs::whir::paired::CompactGeometry::CORE, 20),
        (pcs::whir::paired::CompactGeometry::CORE, 23),
        (pcs::whir::paired::CompactGeometry::APEX, 18),
        (pcs::whir::paired::CompactGeometry::APEX, 21),
    ] {
        let width = compact.lanes() + 1;
        let row_bits = compact.row_bits();
        let rows = 17;
        let values = (0..rows * width).map(|i| BackendVal::from_canonical_usize(i + 19)).collect();
        let padding =
            (0..width).map(|c| BackendVal::from_canonical_usize(1001 + c)).collect::<Vec<_>>();
        let matrix = CompressedMatrix::new(
            RowMajorMatrix::new(values, width),
            PaddingRow::General(padding.clone()),
            1 << h,
        );
        let device = DeviceCompressedMatrixConcrete::from_host(&matrix, stream.clone(), &allocator);
        let layout = PairedBatchLayout::with_geometry(
            PairedBatchKind::Main,
            &[matrix.dimensions()],
            compact,
        )
        .unwrap();
        let data = CompactCommitData::new(
            layout,
            vec![CompactSource::Device(CompactDeviceSource::base(device.as_ref()))],
            2,
            1,
        )
        .unwrap();
        let geometry = &data.layout.pools()[0];
        assert_eq!(geometry.prefix_log_height, row_bits);
        assert_eq!(geometry.tail_log_height, h - row_bits);
        assert_eq!(geometry.physical_log_height, 22);
        let n = 1 << geometry.physical_log_height;
        let tail = 1 << geometry.tail_log_height;
        for first in [1, tail + 1] {
            let (columns, _) = data.columns(0, first, 1, &stream, &allocator).unwrap();
            let descriptors =
                DeviceAllocation::from_host_slice(&columns, Some(stream.clone()), Some(&allocator))
                    .unwrap();
            let output = DeviceAllocation::<BackendVal>::alloc_async_from_pool(
                n,
                stream.clone(),
                &allocator,
            )
            .unwrap();
            unsafe {
                cuda_check(compact_pack_columns(
                    descriptors.as_ptr(),
                    output.as_mut_ptr().cast(),
                    22,
                    1,
                    stream.as_raw(),
                ))
                .unwrap();
            }
            let queries = vec![0u32, 1, 8, (1 << row_bits), (1 << row_bits) + 1, n as u32 - 1];
            let qdev =
                DeviceAllocation::from_host_slice(&queries, Some(stream.clone()), Some(&allocator))
                    .unwrap();
            let selected = DeviceAllocation::<BackendVal>::alloc_async_from_pool(
                queries.len(),
                stream.clone(),
                &allocator,
            )
            .unwrap();
            unsafe {
                cuda_check(compact_gather_columns(
                    output.as_ptr().cast(),
                    qdev.as_ptr(),
                    selected.as_mut_ptr().cast(),
                    1 << 22,
                    1,
                    queries.len() as u32,
                    1,
                    0,
                    stream.as_raw(),
                ))
                .unwrap();
            }
            let actual = selected.to_host_vec_on(&stream).unwrap();
            for (&physical, &value) in queries.iter().zip(&actual) {
                let lane = (physical as usize) >> row_bits;
                let x = (physical as usize) & ((1 << row_bits) - 1);
                let column = (first / tail) * compact.lanes() + lane;
                let original = (x << (h - row_bits)) | (first % tail);
                let expected = if column >= width {
                    BackendVal::zero()
                } else if original >= rows {
                    padding[column]
                } else {
                    BackendVal::from_canonical_usize(original * width + column + 19)
                };
                assert_eq!(value, expected, "h={h}, column={first}, physical={physical}");
            }
        }
    }
    assert!(PairedBatchLayout::new(
        PairedBatchKind::Main,
        &[Dimensions { width: 1, height: 1 << 24 }]
    )
    .is_err());
}

#[test]
fn compact_tiles_and_regenerated_rows_match_native_with_host_backing() {
    let _device = cuda_kernels::cudart::resource::CudaDeviceScope::new(0).unwrap();
    let stream = Arc::new(CudaStream::new().unwrap());
    let allocator = CudaMemPool::create_perf().unwrap();
    let mut failures_checked = 0;
    let config = HartSuite::default();
    let mmcs = ByteValMmcs::new(Default::default(), Default::default());
    for compact_geometry in
        [pcs::whir::paired::CompactGeometry::CORE, pcs::whir::paired::CompactGeometry::APEX]
    {
        let lanes = compact_geometry.lanes();
        for kind in [PairedBatchKind::Preprocessed, PairedBatchKind::Main, PairedBatchKind::P] {
            let e = if kind == PairedBatchKind::P { 5 } else { 1 };
            let shapes = if kind == PairedBatchKind::Preprocessed {
                // Distinct pools at one encoded height form a single 32-word
                // message, crossing the 15/17-word pool boundary.
                [(9, 120), (9, 136), (3, 4)]
            } else {
                [(9, 9), (3, 4), (9, 7)]
            };
            let matrices = shapes
                .into_iter()
                .enumerate()
                .map(|(source, (h, w))| {
                    let width = w * e;
                    let rows = (1 << h) - 3;
                    let values = (0..rows * width)
                        .map(|i| {
                            let n = 17 + i * 31 + source * 1009;
                            BackendVal::from_canonical_usize(if source == 0 && e == 1 {
                                match i % width % 3 {
                                    0 => n % 256,
                                    1 => n % 65536,
                                    _ => n,
                                }
                            } else {
                                n
                            })
                        })
                        .collect();
                    Arc::new(CompressedMatrix::new(
                        RowMajorMatrix::new(values, width),
                        PaddingRow::General(
                            (0..width)
                                .map(|c| {
                                    BackendVal::from_canonical_usize(
                                        if source == 0 && e == 1 && c % 3 == 0 {
                                            (23 + c * 37) % 256
                                        } else {
                                            23 + c * 37
                                        },
                                    )
                                })
                                .collect(),
                        ),
                        1 << h,
                    ))
                })
                .collect::<Vec<_>>();
            let (root, _) = config.pcs().commit_with_options(
                matrices.iter().map(|m| m.as_ref()).collect(),
                MlCommitOptions::paired_with_geometry(kind, compact_geometry),
            );
            let mut base = Vec::new();
            let mut extension = Vec::new();
            let mut sources = Vec::new();
            for (i, m) in matrices.iter().enumerate() {
                if i == 0 && kind != PairedBatchKind::P {
                    let sizes = (0..m.width()).map(|c| [1u8, 2, 4][c % 3]).collect::<Vec<_>>();
                    let stride = m.stored_height() + 1;
                    let mut bytes = Vec::new();
                    for (c, &size) in sizes.iter().enumerate() {
                        let size = size as usize;
                        bytes.resize((bytes.len() + size - 1) & !(size - 1), 0);
                        for r in 0..stride {
                            let value = m.get(r, c);
                            if size == 4 {
                                bytes.extend_from_slice(unsafe {
                                    std::slice::from_raw_parts(
                                        (&value as *const BackendVal).cast::<u8>(),
                                        4,
                                    )
                                });
                            } else {
                                bytes.extend_from_slice(
                                    &value.as_canonical_u32().to_le_bytes()[..size],
                                );
                            }
                        }
                    }
                    let backing = if kind == PairedBatchKind::Main {
                        let device = DeviceAllocation::alloc_async_from_pool(
                            bytes.len(),
                            stream.clone(),
                            &allocator,
                        )
                        .unwrap();
                        device.copy_from_host_owned(bytes).unwrap();
                        cuda_kernels::matrix::PackedBacking::Device(device)
                    } else {
                        cuda_kernels::matrix::PackedBacking::Host(
                            prover_core::engine::raw::PackedBytes::Owned(Arc::new(bytes)),
                        )
                    };
                    let packed = Arc::new(cuda_kernels::matrix::PackedMatrix::new(
                        backing,
                        m.total_height,
                        m.stored_height(),
                        sizes,
                        &stream,
                        &allocator,
                    ));
                    sources.push(CompactSource::Packed(packed));
                    continue;
                }
                if kind == PairedBatchKind::P {
                    if i == 1 {
                        // Native scalar-coefficient sources remain valid beside
                        // the GPU's single interleaved extension backing.
                        sources.push(CompactSource::Host(Arc::new(
                            cuda_kernels::matrix::HostMatrix::from_cpu(m),
                        )));
                        continue;
                    }
                    let rows = m
                        .main
                        .values
                        .chunks_exact(5)
                        .map(BackendChallenge::from_base_slice)
                        .collect();
                    let padding = match &m.padding_row {
                        PaddingRow::General(v) => {
                            v.chunks_exact(5).map(BackendChallenge::from_base_slice).collect()
                        }
                        _ => unreachable!(),
                    };
                    let ext = CompressedMatrix::new(
                        RowMajorMatrix::new(rows, m.width() / 5),
                        PaddingRow::General(padding),
                        m.height(),
                    );
                    if i == 0 {
                        sources.push(CompactSource::HostExt(Arc::new(
                            cuda_kernels::matrix::HostMatrix::from_cpu(&ext),
                        )));
                        continue;
                    }
                    extension.push(DeviceCompressedMatrixConcrete::from_host(
                        &ext,
                        stream.clone(),
                        &allocator,
                    ));
                    sources.push(CompactSource::Device(CompactDeviceSource::extension(
                        extension.last().unwrap().as_ref(),
                    )));
                } else {
                    base.push(DeviceCompressedMatrixConcrete::from_host(
                        m,
                        stream.clone(),
                        &allocator,
                    ));
                    sources.push(CompactSource::Device(CompactDeviceSource::base(
                        base.last().unwrap().as_ref(),
                    )));
                }
            }
            let layout = PairedBatchLayout::with_geometry(
                kind,
                &matrices.iter().map(|m| m.dimensions()).collect::<Vec<_>>(),
                compact_geometry,
            )
            .unwrap();
            // One scalar column per whole-domain tile, including P's five coefficients.
            let mut data = CompactCommitData::new(layout, sources, 2, 1).unwrap();
            let grant = if kind == PairedBatchKind::Preprocessed {
                0
            } else {
                4 << (data.layout.pools()[0].physical_log_height + 2)
            };
            data.encoding_budget = Some(EncodingBudget::new(
                grant,
                32 * 1024 * 1024,
                if kind == PairedBatchKind::Main { [1, 0] } else { [0, 1] },
            ));
            let tree = data.commit(&stream, &allocator, false).unwrap();
            assert_eq!(
                data.retained
                    .lock()
                    .unwrap()
                    .iter()
                    .flat_map(|p| &p.tiles)
                    .map(|t| t.values.byte_len())
                    .sum::<usize>(),
                grant
            );
            let bytes = tree.merkle_root.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
            assert_eq!(bytes.as_slice(), root.as_ref(), "{kind:?}");
            assert!(tree.leaf_storage(tree.max_log_n).is_none() && !tree.has_leaf_matrices());
            // Native original rows independently determine a lifted weighted sum.
            // Traverse source columns, not the candidate's physical-column reader.
            let aggregate_log = data.layout.pools()[0].physical_log_height + 2;
            let mut expected = vec![BackendChallenge::zero(); 1 << aggregate_log];
            let mut weights = pcs::whir::paired::PairedWeights {
                point: vec![BackendChallenge::zero(); aggregate_log],
                claims: Default::default(),
                coefficients: Default::default(),
                encodings: vec![kind.encoding()],
            };
            for (pool_index, geometry) in data.layout.pools().iter().enumerate() {
                let physical_width = data.layout.physical_dimensions()[pool_index].width;
                let q = (0..physical_width / e)
                    .map(|c| {
                        BackendChallenge::from_base_fn(|k| {
                            BackendVal::from_canonical_usize(7 + 13 * c + k)
                        })
                    })
                    .collect::<Vec<_>>();
                let factors = (0..physical_width)
                    .map(|c| {
                        if e == 1 {
                            q[c]
                        } else {
                            q[c / e]
                                * BackendChallenge::from_base_fn(|k| {
                                    if k == c % e {
                                        BackendVal::one()
                                    } else {
                                        BackendVal::zero()
                                    }
                                })
                        }
                    })
                    .collect::<Vec<_>>();
                let tail = 1 << geometry.tail_log_height;
                for (r, expected) in expected.iter_mut().enumerate() {
                    let physical_row = r >> (aggregate_log - geometry.physical_log_height);
                    let lane = physical_row >> geometry.prefix_log_height;
                    let x = physical_row & ((1 << geometry.prefix_log_height) - 1);
                    for span in &geometry.spans {
                        for column in 0..span.width {
                            let logical_column = span.start + column;
                            if logical_column % lanes != lane {
                                continue;
                            }
                            for suffix in 0..tail {
                                let row = matrices[span.source]
                                    .get_row((x << geometry.tail_log_height) | suffix);
                                let start = (logical_column / lanes * tail + suffix) * e;
                                for coefficient in 0..e {
                                    *expected += factors[start + coefficient]
                                        * row[column * e + coefficient];
                                }
                            }
                        }
                    }
                }
                weights
                    .coefficients
                    .entry(geometry.physical_log_height)
                    .or_default()
                    .push(((0, pool_index), q));
            }
            let aggregate =
                crate::pcs_open::project(&[&data], &weights, &stream, &allocator).unwrap();
            assert_eq!(
                aggregate.to_host_vec_on(&stream).unwrap(),
                expected,
                "{kind:?} lifted aggregate"
            );
            // Original rows also determine the first scalar commitment on a
            // nonzero absolute NTT branch, independently of the GPU projection.
            let expected_device = DeviceAllocation::from_host_slice(
                &expected,
                Some(stream.clone()),
                Some(&allocator),
            )
            .unwrap();
            for rank in 0..2 {
                let branch = cuda_kernels::ntt_mle::NttBranch::new(1, rank);
                let actual = crate::pcs_open::commit_iopp_codeword(
                    &aggregate,
                    aggregate_log,
                    2,
                    3,
                    branch,
                    &stream,
                    &allocator,
                )
                .unwrap();
                let expected_tree = crate::pcs_open::commit_iopp_codeword(
                    &expected_device,
                    aggregate_log,
                    2,
                    3,
                    branch,
                    &stream,
                    &allocator,
                )
                .unwrap();
                assert_eq!(actual.merkle_root, expected_tree.merkle_root, "branch {rank}");
            }
            let mut zero_top = weights;
            let top = *zero_top.coefficients.last_key_value().unwrap().0;
            for (_, q) in zero_top.coefficients.get_mut(&top).unwrap() {
                q.fill(BackendChallenge::zero());
            }
            // A zero top group and a missing top group must both lift the sole
            // remaining lower group through the final table height.
            let with_zero =
                crate::pcs_open::project(&[&data], &zero_top, &stream, &allocator).unwrap();
            zero_top.coefficients.remove(&top);
            let without_top =
                crate::pcs_open::project(&[&data], &zero_top, &stream, &allocator).unwrap();
            let low_expected: Vec<_> = expected
                .iter()
                .enumerate()
                .map(|(r, _)| {
                    let mut sum = BackendChallenge::zero();
                    for (&h, entries) in &zero_top.coefficients {
                        let physical_row = r >> (aggregate_log - h);
                        for ((_, pool), q) in entries {
                            let geometry = &data.layout.pools()[*pool];
                            let lane = physical_row >> geometry.prefix_log_height;
                            let x = physical_row & ((1 << geometry.prefix_log_height) - 1);
                            for span in &geometry.spans {
                                for column in 0..span.width {
                                    let logical_column = span.start + column;
                                    if logical_column % lanes != lane {
                                        continue;
                                    }
                                    for suffix in 0..1 << geometry.tail_log_height {
                                        let row = matrices[span.source]
                                            .get_row((x << geometry.tail_log_height) | suffix);
                                        let block = logical_column / lanes
                                            * (1 << geometry.tail_log_height)
                                            + suffix;
                                        for coefficient in 0..e {
                                            let basis = if e == 1 {
                                                BackendChallenge::one()
                                            } else {
                                                BackendChallenge::from_base_fn(|k| {
                                                    if k == coefficient {
                                                        BackendVal::one()
                                                    } else {
                                                        BackendVal::zero()
                                                    }
                                                })
                                            };
                                            sum += q[block] * basis * row[column * e + coefficient];
                                        }
                                    }
                                }
                            }
                        }
                    }
                    sum
                })
                .collect();
            assert_eq!(with_zero.to_host_vec_on(&stream).unwrap(), low_expected);
            assert_eq!(without_top.to_host_vec_on(&stream).unwrap(), low_expected);
            for entries in zero_top.coefficients.values_mut() {
                for (_, q) in entries {
                    q.fill(BackendChallenge::zero());
                }
            }
            let all_zero =
                crate::pcs_open::project(&[&data], &zero_top, &stream, &allocator).unwrap();
            assert!(all_zero
                .to_host_vec_on(&stream)
                .unwrap()
                .iter()
                .all(|x| *x == BackendChallenge::zero()));
            let queries = [3, 0, 3, (1u32 << tree.max_log_n) - 1];
            let unique = vec![0, 3, ((1u32 << tree.max_log_n) - 1) as usize];
            let rows = data.query_rows(&unique, &stream, &allocator).unwrap();
            assert!(data
                .retained
                .lock()
                .unwrap()
                .iter()
                .all(|p| p.tiles.is_empty() && p.prefix == 0));
            if kind == PairedBatchKind::Preprocessed && lanes == 8 {
                assert!(data.layout.physical_dimensions()[0].width > 2);
                for (failure, message) in [
                    (QueryFailure::SecondGather, "injected second gather failure"),
                    (QueryFailure::Tail, "injected tail regeneration failure"),
                ] {
                    let mut pools = data.retained.lock().unwrap();
                    for (pool, cached) in pools[..2].iter_mut().enumerate() {
                        data.encoded_columns(
                            pool,
                            0..2,
                            None,
                            None,
                            None,
                            &stream,
                            &allocator,
                            |first, count, tile| {
                                cached.prefix += count;
                                cached.tiles.push(RetainedTile {
                                    first,
                                    count,
                                    stride: tile.column_stride,
                                    values: tile.values,
                                });
                                Ok(())
                            },
                        )
                        .unwrap();
                        assert_eq!(cached.tiles.len(), 2);
                    }
                    pools[0].failure = Some(failure);
                    drop(pools);
                    assert_eq!(data.query_rows(&unique, &stream, &allocator).unwrap_err(), message);
                    let pools = data.retained.lock().unwrap();
                    assert_eq!(pools[0].prefix, 0);
                    assert!(pools[0].tiles.is_empty());
                    assert_eq!(pools[1].prefix, 2);
                    assert_eq!(pools[1].tiles.len(), 2);
                    drop(pools);
                    failures_checked += 1;
                    // Rebuild pool zero and consume the unaffected second pool.
                    assert_eq!(data.query_rows(&unique, &stream, &allocator).unwrap(), rows);
                }
            }
            let paths = cuda_kernels::ops::iopp::get_merkle_paths(
                &tree,
                tree.max_log_n as u32,
                &queries,
                &stream,
                &allocator,
            )
            .unwrap();
            let dims = data
                .layout
                .physical_dimensions()
                .into_iter()
                .map(|mut d| {
                    d.height <<= 2;
                    d
                })
                .collect::<Vec<_>>();
            for (q, &index) in queries.iter().enumerate() {
                let slot = unique.binary_search(&(index as usize)).unwrap();
                let path = paths[q]
                    .iter()
                    .map(|w| {
                        let mut bytes = [0; 32];
                        for (dst, x) in bytes.chunks_exact_mut(4).zip(w) {
                            dst.copy_from_slice(&x.to_le_bytes());
                        }
                        bytes
                    })
                    .collect::<Vec<_>>();
                mmcs.verify_batch(&root, &dims, index as usize, &rows[slot], &path).unwrap();
            }
            if kind != PairedBatchKind::Preprocessed {
                let full_bytes = data
                    .layout
                    .pools()
                    .iter()
                    .zip(data.layout.physical_dimensions())
                    .map(|(p, d)| d.width * (4usize << (p.physical_log_height + 2)))
                    .sum::<usize>();
                data.tile_bytes =
                    3 * (4usize << (data.layout.pools()[0].physical_log_height + 2)) + 1024;
                for quota in [0, full_bytes] {
                    data.encoding_budget = Some(EncodingBudget::new(
                        quota,
                        32 * 1024 * 1024,
                        if kind == PairedBatchKind::Main { [1, 0] } else { [0, 1] },
                    ));
                    let tree = data.commit(&stream, &allocator, false).unwrap();
                    assert_eq!(
                        data.retained
                            .lock()
                            .unwrap()
                            .iter()
                            .flat_map(|p| &p.tiles)
                            .map(|t| t.values.byte_len())
                            .sum::<usize>(),
                        quota
                    );
                    let bytes =
                        tree.merkle_root.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
                    assert_eq!(bytes.as_slice(), root.as_ref());
                    assert_eq!(data.query_rows(&unique, &stream, &allocator).unwrap(), rows);
                    assert!(data
                        .retained
                        .lock()
                        .unwrap()
                        .iter()
                        .all(|p| p.tiles.is_empty() && p.prefix == 0));
                }
            }
        }
    }
    assert_eq!(failures_checked, 2);
}
#[test]
fn selected_query_regeneration_matches_full_with_extension_sources() {
    let stream = Arc::new(CudaStream::new().unwrap());
    let allocator = CudaMemPool::create_perf().unwrap();
    let sources = [(20usize, 2usize, 17usize), (5, 7, 3)].map(|(h, width, rows)| {
        Arc::new(CompressedMatrix::new(
            RowMajorMatrix::new(
                (0..rows * width)
                    .map(|i| {
                        BackendChallenge::from_base_fn(|k| {
                            BackendVal::from_canonical_usize(7 + 31 * i + k)
                        })
                    })
                    .collect(),
                width,
            ),
            PaddingRow::General(
                (0..width)
                    .map(|c| {
                        BackendChallenge::from_base_fn(|k| {
                            BackendVal::from_canonical_usize(1009 + c * 13 + k)
                        })
                    })
                    .collect(),
            ),
            1 << h,
        ))
    });
    let resident =
        DeviceCompressedMatrixConcrete::from_host(&sources[1], stream.clone(), &allocator);
    let layout = PairedBatchLayout::new(
        PairedBatchKind::P,
        &sources
            .iter()
            .map(|m| Dimensions { width: m.width() * 5, height: m.height() })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let data = CompactCommitData::new(
        layout,
        vec![
            CompactSource::HostExt(Arc::new(cuda_kernels::matrix::HostMatrix::from_cpu(
                &sources[0],
            ))),
            CompactSource::Device(CompactDeviceSource::extension(resident.as_ref())),
        ],
        2,
        usize::MAX,
    )
    .unwrap();
    let dimensions = data.layout.physical_dimensions();
    let max_height = data.layout.pools()[0].physical_log_height;
    assert_eq!(max_height + 2, 24);
    let mask = (1u32 << (max_height + 2)) - 1;
    let mut queries = (0..160u32).map(|i| i * 104729 & mask).collect::<Vec<_>>();
    queries[..5].copy_from_slice(&[0, (1 << 14) - 1, 1 << 14, mask, 1 << 14]);
    assert!(data.query_rows(&[], &stream, &allocator).unwrap().is_empty());
    cuda_kernels::ntt_mle::ensure_ntt_set_up().unwrap();
    stream.synchronize().unwrap();
    let mut full = vec![Vec::new(); queries.len()];
    for (pool, dims) in dimensions.iter().enumerate() {
        let h = data.layout.pools()[pool].physical_log_height;
        let shifted = queries.iter().map(|q| q >> (max_height - h)).collect::<Vec<_>>();
        let qdev =
            DeviceAllocation::from_host_slice(&shifted, Some(stream.clone()), Some(&allocator))
                .unwrap();
        let rows = DeviceAllocation::<BackendVal>::alloc_async_from_pool(
            queries.len() * dims.width,
            stream.clone(),
            &allocator,
        )
        .unwrap();
        data.encoded_tiles(pool, None, &stream, &allocator, |first, count, tile| unsafe {
            cuda_check(compact_gather_columns(
                tile.values.as_ptr().cast(),
                qdev.as_ptr(),
                rows.as_mut_ptr().cast(),
                tile.column_stride,
                count as u32,
                queries.len() as u32,
                dims.width as u32,
                first as u32,
                stream.as_raw(),
            ))
            .map_err(|_| "qualification full regeneration gather")
        })
        .unwrap();
        for (dst, row) in
            full.iter_mut().zip(rows.to_host_vec_on(&stream).unwrap().chunks_exact(dims.width))
        {
            dst.push(row.to_vec());
        }
    }
    let selected = data
        .query_rows(&queries.iter().map(|q| *q as usize).collect::<Vec<_>>(), &stream, &allocator)
        .unwrap();
    assert_eq!(selected, full);
}

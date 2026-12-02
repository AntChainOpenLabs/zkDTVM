//! Cross-check CUDA commitments and openings against the CPU PCS.
use cuda_kernels::cudart::{memory_pool::CudaMemPool, stream::CudaStream};

use p3_field::{
    extension::QuinticTrinomialExtensionField, AbstractField, Field as FieldTrait, PrimeField32,
};
use pcs::merkle::Mmcs;

use p3_matrix::{compressed::CompressedMatrix, dense::RowMajorMatrix, Dimensions};
use prover_core::KoalaBear;
use rand::Rng;
use rand_core::SeedableRng;
use rand_xoshiro::Xoroshiro128Plus;
use std::sync::Arc;

fn digest_le(words: [u32; 8]) -> [u8; 32] {
    let mut bytes = [0; 32];
    for (chunk, word) in bytes.chunks_exact_mut(4).zip(words) {
        chunk.copy_from_slice(&word.to_le_bytes());
    }
    bytes
}

#[test]
fn blake_incremental_leaves_match_native() {
    use cuda_kernels::{blake3::Blake3Rows, cudart::allocation::DeviceAllocation};

    use prover_core::protocol::blake3::Purpose;
    let stream = Arc::new(CudaStream::new().unwrap());
    let pool = CudaMemPool::create_perf().unwrap();
    let mut high_bit = false;
    for (width, splits) in
        [0usize, 1, 15, 16, 17, 32, 40].into_iter().map(|w| (w, vec![3])).chain([
            (32, vec![32]),
            (40, vec![32]),
            (32, vec![16]),
            (33, vec![16]),
            (33, vec![15, 17, 1]),
            (769, vec![15, 241, 13, 255, 64]),
        ])
    {
        let n = 8;
        let values = (0..width * n)
            .map(|i| {
                TestF::from_canonical_u32(
                    ((i as u64 * 104729 + 1234567) % u64::from(TestF::ORDER_U32)) as u32,
                )
            })
            .collect::<Vec<_>>();
        let input =
            DeviceAllocation::from_host_slice(&values, Some(stream.clone()), Some(&pool)).unwrap();
        let mut absorber = Blake3Rows::new(3, width as u64, Purpose::Leaf, stream.clone(), &pool);
        let digests =
            DeviceAllocation::<u32>::alloc_async_from_pool(8 * n, stream.clone(), &pool).unwrap();
        let mut offset = 0;
        let mut part = 0;
        loop {
            let count = (width - offset).min(splits[part % splits.len()]);
            unsafe {
                absorber
                    .absorb(input.as_ptr().add(offset * n).cast(), count, digests.as_mut_ptr(), n)
                    .unwrap();
            }
            offset += count;
            part += 1;
            if offset == width {
                break;
            }
        }
        let output = digests.to_host_vec_on(&stream).unwrap();
        for row in 0..n {
            let bytes = (0..width)
                .flat_map(|col| values[col * n + row].as_canonical_u32().to_le_bytes())
                .collect::<Vec<_>>();
            let expected = Purpose::Leaf.hash(&bytes);
            let words = core::array::from_fn(|i| output[i * n + row]);
            high_bit |= words.iter().any(|word| word & 0x80000000 != 0);
            assert_eq!(digest_le(words), expected, "width={width}, row={row}");
        }
    }
    assert!(high_bit);
}
fn verify_gathered_paths<M, W: Clone, const N: usize>(
    mmcs: &M,
    root: &M::Commitment,
    dims: &[Dimensions],
    tree: &cuda_kernels::pcs_commit::MerkleTree<TestF>,
    stream: &Arc<CudaStream>,
    pool: &CudaMemPool,
    decode: impl Fn([u32; 8]) -> [W; N],
) where
    M: Mmcs<TestF, Proof = Vec<[W; N]>>,
    M::Error: std::fmt::Debug,
{
    let queries = [3, 0, 3, (1u32 << tree.max_log_n) - 1];
    let values = cuda_kernels::ops::iopp::get_leaves_value(
        &[tree],
        tree.max_log_n as u32,
        &queries,
        stream,
        pool,
    )
    .unwrap();
    let paths = cuda_kernels::ops::iopp::get_merkle_paths(
        &[tree],
        tree.max_log_n as u32,
        &queries,
        stream,
        pool,
    )
    .unwrap();
    for (slot, query) in queries.into_iter().enumerate() {
        let path = paths[slot][0].iter().copied().map(&decode).collect::<Vec<_>>();
        mmcs.verify_batch(root, dims, query as usize, &values[slot][0], &path).unwrap();
    }
}

pub type TestF = KoalaBear;
pub type TestEF = QuinticTrinomialExtensionField<TestF>;
fn random_matrix(height: usize, width: usize, seed: u64) -> RowMajorMatrix<TestF> {
    let mut rng = Xoroshiro128Plus::seed_from_u64(seed);
    let values: Vec<TestF> = (0..(height * width))
        .map(|_| {
            let v: TestF = rng.gen();
            if v.is_zero() {
                TestF::one()
            } else {
                v
            }
        })
        .collect();
    RowMajorMatrix::new(values, width)
}

// Compare GPU stacked commitment roots with CPU commit_with_options(stacking).
// Compare the GPU stacked commitment's Merkle root
// with CPU pcs.commit_with_options(MlCommitOptions::stacking_log_height(h)),
// byte for byte, using BLAKE3 and log_blowup = 4.
#[test]
fn test_blake3_stacked_commit_matches_cpu() {
    use crate::{
        pcs_commit::compact::CompactSource,
        staged_backend::{commit_device_batch, DeviceCommitDescriptor, DeviceCommitMode},
    };
    use pcs::whir::mlpcs::{MlCommitOptions, MlPCS};
    use prover_core::{protocol::SealSuite, ProofProtocol};

    let stack_log_height: usize = 14;
    let width: usize = crate::EXT_DEGREE;
    let m_tall =
        CompressedMatrix::<TestF>::from_full_matrix_no_padding(random_matrix(1 << 13, width, 0xf1));
    let m_short =
        CompressedMatrix::<TestF>::from_full_matrix_no_padding(random_matrix(1 << 12, width, 0xf2));
    let mats = vec![Arc::new(m_tall), Arc::new(m_short)];

    let config = SealSuite::default();
    let cpu_refs: Vec<&CompressedMatrix<TestF>> = mats.iter().map(Arc::as_ref).collect();
    let opts = MlCommitOptions::stacking_log_height(stack_log_height);
    let (cpu_commitment, _cpu_prover_data) = config.pcs().commit_with_options(cpu_refs, opts);
    let cpu_root_bytes: [u8; 32] = cpu_commitment.into();

    let stream = Arc::new(CudaStream::new().unwrap());
    let mem_pool = CudaMemPool::create_perf().unwrap();
    let source = mats.iter().cloned().map(CompactSource::Compressed).collect();
    let data = commit_device_batch(
        source,
        DeviceCommitDescriptor {
            branch: cuda_kernels::ntt_mle::NttBranch::FULL,
            log_blowup: 4,
            mode: DeviceCommitMode::Stacked {
                log_height: stack_log_height,
                column_alignment: prover_core::protocol::SEAL_COLUMN_ALIGNMENT,
                budget: None,
            },
        },
        stream.clone(),
        &mem_pool,
    )
    .unwrap();
    let gpu_root_bytes = digest_le(data.root());
    assert_eq!(&cpu_root_bytes, &gpu_root_bytes, "stacked commit GPU BLAKE3 root != CPU root");
    let layout = &data.stacked.as_ref().unwrap().layout;
    let queries = [0, 3, 2047, (1 << (stack_log_height + 4)) - 1];
    let opened = data.open_rows(&queries, stack_log_height + 4, &stream, &mem_pool).unwrap();
    let mmcs = config.pcs().input_mmcs();
    for (&query, (rows, path)) in queries.iter().zip(opened) {
        let proof = path.into_iter().map(digest_le).collect::<Vec<_>>();
        mmcs.verify_batch(
            &cpu_root_bytes.into(),
            &[Dimensions { width: layout.width, height: (1 << stack_log_height) << 4 }],
            query,
            &rows,
            &proof,
        )
        .unwrap();
    }
}

#[test]
fn encoded_ext5_leaves_branches_roots_and_queries_match_cpu() {
    use cuda_kernels::{cudart::allocation::DeviceAllocation, ntt_mle::NttBranch};
    use p3_field::AbstractExtensionField;
    let stream = Arc::new(CudaStream::new().unwrap());
    let pool = CudaMemPool::create_perf().unwrap();
    let mmcs = prover_core::protocol::ByteValMmcs::new(Default::default(), Default::default());
    let dft = p3_dft::dft_eval::EvalsDft::new(1 << 12);
    for (h, b, width, parts, rank) in [(3usize, 2, 1, 0, 0), (7, 2, 3, 1, 1), (8, 4, 5, 2, 3)] {
        let values = (0..(1usize << h))
            .map(|i| {
                TestEF::from_base_slice(&core::array::from_fn::<_, 5, _>(|d| {
                    TestF::from_canonical_usize(1 + i * 31 + d * 997)
                }))
            })
            .collect::<Vec<_>>();
        let source = CompressedMatrix::from_full_matrix_no_padding(RowMajorMatrix::new(
            values.iter().flat_map(|v| v.as_base_slice().iter().copied()).collect(),
            5,
        ));
        let encoded = dft.dft_batch_by_evals_skip(source.decompress_and_repeat(1 << b), b);
        let branch = NttBranch::new(parts, rank);
        let interval = branch.rows(h as u32, b as u32, 0);
        let row_width = 5usize << width;
        let leaves = RowMajorMatrix::new(
            encoded.values[interval.start * 5..interval.end * 5].to_vec(),
            row_width,
        );
        let rows = interval.len() >> width;
        let expected = (0..row_width)
            .flat_map(|c| {
                let values = &leaves.values;
                (0..rows).map(move |r| values[r * row_width + c])
            })
            .collect::<Vec<_>>();
        let (root, _) = mmcs.commit(vec![leaves]);
        let input = DeviceAllocation::from_host_slice(&values, None, None).unwrap();
        let tree =
            crate::pcs_open::commit_iopp_codeword(&input, h, b, width, branch, &stream, &pool)
                .unwrap();
        assert_eq!(
            tree.leaf_storage(rows.ilog2() as usize).unwrap().to_host_vec().unwrap(),
            expected
        );
        assert_eq!(digest_le(tree.merkle_root), <[u8; 32]>::from(root.clone()));
        verify_gathered_paths(
            &mmcs,
            &root,
            &[Dimensions { width: row_width, height: rows }],
            &tree,
            &stream,
            &pool,
            digest_le,
        );
    }
}

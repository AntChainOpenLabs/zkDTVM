// Batched IOPP leaf and Merkle-path queries over base-field storage.
// Rust FFI: src/ops/iopp.rs.
// open_matrices extracts each query's matrix leaf values; open_merkle extracts each query's tree
// authentication paths.
#include "../field.cuh"
using field::Field;

static constexpr unsigned DIGEST_ELEMS = 8;

__global__ void open_matrices_kernel(const Field **ptrs, const unsigned *num_polys, const unsigned *log_ns,
                                    const unsigned *offsets, const unsigned num_matrix,
                                    const unsigned *query_indexes, unsigned max_log_n,
                                    unsigned length_per_query, Field *results)
{
    unsigned qid = blockIdx.x;
    for (size_t pid = threadIdx.x; pid < num_matrix; pid += blockDim.x)
    {
        const Field *mat_ptr = ptrs[pid];
        unsigned num_poly = num_polys[pid];
        unsigned log_n = log_ns[pid];
        unsigned offset = offsets[pid];
        unsigned query_index = query_indexes[qid] >> (max_log_n - log_n);
        Field *temp_result = results + (size_t(qid) * length_per_query) + offset;
        for (unsigned i = 0; i < num_poly; i++)
            *(temp_result + i) = mat_ptr[query_index + (size_t(i) << log_n)];
    }
}

extern "C" cudaError_t open_matrices(const Field **ptrs, const unsigned *num_polys, const unsigned *log_ns,
                                    const unsigned *offsets, const unsigned num_matrix,
                                    const unsigned *query_indexes, unsigned num_query, unsigned max_log_n,
                                    unsigned length_per_query, Field *results, cudaStream_t stream)
{
    if (num_query == 0 || num_matrix == 0) return cudaSuccess;
    open_matrices_kernel<<<num_query, min(num_matrix, 1024u), 0, stream>>>(
        ptrs, num_polys, log_ns, offsets, num_matrix, query_indexes, max_log_n,
        length_per_query, results);
    return cudaGetLastError();
}

__global__ void open_merkle_kernel(const Field **ptrs, const unsigned *log_ns, const unsigned *offsets,
                                   const unsigned num_merkle, const unsigned *query_indexes,
                                   unsigned max_log_n, unsigned length_per_query,
                                   Field *results)
{
    unsigned qid = blockIdx.x;
    for (size_t mid = threadIdx.x; mid < num_merkle; mid += blockDim.x)
    {
        const Field *digest_ptr = ptrs[mid];
        unsigned log_n = log_ns[mid];
        unsigned offset = offsets[mid];
        const size_t hash_stride = size_t(2) << log_n;
        unsigned query_index = query_indexes[qid] >> (max_log_n - log_n);
        Field *temp_result = results + ((size_t(qid) * length_per_query) + offset) * DIGEST_ELEMS;
        for (unsigned i = log_n; i >= 1; i--)
        {
            size_t temp = (size_t(1) << i) + ((query_index >> (log_n - i)) ^ 1);
            for (unsigned j = 0; j < DIGEST_ELEMS; j++)
                *(temp_result + (log_n - i) * DIGEST_ELEMS + j) = digest_ptr[temp + j * hash_stride];
        }
    }
}

extern "C" cudaError_t open_merkle(const Field **ptrs, const unsigned *log_ns, const unsigned *offsets,
                                   const unsigned num_merkle, const unsigned *query_indexes,
                                   unsigned num_query, unsigned max_log_n, unsigned length_per_query,
                                   Field *results, cudaStream_t stream)
{
    if (num_query == 0 || num_merkle == 0) return cudaSuccess;
    open_merkle_kernel<<<num_query, min(num_merkle, 1024u), 0, stream>>>(
        ptrs, log_ns, offsets, num_merkle, query_indexes, max_log_n, length_per_query,
        results);
    return cudaGetLastError();
}

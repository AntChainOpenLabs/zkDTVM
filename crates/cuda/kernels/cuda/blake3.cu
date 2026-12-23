#include "field.cuh"
#include "blake3.cuh"

namespace {
constexpr unsigned RESIDENT_ROWS = 1u << 24;

template<unsigned MaxLevels>
__device__ __forceinline__ void finish_tree_reg(
    uint32_t *cv, uint64_t left_chunks,
    const uint32_t (&f0)[8], const uint32_t (&f1)[8],
    const uint32_t (&f2)[8], const uint32_t (&f3)[8],
    const blake3::Key &key) {
    if constexpr (MaxLevels > 0) {
        if (left_chunks & 1) blake3::parent(cv, f0, 1, key, left_chunks == 1);
        left_chunks >>= 1;
    }
    if constexpr (MaxLevels > 1) {
        if (left_chunks & 1) blake3::parent(cv, f1, 1, key, left_chunks == 1);
        left_chunks >>= 1;
    }
    if constexpr (MaxLevels > 2) {
        if (left_chunks & 1) blake3::parent(cv, f2, 1, key, left_chunks == 1);
        left_chunks >>= 1;
    }
    if constexpr (MaxLevels > 3) {
        if (left_chunks & 1) blake3::parent(cv, f3, 1, key, left_chunks == 1);
    }
}

template<unsigned MaxLevels>
__device__ __forceinline__ void data_reg(
    uint32_t *cv, const uint32_t (&m)[16],
    unsigned len, uint64_t offset, uint64_t total, const blake3::Key &key,
    uint32_t (&f0)[8], uint32_t (&f1)[8], uint32_t (&f2)[8], uint32_t (&f3)[8]) {
    const uint64_t end = offset + len;
    const bool last = end == total;
    const bool chunk_end = last || end % 1024 == 0;
    unsigned flags = blake3::MATERIAL | (offset % 1024 == 0 ? blake3::START : 0) | (chunk_end ? blake3::END : 0);
    if (last && total <= 1024) flags |= blake3::ROOT;
    blake3::compress(cv, m, offset / 1024, len, flags);
    if (last) {
        finish_tree_reg<MaxLevels>(cv, offset / 1024, f0, f1, f2, f3, key);
    } else if (chunk_end) {
        if constexpr (MaxLevels > 0) {
            uint64_t chunks = end / 1024;
            unsigned level = 0;
            if ((chunks & 1) == 0) {
                blake3::parent(cv, f0, 1, key, false);
                chunks >>= 1;
                level = 1;
                if constexpr (MaxLevels > 1) {
                    if ((chunks & 1) == 0) {
                        blake3::parent(cv, f1, 1, key, false);
                        chunks >>= 1;
                        level = 2;
                        if constexpr (MaxLevels > 2) {
                            if ((chunks & 1) == 0) {
                                blake3::parent(cv, f2, 1, key, false);
                                chunks >>= 1;
                                level = 3;
                            }
                        }
                    }
                }
            }
            if (level == 0) {
#pragma unroll
                for (unsigned i = 0; i < 8; i++) f0[i] = cv[i];
            } else if constexpr (MaxLevels > 1) {
                if (level == 1) {
#pragma unroll
                    for (unsigned i = 0; i < 8; i++) f1[i] = cv[i];
                } else if constexpr (MaxLevels > 2) {
                    if (level == 2) {
#pragma unroll
                        for (unsigned i = 0; i < 8; i++) f2[i] = cv[i];
                    } else if constexpr (MaxLevels > 3) {
#pragma unroll
                        for (unsigned i = 0; i < 8; i++) f3[i] = cv[i];
                    }
                }
            }
            blake3::initialize(cv, key);
        }
    }
}

template<bool FoldBottom>
__device__ __forceinline__ void emit_digest(
    uint32_t (&cv)[8], uint32_t *digests, size_t row, unsigned stride, blake3::Key node_key) {
    if constexpr (FoldBottom) {
        const unsigned lane = threadIdx.x & 31;
#pragma unroll
        for (unsigned step = 1; step < 32; step *= 2) {
            uint32_t m[16];
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                m[i] = cv[i];
                m[i + 8] = __shfl_down_sync(0xffffffffu, cv[i], step);
            }
            if (!(lane & (2 * step - 1))) {
                blake3::initialize(cv, node_key);
                blake3::compress(cv, m, 0, 64, blake3::MATERIAL | blake3::START | blake3::END | blake3::ROOT);
            }
        }
        if (!lane) {
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) digests[size_t(i) * stride + (row >> 5)] = cv[i];
        }
    } else {
#pragma unroll
        for (unsigned i = 0; i < 8; i++) digests[size_t(i) * stride + row] = cv[i];
    }
}
} // namespace

// Single-tile zero-global-state fast path for total <= 4096 words (<= 4 frontier levels).
// Statically unrolled register frontier avoids any local-memory spill (lmem = 0).
template<bool FoldBottom, unsigned MaxLevels>
__global__ void blake3_rows_single_tile_kernel(
    const field::Field *tile, uint32_t *digests, unsigned log_n,
    unsigned width, unsigned stride, blake3::Key key, blake3::Key node_key) {
    const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n = size_t(1) << log_n;
    if (row >= n) return;
    uint32_t cv[8];
    blake3::initialize(cv, key);
    uint32_t f0[8], f1[8], f2[8], f3[8];
    const uint64_t total_bytes = uint64_t(width) * 4;
    unsigned read = 0;
    while (width - read >= 16) {
        uint32_t m[16];
#pragma unroll
        for (unsigned i = 0; i < 16; i++) m[i] = tile[size_t(read + i) * n + row].to_u32();
        data_reg<MaxLevels>(cv, m, 64, uint64_t(read) * 4, total_bytes, key, f0, f1, f2, f3);
        read += 16;
    }
    const unsigned tail = width - read;
    if (tail || width == 0) {
        uint32_t m[16];
#pragma unroll
        for (unsigned i = 0; i < 16; i++) m[i] = i < tail ? tile[size_t(read + i) * n + row].to_u32() : 0;
        data_reg<MaxLevels>(cv, m, 4 * tail, uint64_t(read) * 4, total_bytes, key, f0, f1, f2, f3);
    }
    emit_digest<FoldBottom>(cv, digests, row, stride, node_key);
}

// The cursor and shape are shared by all rows. Pending and frontier storage is
// SoA and sized by the caller from the actual total, never a per-thread stack.
template<bool FoldBottom>
__global__ void blake3_rows_kernel(uint32_t *chaining, uint32_t *pending, uint32_t *frontier,
    uint64_t words, const field::Field *tile, uint32_t *digests, unsigned log_n,
    unsigned width, unsigned stride, uint64_t total, blake3::Key key, blake3::Key node_key) {
    const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n = size_t(1) << log_n;
    if (row >= n) return;
    const unsigned retained = unsigned(words % 16);
    const bool last = words + width == total;
    if (!last && retained + width < 16) {
        for (unsigned i = 0; i < width; i++) pending[size_t(retained + i) * n + row] = tile[size_t(i) * n + row].to_u32();
        return;
    }
    uint32_t cv[8];
    blake3::initialize(cv, key);
    if (words % 256 >= 16) {
#pragma unroll
        for (unsigned i = 0; i < 8; i++) cv[i] = chaining[size_t(i) * n + row];
    }
    unsigned read = 0;
    if (retained) {
        const unsigned take = min(16 - retained, width);
        const unsigned used = retained + take;
        uint32_t m[16];
#pragma unroll
        for (unsigned i = 0; i < 16; i++) m[i] = i < retained ? pending[size_t(i) * n + row] :
            i < used ? tile[size_t(i - retained) * n + row].to_u32() : 0;
        read = take;
        blake3::data(cv, m, 4 * used, 4 * (words - retained), 4 * total, key, frontier + row, n);
    }
    while (width - read >= 16) {
        uint32_t m[16];
#pragma unroll
        for (unsigned i = 0; i < 16; i++) m[i] = tile[size_t(read + i) * n + row].to_u32();
        blake3::data(cv, m, 64, 4 * (words + read), 4 * total, key, frontier + row, n);
        read += 16;
    }
    const unsigned tail = width - read;
    if (last && (tail || total == 0)) {
        uint32_t m[16];
#pragma unroll
        for (unsigned i = 0; i < 16; i++) m[i] = i < tail ? tile[size_t(read + i) * n + row].to_u32() : 0;
        blake3::data(cv, m, 4 * tail, 4 * (words + read), 4 * total, key, frontier + row, n);
    } else if (tail) {
        for (unsigned i = 0; i < tail; i++) pending[size_t(i) * n + row] = tile[size_t(read + i) * n + row].to_u32();
    }
    if constexpr (FoldBottom) {
        emit_digest<true>(cv, digests, row, stride, node_key);
    } else {
        for (unsigned i = 0; i < 8; i++) {
            if (last) digests[size_t(i) * stride + row] = cv[i];
            else chaining[size_t(i) * n + row] = cv[i];
        }
    }
}

extern "C" cudaError_t blake3_absorb_rows_single_tile(
    const void *tile, uint32_t *digests, unsigned log_n, unsigned width,
    unsigned stride, blake3::Key key, bool fold, blake3::Key node_key, cudaStream_t stream) {
    const unsigned n = 1u << log_n;
    const unsigned blocks = (n + 255) / 256;
    const auto *in = static_cast<const field::Field *>(tile);
    if (fold) {
        if (width <= 256)
            blake3_rows_single_tile_kernel<true, 0><<<blocks, 256, 0, stream>>>(in, digests, log_n, width, stride, key, node_key);
        else if (width <= 1024)
            blake3_rows_single_tile_kernel<true, 2><<<blocks, 256, 0, stream>>>(in, digests, log_n, width, stride, key, node_key);
        else
            blake3_rows_single_tile_kernel<true, 4><<<blocks, 256, 0, stream>>>(in, digests, log_n, width, stride, key, node_key);
    } else {
        if (width <= 256)
            blake3_rows_single_tile_kernel<false, 0><<<blocks, 256, 0, stream>>>(in, digests, log_n, width, stride, key, node_key);
        else if (width <= 1024)
            blake3_rows_single_tile_kernel<false, 2><<<blocks, 256, 0, stream>>>(in, digests, log_n, width, stride, key, node_key);
        else
            blake3_rows_single_tile_kernel<false, 4><<<blocks, 256, 0, stream>>>(in, digests, log_n, width, stride, key, node_key);
    }
    return cudaGetLastError();
}

extern "C" cudaError_t blake3_absorb_rows(uint32_t *chaining, uint32_t *pending, uint32_t *frontier,
    uint64_t words, const void *tile, uint32_t *digests, unsigned log_n, unsigned width,
    unsigned stride, uint64_t total, blake3::Key key, bool fold, blake3::Key node_key, cudaStream_t stream) {
    const unsigned n = 1u << log_n;
    if (fold && words + width == total)
        blake3_rows_kernel<true><<<(n + 255) / 256, 256, 0, stream>>>(chaining, pending, frontier, words,
            static_cast<const field::Field *>(tile), digests, log_n, width, stride, total, key, node_key);
    else
        blake3_rows_kernel<false><<<(n + 255) / 256, 256, 0, stream>>>(chaining, pending, frontier, words,
            static_cast<const field::Field *>(tile), digests, log_n, width, stride, total, key, node_key);
    return cudaGetLastError();
}

// Resident CpuFull and auxiliary rows occupy complete BLAKE3 blocks in a single chunk.
// Only the chaining value crosses tile boundaries.
template<bool Last, bool FoldBottom>
__global__ void cpu_full_blocks(uint32_t *chaining, const field::Field *tile,
    uint32_t *digests, unsigned first, unsigned width, unsigned stride,
    blake3::Key key, blake3::Key node_key) {
    const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    uint32_t cv[8];
#pragma unroll
    for (unsigned i = 0; i < 8; ++i)
        cv[i] = first ? chaining[size_t(i) * RESIDENT_ROWS + row] : key.words[i];

    for (unsigned pos = 0; pos < width; pos += 16) {
        uint32_t m[16];
#pragma unroll
        for (unsigned i = 0; i < 16; ++i)
            m[i] = tile[size_t(pos + i) * RESIDENT_ROWS + row].to_u32();
        unsigned flags = blake3::MATERIAL;
        if (first + pos == 0) flags |= blake3::START;
        if (Last && pos + 16 == width) flags |= blake3::END | blake3::ROOT;
        blake3::compress(cv, m, 0, 64, flags);
    }

    if constexpr (Last) {
        emit_digest<FoldBottom>(cv, digests, row, stride, node_key);
    } else {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) chaining[size_t(i) * RESIDENT_ROWS + row] = cv[i];
    }
}

extern "C" cudaError_t blake3_cpu_full(uint32_t *chaining, const field::Field *tile,
    uint32_t *digests, unsigned first, unsigned width, unsigned total, unsigned stride,
    blake3::Key key, bool fold, blake3::Key node_key, cudaStream_t stream) {
    constexpr unsigned threads = 256;
    constexpr unsigned blocks = RESIDENT_ROWS / threads;

    if (total > 256 || width == 0 || first >= total || width > total - first ||
        ((first | width | total) & 15) != 0)
        return cudaErrorInvalidValue;

    if (first + width < total)
        cpu_full_blocks<false, false><<<blocks, threads, 0, stream>>>(
            chaining, tile, digests, first, width, stride, key, node_key);
    else if (fold)
        cpu_full_blocks<true, true><<<blocks, threads, 0, stream>>>(
            chaining, tile, digests, first, width, stride, key, node_key);
    else
        cpu_full_blocks<true, false><<<blocks, threads, 0, stream>>>(
            chaining, tile, digests, first, width, stride, key, node_key);
    return cudaGetLastError();
}

__global__ void blake3_node_kernel(uint32_t *hashes, unsigned stride, unsigned log_next,
    unsigned levels, bool inject, blake3::Key key) {
    constexpr unsigned flags = blake3::MATERIAL | blake3::START | blake3::END | blake3::ROOT;

    const size_t row = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t rows = size_t(1) << log_next;
    uint32_t cv[8] = {};
    if (row < rows) {
        uint32_t *output = hashes + rows + row;
        const uint32_t *left = inject ? output : hashes + 2 * (rows + row);
        const uint32_t *right = inject ? hashes + row : left + 1;
        uint32_t m[16];
#pragma unroll
        for (unsigned i = 0; i < 8; i++) {
            m[i] = left[size_t(i) * stride];
            m[8 + i] = right[size_t(i) * stride];
        }
        blake3::initialize(cv, key);
        blake3::compress(cv, m, 0, 64, flags);
#pragma unroll
        for (unsigned i = 0; i < 8; i++) output[size_t(i) * stride] = cv[i];
    }
    for (unsigned level = 1; level < levels; ++level) {
        const unsigned step = 1 << (level - 1);
        uint32_t m[16];
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            m[i] = cv[i];
            m[i + 8] = __shfl_down_sync(0xffffffffu, cv[i], step);
        }
        if (row < rows && !(row & (2 * step - 1))) {
            blake3::initialize(cv, key);
            blake3::compress(cv, m, 0, 64, flags);
            uint32_t *output = hashes + ((rows + row) >> level);
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) output[size_t(i) * stride] = cv[i];
        }
    }
}
extern "C" cudaError_t blake3_nodes(uint32_t *hashes, unsigned stride, unsigned log_next,
    unsigned levels, bool inject, blake3::Key key, cudaStream_t stream) {
    const unsigned n = 1u << log_next;
    blake3_node_kernel<<<(n + 255) / 256, 256, 0, stream>>>(hashes, stride, log_next, levels, inject, key);
    return cudaGetLastError();
}

// A transcript grinding prefix is word aligned. Its one-word witness therefore
// fits in the pending block, even at 64/1024-byte boundaries. All completed
// prefix chunks are immutable shared storage; nonce threads keep no CV stack.
struct Blake3Prefix {
    uint32_t cv[8];
    uint32_t block[16];
    uint64_t offset;
    uint32_t used;
};
static_assert(sizeof(Blake3Prefix) == 112 && alignof(Blake3Prefix) == 8);
static_assert(offsetof(Blake3Prefix, offset) == 96 && offsetof(Blake3Prefix, used) == 104);
__global__ void blake3_pow_kernel(const __grid_constant__ Blake3Prefix prefix, const uint32_t *frontier,
    uint32_t start, unsigned count, uint32_t mask, blake3::Key key, uint32_t *result) {
    __shared__ uint32_t warp_minima[8];
    const unsigned lane = threadIdx.x & 31;
    uint32_t best = UINT32_MAX;
    const unsigned flags = blake3::MATERIAL | blake3::END |
        (prefix.offset % 1024 == 0 ? blake3::START : 0) | (prefix.offset < 1024 ? blake3::ROOT : 0);
    for (unsigned first = blockIdx.x * blockDim.x + threadIdx.x - lane;
         first < count; first += gridDim.x * blockDim.x) {
        const uint32_t witness = start + first + lane;
        bool hit = false;
        if (first + lane < count) {
            uint32_t cv[8], block[16];
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) cv[i] = prefix.cv[i];
#pragma unroll
            for (unsigned i = 0; i < 16; ++i) block[i] = i == prefix.used / 4 ? witness : prefix.block[i];
            blake3::compress(cv, block, prefix.offset / 1024, prefix.used + 4, flags);
            blake3::finish_tree(cv, prefix.offset / 1024, frontier, 1, key);
            hit = (__byte_perm(cv[7], 0, 0x0123) & mask) == 0;
        }
        const unsigned hits = __ballot_sync(0xffffffffu, hit);
        if (hits) {
            best = start + first + __ffs(hits) - 1;
            break;
        }
    }
    if (lane == 0) warp_minima[threadIdx.x / 32] = best;
    __syncthreads();
    if (threadIdx.x == 0) {
#pragma unroll
        for (uint32_t warp : warp_minima) best = min(best, warp);
        result[blockIdx.x] = best;
    }
}
extern "C" cudaError_t blake3_pow_launch(const Blake3Prefix *state, const uint32_t *frontier,
    uint32_t start, unsigned count, unsigned bits, unsigned blocks, blake3::Key key, uint32_t *result, cudaStream_t stream) {
    blake3_pow_kernel<<<blocks, 256, 0, stream>>>(*state,
        frontier, start, count, (1u << bits) - 1, key, result);
    return cudaGetLastError();
}

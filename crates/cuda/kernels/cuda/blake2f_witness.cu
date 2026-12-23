#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include "native_byte_counts.cuh"

namespace {

#include "blake2f_layout.cuh"
constexpr unsigned THREADS_PER_BLOCK = 64;

struct Blake2fSegment {
    uint32_t step;
    uint32_t row_offset;
    uint16_t round_blk;
    uint8_t row_count;
    uint8_t last_delta;
    uint8_t pad[4];
    uint64_t v_start[16];
    uint64_t m[16];
};
static_assert(sizeof(Blake2fSegment) == 272);
static_assert(offsetof(Blake2fSegment, step) == 0);
static_assert(offsetof(Blake2fSegment, row_offset) == 4);
static_assert(offsetof(Blake2fSegment, round_blk) == 8);
static_assert(offsetof(Blake2fSegment, row_count) == 10);
static_assert(offsetof(Blake2fSegment, last_delta) == 11);
static_assert(offsetof(Blake2fSegment, pad) == 12);
static_assert(offsetof(Blake2fSegment, v_start) == 16);
static_assert(offsetof(Blake2fSegment, m) == 144);

__device__ __constant__ uint8_t SIGMA[10][16] = {
    {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3},
    {11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4},
    {7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8},
    {9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13},
    {2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9},
    {12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11},
    {13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10},
    {6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5},
    {10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0},
};

__device__ __constant__ uint8_t G_IDX[8][4] = {
    {0, 4, 8, 12},
    {1, 5, 9, 13},
    {2, 6, 10, 14},
    {3, 7, 11, 15},
    {0, 5, 10, 15},
    {1, 6, 11, 12},
    {2, 7, 8, 13},
    {3, 4, 9, 14},
};

__device__ __forceinline__ uint64_t rotr64(uint64_t x, unsigned n) {
    return (x >> n) | (x << (64u - n));
}

__device__ __forceinline__ void mix_g_fast(
    uint64_t *v, unsigned a, unsigned b, unsigned c, unsigned d, uint64_t x, uint64_t y
) {
    v[a] = v[a] + v[b] + x;
    v[d] = rotr64(v[d] ^ v[a], 32);
    v[c] = v[c] + v[d];
    v[b] = rotr64(v[b] ^ v[c], 24);
    v[a] = v[a] + v[b] + y;
    v[d] = rotr64(v[d] ^ v[a], 16);
    v[c] = v[c] + v[d];
    v[b] = rotr64(v[b] ^ v[c], 63);
}

__device__ __forceinline__ void write_u8(
    const uint32_t *offsets, uint8_t *data, unsigned col, unsigned row, uint8_t val
) {
    data[size_t(offsets[col]) + row] = val;
}

__device__ __forceinline__ void write_u16(
    const uint32_t *offsets, uint8_t *data, unsigned col, unsigned row, uint16_t val
) {
    reinterpret_cast<uint16_t *>(data + size_t(offsets[col]))[row] = val;
}

__device__ __forceinline__ void write_u64_limbs(
    const uint32_t *offsets, uint8_t *data, unsigned col_base, unsigned row, uint64_t val
) {
    write_u16(offsets, data, col_base + 0, row, uint16_t(val));
    write_u16(offsets, data, col_base + 1, row, uint16_t(val >> 16));
    write_u16(offsets, data, col_base + 2, row, uint16_t(val >> 32));
    write_u16(offsets, data, col_base + 3, row, uint16_t(val >> 48));
}

__device__ __forceinline__ void write_u64_bytes(
    const uint32_t *offsets, uint8_t *data, unsigned col_base, unsigned row, uint64_t val
) {
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        write_u8(offsets, data, col_base + i, row, uint8_t(val >> (8u * i)));
    }
}

__device__ __forceinline__ void count_slot(uint32_t *counts, uint32_t slot) {
    if (!counts) return;
    const unsigned mask = __activemask();
    const unsigned group = __match_any_sync(mask, slot);
    if ((threadIdx.x & 31u) == unsigned(__ffs(group) - 1)) {
        atomicAdd(counts + slot, __popc(group));
    }
}

__device__ __forceinline__ void count_xor_u64(uint32_t *counts, uint64_t lhs, uint64_t rhs) {
    if (!counts) return;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const uint32_t lb = (lhs >> (8u * i)) & 0xffu;
        const uint32_t rb = (rhs >> (8u * i)) & 0xffu;
        count_slot(counts, native_byte::slot((lb << 8) | rb, native_byte::XorByte));
    }
}

__device__ __forceinline__ void count_xor_split7_u64(uint32_t *counts, uint64_t lhs, uint64_t rhs) {
    if (!counts) return;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
        const uint32_t lb = (lhs >> (8u * i)) & 0xffu;
        const uint32_t rb = (rhs >> (8u * i)) & 0xffu;
        count_slot(counts, native_byte::slot((lb << 8) | rb, native_byte::XorSplit7));
    }
}

// One 64-thread block processes one Blake2fSegment (up to 64 contiguous rows):
//   Phase 1: thread 0 expands starting states v_start for all row_count rows into shared memory.
//   Phase 2: all row_count threads run 10 rounds in parallel, scattering coalesced column planes
//            and warp-aggregated ByteCounts.
__global__ __launch_bounds__(THREADS_PER_BLOCK) void blake2f_witness_kernel(
    const Blake2fSegment *segments,
    unsigned segment_count,
    const uint32_t *offsets,
    uint8_t *data,
    uint32_t *byte_counts
) {
    const unsigned seg_idx = blockIdx.x;
    if (seg_idx >= segment_count) return;

    __shared__ uint64_t sh_v[THREADS_PER_BLOCK][16];
    __shared__ uint64_t sh_m[16];

    const Blake2fSegment &seg = segments[seg_idx];
    const unsigned row_count = seg.row_count;
    const unsigned tid = threadIdx.x;

    if (tid < 16) {
        sh_m[tid] = seg.m[tid];
    }
    __syncthreads();

    // Phase 1: thread 0 computes the row_count starting states within this segment.
    if (tid == 0) {
        uint64_t v[16];
#pragma unroll
        for (unsigned w = 0; w < 16; ++w) {
            v[w] = seg.v_start[w];
            sh_v[0][w] = v[w];
        }
        for (unsigned r = 1; r < row_count; ++r) {
            for (unsigned t = 0; t < ROUNDS_PER_ROW; ++t) {
#pragma unroll
                for (unsigned g = 0; g < 8; ++g) {
                    const uint64_t x = sh_m[SIGMA[t][2 * g]];
                    const uint64_t y = sh_m[SIGMA[t][2 * g + 1]];
                    mix_g_fast(v, G_IDX[g][0], G_IDX[g][1], G_IDX[g][2], G_IDX[g][3], x, y);
                }
            }
#pragma unroll
            for (unsigned w = 0; w < 16; ++w) {
                sh_v[r][w] = v[w];
            }
        }
    }
    __syncthreads();

    // Phase 2: coalesced per-row witness fill + warp-aggregated ByteCounts.
    if (tid >= row_count) return;

    const unsigned row = seg.row_offset + tid;
    const unsigned round_blk = unsigned(seg.round_blk) + tid;
    const unsigned delta = (tid + 1 == row_count) ? unsigned(seg.last_delta) : ROUNDS_PER_ROW;

    write_u8(offsets, data, COL_ACTIVE, row, 1);
    write_u16(offsets, data, COL_STEP + 0, row, uint16_t(seg.step));
    write_u16(offsets, data, COL_STEP + 1, row, uint16_t(seg.step >> 16));
    write_u16(offsets, data, COL_ROUND_BLK, row, uint16_t(round_blk));
    write_u8(offsets, data, COL_TAKE + (delta - 1), row, 1);

    // 2 x BitRange(13) for round_blk and (6552 - round_blk)
    count_slot(byte_counts, native_byte::slot(8192u + round_blk, native_byte::BitRange));
    count_slot(byte_counts, native_byte::slot(8192u + (MAX_ROUND_BLK - round_blk), native_byte::BitRange));

    uint64_t v[16];
#pragma unroll
    for (unsigned w = 0; w < 16; ++w) {
        v[w] = sh_v[tid][w];
    }

    // Write v_in_ac (v[0..4], v[8..12] as u16 limbs) and v_in_bd (v[4..8], v[12..16] as bytes).
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        write_u64_limbs(offsets, data, COL_V_IN_AC + i * 4, row, v[i]);
        write_u64_limbs(offsets, data, COL_V_IN_AC + (i + 4) * 4, row, v[8 + i]);
        write_u64_bytes(offsets, data, COL_V_IN_BD + i * 8, row, v[4 + i]);
        write_u64_bytes(offsets, data, COL_V_IN_BD + (i + 4) * 8, row, v[12 + i]);
    }

    // Write m[0..16] as u16 limbs.
#pragma unroll
    for (unsigned w = 0; w < 16; ++w) {
        write_u64_limbs(offsets, data, COL_M + w * 4, row, sh_m[w]);
    }

    uint64_t v_snap[16];
    // Hard tail-row invariant: ALWAYS run all 10 rounds and count all 2,560 mixed byte lookups
    // (plus the 2 BitRange(13) lookups above = 2,562 RequestByte lookups per active row);
    // snapshot v_out ONLY at t + 1 == delta.
    for (unsigned t = 0; t < ROUNDS_PER_ROW; ++t) {
        for (unsigned g = 0; g < 8; ++g) {
            const unsigned ai = G_IDX[g][0];
            const unsigned bi = G_IDX[g][1];
            const unsigned ci = G_IDX[g][2];
            const unsigned di = G_IDX[g][3];
            const uint64_t x = sh_m[SIGMA[t][2 * g]];
            const uint64_t y = sh_m[SIGMA[t][2 * g + 1]];

            const uint64_t a = v[ai];
            const uint64_t bv = v[bi];
            const uint64_t cv = v[ci];
            const uint64_t d = v[di];

            const unsigned base = COL_G_ROUNDS + (t * 8 + g) * 72;

            const uint64_t a1 = a + bv + x;
            write_u64_bytes(offsets, data, base + 0, row, a1);

            const uint64_t xor_d1 = d ^ a1;
            write_u64_bytes(offsets, data, base + 8, row, xor_d1);
            count_xor_u64(byte_counts, d, a1);
            const uint64_t d1 = rotr64(xor_d1, 32);

            const uint64_t c1 = cv + d1;
            write_u64_bytes(offsets, data, base + 16, row, c1);

            const uint64_t xor_b1 = bv ^ c1;
            write_u64_bytes(offsets, data, base + 24, row, xor_b1);
            count_xor_u64(byte_counts, bv, c1);
            const uint64_t b1 = rotr64(xor_b1, 24);

            const uint64_t a2 = a1 + b1 + y;
            write_u64_bytes(offsets, data, base + 32, row, a2);

            const uint64_t xor_d2 = d1 ^ a2;
            write_u64_bytes(offsets, data, base + 40, row, xor_d2);
            count_xor_u64(byte_counts, d1, a2);
            const uint64_t d2 = rotr64(xor_d2, 16);

            const uint64_t c2 = c1 + d2;
            write_u64_bytes(offsets, data, base + 48, row, c2);

            const uint64_t xor_b2 = b1 ^ c2;
            count_xor_split7_u64(byte_counts, b1, c2);
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) {
                const uint8_t xb = uint8_t(xor_b2 >> (8u * i));
                write_u8(offsets, data, base + 56 + i, row, xb >> 7);
                write_u8(offsets, data, base + 64 + i, row, xb & 0x7fu);
            }
            const uint64_t b2 = rotr64(xor_b2, 63);

            v[ai] = a2;
            v[bi] = b2;
            v[ci] = c2;
            v[di] = d2;
        }
        if (t + 1 == delta) {
#pragma unroll
            for (unsigned w = 0; w < 16; ++w) {
                v_snap[w] = v[w];
            }
        }
    }

#pragma unroll
    for (unsigned w = 0; w < 16; ++w) {
        write_u64_limbs(offsets, data, COL_V_OUT + w * 4, row, v_snap[w]);
    }
}

}  // namespace

extern "C" cudaError_t native_blake2f_witness(
    const Blake2fSegment *segments,
    uint32_t segment_count,
    const uint32_t *offsets,
    uint8_t *data,
    uint32_t *byte_counts,
    cudaStream_t stream
) {
    if (segment_count == 0) {
        return cudaSuccess;
    }
    blake2f_witness_kernel<<<segment_count, THREADS_PER_BLOCK, 0, stream>>>(
        segments, segment_count, offsets, data, byte_counts
    );
    return cudaGetLastError();
}

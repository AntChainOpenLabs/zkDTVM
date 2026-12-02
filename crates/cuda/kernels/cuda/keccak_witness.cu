#include <cuda_runtime.h>
#include <stdint.h>
#include <stddef.h>
#include "native_byte_counts.cuh"
#include "field.cuh"

namespace {
constexpr unsigned lanes = 25;
constexpr unsigned rounds = 24;
constexpr unsigned word_bytes = 8;
constexpr unsigned calls_per_block = 16;
// Pad the per-plane stride to an odd number of shared-memory words.
constexpr unsigned tile_stride = calls_per_block + 4;
constexpr unsigned theta_splits = 22;

struct Record {
    uint32_t step, addr;
    uint64_t state[lanes];
};
static_assert(sizeof(Record) == 208);

enum Column {
    Active, Step, Round, RoundLo, RoundHi, Before, After, IotaChi, IotaAux,
    Parity, CLow, Delta, Theta, ThetaLow, ChiParts, ColumnCount
};

struct Layout {
    uint32_t column[2][ColumnCount];
    uint32_t rotate[lanes];
    uint32_t split_index[lanes];
    uint64_t constant[rounds];
};
static_assert(sizeof(Layout) == 512);

// One byte of each Keccak word fits in one shared tile. A producer warp
// writes one call, then output warps scatter whole contiguous call spans.
enum TileColumn {
    TileBefore = 0,
    TileAfter = TileBefore + lanes,
    TileTheta = TileAfter + lanes,
    TileThetaLow = TileTheta + lanes,
    TileParity = TileThetaLow + theta_splits,
    TileCLow = TileParity + 20,
    TileDelta = TileCLow + 5,
    TileIotaChi = TileDelta + 5,
    TileIotaAux,
    TileColumns
};

struct Writer {
    uint8_t *call;
    uint32_t *counts;

    __device__ void byte(unsigned column, unsigned v) const {
        call[column * tile_stride] = uint8_t(v);
    }

    __device__ void count(unsigned slot) const {
        if (!counts) return;
        const unsigned group = __match_any_sync(__activemask(), slot);
        if ((threadIdx.x & 31) == unsigned(__ffs(group) - 1)) atomicAdd(counts + slot, __popc(group));
    }

    __device__ void pair(unsigned opcode, unsigned a, unsigned b) const {
        count(native_byte::slot(a * 256 + b, opcode));
    }
};

__device__ uint64_t rotl(uint64_t word, unsigned n) {
    return n == 0 ? word : (word << n) | (word >> (64 - n));
}

__device__ unsigned source(unsigned lane) {
    const unsigned x = lane % 5, y = lane / 5;
    return 5 * x + (x + 3 * y) % 5;
}

__device__ unsigned at(uint64_t word, unsigned byte) { return (word >> (8 * byte)) & 255; }
__device__ uint64_t word_from(uint64_t word, unsigned lane) {
    return __shfl_sync(0xffffffffu, static_cast<unsigned long long>(word), lane);
}

__device__ unsigned trace_column(const uint32_t *col, unsigned tile, unsigned byte) {
    if (tile < TileAfter) return col[Before] + word_bytes * (tile - TileBefore) + byte;
    if (tile < TileTheta) return col[After] + word_bytes * (tile - TileAfter) + byte;
    if (tile < TileThetaLow) return col[Theta] + word_bytes * (tile - TileTheta) + byte;
    if (tile < TileParity) return col[ThetaLow] + word_bytes * (tile - TileThetaLow) + byte;
    if (tile < TileCLow) return col[Parity] + word_bytes * (tile - TileParity) + byte;
    if (tile < TileDelta) return col[CLow] + word_bytes * (tile - TileCLow) + byte;
    if (tile < TileIotaChi) return col[Delta] + word_bytes * (tile - TileDelta) + byte;
    const unsigned iota = byte == 0 ? 0 : byte == 1 ? 1 : byte == 3 ? 2 : 3;
    return col[tile == TileIotaChi ? IotaChi : IotaAux] + iota;
}

// One warp carries the permutation state, with lane i owning word i.
// Full warp shuffles precede the trace writes and byte-demand atomics.
__global__ __launch_bounds__(calls_per_block * 32) void keccak_witness(const Record *records, unsigned count,
    const __grid_constant__ Layout layout,
    const uint32_t *offsets, uint8_t *data, uint32_t *bytes) {
    __shared__ uint8_t tile[TileColumns * tile_stride];
    const unsigned first_call = blockIdx.x * calls_per_block;
    const unsigned input_slot = threadIdx.x / 32;
    const unsigned call = first_call + input_slot;
    const unsigned output_slot = threadIdx.x % calls_per_block;
    const unsigned output_call = first_call + output_slot;
    const unsigned lane = threadIdx.x % 32;
    const unsigned x = lane % 5, y = lane / 5;
    const unsigned src = source(lane);
    uint64_t state = call < count && lane < lanes ? records[call].state[lane] : 0;
    const Writer w{tile + input_slot, bytes};

    for (unsigned round = 0; round < rounds; ++round) {
        const auto &col = layout.column[round%2];
        uint64_t column[5];
        uint64_t parity = 0;
#pragma unroll
        for (unsigned i = 0; i < 5; ++i) {
            column[i] = word_from(state, x + 5 * i);
            parity ^= column[i];
        }
        const uint64_t c_left = word_from(parity, (x + 4) % 5);
        const uint64_t c_right = rotl(word_from(parity, (x + 1) % 5), 1);
        const uint64_t delta = c_left ^ c_right;
        const uint64_t theta = state ^ delta;
        const uint64_t remote_theta = word_from(theta, src);
        const uint64_t permuted = rotl(remote_theta, layout.rotate[src]);
        const uint64_t neighbor = word_from(permuted, 5 * y + (x + 1) % 5);
        const uint64_t second = word_from(permuted, 5 * y + (x + 2) % 5);
        const uint64_t both = neighbor & second;
        const uint64_t chi = permuted ^ (second ^ both);
        const uint64_t rc = layout.constant[round];
        const uint64_t next = chi ^ (lane == 0 ? rc : 0);
        const unsigned row = (round / 2) * count + output_call;
        if (round % 2 == 0 && threadIdx.x < calls_per_block && output_call < count) {
            const uint32_t step = records[output_call].step;
            data[size_t(offsets[col[Active]]) + row] = 1;
            reinterpret_cast<uint16_t *>(data + offsets[col[Step]])[row] = uint16_t(step);
            reinterpret_cast<uint16_t *>(data + offsets[col[Step] + 1])[row] = uint16_t(step >> 16);
            data[size_t(offsets[col[Round]]) + row] = uint8_t(round);
            data[size_t(offsets[col[RoundLo] + (round/2) % 2]) + row] = 1;
            data[size_t(offsets[col[RoundHi] + round / 4]) + row] = 1;
        }
        const unsigned shift = layout.rotate[lane < lanes ? lane : 0] % 8;
        for (unsigned byte = 0; byte < word_bytes; ++byte) {
            if (call < count && lane < lanes) {
                if (y == 0) {
                    unsigned prefix = at(column[0], byte);
#pragma unroll
                    for (unsigned i = 1; i < 4; ++i) {
                        const unsigned limb = at(column[i], byte);
                        w.pair(native_byte::XorByte, prefix, limb);
                        prefix ^= limb;
                        w.byte(TileParity + 4 * x + i - 1, prefix);
                    }
                    const unsigned last = at(column[4], byte);
                    w.pair(native_byte::xor_split(7), prefix, last);
                    prefix ^= last;
                    w.byte(TileParity + 4 * x + 3, prefix >> 7);
                    w.byte(TileCLow + x, prefix & 127);
                    w.pair(native_byte::XorByte, at(c_left, byte), at(c_right, byte));
                    w.byte(TileDelta + x, at(delta, byte));
                }
                const unsigned input = at(state, byte);
                const unsigned t = at(theta, byte);
                w.byte(TileBefore + lane, input);
                if (shift == 0) {
                    w.pair(native_byte::XorByte, input, at(delta, byte));
                    w.byte(TileTheta + lane, t);
                } else {
                    const unsigned bits = 8 - shift;
                    w.pair(native_byte::xor_split(bits), input, at(delta, byte));
                    w.byte(TileTheta + lane, t >> bits);
                    w.byte(TileThetaLow + layout.split_index[lane], t & ((1u << bits) - 1));
                }
                const uint32_t raw = at(chi, byte);
                const uint32_t source_byte = at(permuted, byte);
                constexpr uint32_t active_lanes = (1u << lanes) - 1u;
                const unsigned input_row = (round / 2) * count + call;
                for (unsigned group = 0; group < 3; ++group) {
                    const unsigned digit = (source_byte >> (3 * group)) & 7u;
                    const unsigned result = (raw >> (3 * group)) & 7u;
                    unsigned index=0, input_lo=0, input_hi=0, output_lo=0, output_hi=0;
#pragma unroll
                    for (unsigned k=0; k<5; ++k) {
                        const unsigned v=__shfl_sync(active_lanes, digit, 5*y+k);
                        const unsigned o=__shfl_sync(active_lanes, result, 5*y+k);
                        index |= v << (3*k);
                        if (k<3) {
                            input_lo |= v << (9*k);
                            output_lo |= o << (9*k);
                        } else {
                            input_hi |= v << (9*(k-3));
                            output_hi |= o << (9*(k-3));
                        }
                    }
                    if (x==0) {
                        w.count(native_byte::slot(index,native_byte::KeccakChi));
                        if (group<2) {
                            const unsigned pos = col[ChiParts] + ((y * word_bytes + byte) * 2 + group) * 4;
                            reinterpret_cast<uint32_t *>(data+offsets[pos])[input_row] = field::Field::from_u32_dynamic(input_lo).val;
                            reinterpret_cast<uint16_t *>(data+offsets[pos+1])[input_row] = uint16_t(input_hi);
                            reinterpret_cast<uint32_t *>(data+offsets[pos+2])[input_row] = field::Field::from_u32_dynamic(output_lo).val;
                            reinterpret_cast<uint16_t *>(data+offsets[pos+3])[input_row] = uint16_t(output_hi);
                        }
                    }
                }
                if (lane == 0 && (byte == 0 || byte == 1 || byte == 3 || byte == 7)) {
                    w.byte(TileIotaChi, raw);
                    w.byte(TileIotaAux, at(rc,byte));
                    w.pair(native_byte::XorByte, raw, at(rc,byte));
                }
                if ((round & 1u) != 0 && (byte & 1u) == 0)
                    w.pair(native_byte::U8Range, at(next,byte), at(next,byte+1));
                w.byte(TileAfter + lane, at(next, byte));
            }
            __syncthreads();
            if (output_call < count) {
                const unsigned end = (byte == 0 || byte == 1 || byte == 3 || byte == 7)
                    ? TileColumns : TileIotaChi;
                const unsigned begin = round % 2 == 0 ? TileBefore : TileAfter;
                for (unsigned slot = begin + threadIdx.x / calls_per_block; slot < end; slot += 32) {
                    const unsigned column = trace_column(col, slot, byte);
                    data[size_t(offsets[column]) + row] = tile[slot * tile_stride + output_slot];
                }
            }
            __syncthreads();
        }
        state = next;
    }
}
}

extern "C" cudaError_t native_keccak_witness(
    const Record *records, unsigned count, const Layout *layout, const uint32_t *offsets,
    uint8_t *data, uint32_t *byte_counts, cudaStream_t stream) {
    if (count == 0) return cudaSuccess;
    keccak_witness<<<(count + calls_per_block - 1) / calls_per_block, calls_per_block * 32, 0, stream>>>(
        records, count, *layout, offsets, data, byte_counts);
    return cudaGetLastError();
}



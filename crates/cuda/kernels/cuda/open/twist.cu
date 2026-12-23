// Streaming CUDA Twist prover for instruction-ordered register files.
// Reads bit-packed selectors and 1-, 2-, or 4-byte Main columns directly.
#include "matrix_read.cuh"
#include <cub/device/device_scan.cuh>
#include <cub/block/block_scan.cuh>
#include <thrust/iterator/reverse_iterator.h>

using E = field::QuinticExt;
using F = field::Field;

constexpr unsigned READ_POINTS = 6;
constexpr unsigned WRITE_POINTS = 7;
constexpr unsigned WRITE_COLUMNS = 7;
constexpr unsigned READ_COLUMNS = 19;

// Keep the existing scratch ABI. Source ports are always enabled, so each
// needs 32 keys. The old-value port may be disabled with any low four bits.
constexpr unsigned READ_PAIRS = 2 * 32 * 32 + 48 * 48;
constexpr unsigned READ_COEFFICIENTS = READ_POINTS * 3 * 40 * 40;
static_assert(READ_POINTS * READ_PAIRS <= READ_COEFFICIENTS);
constexpr unsigned COEFFICIENTS = READ_COEFFICIENTS + WRITE_POINTS * 32 * 32;

// One more compressed generation if all pairwise lookup values
// fit in the four unused selector planes.
constexpr unsigned PACK_MIN_HEIGHT = 1u << 14;
static_assert(81 * 81 + 4 * 256 <= 4 * (PACK_MIN_HEIGHT / 8));
static_assert(81 + 4 * 16 <= 4 * (512 / 4));

struct TwistWeights {
    E values[3];
};

struct TwistSelectors {
    E bit[5][2];
};

struct TwistQuarterWeights {
    E weight[4], word_high[3][4];
    TwistSelectors selector[4];
};

struct TwistAddressWeights {
    E values[32];
};

// These cache entries are used only at Boolean time coordinates. The read
// and write endpoints still evaluate the committed Main columns directly.
struct TwistAccess {
    uint32_t selectors;
    uint64_t words[4];

    DEVICE_FORCEINLINE unsigned address(unsigned port) const {
        return (selectors >> (6 * port)) & 31;
    }
    DEVICE_FORCEINLINE bool writes() const { return (selectors >> 18) & 1; }
};

DEVICE_FORCEINLINE uint64_t twist_canonical_word(const MatrixRead &main, unsigned lo, unsigned row) {
    uint64_t word = 0;
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i)
        word |= uint64_t((main.at<F>(lo + i, row) * F(1)).val) << (16 * i);
    return word;
}

struct TwistMix { E power[3]; };

DEVICE_FORCEINLINE F twist_limb(uint64_t word, unsigned i) {
    return F::from_u32_dynamic(unsigned(word >> (16 * i)) & 65535);
}

DEVICE_FORCEINLINE E twist_mix_word(uint64_t word, TwistMix eta) {
    E v(twist_limb(word, 0));
    #pragma unroll
    for (unsigned i = 1; i < 4; ++i) v = v + eta.power[i - 1].mul_base(twist_limb(word, i));
    return v;
}

DEVICE_FORCEINLINE TwistAccess twist_access(MatrixRead main, unsigned base, unsigned row) {
    TwistAccess access{};
    #pragma unroll
    for (unsigned p = 0; p < 3; ++p) {
        const unsigned c = base + 12 * p;
        const unsigned msb = !main.at<F>(c + 1, row).is_zero();
        const bool enabled = p < 2 || msb || !main.at<F>(c, row).is_zero();
        unsigned addr = msb;
        #pragma unroll
        for (unsigned b = 4; b <= 7; ++b) addr = 2 * addr + !main.at<F>(c + b, row).is_zero();
        access.selectors |= (addr | (unsigned(enabled) << 5)) << (6 * p);
        access.words[p] = twist_canonical_word(main, c + 8, row);
    }
    access.selectors |= unsigned(!main.at<F>(base + 36, row).is_zero()) << 18;
    access.words[3] = twist_canonical_word(main, base + 37, row);
    return access;
}

struct TwistEventRows {
    const uint32_t *data;
    unsigned height;

    DEVICE_FORCEINLINE unsigned selector(unsigned p, unsigned row) const {
        return (data[row] >> (6 * p)) & 63;
    }
    DEVICE_FORCEINLINE bool writes(unsigned row) const { return (data[row] & (1u << 18)) != 0; }
    DEVICE_FORCEINLINE uint64_t word(unsigned p, unsigned row) const {
        return reinterpret_cast<const uint64_t *>(data + height)[size_t(p) * height + row];
    }
    DEVICE_FORCEINLINE F limb(unsigned p, unsigned row, unsigned i) const {
        return twist_limb(word(p, row), i);
    }
    DEVICE_FORCEINLINE E delta(unsigned row, TwistMix eta) const {
        E v(limb(3, row, 0) - limb(2, row, 0));
        #pragma unroll
        for (unsigned i = 1; i < 4; ++i)
            v = v + eta.power[i - 1].mul_base(limb(3, row, i) - limb(2, row, i));
        return v;
    }
};

template <unsigned Width>
DEVICE_FORCEINLINE void twist_reduce_block(const E (&acc)[Width], E *out) {
    __shared__ E warps[Width][8];
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x >> 5;
    const auto warp_sum = [](E value) {
        for (unsigned offset = 16; offset != 0; offset >>= 1) {
            #pragma unroll
            for (unsigned i = 0; i < 5; ++i) {
                value.bases[i] = value.bases[i] +
                    F(__shfl_down_sync(0xffffffffu, value.bases[i].val, offset));
            }
        }
        return value;
    };
    for (unsigned c = 0; c < Width; ++c) {
        const E value = warp_sum(acc[c]);
        if (lane == 0) warps[c][warp] = value;
    }
    __syncthreads();
    if (warp == 0) {
        for (unsigned c = 0; c < Width; ++c) {
            const E value = warp_sum(lane < (blockDim.x >> 5) ? warps[c][lane] : E::zero());
            if (lane == 0) out[size_t(c) * gridDim.x + blockIdx.x] = value;
        }
    }
}

// Summarize the last write in each grain, then prefix-scan in
// register-major order. A seed is newer than every entry of the prior register.
__global__ void twist_block_scan_kernel(MatrixRead main, unsigned col, unsigned grains,
    uint64_t *writes, uint32_t *events) {
    __shared__ int latest[32];
    const unsigned t = threadIdx.x, grain = blockIdx.x, start = grain * blockDim.x;
    if (t < 32) latest[t] = -1;
    __syncthreads();
    const TwistAccess a = twist_access(main, col, start + t);
    const size_t height = size_t(grains) * blockDim.x;
    events[start + t] = a.selectors;
    #pragma unroll
    for (unsigned p = 0; p < 4; ++p)
        reinterpret_cast<uint64_t *>(events + height)[p * height + start + t] = a.words[p];
    if (a.writes()) atomicMax(latest + a.address(2), int(t));
    __syncthreads();
    if (t < 32) {
        const unsigned base = t * (grains + 1), pos = base + grain + 1;
        // Low half is the event index plus one, zero selects the register seed.
        if (!grain) writes[base] = uint64_t(base + 1) << 32;
        writes[pos] = latest[t] < 0 ? 0 : (uint64_t(pos + 1) << 32)
            | (start + latest[t] + 1);
    }
}

struct NewerWrite {
    __host__ __device__ __forceinline__ uint64_t operator()(uint64_t left, uint64_t right) const {
        return left < right ? right : left;
    }
};

__global__ void twist_prefix_words_kernel(
    const uint64_t *writes, unsigned blocks, uint64_t *before,
    const uint64_t *initial, TwistEventRows events
) {
    const unsigned b = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned reg = blockIdx.y;
    const uint64_t *entries = writes + reg * (blocks + 1);
    if (b < blocks) {
        const unsigned index = uint32_t(entries[b]);
        before[b * 32 + reg] = index ? events.word(3, index - 1) : initial[reg];
    }
}

EXTERN cudaError_t twist_register_prefix_cuda(
    void *temporary, size_t *bytes, MatrixRead main, unsigned col, unsigned grain, unsigned num_blocks,
    const uint64_t *initial, uint64_t *writes, uint64_t *before,
    uint32_t *events, cudaStream_t stream
) {
    if (temporary) {
        twist_block_scan_kernel<<<num_blocks, grain, 0, stream>>>(main, col, num_blocks, writes, events);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;
    }
    auto status = cub::DeviceScan::InclusiveScan(
        temporary, *bytes, writes, writes, NewerWrite{}, 32u * (num_blocks + 1), stream);
    if (status != cudaSuccess || !temporary) return status;
    twist_prefix_words_kernel<<<dim3((num_blocks + 127) / 128, 32), 128, 0, stream>>>(
        writes, num_blocks, before, initial, {events, num_blocks * grain});
    return cudaGetLastError();
}

// Two read addresses per warp keep the original number of wide accumulators.
// Subtracting the observed word from every writer column absorbs the linear term:
// the 32 address equality weights sum to one, also after every sumcheck fold.
struct TwistLimbSum {
    int64_t lo[5], hi[5];

    DEVICE_FORCEINLINE void add(E demand, uint32_t state, uint32_t observed) {
        const int dl = int(state & 65535) - int(observed & 65535);
        const int dh = int(state >> 16) - int(observed >> 16);
        #pragma unroll
        for (unsigned i = 0; i < 5; ++i) {
            lo[i] += int64_t(demand.bases[i].val) * dl;
            hi[i] += int64_t(demand.bases[i].val) * dh;
        }
    }

    DEVICE_FORCEINLINE E finish(E eta) const {
        // A grain has at most 768 reads of 16-bit limbs. Signed sums fit in 58 bits.
        E a, b;
        #pragma unroll
        for (unsigned i = 0; i < 5; ++i) {
            int64_t l = lo[i] % int64_t(F::get_p()), h = hi[i] % int64_t(F::get_p());
            a.bases[i] = F(unsigned(l < 0 ? l + F::get_p() : l));
            b.bases[i] = F(unsigned(h < 0 ? h + F::get_p() : h));
        }
        return a + eta * b;
    }
};

__global__ void twist_histogram_kernel(const uint32_t *events, unsigned grains, unsigned blocks,
    const uint64_t *before, const E *low_weights, const E *grain_eq, E eta, E *partial) {
    // Keep the output tile count fixed. Four warps allow finer scheduling
    // when the two halves of a register keep many accumulators live.
    constexpr unsigned warps = 4;
    __shared__ E sums[warps][2][32];
    const unsigned bank = blockIdx.x % 16, tile = blockIdx.x / 16;
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5, height = 256 * grains;
    const TwistEventRows source{events, height};
    E total[2] = {};
    for (unsigned g = tile * warps + warp; g < grains; g += warps * blocks) {
        uint64_t initial = before[g * 32 + lane];
        TwistLimbSum acc[2][2] = {};
        for (unsigned sub = 0; sub < 256; sub += 32) {
            const unsigned row = g * 256 + sub + lane;
            const uint32_t tag = events[row];
            const uint64_t after = source.word(3, row);
            unsigned writes = __ballot_sync(0xffffffffu, (tag >> 18) & 1u);
            #pragma unroll
            for (unsigned bit = 1; bit < 32; bit <<= 1) {
                const unsigned set = __ballot_sync(0xffffffffu, (tag >> 12) & bit);
                writes &= lane & bit ? set : ~set;
            }
            #pragma unroll
            for (unsigned p = 0; p < 3; ++p) {
                const unsigned selector = (tag >> (6 * p)) & 63;
                const unsigned hit = __ballot_sync(0xffffffffu, (selector >> 1) == (16 + bank));
                if (!hit) continue;
                const uint64_t word = source.word(p, row);
                const unsigned b0 = __ballot_sync(0xffffffffu, selector & 1u);
                #pragma unroll
                for (unsigned k = 0; k < 2; ++k) {
                    unsigned rows = hit & (k ? b0 : ~b0);
                    while (rows) {
                        const unsigned t = __ffs(rows) - 1;
                        const unsigned prior = writes & ((1u << t) - 1);
                        const uint64_t written = __shfl_sync(0xffffffffu, after, 31 - __clz(prior | 1u));
                        const uint64_t observed = __shfl_sync(0xffffffffu, word, t);
                        const uint64_t state = prior ? written : initial;
                        const E demand = low_weights[p * 256 + sub + t];
                        acc[k][0].add(demand, uint32_t(state), uint32_t(observed));
                        acc[k][1].add(demand, uint32_t(state >> 32), uint32_t(observed >> 32));
                        rows &= rows - 1;
                    }
                }
            }
            const uint64_t last = __shfl_sync(0xffffffffu, after, 31 - __clz(writes | 1u));
            if (writes) initial = last;
        }
        const E high = grain_eq[g];
        #pragma unroll
        for (unsigned k = 0; k < 2; ++k)
            total[k] = total[k] + high * (acc[k][0].finish(eta) + (eta * eta) * acc[k][1].finish(eta));
    }
    #pragma unroll
    for (unsigned k = 0; k < 2; ++k) sums[warp][k][lane] = total[k];
    __syncthreads();
    if (warp < 2) {
        E result = E::zero();
        #pragma unroll
        for (unsigned w = 0; w < warps; ++w) result = result + sums[w][warp][lane];
        partial[((2 * bank + warp) * 32 + lane) * blocks + tile] = result;
    }
}

EXTERN cudaError_t twist_histogram_cuda(const uint32_t *events, unsigned grains, unsigned blocks,
    const uint64_t *before, const void *low_weights, const void *grain_eq, const void *eta,
    void *out, cudaStream_t stream) {
    twist_histogram_kernel<<<16 * blocks, 128, 0, stream>>>(events, grains, blocks, before,
        static_cast<const E *>(low_weights), static_cast<const E *>(grain_eq),
        *static_cast<const E *>(eta), static_cast<E *>(out));
    return cudaGetLastError();
}

struct TwistSum {
    __device__ E operator()(E a, E b) const { return a + b; }
};

// One CTA per grain. The state at row t excludes its own write.
__global__ void twist_fill_val_table_kernel(TwistEventRows events,
    const uint64_t *before, TwistMix eta, TwistAddressWeights addr_w, E *out) {
    using Scan = cub::BlockScan<E, 256>;
    __shared__ typename Scan::TempStorage scratch;
    __shared__ E initial;
    const unsigned t = threadIdx.x, g = blockIdx.x, row = 256 * g + t;
    if (t < 32) {
        E v = twist_mix_word(before[g * 32 + t], eta) * addr_w.values[t];
        for (unsigned d = 16; d; d /= 2) {
            #pragma unroll
            for (unsigned i = 0; i < 5; ++i)
                v.bases[i] = v.bases[i] + F(__shfl_down_sync(0xffffffffu, v.bases[i].val, d));
        }
        if (!t) initial = v;
    }
    E delta = E::zero();
    if (events.writes(row)) {
        unsigned k = events.selector(2, row) & 31;
        delta = addr_w.values[k] * events.delta(row, eta);
    }
    E prefix;
    Scan(scratch).ExclusiveScan(delta, prefix, E::zero(), TwistSum{});
    __syncthreads();
    out[row] = initial + prefix;
}

EXTERN cudaError_t twist_fill_val_table_cuda(const uint32_t *events, unsigned grains,
    const void *before, const void *eta, const void *weights, void *out, cudaStream_t stream) {
    twist_fill_val_table_kernel<<<grains, 256, 0, stream>>>({events, 256 * grains},
        static_cast<const uint64_t *>(before), *static_cast<const TwistMix *>(eta),
        *static_cast<const TwistAddressWeights *>(weights), static_cast<E *>(out));
    return cudaGetLastError();
}

// A quarter-folded bit has only 16 possible values (81 for the
// first bit of a read, whose disabled factor is zero). Store five
// small lookup indices in one E slot. One or two folds expand the
// usual column-major layout before the CPU tail can see it.
template<bool Read>
DEVICE_FORCEINLINE void twist_quarter_lut(const TwistQuarterWeights &q, E *dst) {
    constexpr unsigned first = Read ? 81 : 16;
    const unsigned i = threadIdx.x;
    if (blockIdx.x || blockIdx.z || i >= first + 64) return;
    const unsigned b = i < first ? 0 : 1 + ((i - first) >> 4);
    unsigned digits = i < first ? i : (i - first) & 15;
    E v = E::zero();
    #pragma unroll
    for (unsigned k = 0; k < 4; ++k) {
        const unsigned digit = Read && !b ? digits % 3 : digits % 2;
        digits = Read && !b ? digits / 3 : digits / 2;
        if (digit < 2) v = v + q.selector[k].bit[b][digit];
    }
    dst[i] = v;
}

template<bool Read>
DEVICE_FORCEINLINE E twist_quarter_code(TwistEventRows events, unsigned p, unsigned i, unsigned quarter) {
    E code{};
    #pragma unroll
    for (unsigned b = 1; b < 5; ++b) code.bases[b].val = (Read ? 81 : 16) + 16 * (b - 1);
    #pragma unroll
    for (unsigned q = 0; q < 4; ++q) {
        const unsigned s = events.selector(p, i + q * quarter);
        const unsigned top = Read && !(s & 32) ? 2 : ((s >> 4) & 1);
        code.bases[0].val += top * (Read ? (q == 0 ? 1 : q == 1 ? 3 : q == 2 ? 9 : 27) : 1u << q);
        #pragma unroll
        for (unsigned b = 1; b < 5; ++b) code.bases[b].val += ((s >> (4 - b)) & 1) << q;
    }
    return code;
}

// Materialize the quarter-folded read factors without time EQ.
DEVICE_FORCEINLINE void twist_read_materialize_quarter_body(
    TwistEventRows events, const E *time, unsigned quarter,
    const TwistQuarterWeights &weights, E *out
) {
    const unsigned i = blockIdx.x * 256u + threadIdx.x;
    if (i >= quarter) return;
    const unsigned p = blockIdx.z;
    if (p == 3) {
        E state = E::zero();
        for (unsigned q = 0; q < 4; ++q) state = state + weights.weight[q] * time[i + q * quarter];
        out[i] = state;
        return;
    }
    E word = E::zero();
    #pragma unroll
    for (unsigned q = 0; q < 4; ++q) {
        const unsigned row = i + q * quarter;
        word = word + weights.weight[q].mul_base(events.limb(p, row, 0));
        #pragma unroll
        for (unsigned i = 1; i < 4; ++i)
            word = word + weights.word_high[i - 1][q].mul_base(events.limb(p, row, i));
    }
    out += size_t(1 + 6 * p) * quarter + i;
    out[0] = twist_quarter_code<true>(events, p, i, quarter);
    out[5 * quarter] = word;
}

// Assign consecutive warps to ports modulo three. Every warp keeps a
// constant port so its transcript weight can follow the entire sum.
template<bool Packed>
DEVICE_FORCEINLINE void twist_read_table_round_body(const E *lut,
    const E *table, const E *prefix_eq, unsigned half, unsigned skip, TwistWeights weights, E *partial
) {
    E acc[READ_POINTS] = {};
    const unsigned warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const unsigned p = warp % 3, lane = threadIdx.x & 31;
    const unsigned count = ((gridDim.x * blockDim.x >> 5) + 2 - p) / 3;
    {
        const size_t stride = size_t(2) * half;
        const E *port = table + (1 + 6 * p) * stride;
        for (unsigned i = (warp / 3) * 32 + lane; i < half; i += count * 32) {
            const E eq = prefix_eq[i];
            // Pair affine factors into quadratics. Their second forward
            // difference is twice the product of the two slopes.
            E q[3], d[3], dd[3], first[3];
            #pragma unroll
            for (unsigned k = 0; k < 3; ++k) {
                const auto get = [&](unsigned c, unsigned row) {
                    if (Packed && c < 5) return lut[port[row].bases[c].val];
                    return port[c * stride + row];
                };
                const E a0 = get(2 * k, i), a1 = get(2 * k, i + half);
                E b0 = get(2 * k + 1, i), b1 = get(2 * k + 1, i + half);
                // EQ is independent of the current coordinate.
                if (k == 2) {
                    b0 = (b0 - table[i]) * eq;
                    b1 = (b1 - table[i + half]) * eq;
                }
                const E q0 = a0 * b0, q1 = a1 * b1;
                const E slope = q1 - q0;
                const E lead = (a1 - a0) * (b1 - b0);
                dd[k] = lead + lead;
                const E step1 = slope + dd[k];
                q[k] = q1 + step1;  // q(2)
                d[k] = step1 + dd[k];  // q(3) - q(2)
                first[k] = skip == 0 ? q1 : q0;
            }
            acc[0] = acc[0] + first[0] * first[1] * first[2];
            #pragma unroll
            for (unsigned x = 1; x < READ_POINTS; ++x) {
                acc[x] = acc[x] + q[0] * q[1] * q[2];
                #pragma unroll
                for (unsigned k = 0; k < 3; ++k) {
                    q[k] = q[k] + d[k];
                    d[k] = d[k] + dd[k];
                }
            }
        }
        #pragma unroll
        for (unsigned x = 0; x < READ_POINTS; ++x) acc[x] = acc[x] * weights.values[p];
    }
    twist_reduce_block(acc, partial);
}

DEVICE_FORCEINLINE bool twist_packed(unsigned height, unsigned half) {
    return half * 8 == height || (height >= PACK_MIN_HEIGHT && half * 16 == height);
}

DEVICE_FORCEINLINE void twist_pair_lut(const E *lut, E *dst, bool read, unsigned idx, E r) {
    const unsigned n = read ? 81 : 16;
    if (idx >= n * n + 4 * 256) return;
    const unsigned base = idx < n * n ? 0 : n + ((idx - n * n) / 256) * 16;
    const unsigned i = idx < n * n ? idx : (idx - n * n) % 256;
    const unsigned width = idx < n * n ? n : 16;
    const E a = lut[base + i % width], b = lut[base + i / width];
    dst[idx] = a + r * (b - a);
}

// Fold each column from the most significant bit, pairing rows i and i + half.
DEVICE_FORCEINLINE void twist_fold_columns_body(bool extend, bool packed, const E *lut, const E *in, E *out, unsigned cols, unsigned half, E r) {
    const size_t total = size_t(cols) * half;
    const size_t idx = size_t(blockIdx.x) * 256u + threadIdx.x;
    if (idx >= total) return;
    const unsigned c = idx / half;
    const unsigned i = idx % half;
    const E *src = in + size_t(c) * (size_t(2) * half);
    if (packed) {
        const bool read = cols == READ_COLUMNS;
        if (extend) twist_pair_lut(lut, out + (read ? 2 : 1) * half, read, idx, r);
        const unsigned b = cols == READ_COLUMNS ? (c ? (c - 1) % 6 : 5) : c;
        if (b < 5) {
            if (b) return;
            const E x = src[i], y = src[i + half];
            if (extend) {
                const unsigned n = read ? 81 : 16;
                E code{};
                #pragma unroll
                for (unsigned k = 0; k < 5; ++k) {
                    const unsigned base = k ? n + (k - 1) * 16 : 0;
                    const unsigned dst = k ? n * n + (k - 1) * 256 : 0;
                    code.bases[k].val =
                        dst + (x.bases[k].val - base) + (k ? 16 : n) * (y.bases[k].val - base);
                }
                out[idx] = code;
                return;
            }
            #pragma unroll
            for (unsigned k = 0; k < 5; ++k) {
                const E a = lut[x.bases[k].val], z = lut[y.bases[k].val];
                out[idx + size_t(k) * half] = a + r * (z - a);
            }
            return;
        }
    }
    const E a = src[i];
    const E b = src[i + half];
    out[idx] = a + r * (b - a);
}

// ExclusiveScan permits identical input and output. Reverse iterators preserve
// time order and make the final row's value exactly the exit challenge.
EXTERN cudaError_t twist_suffix_scan_cuda(void *scratch, size_t *bytes, void *values,
    unsigned rows, const void *exit_weight, cudaStream_t stream) {
    auto reverse = thrust::make_reverse_iterator(static_cast<E *>(values) + rows);
    return cub::DeviceScan::ExclusiveScan(scratch, *bytes, reverse, reverse, TwistSum{},
        *static_cast<const E *>(exit_weight), rows, stream);
}

DEVICE_FORCEINLINE void twist_write_quarter_body(TwistEventRows events, const E *time,
    unsigned quarter, const TwistQuarterWeights &weights, E *out) {
    const unsigned i = blockIdx.x * 256u + threadIdx.x;
    if (i >= quarter) return;
    E delta = E::zero(), lt = E::zero();
    #pragma unroll
    for (unsigned q = 0; q < 4; ++q) {
        const unsigned row = i + q * quarter;
        const E weight = weights.weight[q];
        delta = delta + weight.mul_base(events.limb(3, row, 0) - events.limb(2, row, 0));
        #pragma unroll
        for (unsigned i = 1; i < 4; ++i)
            delta = delta + weights.word_high[i - 1][q].mul_base(events.limb(3, row, i) -
                                                                 events.limb(2, row, i));
        lt = lt + weight * time[row];
    }
    out[i] = twist_quarter_code<false>(events, 2, i, quarter);
    out[5 * quarter + i] = delta;
    out[6 * quarter + i] = lt;
}

// Write sumcheck round on column-major WRITE_COLUMNS * (2*half) table.
template<bool Packed>
DEVICE_FORCEINLINE void twist_write_table_round_body(const E *lut, const E *table, unsigned half, E *partial) {
    E acc[WRITE_POINTS] = {};
    const size_t stride = size_t(2) * half;
    const unsigned step = gridDim.x * blockDim.x;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < half; i += step) {
        const E *port = table;
        // Pair affine factors into quadratics. Their second forward
        // difference is twice the product of the two slopes.
        E q[3], d[3], dd[3], first[3];
        #pragma unroll
        for (unsigned k = 0; k < 3; ++k) {
            const auto get = [&](unsigned c, unsigned row) {
                if (Packed && c < 5) return lut[port[row].bases[c].val];
                return port[c * stride + row];
            };
            const E a0 = get(2 * k, i), a1 = get(2 * k, i + half);
            E b0 = get(2 * k + 1, i), b1 = get(2 * k + 1, i + half);
            const E q0 = a0 * b0, q1 = a1 * b1;
            const E slope = q1 - q0;
            const E lead = (a1 - a0) * (b1 - b0);
            dd[k] = lead + lead;
            const E step1 = slope + dd[k];
            q[k] = q1 + step1;  // q(2)
            d[k] = step1 + dd[k];  // q(3) - q(2)
            first[k] = q0;
        }
        const E *lt = table + 6 * stride + i;
        const E slope = lt[half] - lt[0];
        E time = lt[half] + slope;
        acc[0] = acc[0] + (first[0] * first[1]) * (first[2] * lt[0]);
        #pragma unroll
        for (unsigned x = 1; x < WRITE_POINTS; ++x) {
            acc[x] = acc[x] + (q[0] * q[1]) * (q[2] * time);
            time = time + slope;
            #pragma unroll
            for (unsigned k = 0; k < 3; ++k) {
                q[k] = q[k] + d[k];
                d[k] = d[k] + dd[k];
            }
        }
    }
    twist_reduce_block(acc, partial);
}

// One descriptor per independent transcript. The y dimension selects its member.
// For packed tables, all members have the same height and column layout.
struct TwistRoundJob {
    TwistEventRows events;
    const E *raw_time, *eq;
    E *coefficients;
    TwistMix eta;
    E challenge;
    TwistWeights weights;
    TwistSelectors selectors;
    TwistQuarterWeights quarter;
    unsigned skip;
};

DEVICE_FORCEINLINE unsigned twist_read_key(unsigned sel) {
    return (sel & 32) ? (sel & 31) : 32 + (sel & 15);
}

__global__ void twist_selector_pairs(TwistSelectors selectors, TwistWeights weights,
    unsigned skip, E *table) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= COEFFICIENTS) return;
    const bool read = i < READ_COEFFICIENTS;
    const unsigned k = read ? i : i - READ_COEFFICIENTS;
    if (read && k >= READ_PAIRS * READ_POINTS) return;
    const unsigned inner = read ? k % READ_PAIRS : k % 1024;
    const unsigned port = inner < 2048 ? inner / 1024 : 2;
    const unsigned keys = port == 2 ? 48 : 32;
    const unsigned a = (inner - port * 1024) / keys, b = (inner - port * 1024) % keys;
    const unsigned point = read ? k / READ_PAIRS : k / 1024;
    const F x = F::from_u32_dynamic(point + (point >= (read ? skip : 1u)));
    const auto lerp = [&](E v, E w) { return v + (w - v).mul_base(x); };
    E weight = E::one();
    #pragma unroll
    for (unsigned j = 0; j < 5; ++j) {
        E u = selectors.bit[j][(a >> (4 - j)) & 1], v = selectors.bit[j][(b >> (4 - j)) & 1];
        weight =
            weight * lerp(j == 0 && a >= 32 ? E::zero() : u, j == 0 && b >= 32 ? E::zero() : v);
    }
    table[i] = read ? weight * weights.values[port] : weight;
}

EXTERN cudaError_t twist_selector_pairs_cuda(const void *selectors, const void *weights, unsigned skip,
    void *table, cudaStream_t stream) {
    twist_selector_pairs<<<(COEFFICIENTS + 255) / 256, 256, 0, stream>>>(
        *static_cast<const TwistSelectors *>(selectors),
        *static_cast<const TwistWeights *>(weights), skip, static_cast<E *>(table));
    return cudaGetLastError();
}

// Read each event pair once. Interpolation on the mixed word is
// linear, so all samples can share the two mixed endpoints.
template<bool Read>
__global__ void twist_first_round(const TwistRoundJob *jobs, unsigned half, E *partial) {
    constexpr unsigned points = Read ? READ_POINTS : WRITE_POINTS;
    const auto &j = jobs[blockIdx.y];
    const TwistEventRows events = j.events;
    E acc[points] = {};
    for (unsigned i = blockIdx.x * 256u + threadIdx.x; i < half; i += 256 * gridDim.x) {
        const unsigned b = i + half;
        const unsigned skip = Read ? j.skip : 1;
        if (!Read && !events.writes(i) && !events.writes(b)) continue;
        const E t0 = j.raw_time[i], t1 = j.raw_time[b];
        if constexpr (Read) {
            const E eq = j.eq[i];
            #pragma unroll 1
            for (unsigned p = 0; p < 3; ++p) {
                const unsigned lo = events.selector(p, i), hi = events.selector(p, b);
                if (!((lo | hi) & 32)) continue;
                const E *f = j.coefficients + p * 1024 + twist_read_key(lo) * (p == 2 ? 48 : 32) +
                             twist_read_key(hi);
                const E a = (twist_mix_word(events.word(p, i), j.eta) - t0) * eq;
                const E z = (twist_mix_word(events.word(p, b), j.eta) - t1) * eq;
                const E delta = z - a;
                E v = skip ? a : z;
                #pragma unroll
                for (unsigned x = 0; x < points; ++x) {
                    acc[x] = acc[x] + f[x * READ_PAIRS] * v;
                    v = x == 0 ? z + delta : v + delta;
                }
            }
        } else {
            const E *f = j.coefficients + READ_COEFFICIENTS + (events.selector(2, i) & 31) * 32 +
                         (events.selector(2, b) & 31);
            // The AIR forces zero delta at every disabled knot.
            const E v = events.delta(i, j.eta), z = events.delta(b, j.eta);
            E q = v * t0;
            const E q1 = z * t1, lead = (z - v) * (t1 - t0), dd = lead + lead;
            E d = q1 - q + dd;
            #pragma unroll
            for (unsigned x = 0; x < points; ++x) {
                acc[x] = acc[x] + f[x * 1024] * q;
                q = (x == 0 ? q1 : q) + d;
                d = d + dd;
            }
        }
    }
    twist_reduce_block(acc, partial + size_t(blockIdx.y) * points * gridDim.x);
}

// Round 1 has four Boolean rows at offsets 0,1,2,3 times half.
// The first challenge folds (0,2) and (1,3). The first sample
// uses just one of these pairs, all other samples use both.
template<bool Read>
struct TwistSplit {
    static constexpr unsigned points = Read ? READ_POINTS : WRITE_POINTS;
    // The disabled read's first factor is zero. Its bit 3 remains live.
    static constexpr unsigned radix = Read ? 6 : 4;
    static constexpr unsigned high_pairs = radix * radix;
    static constexpr unsigned pairs = 64 + high_pairs;
    static constexpr unsigned full = 4096 + high_pairs * high_pairs;
    static constexpr unsigned size = pairs + (points - 1) * full;
    static_assert(size <= (Read ? READ_COEFFICIENTS : COEFFICIENTS));

    DEVICE_FORCEINLINE static unsigned high(unsigned s) {
        return ((s >> 3) & 3) + ((Read && !(s & 32)) ? 4 : 0);
    }
    DEVICE_FORCEINLINE static E sample(const E *table, unsigned x, unsigned skip,
        unsigned lo0, unsigned lo1, unsigned hi0, unsigned hi1) {
        if (!x) return table[skip ? lo0 : lo1] * table[64 + (skip ? hi0 : hi1)];
        table += pairs + (x - 1) * full;
        return table[lo0 + 64 * lo1] * table[4096 + hi0 + high_pairs * hi1];
    }
};

template<bool Read>
__global__ void twist_split_build(const TwistRoundJob *jobs) {
    using L = TwistSplit<Read>;
    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= L::size) return;
    const auto &j = jobs[blockIdx.y];
    const bool endpoint = idx < L::pairs;
    const unsigned slab = endpoint ? idx : (idx - L::pairs) % L::full;
    const unsigned offset = endpoint ? 64 : 4096;
    const bool high = slab >= offset;
    unsigned key = high ? slab - offset : slab;
    unsigned k[4];
    #pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        k[i] = high ? key % L::radix : key % 8;
        key = high ? key / L::radix : key / 8;
    }
    const F x = F::from_u32_dynamic(endpoint ? 0 : 2 + (idx - L::pairs) / L::full);
    E product = E::one();
    #pragma unroll
    for (unsigned b = 0; b < 3; ++b) {
        if (high && b == 2) break;
        const unsigned bit = high ? b : b + 2;
        const auto get = [&](unsigned slot, unsigned v) {
            if (Read && !bit && v >= 4) return E::zero();
            return j.quarter.selector[slot].bit[bit][(v >> ((high ? 1 : 2) - b)) & 1];
        };
        const E a = get(0, k[0]) + get(2, k[1]);
        const E b1 = get(0, k[2]) + get(2, k[3]);
        const E factor = endpoint ? a : a + (b1 - a).mul_base(x);
        product = b == 0 ? factor : product * factor;
    }
    j.coefficients[idx] = product;
}

template<bool Read>
__global__ void twist_split_round(const TwistRoundJob *jobs, unsigned half, E *partial) {
    using L = TwistSplit<Read>;
    const auto &j = jobs[blockIdx.y];
    const TwistEventRows events = j.events;
    E acc[L::points] = {};
    for (unsigned i = blockIdx.x * 256u + threadIdx.x; i < half; i += 256 * gridDim.x) {
        const unsigned skip = Read ? j.skip : 1;
        const unsigned a = i, b = i + half, c = i + 2 * half, d = i + 3 * half;
        if (!Read && !events.writes(a) && !events.writes(b) &&
            !events.writes(c) && !events.writes(d)) continue;
        const auto fold = [&](E v, E w) { return v + j.challenge * (w - v); };
        const E time0 = fold(j.raw_time[a], j.raw_time[c]);
        const E time1 = fold(j.raw_time[b], j.raw_time[d]);
        #pragma unroll 1
        for (unsigned p = Read ? 0 : 2; p < 3; ++p) {
            const unsigned s0 = events.selector(p, a), s1 = events.selector(p, b);
            const unsigned s2 = events.selector(p, c), s3 = events.selector(p, d);
            if (Read && !((s0 | s1 | s2 | s3) & 32)) continue;
            const unsigned lo0 = (s0 & 7) + 8 * (s2 & 7), lo1 = (s1 & 7) + 8 * (s3 & 7);
            const unsigned hi0 = L::high(s0) + L::radix * L::high(s2);
            const unsigned hi1 = L::high(s1) + L::radix * L::high(s3);
            const auto word = [&](unsigned row) {
                if constexpr (Read) return twist_mix_word(events.word(p, row), j.eta);
                else return events.delta(row, j.eta);
            };
            E v0 = fold(word(a), word(c)), v1 = fold(word(b), word(d));
            if constexpr (Read) {
                const E weight = j.eq[i] * j.weights.values[p];
                v0 = (v0 - time0) * weight;
                v1 = (v1 - time1) * weight;
            }
            const E lead = (v1 - v0) * (time1 - time0);
            const E dd = Read ? E::zero() : lead + lead;
            E v = Read ? (skip ? v0 : v1) : v0 * time0;
            const E q1 = Read ? v1 : v1 * time1;
            E d1 = Read ? v1 - v0 : q1 - v + dd;
            #pragma unroll
            for (unsigned x = 0; x < L::points; ++x) {
                const E factor = L::sample(j.coefficients, x, skip, lo0, lo1, hi0, hi1);
                acc[x] = acc[x] + factor * v;
                v = (x == 0 ? q1 : v) + d1;
                if (!Read) d1 = d1 + dd;
            }
        }
    }
    twist_reduce_block(acc, partial + size_t(blockIdx.y) * L::points * gridDim.x);
}

template<bool Read>
static cudaError_t twist_split_cuda(const TwistRoundJob *jobs, unsigned half, dim3 grid,
    E *out, cudaStream_t stream) {
    // Stream order retires Read0 before its scratch is reused by Read1.
    // Write0 still needs the tail. Write1 can reuse the entire allocation.
    const dim3 pre((TwistSplit<Read>::size + 255) / 256, grid.y);
    twist_split_build<Read><<<pre, 256, 0, stream>>>(jobs);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    twist_split_round<Read><<<grid, 256, 0, stream>>>(jobs, half, out);
    return cudaGetLastError();
}

enum class TwistRound : unsigned {
    Read0, Read1, ReadQuarter, ReadTable, ReadFold,
    Write0, Write1, WriteQuarter, WriteTable, WriteFold
};

template <TwistRound R>
__global__ void twist_batch_round(const TwistRoundJob *jobs, unsigned half, const E *in, E *out) {
    constexpr unsigned cols = R == TwistRound::ReadFold ? READ_COLUMNS : WRITE_COLUMNS;
    const unsigned member = blockIdx.y;
    const auto &j = jobs[member];
    if constexpr (R == TwistRound::ReadQuarter) {
        twist_quarter_lut<true>(j.quarter, out + (size_t(member) * READ_COLUMNS + 2) * half);
        twist_read_materialize_quarter_body(j.events, j.raw_time, half, j.quarter,
                                            out + size_t(member) * READ_COLUMNS * half);
    } else if constexpr (R == TwistRound::ReadTable) {
        if (twist_packed(j.events.height, half)) {
            twist_read_table_round_body<true>(
                in + (size_t(member) * READ_COLUMNS + 2) * 2 * half,
                in + size_t(member) * READ_COLUMNS * 2 * half, j.eq, half, j.skip, j.weights,
                out + size_t(member) * READ_POINTS * gridDim.x);
        } else {
            twist_read_table_round_body<false>(
                nullptr, in + size_t(member) * READ_COLUMNS * 2 * half, j.eq, half, j.skip,
                j.weights, out + size_t(member) * READ_POINTS * gridDim.x);
        }
    } else if constexpr (R == TwistRound::WriteQuarter) {
        twist_quarter_lut<false>(j.quarter, out + (size_t(member) * WRITE_COLUMNS + 1) * half);
        twist_write_quarter_body(j.events, j.raw_time, half, j.quarter,
                                 out + size_t(member) * WRITE_COLUMNS * half);
    } else if constexpr (R == TwistRound::WriteTable) {
        if (twist_packed(j.events.height, half)) {
            twist_write_table_round_body<true>(
                in + (size_t(member) * WRITE_COLUMNS + 1) * 2 * half,
                in + size_t(member) * WRITE_COLUMNS * 2 * half, half,
                out + size_t(member) * WRITE_POINTS * gridDim.x);
        } else {
            twist_write_table_round_body<false>(
                nullptr, in + size_t(member) * WRITE_COLUMNS * 2 * half, half,
                out + size_t(member) * WRITE_POINTS * gridDim.x);
        }
    } else {
        const size_t stride = size_t(cols) * half;
        const E *lut = in + 2 * (member * stride + (cols == READ_COLUMNS ? 2 : 1) * half);
        twist_fold_columns_body(j.events.height >= PACK_MIN_HEIGHT && half * 8 == j.events.height,
                                twist_packed(j.events.height, half), lut, in + member * 2 * stride,
                                out + member * stride, cols, half, j.challenge);
    }
}

EXTERN cudaError_t twist_batch_round_cuda(TwistRound round, const TwistRoundJob *jobs,
                                         unsigned members, unsigned half, unsigned blocks,
                                         const void *input, void *output, cudaStream_t stream) {
    const dim3 grid(blocks, members, round == TwistRound::ReadQuarter ? 4 : 1);
    const auto *in = static_cast<const E *>(input);
    auto *out = static_cast<E *>(output);
    switch (round) {
#define TWIST_ROUND(name) \
    case TwistRound::name: \
        twist_batch_round<TwistRound::name><<<grid, 256, 0, stream>>>(jobs, half, in, out); \
        break
        case TwistRound::Read0:
            twist_first_round<true><<<grid, 256, 0, stream>>>(jobs, half, out);
            break;
        case TwistRound::Read1: return twist_split_cuda<true>(jobs, half, grid, out, stream);
        TWIST_ROUND(ReadQuarter);
        case TwistRound::ReadTable:
            twist_batch_round<TwistRound::ReadTable><<<grid, 128, 0, stream>>>(
                jobs, half, in, out);
            break;
        TWIST_ROUND(ReadFold);
        case TwistRound::Write0:
            twist_first_round<false><<<grid, 256, 0, stream>>>(jobs, half, out);
            break;
        case TwistRound::Write1: return twist_split_cuda<false>(jobs, half, grid, out, stream);
        TWIST_ROUND(WriteQuarter);
        case TwistRound::WriteTable:
            twist_batch_round<TwistRound::WriteTable><<<grid, 128, 0, stream>>>(
                jobs, half, in, out);
            break;
        TWIST_ROUND(WriteFold);
#undef TWIST_ROUND
    }
    return cudaGetLastError();
}

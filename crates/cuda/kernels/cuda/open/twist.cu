// Streaming CUDA Twist prover for instruction-ordered register files.
// Reads packed 1/2/4-byte Main columns directly.
#include "matrix_read.cuh"
#include <cub/device/device_scan.cuh>
#include <cub/block/block_scan.cuh>
#include <thrust/iterator/reverse_iterator.h>

using E = field::QuinticExt;
using F = field::Field;

constexpr unsigned READ_POINTS = 4;
constexpr unsigned WRITE_POINTS = 6;
constexpr unsigned READ_COLUMNS = 13;

struct TwistWeights {
    E values[3];
};

struct TwistSelectors {
    E high[4];
    E mid[4];
    E low[2];
};

struct TwistQuarterWeights {
    E weight[4], word_high[4];
    TwistSelectors selector[4];
};

struct TwistAddressWeights {
    E values[32];
};

constexpr unsigned NO_READ = 4;

DEVICE_FORCEINLINE unsigned twist_high(const MatrixRead &main, unsigned base, unsigned row) {
    for (unsigned i = 0; i < NO_READ; ++i) {
        if (!main.at<F>(base + i, row).is_zero()) return i;
    }
    return NO_READ;
}

DEVICE_FORCEINLINE unsigned twist_low_bits(const MatrixRead &main, unsigned base, unsigned row) {
    unsigned mid = 0;
    if (!main.at<F>(base + 4, row).is_zero()) mid = 1;
    else if (!main.at<F>(base + 5, row).is_zero()) mid = 2;
    else if (!main.at<F>(base + 6, row).is_zero()) mid = 3;
    const unsigned low = main.at<F>(base + 7, row).is_zero() ? 0u : 1u;
    return (mid << 1) | low;
}

// These cache entries are used only at Boolean time coordinates. The read
// and write endpoints still evaluate the committed Main columns directly.
struct TwistAccess {
    uint32_t selectors;
    uint32_t words[4];

    DEVICE_FORCEINLINE unsigned address(unsigned port) const { return (selectors >> (6 * port)) & 31; }
    DEVICE_FORCEINLINE bool writes() const { return (selectors >> 18) & 1; }
};

DEVICE_FORCEINLINE uint32_t twist_canonical_word(const MatrixRead &main, unsigned lo, unsigned row) {
    const uint32_t low = (main.at<F>(lo, row) * F(1)).val;
    const uint32_t high = (main.at<F>(lo + 1, row) * F(1)).val;
    return low | (high << 16);
}

DEVICE_FORCEINLINE E twist_mix_word(uint32_t word, E eta) {
    return E(F::from_u32_dynamic(word & 0xffff)) + eta.mul_base(F::from_u32_dynamic(word >> 16));
}

DEVICE_FORCEINLINE TwistAccess twist_access(MatrixRead main, unsigned base, unsigned row) {
    TwistAccess access{};
    #pragma unroll
    for (unsigned p = 0; p < 3; ++p) {
        const unsigned c = base + 10 * p;
        const unsigned hi = twist_high(main, c, row);
        const unsigned addr = ((hi & 3) << 3) | twist_low_bits(main, c, row);
        access.selectors |= (addr | (unsigned(hi != NO_READ) << 5)) << (6 * p);
        access.words[p] = twist_canonical_word(main, c + 8, row);
    }
    access.selectors |= unsigned(!main.at<F>(base + 30, row).is_zero()) << 18;
    access.words[3] = twist_canonical_word(main, base + 31, row);
    return access;
}

struct TwistEventRows {
    const uint32_t *data;
    unsigned height;

    DEVICE_FORCEINLINE unsigned selector(unsigned p, unsigned row) const { return (data[row] >> (6 * p)) & 63; }
    DEVICE_FORCEINLINE unsigned high(unsigned p, unsigned row) const {
        const unsigned s = selector(p, row);
        return s & 32 ? (s & 31) >> 3 : NO_READ;
    }
    DEVICE_FORCEINLINE bool writes(unsigned row) const { return (data[row] & (1u << 18)) != 0; }
    DEVICE_FORCEINLINE uint32_t word(unsigned p, unsigned row) const { return data[size_t(p + 1) * height + row]; }
    DEVICE_FORCEINLINE F limb(unsigned p, unsigned row, bool high) const {
        const uint32_t w = word(p, row);
        return F::from_u32_dynamic(high ? w >> 16 : w & 65535);
    }
    DEVICE_FORCEINLINE E delta(unsigned row, E eta) const {
        return E(limb(3, row, false) - limb(2, row, false)) + eta.mul_base(limb(3, row, true) - limb(2, row, true));
    }
};

DEVICE_FORCEINLINE void twist_load_read_port(TwistEventRows events, unsigned p, unsigned row,
    unsigned high, E eta, const TwistSelectors &sel, E state, E (&port)[4]) {
    const unsigned k = events.selector(p, row) & 7;
    port[0] = high == NO_READ ? E::zero() : sel.high[high];
    port[1] = sel.mid[k >> 1];
    port[2] = sel.low[k & 1u];
    port[3] = twist_mix_word(events.word(p, row), eta) - state;
}

DEVICE_FORCEINLINE void twist_load_write_row(TwistEventRows events, const E *lt,
    unsigned row, E eta, const TwistSelectors &sel, E (&out)[6]) {
    const unsigned k = events.selector(2, row) & 31;
    out[0] = events.writes(row) ? E::one() : E::zero();
    out[1] = sel.high[k >> 3];
    out[2] = sel.mid[(k >> 1) & 3];
    out[3] = sel.low[k & 1];
    out[4] = events.delta(row, eta);
    out[5] = lt[row];
}

DEVICE_FORCEINLINE E twist_eval_write(const E (&cur)[6]) {
    return cur[0] * cur[1] * cur[2] * cur[3] * cur[4] * cur[5];
}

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
            const E value = warp_sum(lane < 8 ? warps[c][lane] : E::zero());
            if (lane == 0) out[size_t(c) * gridDim.x + blockIdx.x] = value;
        }
    }
}

// Summarize the last write in each grain, then prefix-scan in
// register-major order. A seed is newer than every entry of the prior register.
__global__ void twist_block_scan_kernel(MatrixRead main, unsigned col, unsigned grains,
    const uint32_t *initial, uint64_t *writes, uint32_t *events) {
    __shared__ int latest[32];
    const unsigned t = threadIdx.x, grain = blockIdx.x, start = grain * blockDim.x;
    if (t < 32) latest[t] = -1;
    __syncthreads();
    const TwistAccess a = twist_access(main, col, start + t);
    const size_t height = size_t(grains) * blockDim.x;
    events[start + t] = a.selectors;
    #pragma unroll
    for (unsigned p = 0; p < 4; ++p) events[(1 + p) * height + start + t] = a.words[p];
    if (a.writes()) atomicMax(latest + a.address(2), int(t));
    __syncthreads();
    if (t < 32) {
        const unsigned base = t * (grains + 1), pos = base + grain + 1;
        if (!grain) writes[base] = (uint64_t(base + 1) << 32) | initial[t];
        writes[pos] = latest[t] < 0 ? 0 : (uint64_t(pos + 1) << 32)
            | twist_canonical_word(main, col + 31, start + latest[t]);
    }
}

struct NewerWrite {
    __host__ __device__ __forceinline__ uint64_t operator()(uint64_t left, uint64_t right) const {
        return left < right ? right : left;
    }
};

__global__ void twist_prefix_words_kernel(
    const uint64_t *writes, unsigned blocks, uint32_t *before
) {
    const unsigned b = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned reg = blockIdx.y;
    const uint64_t *entries = writes + reg * (blocks + 1);
    if (b < blocks) before[b * 32 + reg] = uint32_t(entries[b]);
}

EXTERN cudaError_t twist_register_prefix_cuda(
    void *temporary, size_t *bytes, MatrixRead main, unsigned col, unsigned grain, unsigned num_blocks,
    const uint32_t *initial, uint64_t *writes, uint32_t *before,
    uint32_t *events, cudaStream_t stream
) {
    if (temporary) {
        twist_block_scan_kernel<<<num_blocks, grain, 0, stream>>>(main, col, num_blocks, initial, writes, events);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess) return status;
    }
    auto status = cub::DeviceScan::InclusiveScan(
        temporary, *bytes, writes, writes, NewerWrite{}, 32u * (num_blocks + 1), stream);
    if (status != cudaSuccess || !temporary) return status;
    twist_prefix_words_kernel<<<dim3((num_blocks + 127) / 128, 32), 128, 0, stream>>>(
        writes, num_blocks, before);
    return cudaGetLastError();
}

// Each warp handles one grain and four read addresses. Lane j tracks writer j.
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
    const uint32_t *before, const E *low_weights, const E *grain_eq, E eta, E *partial) {
    __shared__ E sums[8][4][32];
    const unsigned bank = blockIdx.x % 8, tile = blockIdx.x / 8;
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5, height = 256 * grains;
    E total[4] = {};
    for (unsigned g = tile * 8 + warp; g < grains; g += 8 * blocks) {
        uint32_t initial = before[g * 32 + lane];
        TwistLimbSum acc[4] = {};
        for (unsigned sub = 0; sub < 256; sub += 32) {
            const unsigned row = g * 256 + sub + lane;
            const uint32_t tag = events[row];
            const uint32_t after = events[size_t(4) * height + row];
            unsigned writes = __ballot_sync(0xffffffffu, (tag >> 18) & 1u);
            #pragma unroll
            for (unsigned bit = 1; bit < 32; bit <<= 1) {
                const unsigned set = __ballot_sync(0xffffffffu, (tag >> 12) & bit);
                writes &= lane & bit ? set : ~set;
            }
            #pragma unroll
            for (unsigned p = 0; p < 3; ++p) {
                const unsigned selector = (tag >> (6 * p)) & 63;
                const uint32_t word = events[size_t(1 + p) * height + row];
                const unsigned hit = __ballot_sync(0xffffffffu, (selector >> 2) == (8 + bank));
                if (!hit) continue;
                const unsigned b0 = __ballot_sync(0xffffffffu, selector & 1u);
                const unsigned b1 = __ballot_sync(0xffffffffu, selector & 2u);
                #pragma unroll
                for (unsigned k = 0; k < 4; ++k) {
                    unsigned rows = hit & (k & 1 ? b0 : ~b0) & (k & 2 ? b1 : ~b1);
                    while (rows) {
                        const unsigned t = __ffs(rows) - 1;
                        const unsigned prior = writes & ((1u << t) - 1);
                        const uint32_t written = __shfl_sync(0xffffffffu, after, 31 - __clz(prior));
                        const uint32_t observed = __shfl_sync(0xffffffffu, word, t);
                        acc[k].add(low_weights[p * 256 + sub + t], prior ? written : initial, observed);
                        rows &= rows - 1;
                    }
                }
            }
            const uint32_t last = __shfl_sync(0xffffffffu, after, 31 - __clz(writes));
            if (writes) initial = last;
        }
        const E high = grain_eq[g];
        #pragma unroll
        for (unsigned k = 0; k < 4; ++k) total[k] = total[k] + high * acc[k].finish(eta);
    }
    #pragma unroll
    for (unsigned k = 0; k < 4; ++k) sums[warp][k][lane] = total[k];
    __syncthreads();
    if (warp < 4) {
        E result = E::zero();
        #pragma unroll
        for (unsigned w = 0; w < 8; ++w) result = result + sums[w][warp][lane];
        partial[(32 + (4 * bank + warp) * 32 + lane) * blocks + tile] = result;
    }
    if (!bank && !warp) partial[lane * blocks + tile] = E::zero();
}

EXTERN cudaError_t twist_histogram_cuda(const uint32_t *events, unsigned grains, unsigned blocks,
    const uint32_t *before, const void *low_weights, const void *grain_eq, const void *eta,
    void *out, cudaStream_t stream) {
    twist_histogram_kernel<<<8 * blocks, 256, 0, stream>>>(events, grains, blocks, before,
        static_cast<const E *>(low_weights), static_cast<const E *>(grain_eq),
        *static_cast<const E *>(eta), static_cast<E *>(out));
    return cudaGetLastError();
}

struct TwistSum {
    __device__ E operator()(E a, E b) const { return a + b; }
};

// One CTA per grain. The state at row t excludes its own write.
__global__ void twist_fill_val_table_kernel(TwistEventRows events,
    const uint32_t *before, E eta, TwistAddressWeights addr_w, E *out) {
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
        static_cast<const uint32_t *>(before), *static_cast<const E *>(eta),
        *static_cast<const TwistAddressWeights *>(weights), static_cast<E *>(out));
    return cudaGetLastError();
}

// Stream each port separately. A port absent at all original knots has an
// identically zero enable polynomial in this round, regardless of its values.
DEVICE_FORCEINLINE void twist_read_raw_round_body(
    TwistEventRows events, const E *val_table, const E *prefix_eq,
    unsigned pairs, unsigned skip, E first, E eta, TwistWeights weights, TwistSelectors sel, E *partial
) {
    E acc[READ_POINTS];
    for (unsigned x = 0; x < READ_POINTS; ++x) acc[x] = E::zero();
    const unsigned step = gridDim.x * 256u;
    for (unsigned i = blockIdx.x * 256u + threadIdx.x; i < pairs; i += step) {
        const E eq = prefix_eq[i];
        for (unsigned p = 0; p < 3; ++p) {
            const unsigned high0 = events.high(p, i);
            const unsigned high1 = events.high(p, i + pairs);
            unsigned high2 = NO_READ, high3 = NO_READ;
            {
                high2 = events.high(p, i + 2u * pairs);
                high3 = events.high(p, i + 3u * pairs);
            }
            if (high0 == NO_READ && high1 == NO_READ && high2 == NO_READ && high3 == NO_READ) continue;
            E a[4], b[4], delta[4];
            const auto load = [&](unsigned row, unsigned high, E (&out)[4]) {
                twist_load_read_port(events, p, row, high, eta, sel, val_table[row], out);
            };
            load(i, high0, a);
            load(i + pairs, high1, b);
            {
                E next[4];
                load(i + 2u * pairs, high2, next);
                #pragma unroll
                for (unsigned c = 0; c < 4; ++c) a[c] = a[c] + first * (next[c] - a[c]);
                load(i + 3u * pairs, high3, next);
                #pragma unroll
                for (unsigned c = 0; c < 4; ++c) b[c] = b[c] + first * (next[c] - b[c]);
            }
            #pragma unroll
            for (unsigned c = 0; c < 4; ++c) {
                delta[c] = b[c] - a[c];
                if (skip == 0) a[c] = b[c];
            }
            const E weight = eq * weights.values[p];
            for (unsigned x = 0; x < READ_POINTS; ++x) {
                acc[x] = acc[x] + a[0] * a[1] * a[2] * a[3] * weight;
                #pragma unroll
                for (unsigned c = 0; c < 4; ++c) {
                    a[c] = a[c] + delta[c];
                    if (x + 1 == skip) a[c] = a[c] + delta[c];
                }
            }
        }
    }
    twist_reduce_block(acc, partial);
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
    E high = E::zero(), mid = E::zero(), low = E::zero(), word = E::zero();
    #pragma unroll
    for (unsigned q = 0; q < 4; ++q) {
        const unsigned row = i + q * quarter;
        const unsigned h = events.high(p, row), k = (events.selector(p, row) & 7);
        const auto &s = weights.selector[q];
        if (h < NO_READ) high = high + s.high[h];
        mid = mid + s.mid[k >> 1];
        low = low + s.low[k & 1];
        word = word + weights.weight[q].mul_base(events.limb(p, row, false))
                    + weights.word_high[q].mul_base(events.limb(p, row, true));
    }
    out += size_t(1 + 4 * p) * quarter + i;
    out[0] = high;
    out[quarter] = mid;
    out[2 * quarter] = low;
    out[3 * quarter] = word;
}

// All read ports share the state and time EQ. Two warps evaluate one port
// over 64 consecutive pairs, then the CTA combines the weighted port sums.
DEVICE_FORCEINLINE void twist_read_table_round_body(
    const E *table, const E *prefix_eq, unsigned half, unsigned skip, TwistWeights weights, E *partial
) {
    E acc[READ_POINTS] = {};
    const unsigned p = threadIdx.x >> 6, lane = threadIdx.x & 63;
    if (p < 3) {
        const size_t stride = size_t(2) * half;
        const E *port = table + (1 + 4 * p) * stride;
        for (unsigned i = blockIdx.x * 64 + lane; i < half; i += gridDim.x * 64) {
            const E eq = prefix_eq[i];
            E left[4], delta[4];
            #pragma unroll
            for (unsigned c = 0; c < 4; ++c) {
                E a = port[c * stride + i], b = port[c * stride + i + half];
                if (c == 3) { a = a - table[i]; b = b - table[i + half]; }
                delta[c] = b - a;
                left[c] = skip == 0 ? b : a;
            }
            #pragma unroll
            for (unsigned x = 0; x < READ_POINTS; ++x) {
                acc[x] = acc[x] + eq * (left[0] * left[1] * left[2] * left[3]);
                #pragma unroll
                for (unsigned c = 0; c < 4; ++c) {
                    left[c] = left[c] + delta[c];
                    if (x + 1 == skip) left[c] = left[c] + delta[c];
                }
            }
        }
        #pragma unroll
        for (unsigned x = 0; x < READ_POINTS; ++x) acc[x] = acc[x] * weights.values[p];
    }
    twist_reduce_block(acc, partial);
}

// Generic MSB-first column-major fold: out[c * half + i] = in[c * 2*half + i] + r * (in[c * 2*half + i + half] - ...)
DEVICE_FORCEINLINE void twist_fold_columns_body(const E *in, E *out, unsigned cols, unsigned half, E r) {
    const size_t total = size_t(cols) * half;
    const size_t idx = size_t(blockIdx.x) * 256u + threadIdx.x;
    if (idx >= total) return;
    const unsigned c = idx / half;
    const unsigned i = idx % half;
    const E *src = in + size_t(c) * (size_t(2) * half);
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

// Streaming Write Round 1 directly from packed Main + lt_table.
DEVICE_FORCEINLINE void twist_write_raw_round_body(
    TwistEventRows events, const E *lt_table,
    unsigned half, E ch0, E eta, TwistSelectors sel, E *partial
) {
    E acc[WRITE_POINTS];
    for (unsigned x = 0; x < WRITE_POINTS; ++x) acc[x] = E::zero();
    const unsigned step = gridDim.x * 256u;
    for (unsigned i = blockIdx.x * 256u + threadIdx.x; i < half; i += step) {
        if (!events.writes(i) && !events.writes(i + half)) {
            if (!events.writes(i + 2 * half) &&
                !events.writes(i + 3 * half)) continue;
        }
        E a[6], b[6], delta[6];
        twist_load_write_row(events, lt_table, i, eta, sel, a);
        twist_load_write_row(events, lt_table, i + half, eta, sel, b);
        {
            E upper[6];
            twist_load_write_row(events, lt_table, i + 2 * half, eta, sel, upper);
            for (unsigned c = 0; c < 6; ++c) a[c] = a[c] + ch0 * (upper[c] - a[c]);
            twist_load_write_row(events, lt_table, i + 3 * half, eta, sel, upper);
            for (unsigned c = 0; c < 6; ++c) b[c] = b[c] + ch0 * (upper[c] - b[c]);
        }
        for (unsigned c = 0; c < 6; ++c) delta[c] = b[c] - a[c];
        for (unsigned x = 0; x < WRITE_POINTS; ++x) {
            acc[x] = acc[x] + twist_eval_write(a);
            for (unsigned c = 0; c < 6; ++c) {
                a[c] = a[c] + delta[c];
                if (x == 0) a[c] = a[c] + delta[c];
            }
        }
    }
    twist_reduce_block(acc, partial);
}

DEVICE_FORCEINLINE void twist_write_quarter_body(TwistEventRows events, const E *time,
    unsigned quarter, const TwistQuarterWeights &weights, E *out) {
    const unsigned i = blockIdx.x * 256u + threadIdx.x;
    if (i >= quarter) return;
    E enabled = E::zero(), high = E::zero(), mid = E::zero(), low = E::zero();
    E delta = E::zero(), lt = E::zero();
    #pragma unroll
    for (unsigned q = 0; q < 4; ++q) {
        const unsigned row = i + q * quarter;
        const unsigned h = events.high(2, row), k = events.selector(2, row) & 7;
        const auto &s = weights.selector[q];
        const E weight = weights.weight[q];
        if (events.writes(row)) enabled = enabled + weight;
        high = high + s.high[h & 3];
        mid = mid + s.mid[k >> 1];
        low = low + s.low[k & 1];
        delta = delta + weight.mul_base(events.limb(3, row, false) - events.limb(2, row, false))
                      + weights.word_high[q].mul_base(events.limb(3, row, true) - events.limb(2, row, true));
        lt = lt + weight * time[row];
    }
    out[i] = enabled;
    out[quarter + i] = high;
    out[2 * quarter + i] = mid;
    out[3 * quarter + i] = low;
    out[4 * quarter + i] = delta;
    out[5 * quarter + i] = lt;
}

// Write sumcheck round on column-major 6 * (2*half) table.
DEVICE_FORCEINLINE void twist_write_table_round_body(const E *table, unsigned half, E *partial) {
    E acc[WRITE_POINTS];
    for (unsigned x = 0; x < WRITE_POINTS; ++x) acc[x] = E::zero();
    const size_t stride = size_t(2) * half;
    const unsigned step = gridDim.x * 256u;
    for (unsigned i = blockIdx.x * 256u + threadIdx.x; i < half; i += step) {
        E a[6], delta[6];
        for (unsigned c = 0; c < 6; ++c) {
            const E v0 = table[size_t(c) * stride + i];
            const E v1 = table[size_t(c) * stride + i + half];
            a[c] = v0;
            delta[c] = v1 - v0;
        }
        for (unsigned x = 0; x < WRITE_POINTS; ++x) {
            acc[x] = acc[x] + twist_eval_write(a);
            for (unsigned c = 0; c < 6; ++c) {
                a[c] = a[c] + delta[c];
                if (x == 0) a[c] = a[c] + delta[c];
            }
        }
    }
    twist_reduce_block(acc, partial);
}

// One descriptor per independent transcript. The y dimension selects its member.
// For packed tables, all members have the same height and column layout.
struct TwistRoundJob {
    TwistEventRows events;
    const E *raw_time, *eq, *coefficients;
    E eta, challenge;
    TwistWeights weights;
    TwistSelectors selectors;
    TwistQuarterWeights quarter;
    unsigned skip;
};

constexpr unsigned READ_KEYS = 40, READ_PAIRS = READ_KEYS * READ_KEYS;
constexpr unsigned READ_COEFFICIENTS = READ_POINTS * 3 * READ_PAIRS;
constexpr unsigned COEFFICIENTS = READ_COEFFICIENTS + WRITE_POINTS * 32 * 32;

DEVICE_FORCEINLINE unsigned twist_read_key(unsigned sel) {
    return (sel & 32) ? (sel & 31) : 32 + (sel & 7);
}

__global__ void twist_selector_pairs(TwistSelectors selectors, TwistWeights weights,
    unsigned skip, E *table) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= COEFFICIENTS) return;
    const bool read = i < READ_COEFFICIENTS;
    const unsigned k = read ? i : i - READ_COEFFICIENTS;
    const unsigned keys = read ? READ_KEYS : 32;
    const unsigned a = (k / keys) % keys, b = k % keys, group = k / (keys * keys);
    const unsigned point = read ? group / 3 : group;
    const F x = F::from_u32_dynamic(point + (point >= (read ? skip : 1u)));
    const auto lerp = [&](E v, E w) { return v + (w-v).mul_base(x); };
    E h = lerp(a < 32 ? selectors.high[a >> 3] : E::zero(), b < 32 ? selectors.high[b >> 3] : E::zero());
    E m = lerp(selectors.mid[(a >> 1) & 3], selectors.mid[(b >> 1) & 3]);
    E l = lerp(selectors.low[a & 1], selectors.low[b & 1]);
    E weight = h * m * l;
    table[i] = read ? weight * weights.values[group % 3] : weight;
}

EXTERN cudaError_t twist_selector_pairs_cuda(const void *selectors, const void *weights, unsigned skip,
    void *table, cudaStream_t stream) {
    twist_selector_pairs<<<(COEFFICIENTS+255)/256,256,0,stream>>>(*static_cast<const TwistSelectors *>(selectors),
        *static_cast<const TwistWeights *>(weights), skip, static_cast<E *>(table));
    return cudaGetLastError();
}

DEVICE_FORCEINLINE F twist_signed(int v) {
    return F::from_u32_dynamic(v < 0 ? unsigned(v) + F::get_p() : unsigned(v));
}

template<bool Read>
__global__ void twist_first_round(const TwistRoundJob *jobs, unsigned half, E *partial) {
    constexpr unsigned points = Read ? READ_POINTS : WRITE_POINTS;
    const unsigned member = blockIdx.y, sample = blockIdx.z;
    const auto &job = jobs[member];
    const unsigned x = sample + (sample >= (Read ? job.skip : 1u));
    const F fx = F::from_u32_dynamic(x);
    E sum[1] = {E::zero()};
    for (unsigned i = blockIdx.x * 256u + threadIdx.x; i < half; i += 256 * gridDim.x) {
        const unsigned j = i + half;
        const uint32_t t0 = job.events.data[i], t1 = job.events.data[j];
        if constexpr (Read) {
            if (!((t0 | t1) & 0x20820u)) continue;
        } else if (!((t0 | t1) & (1u << 18))) continue;
        const auto extrap = [x](int a, int b) { return a + int(x) * (b - a); };
        const auto word = [&](uint32_t a, uint32_t b) {
            return E(twist_signed(extrap(int(a & 65535), int(b & 65535)))) +
                job.eta.mul_base(twist_signed(extrap(int(a >> 16), int(b >> 16))));
        };
        const E a = job.raw_time[i], state = a + (job.raw_time[j] - a).mul_base(fx);
        if constexpr (Read) {
            E value = E::zero();
            #pragma unroll
            for (unsigned p = 0; p < 3; ++p) {
                const unsigned lo = (t0 >> (6*p)) & 63, hi = (t1 >> (6*p)) & 63;
                if (!((lo | hi) & 32)) continue;
                const E factor = job.coefficients[(3 * sample + p) * READ_PAIRS +
                    twist_read_key(lo) * READ_KEYS + twist_read_key(hi)];
                value = value + factor * (word(job.events.word(p,i), job.events.word(p,j)) - state);
            }
            sum[0] = sum[0] + value * job.eq[i];
        } else {
            const E factor = job.coefficients[READ_COEFFICIENTS + sample * 1024 +
                ((t0 >> 12) & 31) * 32 + ((t1 >> 12) & 31)];
            const int enabled = extrap(int((t0 >> 18) & 1), int((t1 >> 18) & 1));
            if (!enabled) continue;
            const uint32_t n0=job.events.word(3,i), n1=job.events.word(3,j);
            const uint32_t o0=job.events.word(2,i), o1=job.events.word(2,j);
            const int lo = extrap(int(n0 & 65535)-int(o0 & 65535), int(n1 & 65535)-int(o1 & 65535));
            const int hi = extrap(int(n0 >> 16)-int(o0 >> 16), int(n1 >> 16)-int(o1 >> 16));
            const E delta = E(twist_signed(enabled * lo)) + job.eta.mul_base(twist_signed(enabled * hi));
            sum[0] = sum[0] + factor * delta * state;
        }
    }
    twist_reduce_block(sum, partial + (size_t(member)*points + sample)*gridDim.x);
}

enum class TwistRound : unsigned { Read0, Read1, ReadQuarter, ReadTable, ReadFold,
                                   Write0, Write1, WriteQuarter, WriteTable, WriteFold };

template<TwistRound R>
__global__ void twist_batch_round(const TwistRoundJob *jobs, unsigned half, const E *in, E *out) {
    const unsigned member = blockIdx.y;
    const auto &j = jobs[member];
    if constexpr (R == TwistRound::Read1) {
        twist_read_raw_round_body(j.events, j.raw_time, j.eq, half,
            j.skip, j.challenge, j.eta, j.weights, j.selectors, out + size_t(member) * READ_POINTS * gridDim.x);
    } else if constexpr (R == TwistRound::ReadQuarter) {
        twist_read_materialize_quarter_body(j.events, j.raw_time, half, j.quarter,
            out + size_t(member) * READ_COLUMNS * half);
    } else if constexpr (R == TwistRound::ReadTable) {
        twist_read_table_round_body(in + size_t(member) * READ_COLUMNS * 2 * half, j.eq, half,
            j.skip, j.weights, out + size_t(member) * READ_POINTS * gridDim.x);
    } else if constexpr (R == TwistRound::Write1) {
        twist_write_raw_round_body(j.events, j.raw_time, half,
            j.challenge, j.eta, j.selectors, out + size_t(member) * WRITE_POINTS * gridDim.x);
    } else if constexpr (R == TwistRound::WriteQuarter) {
        twist_write_quarter_body(j.events, j.raw_time, half, j.quarter,
            out + size_t(member) * 6 * half);
    } else if constexpr (R == TwistRound::WriteTable) {
        twist_write_table_round_body(in + size_t(member) * 6 * 2 * half, half,
            out + size_t(member) * WRITE_POINTS * gridDim.x);
    } else {
        constexpr unsigned cols = R == TwistRound::ReadFold ? READ_COLUMNS : 6;
        const size_t stride = size_t(cols) * half;
        twist_fold_columns_body(in + member * 2 * stride, out + member * stride, cols, half, j.challenge);
    }
}

EXTERN cudaError_t twist_batch_round_cuda(TwistRound round, const TwistRoundJob *jobs, unsigned members,
    unsigned half, unsigned blocks, const void *input, void *output, cudaStream_t stream) {
    const dim3 grid(blocks, members, round == TwistRound::ReadQuarter ? 4 : 1);
    const auto *in = static_cast<const E *>(input);
    auto *out = static_cast<E *>(output);
    switch (round) {
#define TWIST_ROUND(name) case TwistRound::name: twist_batch_round<TwistRound::name><<<grid,256,0,stream>>>(jobs,half,in,out); break
        case TwistRound::Read0:
            twist_first_round<true><<<dim3(blocks,members,READ_POINTS),256,0,stream>>>(jobs,half,out);
            break;
        TWIST_ROUND(Read1);
        TWIST_ROUND(ReadQuarter);
        TWIST_ROUND(ReadTable);
        TWIST_ROUND(ReadFold);
        case TwistRound::Write0:
            twist_first_round<false><<<dim3(blocks,members,WRITE_POINTS),256,0,stream>>>(jobs,half,out);
            break;
        TWIST_ROUND(Write1);
        TWIST_ROUND(WriteQuarter);
        TWIST_ROUND(WriteTable);
        TWIST_ROUND(WriteFold);
#undef TWIST_ROUND
    }
    return cudaGetLastError();
}

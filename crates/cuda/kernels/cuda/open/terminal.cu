// Native terminal arithmetic for BLAKE3 proof suites.
#include "matrix_read.cuh"
#include "open/compact.cuh"
#include "boolean_fold.cuh"

using E = field::QuinticExt;
using F = field::Field;

constexpr unsigned basis_factor = 1u << 31;
constexpr unsigned xor_affine = 1u << 30;
constexpr unsigned basis_clock_limb = 1u << 31;

struct NativeLeafSpan {
    unsigned end, kind, scalar, dictionary_len, literal_stride;
    E repeated[2];
    const void *multiplicity;
    const unsigned *addresses;
    const E *dictionary,*denominators;

    DEVICE_FORCEINLINE void at(unsigned i,E *out) const {
        if(kind==0) {
            for(unsigned j=0;j<2;++j)out[j]=repeated[j];
            return;
        }
        if(kind==1)out[0]=E(F::from_u32_dynamic(scalar));
        else if(kind==2)out[0]=E(F::from_u32_dynamic(static_cast<const unsigned*>(multiplicity)[i]));
        else if(kind==4)out[0]=E(static_cast<const F*>(multiplicity)[i]);
        else out[0]=static_cast<const E*>(multiplicity)[i];
        if (addresses) {
            const unsigned address = addresses[i];
            out[1] = address < dictionary_len ? dictionary[address]
                : denominators[address - dictionary_len - literal_stride];
        } else {
            out[1] = denominators[i];
        }
    }
};
struct TerminalSource {
    const NativeLeafSpan *spans;
    unsigned count;

    DEVICE_FORCEINLINE void at(unsigned row,E *v) const {
        unsigned lo=0,hi=count;
        while(lo<hi) {const unsigned mid=(lo+hi)/2;if(spans[mid].end<=row)lo=mid+1;else hi=mid;}
        spans[lo].at(row-(lo?spans[lo-1].end:0),v);
    }
};
struct GkrSpan {
    unsigned end, stride;
    const E *values;
    E constant[4];
};
struct GkrRows {
    TerminalSource leaves;
    const GkrSpan *spans;
    const E *values;
    unsigned count, packed, stride;

    template <unsigned Width>
    DEVICE_FORCEINLINE void row(unsigned i, E *out) const {
        if constexpr (Width == 2) {
            if (leaves.count) {
                leaves.at(i, out);
                return;
            }
        }
        const E *base = values;
        unsigned pitch = stride;
        if (count) {
            unsigned lo = 0, hi = count;
            while (lo < hi) {
                const unsigned mid = (lo + hi) / 2;
                if (spans[mid].end <= i) lo = mid + 1;
                else hi = mid;
            }
            const GkrSpan &span = spans[lo];
            if (!span.stride) {
                for (unsigned c = 0; c < Width; ++c) out[c] = span.constant[c];
                return;
            }
            i -= lo ? spans[lo - 1].end : 0;
            base = span.values;
            pitch = span.stride;
        }
        for (unsigned c = 0; c < Width; ++c) out[c] = base[size_t(pitch) * i + c];
    }

    DEVICE_FORCEINLINE void pair(unsigned i, E (&out)[4]) const {
        if (packed == 2) {
            row<2>(2 * i, out);
            row<2>(2 * i + 1, out + 2);
        } else {
            row<4>(i, out);
        }
    }
};
__global__ void terminal_merge_rows(GkrRows in, E *out, unsigned rows) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    E left[2], right[2];
    in.row<2>(2 * row, left);
    in.row<2>(2 * row + 1, right);
    out[2ull * row] = left[0] * right[1] + right[0] * left[1];
    out[2ull * row + 1] = left[1] * right[1];
}
EXTERN cudaError_t terminal_merge_rows_cuda(const void *in, void *out, unsigned rows, cudaStream_t stream) {
    terminal_merge_rows<<<(rows + 255) / 256, 256, 0, stream>>>(
        *static_cast<const GkrRows *>(in), static_cast<E *>(out), rows);
    return cudaGetLastError();
}

struct GkrParentSpan { unsigned end, first_pair; };

__global__ void terminal_merge_parent_spans(GkrRows in, const GkrParentSpan *spans,
    unsigned count, E *out, unsigned rows) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    unsigned lo = 0, hi = count;
    while (lo < hi) {
        const unsigned mid = (lo + hi) / 2;
        if (spans[mid].end <= row) lo = mid + 1;
        else hi = mid;
    }
    const unsigned pair = spans[lo].first_pair + row - (lo ? spans[lo - 1].end : 0);
    E left[2], right[2];
    in.row<2>(2 * pair, left);
    in.row<2>(2 * pair + 1, right);
    out[2ull * row] = left[0] * right[1] + right[0] * left[1];
    out[2ull * row + 1] = left[1] * right[1];
}

EXTERN cudaError_t terminal_merge_parent_spans_cuda(const void *in, const GkrParentSpan *spans,
    unsigned count, void *out, unsigned rows, cudaStream_t stream) {
    terminal_merge_parent_spans<<<(rows + 255) / 256, 256, 0, stream>>>(
        *static_cast<const GkrRows *>(in), spans, count, static_cast<E *>(out), rows);
    return cudaGetLastError();
}
DEVICE_FORCEINLINE E relation(const E (&v)[4], E numerator_weight, E denominator_weight) {
    return numerator_weight * (v[0] * v[3] + v[2] * v[1])
        + denominator_weight * v[1] * v[3];
}
DEVICE_FORCEINLINE void gkr_contribution(const E (&a)[4], const E (&b)[4], E z,
    E numerator_weight, E denominator_weight, E weight, E (&s)[2]) {
    E delta[4];
    for (unsigned c = 0; c < 4; ++c) delta[c] = b[c] - a[c];
    s[0] = relation(z.is_zero() ? b : a, numerator_weight, denominator_weight) * weight;
    s[1] = relation(delta, numerator_weight, denominator_weight) * weight;
}
DEVICE_FORCEINLINE E terminal_warp_sum(E value, unsigned mask, unsigned width) {
    for (unsigned step = width / 2; step != 0; step >>= 1) {
#pragma unroll
        for (unsigned limb = 0; limb < 5; ++limb) {
            value.bases[limb] = value.bases[limb] +
                F(__shfl_down_sync(mask, value.bases[limb].val, step, width));
        }
    }
    return value;
}
template <unsigned Width, unsigned Warps = 8>
DEVICE_FORCEINLINE void write_terminal_message(E (&s)[Width], E *out, size_t stride, size_t slot) {
    __shared__ E sum[Width][Warps];
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = threadIdx.x >> 5;
#pragma unroll
    for (unsigned c = 0; c < Width; ++c) {
        const E value = terminal_warp_sum(s[c], 0xffffffffu, 32);
        if (lane == 0) sum[c][warp] = value;
    }
    __syncthreads();
    if (threadIdx.x < Warps) {
#pragma unroll
        for (unsigned c = 0; c < Width; ++c) {
            const E value = terminal_warp_sum(sum[c][lane], (1u << Warps) - 1, Warps);
            if (lane == 0) out[size_t(c) * stride + slot] = value;
        }
    }
}
template <unsigned Width>
DEVICE_FORCEINLINE void write_terminal_message(E (&s)[Width], E *out) {
    write_terminal_message(s, out, gridDim.x, blockIdx.x);
}
// Offsets address affine factors, never cleared numerator/denominator columns.
struct AuxiliarySite {
    unsigned offset, kind, activation, negative, maximum;
};
struct AuxiliaryBatch {
    unsigned first, count, fingerprint, fingerprints, count_sites;
};
struct AuxiliaryFraction {
    E numerator, denominator;
};

DEVICE_FORCEINLINE AuxiliaryFraction merge_fraction(AuxiliaryFraction a, AuxiliaryFraction b) {
    return {a.numerator * b.denominator + b.numerator * a.denominator,
        a.denominator * b.denominator};
}

template<class Reader>
DEVICE_FORCEINLINE AuxiliaryFraction auxiliary_fraction(const AuxiliarySite &site, unsigned fingerprint,
    Reader read, E &population) {
    const unsigned offset = site.offset;
    if (site.kind == 0) {
        population = E::zero();
        return {read(offset), read(offset + 1 + fingerprint)};
    }
    E active = read(offset);
    if (site.activation == 2) active = active * read(offset + 1);
    const unsigned next = offset + site.activation;
    const bool counter = site.kind == 2;
    population = counter ? read(next) : active;
    const E d = read(next + unsigned(counter) + fingerprint);
    if (site.kind == 3) {
        const E other = read(next + 3 + fingerprint);
        return {active * (other - d), E::one() - active + active * d * other};
    }
    const E m = site.negative ? population.neg() : population;
    return {m, E::one() + active * (d - E::one())};
}

template<class Reader, class Count>
DEVICE_FORCEINLINE AuxiliaryFraction auxiliary_batch(AuxiliaryBatch batch, unsigned color,
    const AuxiliarySite *sites, Reader read, Count count) {
    const unsigned fingerprint = batch.fingerprint + color;
    const unsigned owned = color == 0 ? batch.count_sites : 0;
    E population;
    auto product = auxiliary_fraction(sites[batch.first], fingerprint, read, population);
    if (owned & 1) count(batch.first, population);
    for (unsigned i = 1; i < batch.count; ++i) {
        const unsigned index = batch.first + i;
        const auto term = auxiliary_fraction(sites[index], fingerprint, read, population);
        product = {product.numerator * term.denominator + term.numerator * product.denominator,
            product.denominator * term.denominator};
        if (owned & (1u << i)) count(index, population);
    }
    return product;
}

// Four rows per inversion, with neighbouring lanes reading neighbouring rows.
// Only the immutable I and reduced N*I are written out of a witness tile.
template<unsigned Colors, bool Split = false>
__global__ void terminal_auxiliary_witness(MatrixRead factors, MatrixRead base, const unsigned *columns,
    const AuxiliarySite *sites,
    const AuxiliaryBatch *batches, unsigned rows, unsigned padding, unsigned pitch,
    E *output, E *partials, unsigned long long *counts, unsigned *error) {
    constexpr unsigned block = 128;
    constexpr unsigned items = 4;
    const unsigned first = blockIdx.x * block * items + threadIdx.x;
    const AuxiliaryBatch batch = batches[blockIdx.y];
    E denominators[items];
    E numerators[items][Colors];
    E prefixes[items];
    E product = E::one();
    unsigned length = 0;
    unsigned long long population[4] = {};
    for (unsigned i = 0; i < items && first + i * block < rows; ++i) {
        const unsigned row = first + i * block;
        const auto count = [&](unsigned index, E value) {
            const unsigned maximum = sites[index].maximum;
            const unsigned base = value.bases[0].to_u32();
            if (base > maximum || !value.bases[1].is_zero() || !value.bases[2].is_zero()
                || !value.bases[3].is_zero() || !value.bases[4].is_zero()) {
                atomicOr(error, 2u);
            } else {
                population[index - batch.first] += static_cast<unsigned long long>(base)
                    * (padding && row == rows - 1 ? padding : 1);
            }
        };
        const auto read = [&](unsigned column) {
            if constexpr (Split) {
                column = columns[column];
                if (column & basis_factor) return E(base.at<F, false>(column & ~basis_factor, row));
            }
            return factors.at<E>(column, row);
        };
        const auto first_term = auxiliary_batch(batch, 0, sites,
            read, count);
        numerators[i][0] = first_term.numerator;
        E denominator = first_term.denominator;
        for (unsigned color = 1; color < Colors && color < batch.fingerprints; ++color) {
            const auto term = auxiliary_batch(batch, color, sites, read, count);
            for (unsigned prior = 0; prior < color; ++prior)
                numerators[i][prior] = numerators[i][prior] * term.denominator;
            numerators[i][color] = term.numerator * denominator;
            denominator = denominator * term.denominator;
        }
        denominators[i] = denominator;
        prefixes[i] = product;
        product = product * denominator;
        ++length;
    }
    E sums[Colors];
    for (unsigned color = 0; color < Colors; ++color) sums[color] = E::zero();
    if (length != 0 && product.is_zero()) {
        atomicOr(error, 1u);
    } else if (length != 0) {
        E inverse = product.inverse();
        for (unsigned i = length; i-- > 0;) {
            const unsigned row = first + i * block;
            const E value = inverse * prefixes[i];
            inverse = inverse * denominators[i];
            output[size_t(blockIdx.y) * pitch + row] = value;
            for (unsigned color = 0; color < Colors && color < batch.fingerprints; ++color) {
                const E contribution = numerators[i][color] * value;
                sums[color] = sums[color] + (padding && row == rows - 1
                    ? contribution.mul_base(F::from_u32_dynamic(padding)) : contribution);
            }
        }
    }
    for (unsigned i = 0; i < batch.count; ++i) {
        if (!(batch.count_sites & (1u << i))) continue;
        auto value = population[i];
        for (unsigned delta = 16; delta; delta /= 2) value += __shfl_down_sync(0xffffffffu, value, delta);
        if ((threadIdx.x & 31) == 0 && value != 0) atomicAdd(counts + batch.first + i, value);
    }
    __shared__ E reduction[block];
    for (unsigned color = 0; color < Colors; ++color) {
        if (color < batch.fingerprints) {
            reduction[threadIdx.x] = sums[color];
            __syncthreads();
            for (unsigned delta = block / 2; delta != 0; delta /= 2) {
                if (threadIdx.x < delta) reduction[threadIdx.x] = reduction[threadIdx.x] + reduction[threadIdx.x + delta];
                __syncthreads();
            }
            if (threadIdx.x == 0)
                partials[(size_t(blockIdx.y) * Colors + color) * gridDim.x + blockIdx.x] = reduction[0];
            if (Colors > 1) __syncthreads();
        } else if (threadIdx.x == 0) {
            partials[(size_t(blockIdx.y) * Colors + color) * gridDim.x + blockIdx.x] = E::zero();
        }
    }
}

// A single fingerprint and no counted or nonlinear sites. Four strided
// rows form a balanced inversion tree. Missing rows are multiplicative
// identities only inside the tree, never written to the witness.
template<bool Split>
__global__ void terminal_plain_witness(MatrixRead factors, MatrixRead base,
    const unsigned *columns, const AuxiliarySite *sites, const AuxiliaryBatch *batches,
    unsigned rows, unsigned padding, unsigned pitch, E *output, E *partials, unsigned *error) {
    const auto batch = batches[blockIdx.y];
    const unsigned first = blockIdx.x * 512 + threadIdx.x;
    AuxiliaryFraction values[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned row = first + i * 128;
        values[i] = {E::zero(), E::one()};
        if (row >= rows) continue;
        // At the original point only the marked numerators are in F.
        // Factor the four poles as two pairs before the final merge in E.
        if constexpr (Split) {
            if (batch.count == 4) {
                unsigned n[4], d[4];
                unsigned common = basis_factor, denominator_flags = 0;
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    const unsigned col = sites[batch.first + j].offset;
                    n[j] = columns[col];
                    d[j] = columns[col + 1 + batch.fingerprint];
                    common &= n[j];
                    denominator_flags |= d[j];
                }
                if (common && !(denominator_flags & basis_factor)) {
                    const auto pair = [&](unsigned j) {
                        const F a = base.at<F, false>(n[j] & ~basis_factor, row);
                        const F b = base.at<F, false>(n[j + 1] & ~basis_factor, row);
                        const E x = factors.at<E>(d[j], row);
                        const E y = factors.at<E>(d[j + 1], row);
                        return AuxiliaryFraction{y.mul_base(a) + x.mul_base(b), x * y};
                    };
                    values[i] = merge_fraction(pair(0), pair(2));
                    continue;
                }
            }
        }
        const auto read = [&](unsigned col) {
            if constexpr (Split) {
                col = columns[col];
                if (col & basis_factor) return E(base.at<F, false>(col & ~basis_factor, row));
            }
            return factors.at<E>(col, row);
        };
        for (unsigned j = 0; j < batch.count; ++j) {
            unsigned col = sites[batch.first + j].offset;
            AuxiliaryFraction term{read(col), read(col + 1 + batch.fingerprint)};
            values[i] = j == 0 ? term : merge_fraction(values[i], term);
        }
    }
    const E a = values[0].denominator * values[1].denominator;
    const E b = values[2].denominator * values[3].denominator;
    const E product = a * b;
    E sum[1] = {E::zero()};
    if (product.is_zero()) {
        atomicOr(error, 1u);
    } else if (first < rows) {
        const E inverse = product.inverse();
        const E halves[2] = {inverse * b, inverse * a};
#pragma unroll
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned row = first + i * 128;
            if (row >= rows) continue;
            const E value = halves[i / 2] * values[i ^ 1].denominator;
            output[size_t(blockIdx.y) * pitch + row] = value;
            const E x = values[i].numerator * value;
            sum[0] = sum[0] + (padding && row == rows - 1
                ? x.mul_base(F::from_u32_dynamic(padding)) : x);
        }
    }
    write_terminal_message<1, 4>(sum, partials, size_t(gridDim.y) * gridDim.x,
        size_t(blockIdx.y) * gridDim.x + blockIdx.x);
}

EXTERN cudaError_t terminal_auxiliary_witness_cuda(MatrixRead factors, MatrixRead base, const unsigned *columns,
    const void *sites,
    const void *batches, unsigned width, unsigned colors, unsigned plain, unsigned rows, unsigned padding, unsigned pitch,
    void *output, void *partials, unsigned long long *counts, unsigned *error, cudaStream_t stream) {
    if (!rows || !width) return cudaSuccess;
    const dim3 grid((rows + 511) / 512, width);
    const auto typed_sites = static_cast<const AuxiliarySite*>(sites);
    const auto typed_batches = static_cast<const AuxiliaryBatch*>(batches);
    const auto coefficients = static_cast<E*>(output);
    const auto sums = static_cast<E*>(partials);
    if (plain) {
        if (colors != 1 || counts) return cudaErrorInvalidValue;
        if (columns)
            terminal_plain_witness<true><<<grid, 128, 0, stream>>>(
                factors, base, columns, typed_sites, typed_batches, rows, padding, pitch, coefficients, sums, error);
        else
            terminal_plain_witness<false><<<grid, 128, 0, stream>>>(
                factors, base, nullptr, typed_sites, typed_batches, rows, padding, pitch, coefficients, sums, error);
        return cudaGetLastError();
    }
    if (columns) {
        // Native lookup groups have one fingerprint.
        if (colors != 1) return cudaErrorInvalidValue;
        terminal_auxiliary_witness<1, true><<<grid, 128, 0, stream>>>(
            factors, base, columns, typed_sites, typed_batches, rows, padding, pitch, coefficients, sums, counts, error);
    } else switch (colors) {
    case 1: terminal_auxiliary_witness<1><<<grid, 128, 0, stream>>>(
        factors, base, nullptr, typed_sites, typed_batches, rows, padding, pitch, coefficients, sums, counts, error); break;
    case 2: terminal_auxiliary_witness<2><<<grid, 128, 0, stream>>>(
        factors, base, nullptr, typed_sites, typed_batches, rows, padding, pitch, coefficients, sums, counts, error); break;
    case 3: terminal_auxiliary_witness<3><<<grid, 128, 0, stream>>>(
        factors, base, nullptr, typed_sites, typed_batches, rows, padding, pitch, coefficients, sums, counts, error); break;
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

struct XorAddress { unsigned left, right, projection; };
struct XorByte { unsigned columns[3], shift; };

template<bool Provider>
__global__ void terminal_xor_auxiliary_witness(MatrixRead factors, MatrixRead main,
    const XorAddress *addresses, const XorByte *bytes, const E *dictionary, unsigned first, unsigned rows,
    unsigned padding, unsigned pitch, E *output, E *partials, unsigned *error) {
    constexpr unsigned block = 128;
    constexpr unsigned items = 4;
    const unsigned batch = blockIdx.y;
    E sum = E::zero();
    for (unsigned i = 0; i < items; ++i) {
        const unsigned row = blockIdx.x * block * items + threadIdx.x + i * block;
        if (row >= rows) break;
        E inverse = E::one();
        E contribution = E::zero();
        if constexpr (Provider) {
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const unsigned site = 4 * batch + j;
                const E value = dictionary[(first + row) * 24 + site];
                inverse = inverse * value;
                contribution = contribution + value.mul_base(factors.at<F, false>(site, row));
            }
        } else if (batch + 1 == gridDim.y) {
            const E d = factors.at<E, false>(1, row);
            if (d.is_zero()) {
                atomicOr(error, 1u);
                continue;
            }
            inverse = d.inverse();
            contribution = inverse * factors.at<E, false>(0, row);
        } else {
            const auto byte = [&](unsigned column) {
                if (column & basis_factor) return column & 255u;
                if (!(column & xor_affine)) return main.at<F>(column, row).to_u32();
                const auto form = bytes[column & ~xor_affine];
                const unsigned word = main.at<F>(form.columns[0], row).to_u32();
                const unsigned low = main.at<F>(form.columns[1], row).to_u32();
                const unsigned next = main.at<F>(form.columns[2], row).to_u32();
                const unsigned value = ((word - low) >> form.shift) + (next << (8 - form.shift));
                if (value > 255) atomicOr(error, 4u);
                return value & 255u;
            };
            #pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                const auto tuple = addresses[4 * batch + j];
                const unsigned index = (256 * byte(tuple.left) + byte(tuple.right)) * 3 + tuple.projection;
                const E value = dictionary[index];
                inverse = inverse * value;
                contribution = contribution - value;
            }
        }
        output[size_t(batch) * pitch + row] = inverse;
        sum = sum + (padding && row + 1 == rows ? contribution.mul_base(F::from_u32_dynamic(padding)) : contribution);
    }
    __shared__ E reduction[block];
    reduction[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned delta = block / 2; delta; delta /= 2) {
        if (threadIdx.x < delta) reduction[threadIdx.x] = reduction[threadIdx.x] + reduction[threadIdx.x + delta];
        __syncthreads();
    }
    if (!threadIdx.x) partials[size_t(batch) * gridDim.x + blockIdx.x] = reduction[0];
}

EXTERN cudaError_t terminal_xor_auxiliary_witness_cuda(MatrixRead factors, MatrixRead main,
    const XorAddress *addresses, const void *bytes, const void *dictionary, unsigned first, unsigned rows,
    unsigned padding, unsigned width, unsigned pitch, void *output, void *partials,
    unsigned *error, cudaStream_t stream) {
    const dim3 grid((rows + 511) / 512, width);
    const auto recip = static_cast<const E*>(dictionary);
    if (addresses) {
        terminal_xor_auxiliary_witness<false><<<grid,128,0,stream>>>(factors, main, addresses, static_cast<const XorByte*>(bytes),
            recip, first, rows, padding, pitch, static_cast<E*>(output), static_cast<E*>(partials), error);
    } else {
        terminal_xor_auxiliary_witness<true><<<grid,128,0,stream>>>(factors, main, nullptr, nullptr,
            recip, first, rows, padding, pitch, static_cast<E*>(output), static_cast<E*>(partials), error);
    }
    return cudaGetLastError();
}
struct NativeAffineTerm { unsigned column; E weight; };

__global__ void terminal_mix_round(const E *input, const unsigned *layout,
    const E *coefficients, E *output, unsigned lanes) {
    const unsigned lane = blockIdx.x * blockDim.x + threadIdx.x;
    if (lane >= lanes) return;
    const unsigned *indices = layout + lanes + 1;
    const E *weights = coefficients + lanes;
    E value = coefficients[lane];
    for (unsigned i = layout[lane]; i < layout[lane + 1]; ++i)
        value = value + input[indices[i]] * weights[i];
    output[lane] = value;
}

EXTERN cudaError_t terminal_mix_round_cuda(const void *input, const unsigned *layout,
    const void *coefficients, void *output, unsigned lanes, cudaStream_t stream) {
    terminal_mix_round<<<(lanes + 127) / 128, 128, 0, stream>>>(static_cast<const E*>(input),
        layout, static_cast<const E*>(coefficients),
        static_cast<E*>(output), lanes);
    return cudaGetLastError();
}

DEVICE_FORCEINLINE E folded_at(const F *column, unsigned stride, unsigned row) {
    return E(column[row], column[stride + row], column[2 * stride + row],
        column[3 * stride + row], column[4 * stride + row]);
}

DEVICE_FORCEINLINE void store_folded(F *column, unsigned stride, unsigned row, E value) {
    #pragma unroll
    for (unsigned limb = 0; limb < 5; ++limb) column[limb * stride + row] = value.bases[limb];
}

struct BasisClock {
    unsigned start, bound_bits;
    E low, high, carry;

    DEVICE_FORCEINLINE E at(unsigned limb, unsigned row) const {
        if (bound_bits >= 16) {
            if (limb == 0) return low - carry.mul_base(F::from_u32_dynamic(65536));
            return high + carry + E(F::from_u32_dynamic(row << (bound_bits - 16)));
        }
        const unsigned width = 16 - bound_bits;
        const unsigned limit = 1u << width;
        const unsigned row_low = row & (limit - 1);
        const unsigned upper = (uint16_t(start) >> bound_bits) + row_low;
        // Only at the last low-limb value can the already bound prefix
        // change whether the addition carries into the high limb.
        const E carry16 = upper >= limit ? E::one() : upper + 1 == limit ? carry : E::zero();
        if (limb == 0) return low + E(F::from_u32_dynamic(row_low << bound_bits))
            - carry16.mul_base(F::from_u32_dynamic(65536));
        return high + E(F::from_u32_dynamic(row >> width)) + carry16;
    }
};

struct BasisRead {
    MatrixRead main, prep, extra;
    unsigned main_width, prep_width, mode;
    E replay;
    BasisClock clock;
    BooleanFoldView boolean;

    DEVICE_FORCEINLINE F base_at(unsigned column, unsigned row) const {
        if (column & basis_clock_limb) {
            return F::from_u32_dynamic(uint16_t((clock.start + row) >> (16 * (column & 1u))));
        }
        if (column < main_width) return main.at<F>(column, row);
        column -= main_width;
        if (column < prep_width) return prep.at<F>(column, row);
        return extra.at<F>(column - prep_width, row);
    }
    DEVICE_FORCEINLINE E at(unsigned column, unsigned row) const {
        if (column & basis_clock_limb) return clock.at(column & 1u, row);
        if (mode == 2) {
            if (boolean.columns) {
                auto c = boolean.columns[column];
                if (c.bits) return boolean.lookup<E>(c, min(row, main.active_rows));
                column = c.dense;
            }
            const F *base = static_cast<const F *>(main.ptr) + size_t(column) * main.stride * 5;
            return folded_at(base, main.stride, min(row, main.active_rows));
        }
        if (mode == 0) return E(base_at(column, row));
        const F a = base_at(column, 2 * row);
        return E(a) + replay.mul_base(base_at(column, 2 * row + 1) - a);
    }
};

struct AffinePair {
    E left, delta;
};

struct BasisAffine {
    BasisRead basis;
    const NativeAffineTerm *terms;
    const unsigned *offsets;
    const E *constants;
    unsigned start;
    const E *projected;
    const unsigned *projected_columns;
    unsigned projected_stride, projected_active;

    DEVICE_FORCEINLINE E projected_at(unsigned column, unsigned row) const {
        return projected[size_t(column) * projected_stride + min(start + row, projected_active)];
    }

    DEVICE_FORCEINLINE E at(unsigned form, unsigned row, unsigned stripe = 0, unsigned stripes = 1) const {
        if (basis.mode == 3) return basis.main.at<E>(form, start + row);
        if (projected_columns) {
            const unsigned column = projected_columns[form];
            if (!(column & basis_factor)) return projected_at(column, row);
        }
        const unsigned first = offsets[form];
        const unsigned end = offsets[form + 1];
        const unsigned source_row = start + row;
        E a = stripe ? E::zero() : constants[form];
        if (basis.mode == 1 && end - first > 1) {
            E delta = E::zero();
            for (unsigned i = first + stripe; i < end; i += stripes) {
                const auto term = terms[i];
                const F lo = basis.base_at(term.column, 2 * source_row);
                const F hi = basis.base_at(term.column, 2 * source_row + 1);
                a = a + term.weight.mul_base(lo);
                delta = delta + term.weight.mul_base(hi - lo);
            }
            return a + basis.replay * delta;
        }
        for (unsigned i = first + stripe; i < end; i += stripes) {
            const auto term = terms[i];
            a = a + (basis.mode == 0
                ? term.weight.mul_base(basis.base_at(term.column, source_row))
                : term.weight * basis.at(term.column, source_row));
        }
        return a;
    }

    DEVICE_FORCEINLINE AffinePair pair(unsigned form, unsigned row, unsigned stripe = 0, unsigned stripes = 1) const {
        if (basis.mode == 3) {
            const E a = basis.main.at<E>(form, start + row);
            return {a, basis.main.at<E>(form, start + row + 1) - a};
        }
        if (projected_columns) {
            const unsigned column = projected_columns[form];
            if (!(column & basis_factor)) {
                const E a = projected_at(column, row);
                return {a, projected_at(column, row + 1) - a};
            }
            E left = constants[form], delta = E::zero();
            const unsigned source_row = start + row;
            for (unsigned i = offsets[form]; i != offsets[form + 1]; ++i) {
                const auto term = terms[i];
                const E a = basis.at(term.column, source_row);
                const E difference = basis.at(term.column, source_row + 1) - a;
                if (term.weight.bases[0].to_u32() == 1) {
                    left = left + a;
                    delta = delta + difference;
                } else {
                    left = left - a;
                    delta = delta - difference;
                }
            }
            return {left, delta};
        }
        E left = stripe ? E::zero() : constants[form], delta = E::zero();
        const unsigned first = offsets[form];
        const unsigned end = offsets[form + 1];
        const unsigned start_row = start + row;
        if (basis.mode == 1 && end - first > 1) {
            // Apply the deferred extension challenge once to each affine sum.
            // Its inputs are still four base-field values per column.
            E left_step = E::zero(), delta_step = E::zero();
            for (unsigned i = first + stripe; i < end; i += stripes) {
                const auto term = terms[i];
                const F a = basis.base_at(term.column, 2 * start_row);
                const F da = basis.base_at(term.column, 2 * start_row + 1) - a;
                const F b = basis.base_at(term.column, 2 * start_row + 2);
                const F db = basis.base_at(term.column, 2 * start_row + 3) - b;
                left = left + term.weight.mul_base(a);
                delta = delta + term.weight.mul_base(b - a);
                left_step = left_step + term.weight.mul_base(da);
                delta_step = delta_step + term.weight.mul_base(db - da);
            }
            return {left + basis.replay * left_step, delta + basis.replay * delta_step};
        }
        for (unsigned i = first + stripe; i < end; i += stripes) {
            const auto term = terms[i];
            if (basis.mode == 0) {
                const F a = basis.base_at(term.column, start_row);
                const F b = basis.base_at(term.column, start_row + 1);
                left = left + term.weight.mul_base(a);
                delta = delta + term.weight.mul_base(b - a);
            } else {
                const E a = basis.at(term.column, start_row);
                const E b = basis.at(term.column, start_row + 1);
                left = left + term.weight * a;
                delta = delta + term.weight * (b - a);
            }
        }
        return {left, delta};
    }
};

// In each degree-four batch the common activation/numerator prefixes use at
// most four affine forms. The selected poles also use at most four forms.
struct AuxiliaryEndpoints {
    AffinePair factors[8];
    unsigned starts[4];
    unsigned size;

    DEVICE_FORCEINLINE static unsigned prefix(AuxiliarySite site) {
        return site.kind == 0 ? 1 : site.activation + unsigned(site.kind == 2);
    }

    DEVICE_FORCEINLINE AuxiliaryEndpoints(BasisAffine source, AuxiliaryBatch batch,
        const AuxiliarySite *sites, unsigned row) {
        unsigned slot = 0;
        for (unsigned i = 0; i < batch.count; ++i) {
            const auto site = sites[batch.first + i];
            starts[i] = slot;
            const unsigned n = prefix(site);
            for (unsigned j = 0; j < n; ++j)
                factors[slot++] = source.pair(site.offset + j, row);
            for (unsigned f = 0; f < batch.fingerprints; ++f)
                factors[slot++] = source.pair(site.offset + n + batch.fingerprint + f, row);
            if (site.kind == 3) {
                for (unsigned f = 0; f < batch.fingerprints; ++f)
                    factors[slot++] = source.pair(site.offset + n + 3 + batch.fingerprint + f, row);
            }
        }
        size = slot;
    }

    DEVICE_FORCEINLINE void advance(bool jump) {
        for (unsigned i = 0; i < size; ++i) {
            factors[i].left = factors[i].left + factors[i].delta;
            if (jump) factors[i].left = factors[i].left + factors[i].delta;
        }
    }

    DEVICE_FORCEINLINE AuxiliaryFraction fraction(const AuxiliarySite *sites, AuxiliaryBatch batch,
        unsigned i, unsigned color, E &population) const {
        const auto site = sites[batch.first + i];
        const unsigned n = prefix(site);
        const auto read = [&](unsigned column) {
            unsigned offset = column - site.offset;
            if (offset >= n) {
                offset -= batch.fingerprint;
                if (offset >= n + 3) offset -= 3 - batch.fingerprints;
            }
            return factors[starts[i] + offset].left;
        };
        return auxiliary_fraction(site, batch.fingerprint + color, read, population);
    }
};

__global__ void terminal_replay_project(MatrixRead src, F *out, unsigned pairs, unsigned cols, unsigned points) {
    const unsigned pair = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned col = blockIdx.y;
    if (pair >= pairs) return;
    const unsigned row = 4 * pair;
    const F a = src.at<F>(col, row);
    const F b = src.at<F>(col, row + 1);
    const F da = src.at<F>(col, row + 2) - a;
    const F db = src.at<F>(col, row + 3) - b;
    F at_s0 = a + da.dbl();
    F at_s1 = b + db.dbl();
    const size_t pitch = size_t(cols) * pairs;
    const size_t index = size_t(col) * pairs + pair;
    for (unsigned x = 0; x < points; ++x) {
        out[2 * x * pitch + index] = at_s0;
        out[(2 * x + 1) * pitch + index] = at_s1 - at_s0;
        at_s0 = at_s0 + da;
        at_s1 = at_s1 + db;
    }
}

EXTERN cudaError_t terminal_replay_project_cuda(MatrixRead src, void *out,
    unsigned pairs, unsigned cols, unsigned points, cudaStream_t stream) {
    terminal_replay_project<<<dim3((pairs + 255) / 256, cols), 256, 0, stream>>>(
        src, static_cast<F *>(out), pairs, cols, points);
    return cudaGetLastError();
}

template<unsigned Points>
__global__ void terminal_auxiliary_round_fused(BasisAffine factors, MatrixRead inverses,
    const AuxiliarySite *sites, const AuxiliaryBatch *batches, const E *inverse_weights,
    const E *sum_weights, const E *count_weights, const E *eq, unsigned pairs,
    unsigned skip, E pad_eq_mass, unsigned pad_repeat, E *partial,
    unsigned batch_start, unsigned width) {
    const unsigned batch_idx = batch_start + blockIdx.y;
    const auto batch = batches[batch_idx];
    const E inv_w = inverse_weights[batch_idx];
    E sums[2 * Points];
    E *acc_res = sums;
    E *acc_tot = sums + Points;
#pragma unroll
    for (unsigned pt = 0; pt < Points; ++pt) {
        acc_res[pt] = E::zero();
        acc_tot[pt] = E::zero();
    }
    const unsigned step = gridDim.x * 256u;
    for (unsigned pair = blockIdx.x * 256u + threadIdx.x; pair < pairs; pair += step) {
        const E w_eq = (eq ? eq[pair] : E::one()) * inv_w;
        const E inv_a = inverses.at<E>(batch_idx, 2 * pair);
        const E inv_d = inverses.at<E>(batch_idx, 2 * pair + 1) - inv_a;
        E inv_cur = inv_a;
        AuxiliaryEndpoints endpoints(factors, batch, sites, 2 * pair);
        if (skip == 0) {
            inv_cur = inv_cur + inv_d;
            endpoints.advance(false);
        }
#pragma unroll
        for (unsigned pt = 0; pt < Points; ++pt) {
            E count = E::zero();
            const auto for_color = [&](unsigned color) {
                E population;
                auto product = endpoints.fraction(sites, batch, 0, color, population);
                const unsigned owned = count_weights && color == 0 ? batch.count_sites : 0;
                if (owned & 1) count = count + count_weights[batch.first] * population;
                for (unsigned i = 1; i < batch.count; ++i) {
                    const auto term = endpoints.fraction(sites, batch, i, color, population);
                    product = merge_fraction(product, term);
                    if (owned & (1u << i)) count = count + count_weights[batch.first + i] * population;
                }
                return product;
            };
            auto product = for_color(0);
            product.numerator = sum_weights[batch.fingerprint] * product.numerator;
            for (unsigned color = 1; color < batch.fingerprints; ++color) {
                const auto term = for_color(color);
                product = {
                    product.numerator * term.denominator +
                        sum_weights[batch.fingerprint + color] * term.numerator * product.denominator,
                    product.denominator * term.denominator,
                };
            }
            acc_res[pt] = acc_res[pt] + w_eq * (product.denominator * inv_cur - E::one());
            acc_tot[pt] = acc_tot[pt] + product.numerator * inv_cur + count;
            if (pt + 1 < Points) {
                const bool jump = pt + 1 == skip;
                inv_cur = inv_cur + inv_d;
                if (jump) inv_cur = inv_cur + inv_d;
                endpoints.advance(jump);
            }
        }
    }
    if (pad_repeat != 0 && blockIdx.x == 0 && threadIdx.x == 0) {
        const unsigned pad_row = 2 * pairs;
        const E inv_p = inverses.at<E>(batch_idx, pad_row);
        const auto read_p = [&](unsigned column) -> E { return factors.at(column, pad_row); };
        E count = E::zero();
        const auto account = [&](unsigned index, E value) {
            if (count_weights) count = count + count_weights[index] * value;
        };
        auto product = auxiliary_batch(batch, 0, sites, read_p, account);
        product.numerator = sum_weights[batch.fingerprint] * product.numerator;
        for (unsigned color = 1; color < batch.fingerprints; ++color) {
            const auto term = auxiliary_batch(batch, color, sites, read_p, account);
            product = {
                product.numerator * term.denominator +
                    sum_weights[batch.fingerprint + color] * term.numerator * product.denominator,
                product.denominator * term.denominator,
            };
        }
        const E p_res = pad_eq_mass * inv_w * (product.denominator * inv_p - E::one());
        const E p_tot = (product.numerator * inv_p + count).mul_base(F::from_u32_dynamic(pad_repeat));
#pragma unroll
        for (unsigned pt = 0; pt < Points; ++pt) {
            acc_res[pt] = acc_res[pt] + p_res;
            acc_tot[pt] = acc_tot[pt] + p_tot;
        }
    }
    const size_t total_blocks = size_t(width) * gridDim.x;
    const size_t block_slot = size_t(batch_idx) * gridDim.x + blockIdx.x;
    write_terminal_message(sums, partial, total_blocks, block_slot);
}

struct QuadraticFraction {
    AuxiliaryFraction value, delta, second;

    DEVICE_FORCEINLINE void advance() {
        value = {value.numerator + delta.numerator, value.denominator + delta.denominator};
        delta = {delta.numerator + second.numerator, delta.denominator + second.denominator};
    }
};

// Multiplication by b in F[X]/(X^5 + X^2 - 1). Transpose the
// reduction into five dot products. All factors are canonical residues.
DEVICE_FORCEINLINE F dot_five(const E &a, F b0, F b1, F b2, F b3, F b4) {
    static_assert(F::get_p() < (1u << 31));
    // Four products are below 2*p*R < 2^64. Reduce before the fifth.
    const uint64_t t = uint64_t(a.bases[0].val) * b0.val + uint64_t(a.bases[1].val) * b1.val
                     + uint64_t(a.bases[2].val) * b2.val + uint64_t(a.bases[3].val) * b3.val;
    return F::monty_reduce(E::reduce_wide(E::reduce_wide(t) + uint64_t(a.bases[4].val) * b4.val));
}

DEVICE_FORCEINLINE E quintic_dot_product(const E &a, const E &b) {
    const auto &x = b.bases;
    const F u = x[1] - x[4], v = x[0] - x[3], w = x[4] - x[2], z = x[3] - u;
    return E{dot_five(a, x[0], x[4], x[3], x[2], u),
             dot_five(a, x[1], x[0], x[4], x[3], x[2]),
             dot_five(a, x[2], u, v, w, z),
             dot_five(a, x[3], x[2], u, v, w),
             dot_five(a, x[4], x[3], x[2], u, v)};
}

// The two affine fractions give a quadratic numerator and denominator. A
// second difference is twice the product of the affine slopes.
template<bool MinusOne = false, bool Dot = false>
DEVICE_FORCEINLINE QuadraticFraction quadratic_pair(const BasisAffine &source, unsigned first,
    unsigned second, unsigned fingerprint, unsigned row) {
    if constexpr (MinusOne) {
        // -1/a - 1/b = -(a+b)/(ab). The numerator is linear and
        // the second difference of the denominator is 2*da*db.
        const auto a = source.pair(first + 1 + fingerprint, row);
        const auto b = source.pair(second + 1 + fingerprint, row);
        const auto ab = quintic_dot_product(a.left, b.left);
        const auto next = quintic_dot_product(a.left + a.delta, b.left + b.delta);
        const auto slope = quintic_dot_product(a.delta, b.delta);
        return {{(a.left + b.left).neg(), ab},
                {(a.delta + b.delta).neg(), next - ab},
                {E::zero(), slope + slope}};
    }
    const auto an = source.pair(first, row);
    const auto ad = source.pair(first + 1 + fingerprint, row);
    const auto bn = source.pair(second, row);
    const auto bd = source.pair(second + 1 + fingerprint, row);
    const auto merge = [](AuxiliaryFraction x, AuxiliaryFraction y) {
        if constexpr (Dot) {
            return AuxiliaryFraction{
                quintic_dot_product(x.numerator, y.denominator) +
                quintic_dot_product(y.numerator, x.denominator),
                quintic_dot_product(x.denominator, y.denominator)};
        } else {
            return merge_fraction(x, y);
        }
    };
    const auto zero = merge({an.left, ad.left}, {bn.left, bd.left});
    const auto one =
        merge({an.left + an.delta, ad.left + ad.delta}, {bn.left + bn.delta, bd.left + bd.delta});
    const auto slope = merge({an.delta, ad.delta}, {bn.delta, bd.delta});
    return {zero, {one.numerator - zero.numerator, one.denominator - zero.denominator},
        {slope.numerator + slope.numerator, slope.denominator + slope.denominator}};
}

template<bool MinusOne, int Mode = -1>
__global__ __launch_bounds__(128, 3) void terminal_four_affine_round(BasisAffine factors,
    MatrixRead inverses, const AuxiliarySite *sites, const AuxiliaryBatch *batches,
    const E *inverse_weights, const E *sum_weights, const E *eq, unsigned pairs,
    unsigned skip, E pad_eq_mass, unsigned pad_repeat, E *partial,
    unsigned batch_start, unsigned width) {
    constexpr unsigned threads = 128;
    constexpr unsigned points = 5;

    // Freeze the source mode only when the caller has verified there
    // is no projected-column indirection. Keep packed and Boolean readers.
    if constexpr (Mode >= 0) {
        factors.basis.mode = Mode;
        factors.projected_columns = nullptr;
    }
    const auto multiply = [](E a, E b) {
        return quintic_dot_product(a, b);
    };
    const unsigned batch_idx = batch_start + blockIdx.y;
    const auto batch = batches[batch_idx];
    const unsigned offsets[4] = {sites[batch.first].offset, sites[batch.first + 1].offset,
        sites[batch.first + 2].offset, sites[batch.first + 3].offset};
    E sums[2 * points] = {};
    const unsigned step = gridDim.x * threads;
    for (unsigned pair = blockIdx.x * threads + threadIdx.x; pair < pairs; pair += step) {
        const unsigned row = 2 * pair;
        const E w = eq ? eq[pair] : E::one();
        const E inv_zero = inverses.at<E>(batch_idx, row);
        const E inv_one = inverses.at<E>(batch_idx, row + 1);
        const E inv_delta = inv_one - inv_zero;
        const E first_inverse = skip == 0 ? inv_one : inv_zero;
        E res_inverse = multiply(w, first_inverse);
        E tot_inverse = first_inverse;
        const E res_delta = multiply(w, inv_delta);
        const E tot_delta = inv_delta;
        auto left =
            quadratic_pair<MinusOne, true>(factors, offsets[0], offsets[1], batch.fingerprint, row);
        auto right =
            quadratic_pair<MinusOne, true>(factors, offsets[2], offsets[3], batch.fingerprint, row);
        if (skip == 0) {
            left.advance();
            right.advance();
        }
#pragma unroll
        for (unsigned pt = 0; pt < points; ++pt) {
            const auto product = AuxiliaryFraction{
                multiply(left.value.numerator, right.value.denominator) +
                multiply(right.value.numerator, left.value.denominator),
                multiply(left.value.denominator, right.value.denominator)};
            sums[pt] = sums[pt] + (multiply(product.denominator, res_inverse) - w);
            sums[points + pt] = sums[points + pt] + multiply(product.numerator, tot_inverse);
            if (pt + 1 < points) {
                left.advance();
                right.advance();
                res_inverse = res_inverse + res_delta;
                tot_inverse = tot_inverse + tot_delta;
                if (pt + 1 == skip) {
                    left.advance();
                    right.advance();
                    res_inverse = res_inverse + res_delta;
                    tot_inverse = tot_inverse + tot_delta;
                }
            }
        }
    }
    if (pad_repeat && blockIdx.x == 0 && threadIdx.x == 0) {
        const unsigned row = 2 * pairs;
        const E inverse = inverses.at<E>(batch_idx, row);
        const auto read = [&](unsigned column) { return factors.at(column, row); };
        AuxiliaryFraction product;
        if constexpr (MinusOne) {
            // Each numerator is the verified constant -1 on padding too.
            const auto pair = [&](unsigned j) {
                const E a = read(offsets[j] + 1 + batch.fingerprint);
                const E b = read(offsets[j + 1] + 1 + batch.fingerprint);
                return AuxiliaryFraction{(a + b).neg(), a * b};
            };
            product = merge_fraction(pair(0), pair(2));
        } else {
            product = auxiliary_batch(batch, 0, sites, read, [](unsigned, E) {});
        }
        const E residual = pad_eq_mass * (product.denominator * inverse - E::one());
        const E total = (product.numerator * inverse).mul_base(F::from_u32_dynamic(pad_repeat));
#pragma unroll
        for (unsigned pt = 0; pt < points; ++pt) {
            sums[pt] = sums[pt] + residual;
            sums[points + pt] = sums[points + pt] + total;
        }
    }
    const size_t block_slot = size_t(batch_idx) * gridDim.x + blockIdx.x;
    // Each column has a block-wide constant weight. Multiply only once
    // after reducing all pairs and any padded contribution, as for two sites.
    __shared__ E by_warp[2 * points][4];
#pragma unroll
    for (unsigned i = 0; i < 2 * points; ++i) {
        const E value = terminal_warp_sum(sums[i], 0xffffffffu, 32);
        if ((threadIdx.x & 31) == 0) by_warp[i][threadIdx.x >> 5] = value;
    }
    __syncthreads();
    const unsigned t = threadIdx.x;
    if (t < 2 * points) {
        const E v = (by_warp[t][0] + by_warp[t][1]) + (by_warp[t][2] + by_warp[t][3]);
        const E factor = t < points ? inverse_weights[batch_idx] : sum_weights[batch.fingerprint];
        partial[size_t(t) * width * gridDim.x + block_slot] = v * factor;
    }
}

// Two affine poles give two quadratics. Multiplication by the linearly
// interpolated inverse leaves cubics before this round's EQ lift.
DEVICE_FORCEINLINE E next_cubic(E a, E b, E c, E d) {
    const E two_c = c + c;
    const E x = (d + b) - c;
    const E twice = x + x;
    return twice + twice - two_c - a;
}

__global__ __launch_bounds__(256, 2) void terminal_two_affine_round(BasisAffine factors,
    MatrixRead inverses, const AuxiliarySite *sites, const AuxiliaryBatch *batches,
    const E *inverse_weights, const E *sum_weights, const E *eq, unsigned pairs,
    unsigned skip, E pad_eq_mass, unsigned pad_repeat, E *partial,
    unsigned batch_start, unsigned width) {
    const unsigned col = batch_start + blockIdx.y;
    const auto batch = batches[col];
    const unsigned a = sites[batch.first].offset;
    const unsigned b = sites[batch.first + 1].offset;
    E sums[8] = {};
    for (unsigned pair = blockIdx.x * 256 + threadIdx.x; pair < pairs; pair += gridDim.x * 256) {
        const unsigned row = 2 * pair;
        const E w = eq ? eq[pair] : E::one();
        E inv = inverses.at<E>(col, row);
        const E step = inverses.at<E>(col, row + 1) - inv;
        E weighted = w * inv;
        const E delta = w * step;
        auto product = quadratic_pair(factors, a, b, batch.fingerprint, row);
#pragma unroll
        for (unsigned pt = 0; pt < 4; ++pt) {
            sums[pt] = sums[pt] + product.value.denominator * weighted - w;
            sums[4 + pt] = sums[4 + pt] + product.value.numerator * inv;
            if (pt < 3) {
                product.advance();
                inv = inv + step;
                weighted = weighted + delta;
            }
        }
    }
    if (pad_repeat && blockIdx.x == 0 && threadIdx.x == 0) {
        const unsigned row = 2 * pairs;
        const E inv = inverses.at<E>(col, row);
        const auto product = auxiliary_batch(
            batch, 0, sites, [&](unsigned i) { return factors.at(i, row); }, [](unsigned, E) {});
        const E res = pad_eq_mass * (product.denominator * inv - E::one());
        const E tot = (product.numerator * inv).mul_base(F::from_u32_dynamic(pad_repeat));
#pragma unroll
        for (unsigned t = 0; t < 4; t++) {
            sums[t] = sums[t] + res;
            sums[4 + t] = sums[4 + t] + tot;
        }
    }
    __shared__ E partials[8][8];
    const unsigned lane = threadIdx.x & 31;
#pragma unroll
    for (unsigned i = 0; i < 8; i++) {
        const E v = terminal_warp_sum(sums[i], 0xffffffffu, 32);
        if (lane == 0) partials[i][threadIdx.x >> 5] = v;
    }
    __syncthreads();
    if (threadIdx.x < 16) {
        const unsigned group = threadIdx.x >> 3;
        E y[6];
#pragma unroll
        for (unsigned t = 0; t < 4; t++)
            y[t] = terminal_warp_sum(partials[group * 4 + t][lane & 7], 0xffffu, 8);
        if ((lane & 7) == 0) {
            y[4] = next_cubic(y[0], y[1], y[2], y[3]);
            y[5] = next_cubic(y[1], y[2], y[3], y[4]);
            const E scale = group ? sum_weights[batch.fingerprint] : inverse_weights[col];
            const size_t stride = size_t(width) * gridDim.x;
            E *out = partial + size_t(col) * gridDim.x + blockIdx.x + group * 5 * stride;
            out[0] = scale * (skip == 0 ? y[1] : y[0]);
#pragma unroll
            for (unsigned t = 1; t < 5; t++) out[t * stride] = scale * y[t + 1];
        }
    }
}

// A short folded band has only one partial per column. Let independent
// blocks evaluate its five points, writing the same ten partial planes.
template<bool MinusOne>
__global__ void terminal_short_four(BasisAffine factors, MatrixRead inverses,
    const AuxiliarySite *sites, const AuxiliaryBatch *batches,
    const E *inverse_weights, const E *sum_weights, const E *eq, unsigned pairs,
    unsigned skip, E *partial, unsigned batch_start, unsigned width) {
    const unsigned col = batch_start + blockIdx.y;
    const auto batch = batches[col];
    const unsigned pt = blockIdx.z;
    const unsigned point = pt + unsigned(pt >= skip);
    const F t = F::from_u32_dynamic(point);
    // The caller admits only non-projected, limb-major folded inputs.
    factors.basis.mode = 2;
    E residual = E::zero(), total = E::zero();
    for (unsigned i = threadIdx.x; i < pairs; i += blockDim.x) {
        const unsigned row = 2 * i;
        const auto affine = [&](unsigned form) {
            const unsigned start = factors.start + row;
            E v = factors.constants[form];
            for (unsigned k = factors.offsets[form]; k < factors.offsets[form + 1]; ++k) {
                const auto term = factors.terms[k];
                const E a = factors.basis.at(term.column, start);
                const E b = factors.basis.at(term.column, start + 1);
                v = v + quintic_dot_product(term.weight, a + (b - a).mul_base(t));
            }
            return v;
        };
        const auto pole = [&](unsigned j) {
            const unsigned offset = sites[batch.first + j].offset;
            const E numerator = MinusOne ? E::one().neg() : affine(offset);
            return AuxiliaryFraction{numerator, affine(offset + 1 + batch.fingerprint)};
        };
        const auto combine = [](AuxiliaryFraction x, AuxiliaryFraction y) {
            return AuxiliaryFraction{
                quintic_dot_product(x.numerator, y.denominator) +
                quintic_dot_product(y.numerator, x.denominator),
                quintic_dot_product(x.denominator, y.denominator)};
        };
        const auto pair = [&](unsigned j) {
            const auto x = pole(j), y = pole(j + 1);
            if constexpr (MinusOne) {
                return AuxiliaryFraction{(x.denominator + y.denominator).neg(),
                    quintic_dot_product(x.denominator, y.denominator)};
            }
            return combine(x, y);
        };
        const auto value = combine(pair(0), pair(2));
        const E a = inverses.at<E>(col, row);
        const E inv = a + (inverses.at<E>(col, row + 1) - a).mul_base(t);
        const E weight = eq ? eq[i] : E::one();
        residual = residual +
            quintic_dot_product(value.denominator, quintic_dot_product(weight, inv)) - weight;
        total = total + quintic_dot_product(value.numerator, inv);
    }
    __shared__ E sums[2][4];
    const E r = terminal_warp_sum(residual, 0xffffffffu, 32);
    const E s = terminal_warp_sum(total, 0xffffffffu, 32);
    if ((threadIdx.x & 31) == 0) {
        sums[0][threadIdx.x >> 5] = r;
        sums[1][threadIdx.x >> 5] = s;
    }
    __syncthreads();
    const unsigned j = threadIdx.x;
    if (j < 2) {
        const E value = (sums[j][0] + sums[j][1]) + (sums[j][2] + sums[j][3]);
        const E scale = j == 0 ? inverse_weights[col] : sum_weights[batch.fingerprint];
        partial[size_t(pt + j * 5) * width + col] = value * scale;
    }
}

EXTERN cudaError_t terminal_auxiliary_round_fused_cuda(const BasisAffine *factors, MatrixRead inverses,
    const void *sites, const void *batches, const void *inverse_weights, const void *sum_weights,
    const void *count_weights, const void *eq, unsigned pairs, unsigned points, unsigned skip, unsigned width,
    unsigned batch_start, unsigned batch_count, unsigned char affine_count, unsigned blocks_x,
    const void *pad_eq_mass, unsigned pad_repeat, void *partial, cudaStream_t stream) {
    if (affine_count && points != 5) return cudaErrorInvalidValue;
    if (!batch_count || (!pairs && !pad_repeat) || !blocks_x) return cudaSuccess;
    const dim3 grid(blocks_x, batch_count);
    const auto s = static_cast<const AuxiliarySite*>(sites);
    const auto b = static_cast<const AuxiliaryBatch*>(batches);
    const auto iw = static_cast<const E*>(inverse_weights);
    const auto sw = static_cast<const E*>(sum_weights);
    const auto cw = static_cast<const E*>(count_weights);
    const auto eq_p = static_cast<const E*>(eq);
    const E pm = pad_eq_mass ? *static_cast<const E*>(pad_eq_mass) : E{F::zero()};
    auto out = static_cast<E*>(partial);
    if (affine_count == 2 && skip <= 1) {
        terminal_two_affine_round<<<grid, 256, 0, stream>>>(*factors, inverses, s, b, iw, sw,
            eq_p, pairs, skip, pm, pad_repeat, out, batch_start, width);
        return cudaGetLastError();
    }
    if ((affine_count == 4 || affine_count == 0x84) && blocks_x == 1 && pairs <= 256
        && !pad_repeat && skip <= 1 && factors->basis.mode == 2 && !factors->projected_columns) {
        const dim3 short_grid(1, batch_count, 5);
        if (affine_count == 0x84) {
            terminal_short_four<true><<<short_grid, 128, 0, stream>>>(
                *factors, inverses, s, b, iw, sw, eq_p, pairs, skip, out, batch_start, width);
        } else {
            terminal_short_four<false><<<short_grid, 128, 0, stream>>>(
                *factors, inverses, s, b, iw, sw, eq_p, pairs, skip, out, batch_start, width);
        }
        return cudaGetLastError();
    }
    if (affine_count == 0x84) {
        const auto launch = [&](auto mode) {
            terminal_four_affine_round<true, decltype(mode)::value><<<grid, 128, 0, stream>>>(
                *factors, inverses, s, b, iw, sw, eq_p, pairs, skip, pm, pad_repeat,
                out, batch_start, width);
        };
        const unsigned mode = factors->basis.mode;
        if (factors->projected_columns || mode > 2) launch(std::integral_constant<int, -1>{});
        else if (mode == 0) launch(std::integral_constant<int, 0>{});
        else if (mode == 1) launch(std::integral_constant<int, 1>{});
        else launch(std::integral_constant<int, 2>{});
        return cudaGetLastError();
    }
    if (affine_count == 4) {
        terminal_four_affine_round<false><<<grid, 128, 0, stream>>>(*factors, inverses, s, b, iw, sw,
            eq_p, pairs, skip, pm, pad_repeat, out, batch_start, width);
        return cudaGetLastError();
    }
    switch (points) {
    case 2: terminal_auxiliary_round_fused<2><<<grid, 256, 0, stream>>>(*factors, inverses, s, b, iw, sw, cw, eq_p, pairs, skip, pm, pad_repeat, out, batch_start, width); break;
    case 3: terminal_auxiliary_round_fused<3><<<grid, 256, 0, stream>>>(*factors, inverses, s, b, iw, sw, cw, eq_p, pairs, skip, pm, pad_repeat, out, batch_start, width); break;
    case 4: terminal_auxiliary_round_fused<4><<<grid, 256, 0, stream>>>(*factors, inverses, s, b, iw, sw, cw, eq_p, pairs, skip, pm, pad_repeat, out, batch_start, width); break;
    case 5: terminal_auxiliary_round_fused<5><<<grid, 256, 0, stream>>>(*factors, inverses, s, b, iw, sw, cw, eq_p, pairs, skip, pm, pad_repeat, out, batch_start, width); break;
    case 6: terminal_auxiliary_round_fused<6><<<grid, 256, 0, stream>>>(*factors, inverses, s, b, iw, sw, cw, eq_p, pairs, skip, pm, pad_repeat, out, batch_start, width); break;
    case 7: terminal_auxiliary_round_fused<7><<<grid, 256, 0, stream>>>(*factors, inverses, s, b, iw, sw, cw, eq_p, pairs, skip, pm, pad_repeat, out, batch_start, width); break;
    default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

__global__ void terminal_auxiliary_fold_window(MatrixRead input, E *out, unsigned rows,
    unsigned pitch, unsigned width, unsigned start, E r) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= size_t(rows) * width) return;
    const unsigned c = i / rows;
    const unsigned row = i % rows;
    const E a = input.at<E>(c, 2 * row);
    out[size_t(c) * pitch + start + row] = a + r * (input.at<E>(c, 2 * row + 1) - a);
}

EXTERN cudaError_t terminal_auxiliary_fold_window_cuda(MatrixRead input, void *output, unsigned rows,
    unsigned pitch, unsigned width, unsigned start, const void *challenge, cudaStream_t stream) {
    if (!rows || !width) return cudaSuccess;
    terminal_auxiliary_fold_window<<<(size_t(rows) * width + 255) / 256, 256, 0, stream>>>(
        input, static_cast<E*>(output), rows, pitch, width, start, *static_cast<const E*>(challenge));
    return cudaGetLastError();
}

__global__ void terminal_auxiliary_copy(MatrixRead input, E *output, unsigned rows, unsigned width) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < size_t(rows) * width) output[i] = input.at<E>(i / rows, i % rows);
}

EXTERN cudaError_t terminal_auxiliary_copy_cuda(MatrixRead input, void *output, unsigned rows,
    unsigned width, cudaStream_t stream) {
    if (rows && width) terminal_auxiliary_copy<<<(size_t(rows) * width + 255) / 256, 256, 0, stream>>>(
        input, static_cast<E*>(output), rows, width);
    return cudaGetLastError();
}

__global__ void terminal_gkr_message(GkrRows input, const E *eq, E *out, unsigned pairs,
    E z, E numerator_weight, E denominator_weight) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    E s[2] = {E::zero(), E::zero()};
    if (row < pairs) {
        E a[4], b[4];
        input.pair(2 * row, a);
        input.pair(2 * row + 1, b);
        gkr_contribution(a, b, z, numerator_weight, denominator_weight, eq[row], s);
    }
    write_terminal_message(s, out);
}
// Four old rows produce two next rows and their next message in one pass.
__global__ void terminal_gkr_fold(GkrRows input, E *out, unsigned rows, E r, const E *eq,
    E *message, E z, E numerator_weight, E denominator_weight) {
    const unsigned pair = blockIdx.x * blockDim.x + threadIdx.x, row = 2 * pair;
    E next[2][4];
    for (unsigned side = 0; side < 2 && row + side < rows; ++side) {
        E a[4], b[4];
        input.pair(2 * (row + side), a);
        input.pair(2 * (row + side) + 1, b);
        for (unsigned c = 0; c < 4; ++c) {
            next[side][c] = a[c] + r * (b[c] - a[c]);
            out[4ull * (row + side) + c] = next[side][c];
        }
    }
    if (message) {
        E s[2] = {E::zero(), E::zero()};
        if (row + 1 < rows)
            gkr_contribution(next[0], next[1], z, numerator_weight, denominator_weight, eq[pair], s);
        write_terminal_message(s, message);
    }
}
EXTERN cudaError_t terminal_gkr_message_cuda(const void *in, const void *eq, void *out,
    unsigned pairs, const void *args, cudaStream_t stream) {
    const E *a = static_cast<const E *>(args);
    terminal_gkr_message<<<(pairs + 255) / 256, 256, 0, stream>>>(
        *static_cast<const GkrRows *>(in), static_cast<const E *>(eq), static_cast<E *>(out),
        pairs, a[0], a[1], a[2]);
    return cudaGetLastError();
}
EXTERN cudaError_t terminal_gkr_fold_cuda(const void *in, void *out, unsigned rows,
    const void *host_r, const void *eq, void *message, const void *args, cudaStream_t stream) {
    const E *a = static_cast<const E *>(args);
    terminal_gkr_fold<<<((rows + 1) / 2 + 255) / 256, 256, 0, stream>>>(
        *static_cast<const GkrRows *>(in), static_cast<E *>(out), rows, *static_cast<const E *>(host_r),
        static_cast<const E *>(eq), static_cast<E *>(message), a[0], a[1], a[2]);
    return cudaGetLastError();
}

__global__ void terminal_add_pair(E *out, const E *in, E scale) {
    const unsigned i = threadIdx.x;
    out[i] = out[i] + scale*in[i];
}
EXTERN cudaError_t terminal_add_pair_cuda(void *out, const void *in, const void *scale, cudaStream_t stream) {
    terminal_add_pair<<<1,2,0,stream>>>(static_cast<E *>(out), static_cast<const E *>(in), *static_cast<const E *>(scale));
    return cudaGetLastError();
}

struct NativeAffineColumn {
    uintptr_t values;
    unsigned first,end;
    F before,after;
    unsigned stride;
    DEVICE_FORCEINLINE F at(unsigned row) const {
        if(row<first)return before;
        if(row>=end)return after;
        if (!stride) return F::from_u32_dynamic(unsigned(values));
        if ((stride >> 30) == 3) {
            return F::from_u32_dynamic(uint16_t((values + row - first) >> (16 * (stride & 1u))));
        }
        return OriginalColumn{reinterpret_cast<const F *>(values),stride,end-first-1}.at(row-first);
    }
};
template<class T>
DEVICE_FORCEINLINE T affine_value(const NativeAffineColumn *source, const NativeAffineTerm *terms,
    const unsigned *offsets, const E *constants, unsigned column, unsigned row) {
    if constexpr (std::is_same_v<T, F>) {
        F value = constants[column].bases[0];
        for (unsigned k = offsets[column]; k < offsets[column + 1]; ++k) {
            const auto term = terms[k];
            value = value + term.weight.bases[0] * source[term.column].at(row);
        }
        return value;
    } else {
        E value = constants[column];
        for (unsigned k = offsets[column]; k < offsets[column + 1]; ++k) {
            const auto term = terms[k];
            value = value + term.weight.mul_base(source[term.column].at(row));
        }
        return value;
    }
}

__global__ void terminal_native_affine(const NativeAffineColumn *source,const NativeAffineTerm *terms,const unsigned *offsets,
    const E *constants,F *base,E *ext,unsigned rows,unsigned columns,unsigned base_columns) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=size_t(rows)*columns)return;
    const unsigned column=i/rows,row=i%rows;
    if (column < base_columns) base[i] = affine_value<F>(source, terms, offsets, constants, column, row);
    else ext[i - size_t(base_columns)*rows] = affine_value<E>(source, terms, offsets, constants, column, row);
}
EXTERN cudaError_t terminal_native_affine_cuda(const void *source,const void *terms,const unsigned *offsets,
    const void *constants,void *base,void *ext,unsigned rows,unsigned columns,unsigned base_columns,cudaStream_t stream) {
    terminal_native_affine<<<(size_t(rows)*columns+255)/256,256,0,stream>>>(
        static_cast<const NativeAffineColumn*>(source),static_cast<const NativeAffineTerm*>(terms),offsets,
        static_cast<const E*>(constants),static_cast<F*>(base),static_cast<E*>(ext),rows,columns,base_columns);
    return cudaGetLastError();
}
struct NativeReadCell { unsigned row, column; };
__global__ void terminal_read_cells(MatrixRead source, const NativeReadCell *cells, F *out, unsigned count) {
    const unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < count) out[i] = source.at<F>(cells[i].column, cells[i].row);
}
EXTERN cudaError_t terminal_read_cells_cuda(MatrixRead source, const void *cells, void *out, unsigned count, cudaStream_t stream) {
    terminal_read_cells<<<(count+255)/256,256,0,stream>>>(
        source, static_cast<const NativeReadCell *>(cells), static_cast<F *>(out), count);
    return cudaGetLastError();
}
__global__ void terminal_original_dot(MatrixRead source, const unsigned *columns, unsigned start,
    const E *eq, E *partial, unsigned rows, bool padded) {
    const unsigned row = blockIdx.x*blockDim.x + threadIdx.x;
    const unsigned c = columns[blockIdx.y];
    E result = E::zero();
    if (row < rows) {
        F x = source.at<F>(c, start + row);
        if (padded) x = x - source.at<F>(c, source.active_rows);
        result = eq[row].mul_base(x);
    }
    __shared__ E sum[256];
    sum[threadIdx.x] = result;
    __syncthreads();
    for (unsigned d = 128; d; d >>= 1) {
        if (threadIdx.x < d) sum[threadIdx.x] = sum[threadIdx.x] + sum[threadIdx.x+d];
        __syncthreads();
    }
    if (!threadIdx.x) partial[size_t(blockIdx.y)*gridDim.x + blockIdx.x] = sum[0];
}
EXTERN cudaError_t terminal_original_dot_cuda(MatrixRead source, const unsigned *columns, unsigned start,
    const void *eq, void *partials, unsigned rows, unsigned width, bool padded, cudaStream_t stream) {
    terminal_original_dot<<<dim3((rows+255)/256,width),256,0,stream>>>(
        source, columns, start, static_cast<const E *>(eq), static_cast<E *>(partials), rows, padded);
    return cudaGetLastError();
}
static dim3 folded_block(unsigned stride) {
    unsigned rows = 256;
    while (rows / 2 >= stride) rows /= 2;
    return dim3(rows, 256 / rows);
}

__global__ void terminal_fold_raw_to_ext(MatrixRead src, F *out, unsigned out_active,
    unsigned out_stride, unsigned columns, bool padded, E r) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= out_stride || col >= columns) return;
    F *column = out + (size_t(col) * 5 * out_stride);
    E value;
    if (padded && row == out_active) {
        value = E(src.at<F>(col, src.active_rows));
    } else {
        const F a = src.at<F>(col, 2 * row);
        const F b = src.at<F>(col, 2 * row + 1);
        value = E(a) + r.mul_base(b - a);
    }
    store_folded(column, out_stride, row, value);
}
EXTERN cudaError_t terminal_fold_raw_to_ext_cuda(MatrixRead src, void *out, unsigned out_active,
    unsigned out_stride, unsigned columns, bool padded, const void *host_r, cudaStream_t stream) {
    if (out_stride && columns) {
        const dim3 block = folded_block(out_stride);
        const dim3 grid((out_stride + block.x - 1) / block.x, (columns + block.y - 1) / block.y);
        terminal_fold_raw_to_ext<<<grid, block, 0, stream>>>(
            src, static_cast<F*>(out), out_active, out_stride, columns, padded, *static_cast<const E*>(host_r));
    }
    return cudaGetLastError();
}

struct QuarterFoldWeights { E first, second, product; };

__global__ void terminal_quarter_fold_raw_to_ext(MatrixRead src, F *out, const FoldColumn *directory, unsigned out_active,
    unsigned out_stride, unsigned columns, bool padded, QuarterFoldWeights weights) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= out_stride || col >= columns) return;
    if (directory && directory[col].bits) return;
    F *column = out + size_t(directory ? directory[col].dense : col) * 5 * out_stride;
    E value;
    if (padded && row == out_active) {
        value = E(src.at<F>(col, src.active_rows));
    } else {
        const F a0 = src.at<F>(col, 4 * row);
        const F a1 = src.at<F>(col, 4 * row + 1);
        const F a2 = src.at<F>(col, 4 * row + 2);
        const F a3 = src.at<F>(col, 4 * row + 3);
        const F low = a1 - a0;
        value = E(a0) + weights.first.mul_base(low) + weights.second.mul_base(a2 - a0) +
            weights.product.mul_base(a3 - a2 - low);
    }
    store_folded(column, out_stride, row, value);
}
EXTERN cudaError_t terminal_quarter_fold_raw_to_ext_cuda(MatrixRead src, void *out, const FoldColumn *directory, unsigned out_active,
    unsigned out_stride, unsigned columns, bool padded, const void *host_weights,
    cudaStream_t stream) {
    if (out_stride && columns) {
        const dim3 block = folded_block(out_stride);
        const dim3 grid((out_stride + block.x - 1) / block.x, (columns + block.y - 1) / block.y);
        terminal_quarter_fold_raw_to_ext<<<grid, block, 0, stream>>>(
            src, static_cast<F*>(out), directory, out_active, out_stride, columns, padded,
            *static_cast<const QuarterFoldWeights*>(host_weights));
    }
    return cudaGetLastError();
}

__global__ void terminal_fold_ext_padded(const F *in, F *out, BooleanFoldView boolean, bool retain_bits, unsigned in_active, unsigned in_stride,
    bool in_padded, unsigned out_active, unsigned out_stride, unsigned columns, bool out_padded, E r) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned col = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= out_stride || col >= columns) return;
    FoldColumn entry{nullptr, col, 0};
    if (boolean.columns) entry = boolean.columns[col];
    if (retain_bits && entry.bits) return;
    const F *col_in = in + size_t(entry.dense) * 5 * in_stride;
    F *col_out = out + size_t(retain_bits ? entry.dense : col) * 5 * out_stride;
    auto read = [&](unsigned r) { return entry.bits ? boolean.lookup<E>(entry, r) : folded_at(col_in, in_stride, r); };
    E value;
    if (out_padded && row == out_active) {
        value = read(in_active);
    } else {
        const unsigned r0 = in_padded ? min(2 * row, in_active) : (2 * row);
        const unsigned r1 = in_padded ? min(2 * row + 1, in_active) : (2 * row + 1);
        const E a = read(r0);
        const E b = read(r1);
        value = a + r * (b - a);
    }
    store_folded(col_out, out_stride, row, value);
}
EXTERN cudaError_t terminal_fold_ext_padded_cuda(const void *in, void *out, BooleanFoldView boolean, bool retain_bits, unsigned in_active,
    unsigned in_stride, bool in_padded, unsigned out_active, unsigned out_stride, unsigned columns,
    bool out_padded, const void *host_r, cudaStream_t stream) {
    if (out_stride && columns) {
        const dim3 block = folded_block(out_stride);
        const dim3 grid((out_stride + block.x - 1) / block.x, (columns + block.y - 1) / block.y);
        terminal_fold_ext_padded<<<grid, block, 0, stream>>>(
            static_cast<const F*>(in), static_cast<F*>(out), boolean, retain_bits, in_active, in_stride, in_padded,
            out_active, out_stride, columns, out_padded, *static_cast<const E*>(host_r));
    }
    return cudaGetLastError();
}

struct FoldJob {
    const F *input;
    size_t offset;
    unsigned first_block, cells, in_active, in_stride, out_active, out_stride, padded;
};

__global__ void terminal_fold_group(const FoldJob *jobs, unsigned count, F *output, E r) {
    unsigned lo = 0, hi = count;
    while (lo + 1 < hi) {
        const unsigned mid = (lo + hi) / 2;
        if (jobs[mid].first_block <= blockIdx.x) lo = mid;
        else hi = mid;
    }
    const auto job = jobs[lo];
    const unsigned cell = (blockIdx.x - job.first_block) * blockDim.x + threadIdx.x;
    if (cell >= job.cells) return;
    const unsigned col = cell / job.out_stride;
    const unsigned row = cell - col * job.out_stride;
    const F *source = job.input + size_t(col) * 5 * job.in_stride;
    const unsigned low = min(2 * row, job.in_active);
    const E left = folded_at(source, job.in_stride, low);
    E value = left;
    if (!job.padded || row < job.out_active) {
        const E right = folded_at(source, job.in_stride, min(2 * row + 1, job.in_active));
        value = left + r * (right - left);
    }
    store_folded(output + job.offset + size_t(col) * 5 * job.out_stride, job.out_stride, row, value);
}

EXTERN cudaError_t terminal_fold_group_cuda(const FoldJob *jobs, unsigned count, unsigned blocks,
    void *output, const void *challenge, cudaStream_t stream) {
    if (blocks) terminal_fold_group<<<blocks, 256, 0, stream>>>(jobs, count, static_cast<F *>(output), *static_cast<const E *>(challenge));
    return cudaGetLastError();
}

struct LinearWeight {
    const E *prefix;
    E selector, same, edge;
    unsigned mode, offset;

    DEVICE_FORCEINLINE E eq(unsigned row) const {
        return prefix[row / 2] * (row & 1 ? selector : E::one() - selector);
    }
    DEVICE_FORCEINLINE E at(unsigned row) const {
        if (mode == 2) return row >= offset ? eq(row - offset) * same : E::zero();
        const E weight = eq(row) * same;
        if (mode == 1 && row >= offset) return weight - eq(row) * edge;
        if (mode == 3 && row > 0) return weight + eq(row - 1) * edge;
        return weight;
    }
};

template <bool SlopeOnly>
__global__ void terminal_linear_round(LinearWeight eq, BasisAffine col, unsigned pairs, E *partial) {
    E acc[SlopeOnly ? 1 : 2] = {};
    for (auto &value : acc) value = E::zero();
    const unsigned step = gridDim.x * 256u;
    for (unsigned pair = blockIdx.x * 256u + threadIdx.x; pair < pairs; pair += step) {
        const auto values = col.pair(0, 2 * pair);
        if constexpr (SlopeOnly) {
            acc[0] = acc[0] + eq.prefix[pair] * values.delta;
        } else {
            const E e0 = eq.at(2 * pair), e1 = eq.at(2 * pair + 1);
            acc[0] = acc[0] + e0 * values.left;
            acc[1] = acc[1] + (e1 - e0) * values.delta;
        }
    }
    write_terminal_message(acc, partial);
}
EXTERN cudaError_t terminal_linear_round_cuda(const LinearWeight *eq, const BasisAffine *col, unsigned pairs,
    unsigned blocks_x, bool slope_only, void *partial, cudaStream_t stream) {
    if (pairs && blocks_x) {
        if (slope_only) terminal_linear_round<true><<<blocks_x, 256, 0, stream>>>(
            *eq, *col, pairs, static_cast<E*>(partial));
        else terminal_linear_round<false><<<blocks_x, 256, 0, stream>>>(
            *eq, *col, pairs, static_cast<E*>(partial));
    }
    return cudaGetLastError();
}

struct BasisTrack {
    BasisAffine input;
    const E *eq;
    E *out;
    E pad_mass;
    unsigned form, live, pad_repeat, pairs, stripes, first_block, end_block;
};

__global__ void terminal_basis_tracks(const BasisTrack *jobs, unsigned count) {
    unsigned lo = 0, hi = count;
    while (lo < hi) {
        const unsigned mid = (lo + hi) / 2;
        if (jobs[mid].end_block <= blockIdx.x) lo = mid + 1;
        else hi = mid;
    }
    const auto &job = jobs[lo];
    const auto &in = job.input;
    const unsigned block = blockIdx.x - job.first_block;
    const unsigned blocks = job.end_block - job.first_block;
    const unsigned form = job.form;
    const E *eq = job.eq;
    const bool pairs = job.pairs != 0;
    E s0 = E::zero(), s1 = E::zero();
    // All stripes contribute to the same reduced message. Sharing long forms
    // across threads also bounds the serial work when only one row is live.
    const unsigned stripes = job.stripes, rows = 256u / stripes;
    const unsigned stripe = threadIdx.x / rows, lane = threadIdx.x % rows;
    const unsigned step = blocks * rows;
    for (unsigned i = block * rows + lane; i < job.live; i += step) {
        if (pairs) {
            const auto values = in.pair(form, 2 * i, stripe, stripes);
            const E right = values.left + values.delta;
            s0 = s0 + (eq ? eq[i] * values.left : values.left);
            s1 = s1 + (eq ? eq[i] * right : right);
        } else {
            const E value = in.at(form, i, stripe, stripes);
            s0 = s0 + (eq ? eq[i] * value : value);
        }
    }
    if (job.pad_repeat != 0 && block == 0 && lane == 0) {
        const E p = in.at(form, pairs ? 2 * job.live : job.live, stripe, stripes);
        const E w = eq ? job.pad_mass : E(F::from_u32_dynamic(job.pad_repeat));
        s0 = s0 + w * p;
        if (pairs) s1 = s1 + w * p;
    }
    if (pairs) {
        E sums[] = {s0, s1};
        write_terminal_message(sums, job.out, blocks, block);
    } else {
        E sums[] = {s0};
        write_terminal_message(sums, job.out, blocks, block);
    }
}
EXTERN cudaError_t terminal_basis_tracks_cuda(const BasisTrack *jobs, unsigned count,
    unsigned blocks, cudaStream_t stream) {
    terminal_basis_tracks<<<blocks, 256, 0, stream>>>(jobs, count);
    return cudaGetLastError();
}

__global__ void terminal_transpose_row_to_col(const F *src, const F *pad, F *dst,
    unsigned stored, unsigned stride, unsigned width, bool padded, unsigned start) {
    constexpr unsigned tile_width = 32;
    constexpr unsigned block_rows = 8;
    __shared__ F tile[tile_width][tile_width + 1];
    const unsigned rows = stored + unsigned(padded);
    const unsigned row_tile = start + blockIdx.y * tile_width;
    const unsigned col_tile = blockIdx.x * tile_width;
    const unsigned col = col_tile + threadIdx.x;
    for (unsigned i = threadIdx.y; i < tile_width; i += block_rows) {
        const unsigned row = row_tile + i;
        if (row < rows && col < width)
            tile[i][threadIdx.x] = row == stored ? pad[col] : src[size_t(row) * width + col];
    }
    __syncthreads();
    const unsigned row = row_tile + threadIdx.x;
    for (unsigned i = threadIdx.y; i < tile_width; i += block_rows) {
        const unsigned col = col_tile + i;
        if (row < rows && col < width)
            dst[size_t(col) * stride + row] = tile[threadIdx.x][i];
    }
}
EXTERN cudaError_t terminal_transpose_row_to_col_cuda(const void *src, const void *pad, void *dst,
    unsigned stored, unsigned stride, unsigned width, bool padded, cudaStream_t stream) {
    constexpr unsigned tile = 32;
    constexpr unsigned grid_y_limit = 65535;
    const unsigned rows = stored + unsigned(padded);
    if (width == 0) return cudaSuccess;
    for (unsigned start = 0; start < rows; start += grid_y_limit * tile) {
        const unsigned batch = min(rows - start, grid_y_limit * tile);
        terminal_transpose_row_to_col<<<dim3((width + tile - 1) / tile, (batch + tile - 1) / tile),
            dim3(tile, 8), 0, stream>>>(
            static_cast<const F*>(src), static_cast<const F*>(pad), static_cast<F*>(dst),
            stored, stride, width, padded, start);
        const cudaError_t status = cudaGetLastError();
        if (status != cudaSuccess) return status;
    }
    return cudaSuccess;
}
__global__ void terminal_native_xor_address(const F *v, unsigned stride, unsigned projection,
    unsigned *out, unsigned max_address) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= stride) return;
    F tuple[4];
    for (unsigned i = 0; i < 3 + unsigned(projection != 0); ++i) tuple[i] = v[size_t(i)*stride + row];
    unsigned address;
    out[row] = checked_xor_address(projection, tuple, address) && address < max_address ? address : 0xffffffffu;
}
EXTERN cudaError_t terminal_native_xor_address_cuda(const void *v, unsigned rows, unsigned projection,
    unsigned *out, unsigned max_address, cudaStream_t stream) {
    terminal_native_xor_address<<<(rows+255)/256,256,0,stream>>>(static_cast<const F *>(v), rows, projection, out, max_address);
    return cudaGetLastError();
}

__global__ void gkr_patch_addresses(unsigned *codes, const unsigned *rows, unsigned n, unsigned dictionary) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) codes[rows[i]] = dictionary + i;
}
EXTERN cudaError_t gkr_patch_addresses_cuda(unsigned *codes, const unsigned *rows, unsigned count,
    unsigned dictionary, cudaStream_t stream) {
    gkr_patch_addresses<<<(count+255)/256,256,0,stream>>>(codes, rows, count, dictionary);
    return cudaGetLastError();
}
struct LeafProjectionJob {
    const NativeAffineColumn *columns;
    const NativeAffineTerm *terms;
    const unsigned *offsets;
    const E *constants;
    F *multiplicity;
    E *ext;
    unsigned *codes;
    unsigned start, rows, forms, base, tuple, projection, dictionary, end_block;
};

__global__ void gkr_project_windows(const LeafProjectionJob *jobs, unsigned count) {
    unsigned lo = 0, hi = count;
    while (lo < hi) {
        const unsigned mid = (lo + hi) / 2;
        if (jobs[mid].end_block <= blockIdx.x) lo = mid + 1; else hi = mid;
    }
    const auto &job = jobs[lo];
    const unsigned i = (blockIdx.x - (lo ? jobs[lo-1].end_block : 0)) * 256 + threadIdx.x;
    if (i >= job.rows) return;
    const unsigned row = job.start + i;
    if (job.multiplicity)
        job.multiplicity[i] = affine_value<F>(job.columns, job.terms, job.offsets, job.constants, 0, row);
    if (job.codes) {
        F tuple[4];
        for (unsigned j = 0; j < 3 + unsigned(job.projection != 0); ++j)
            tuple[j] = affine_value<F>(job.columns, job.terms, job.offsets, job.constants, job.tuple + j, row);
        unsigned address;
        job.codes[i] = checked_xor_address(job.projection, tuple, address) && address < job.dictionary
            ? address : 0xffffffffu;
    }
    for (unsigned c = job.base; c < job.forms; ++c)
        job.ext[size_t(c-job.base) * job.rows + i] =
            affine_value<E>(job.columns, job.terms, job.offsets, job.constants, c, row);
}

EXTERN cudaError_t gkr_project_windows_cuda(const void *jobs, unsigned count, unsigned blocks, cudaStream_t stream) {
    gkr_project_windows<<<blocks,256,0,stream>>>(static_cast<const LeafProjectionJob *>(jobs), count);
    return cudaGetLastError();
}

struct SparseTerm { NativeAffineColumn column; E weight; };

__global__ void gkr_sparse_denominators(const SparseTerm *terms, unsigned width, E constant, bool host,
    unsigned start, const unsigned *rows, unsigned count, E *values) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    E value = host ? constant + values[i] : constant;
    const unsigned row = start + rows[i];
    for (unsigned c = 0; c < width; ++c)
        value = value + terms[c].weight.mul_base(terms[c].column.at(row));
    values[i] = value;
}
EXTERN cudaError_t gkr_sparse_denominators_cuda(const void *terms, unsigned width, const void *constant, bool host,
    unsigned start, const unsigned *rows, unsigned count, void *values, cudaStream_t stream) {
    gkr_sparse_denominators<<<(count+255)/256, 256, 0, stream>>>(static_cast<const SparseTerm *>(terms),
        width, *static_cast<const E *>(constant), host, start, rows, count, static_cast<E *>(values));
    return cudaGetLastError();
}
struct GkrAddressWindow { const unsigned *codes; unsigned len, mask_offset; };

static_assert(sizeof(TerminalSource) == 16 && alignof(TerminalSource) == 8 && offsetof(TerminalSource, spans) == 0 && offsetof(TerminalSource, count) == 8);
static_assert(sizeof(NativeLeafSpan) == 96 && alignof(NativeLeafSpan) == 8 &&
              offsetof(NativeLeafSpan, end) == 0 && offsetof(NativeLeafSpan, kind) == 4 &&
              offsetof(NativeLeafSpan, scalar) == 8 &&
              offsetof(NativeLeafSpan, dictionary_len) == 12 &&
              offsetof(NativeLeafSpan, literal_stride) == 16 &&
              offsetof(NativeLeafSpan, repeated) == 20 &&
              offsetof(NativeLeafSpan, multiplicity) == 64 &&
              offsetof(NativeLeafSpan, addresses) == 72 &&
              offsetof(NativeLeafSpan, dictionary) == 80 &&
              offsetof(NativeLeafSpan, denominators) == 88);
static_assert(sizeof(GkrSpan) == 96 && alignof(GkrSpan) == 8 && offsetof(GkrSpan, end) == 0 &&
              offsetof(GkrSpan, stride) == 4 && offsetof(GkrSpan, values) == 8 &&
              offsetof(GkrSpan, constant) == 16);
static_assert(sizeof(GkrRows) == 48 && alignof(GkrRows) == 8 && offsetof(GkrRows, leaves) == 0 &&
              offsetof(GkrRows, spans) == 16 && offsetof(GkrRows, values) == 24 &&
              offsetof(GkrRows, count) == 32 && offsetof(GkrRows, packed) == 36 &&
              offsetof(GkrRows, stride) == 40);
static_assert(sizeof(GkrParentSpan) == 8 && alignof(GkrParentSpan) == 4 &&
              offsetof(GkrParentSpan, end) == 0 && offsetof(GkrParentSpan, first_pair) == 4);
static_assert(sizeof(AuxiliarySite) == 20 && alignof(AuxiliarySite) == 4 &&
              offsetof(AuxiliarySite, offset) == 0 && offsetof(AuxiliarySite, kind) == 4 &&
              offsetof(AuxiliarySite, activation) == 8 && offsetof(AuxiliarySite, negative) == 12 &&
              offsetof(AuxiliarySite, maximum) == 16);
static_assert(sizeof(AuxiliaryBatch) == 20 && alignof(AuxiliaryBatch) == 4 &&
              offsetof(AuxiliaryBatch, first) == 0 && offsetof(AuxiliaryBatch, count) == 4 &&
              offsetof(AuxiliaryBatch, fingerprint) == 8 &&
              offsetof(AuxiliaryBatch, fingerprints) == 12 &&
              offsetof(AuxiliaryBatch, count_sites) == 16);
static_assert(sizeof(BasisClock) == 68 && alignof(BasisClock) == 4 &&
              offsetof(BasisClock, start) == 0 && offsetof(BasisClock, bound_bits) == 4 &&
              offsetof(BasisClock, low) == 8 && offsetof(BasisClock, high) == 28 &&
              offsetof(BasisClock, carry) == 48);
static_assert(sizeof(FoldColumn) == 16 && alignof(FoldColumn) == 8 &&
              offsetof(FoldColumn, bits) == 0 && offsetof(FoldColumn, dense) == 8 &&
              offsetof(FoldColumn, origin) == 12);
static_assert(sizeof(FoldJob) == 48 && alignof(FoldJob) == 8 && offsetof(FoldJob, input) == 0 &&
              offsetof(FoldJob, offset) == 8 && offsetof(FoldJob, first_block) == 16 &&
              offsetof(FoldJob, cells) == 20 && offsetof(FoldJob, in_active) == 24 &&
              offsetof(FoldJob, in_stride) == 28 && offsetof(FoldJob, out_active) == 32 &&
              offsetof(FoldJob, out_stride) == 36 && offsetof(FoldJob, padded) == 40);
static_assert(sizeof(BooleanFoldView) == 24 && alignof(BooleanFoldView) == 8 &&
              offsetof(BooleanFoldView, columns) == 0 && offsetof(BooleanFoldView, table) == 8 &&
              offsetof(BooleanFoldView, stored) == 16 && offsetof(BooleanFoldView, group) == 20);
static_assert(sizeof(BasisRead) == 224 && alignof(BasisRead) == 8 &&
              offsetof(BasisRead, main) == 0 && offsetof(BasisRead, prep) == 32 &&
              offsetof(BasisRead, extra) == 64 && offsetof(BasisRead, main_width) == 96 &&
              offsetof(BasisRead, prep_width) == 100 && offsetof(BasisRead, mode) == 104 &&
              offsetof(BasisRead, replay) == 108 && offsetof(BasisRead, clock) == 128 &&
              offsetof(BasisRead, boolean) == 200);
static_assert(sizeof(BasisAffine) == 280 && alignof(BasisAffine) == 8 &&
              offsetof(BasisAffine, basis) == 0 && offsetof(BasisAffine, terms) == 224 &&
              offsetof(BasisAffine, offsets) == 232 && offsetof(BasisAffine, constants) == 240 &&
              offsetof(BasisAffine, start) == 248 && offsetof(BasisAffine, projected) == 256 &&
              offsetof(BasisAffine, projected_columns) == 264 &&
              offsetof(BasisAffine, projected_stride) == 272 &&
              offsetof(BasisAffine, projected_active) == 276);
static_assert(sizeof(BasisTrack) == 344 && alignof(BasisTrack) == 8 &&
              offsetof(BasisTrack, input) == 0 && offsetof(BasisTrack, eq) == 280 &&
              offsetof(BasisTrack, out) == 288 && offsetof(BasisTrack, pad_mass) == 296 &&
              offsetof(BasisTrack, form) == 316 && offsetof(BasisTrack, live) == 320 &&
              offsetof(BasisTrack, pad_repeat) == 324 && offsetof(BasisTrack, pairs) == 328 &&
              offsetof(BasisTrack, stripes) == 332 && offsetof(BasisTrack, first_block) == 336 &&
              offsetof(BasisTrack, end_block) == 340);
static_assert(sizeof(GkrAddressWindow) == 16 && alignof(GkrAddressWindow) == 8 &&
              offsetof(GkrAddressWindow, codes) == 0 && offsetof(GkrAddressWindow, len) == 8 &&
              offsetof(GkrAddressWindow, mask_offset) == 12);
static_assert(sizeof(LinearWeight) == 80 && alignof(LinearWeight) == 8 &&
              offsetof(LinearWeight, prefix) == 0 && offsetof(LinearWeight, selector) == 8 &&
              offsetof(LinearWeight, same) == 28 && offsetof(LinearWeight, edge) == 48 &&
              offsetof(LinearWeight, mode) == 68 && offsetof(LinearWeight, offset) == 72);

__global__ void terminal_gkr_find_misses(const GkrAddressWindow *windows, unsigned *output) {
    const auto w = windows[blockIdx.y];
    const unsigned lane = threadIdx.x & 31;
    for (unsigned start = blockIdx.x * blockDim.x + (threadIdx.x & ~31u);
         start < w.len; start += gridDim.x * blockDim.x) {
        const unsigned row = start + lane;
        const unsigned mask = __ballot_sync(0xffffffffu, row < w.len && w.codes[row] == 0xffffffffu);
        if (!lane) output[w.mask_offset + start / 32] = mask;
    }
}
EXTERN cudaError_t terminal_gkr_find_misses_cuda(const GkrAddressWindow *windows,
    unsigned count, unsigned *output, cudaStream_t stream) {
    terminal_gkr_find_misses<<<dim3(32,count),256,0,stream>>>(windows,output);
    return cudaGetLastError();
}

__global__ void terminal_finite_dictionary(const E *fractions,E *dictionary,
    unsigned rows,unsigned first,unsigned stride) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    dictionary[first + row * stride] = fractions[row];
}

EXTERN cudaError_t terminal_finite_dictionary_cuda(const void *fractions,void *dictionary,
    unsigned rows,unsigned first,unsigned stride,cudaStream_t stream) {
    terminal_finite_dictionary<<<(rows+255)/256,256,0,stream>>>(
        static_cast<const E*>(fractions),static_cast<E*>(dictionary),rows,first,stride);
    return cudaGetLastError();
}


__global__ void terminal_place_columns(const F *fields,F *original,size_t count,unsigned width,
    unsigned pitch,unsigned tag,unsigned tag_bits) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const unsigned column = i % width;
    const size_t row = ((i / width) << tag_bits) | tag;
    original[size_t(column)*pitch + row] = fields[i];
}

EXTERN cudaError_t terminal_place_columns_cuda(const void *fields,void *original,size_t count,
    unsigned width,unsigned pitch,unsigned tag,unsigned tag_bits,cudaStream_t stream) {
    terminal_place_columns<<<(count+255)/256,256,0,stream>>>(static_cast<const F*>(fields),
        static_cast<F*>(original),count,width,pitch,tag,tag_bits);
    return cudaGetLastError();
}

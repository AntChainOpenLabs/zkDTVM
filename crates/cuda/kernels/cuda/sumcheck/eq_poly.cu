//! Device construction of the sumcheck equality-polynomial pyramid.
//!
//! The root layer contains only 1.
//! Each round doubles the layer length by appending or prepending one bit.
//! Layer r starts at logical offset 2^r - 1 and contains 2^r coefficients.
//! With a split, the upper allocation starts at the first coefficient of the split layer.

#include "../common.cuh"
#include "../field.cuh"

using field::QuinticExt;

// The root kernel owns all layers before the first legal split.
constexpr unsigned ROOT_DEPTH = 9;

template <bool Prepend>
__device__ inline void expand_eq(const QuinticExt &r, const QuinticExt *prev, QuinticExt *next,
                                 unsigned len, unsigned i)
{
    const unsigned low = Prepend ? i : 2 * i;
    const unsigned high = low + (Prepend ? len : 1);
    const QuinticExt value = prev[i];
    const QuinticExt right = r * value;
    next[low] = value - right;
    next[high] = right;
}

// One CTA builds up to 512 entries per layer. Each barrier publishes the
// complete parent layer before the next layer reads it.
template <bool Prepend>
__global__ void eq_root(unsigned rounds, unsigned depth, const QuinticExt *r, QuinticExt *out)
{
    if (threadIdx.x == 0)
        out[0] = QuinticExt::one();
    for (unsigned bit = 0; bit < depth; ++bit)
    {
        __syncthreads();
        const unsigned len = 1u << bit;
        if (threadIdx.x < len)
            expand_eq<Prepend>(r[Prepend ? rounds - bit - 1 : bit], out + len - 1,
                               out + 2 * len - 1, len, threadIdx.x);
    }
}

template <bool Prepend>
__global__ void get_lin_round_eqpoly(unsigned len, const QuinticExt *r, const QuinticExt *prev,
                                    QuinticExt *next)
{
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < len)
        expand_eq<Prepend>(*r, prev, next, len, i);
}

template <bool Prepend>
static cudaError_t build_eq(unsigned rounds, const QuinticExt *r, QuinticExt *out,
                            unsigned split, QuinticExt *upper, cudaStream_t stream)
{
    constexpr unsigned threads = 256;
    const unsigned depth = rounds < ROOT_DEPTH ? rounds : ROOT_DEPTH;
    const unsigned root_threads = depth ? 1u << (depth - 1) : 1u;
    eq_root<Prepend><<<1, root_threads, 0, stream>>>(rounds, depth, r, out);
    RETURN_IF_CUDA_ERROR(cudaGetLastError());

    QuinticExt *prev = out + (1u << depth) - 1;
    for (unsigned bit = depth; bit < rounds; ++bit)
    {
        const unsigned len = 1u << bit;
        QuinticExt *next = bit + 1 == split ? upper : prev + len;
        const auto *challenge = r + (Prepend ? rounds - bit - 1 : bit);
        get_lin_round_eqpoly<Prepend><<<len / threads, threads, 0, stream>>>(
            len, challenge, prev, next);
        RETURN_IF_CUDA_ERROR(cudaGetLastError());
        prev = next;
    }
    return cudaSuccess;
}

EXTERN cudaError_t build_eq_polynomial_pyramid_cuda(unsigned rounds, const QuinticExt *r,
                                                    QuinticExt *out, bool prepend,
                                                    cudaStream_t stream)
{
    return prepend ? build_eq<true>(rounds, r, out, 0, nullptr, stream)
                   : build_eq<false>(rounds, r, out, 0, nullptr, stream);
}

EXTERN cudaError_t build_eq_split_cuda(unsigned rounds, const QuinticExt *r, QuinticExt *out,
                                       unsigned split, QuinticExt *upper, cudaStream_t stream)
{
    if (split <= ROOT_DEPTH || split > rounds || !upper)
        return cudaErrorInvalidValue;
    return build_eq<false>(rounds, r, out, split, upper, stream);
}

//! Device construction of the sumcheck equality-polynomial pyramid.
//!
//! Store every round's equality coefficients in one contiguous device buffer:
//! eq_polys[0] = 1 is the root layer.
//! Each round doubles the layer length by appending or prepending one bit.
//! Layer r starts at offset 2^r-1 and contains 2^r coefficients.

#include "../common.cuh"
#include "../field.cuh"

using field::QuinticExt;

template <typename F> __global__ void alloc_one_kernel(const unsigned len, F *output)
{
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < len)
        output[gid] = F::one();
}

// The first round writes [1-r0, r0].
__global__ void alloc_constants_kernel(const QuinticExt *challenges, QuinticExt *output)
{
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid < 1)
    {
        output[gid] = QuinticExt::one() - challenges[0];
        output[gid + 1] = challenges[0];
    }
}

template <bool Prepend>
__global__ void get_lin_round_eqpoly(const unsigned prev_len, const QuinticExt *r, QuinticExt *eq_polys)
{
    const unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    const QuinticExt f_one = QuinticExt::one();
    if (gid < prev_len)
    {
        QuinticExt prev_f = eq_polys[gid];
        const unsigned low = Prepend ? gid : 2 * gid;
        const unsigned high = low + (Prepend ? prev_len : 1);
        eq_polys[prev_len + low] = (f_one - r[0]) * prev_f;
        eq_polys[prev_len + high] = r[0] * prev_f;
    }
}

EXTERN cudaError_t build_eq_polynomial_pyramid_cuda(const unsigned num_rounds,
                                                    const QuinticExt *eq_challenges, QuinticExt *eq_polys,
                                                    bool prepend, cudaStream_t cuda_stream)
{
    alloc_one_kernel<<<1, 1, 0, cuda_stream>>>(1, eq_polys);
    RETURN_IF_CUDA_ERROR(cudaGetLastError());

    unsigned prev_len = 1;
    unsigned eqpoly_bias = 1;

    for (unsigned round_idx = 0; round_idx < num_rounds; round_idx++)
    {
        const unsigned tpb = prev_len < 256u ? prev_len : 256u;
        const unsigned bpg = (prev_len + tpb - 1) / tpb;
        const auto *r = eq_challenges + (prepend ? num_rounds - 1 - round_idx : round_idx);
        if (round_idx == 0)
        {
            alloc_constants_kernel<<<1, 1, 0, cuda_stream>>>(r, eq_polys + eqpoly_bias);
            RETURN_IF_CUDA_ERROR(cudaGetLastError());
        }
        else if (prepend)
        {
            get_lin_round_eqpoly<true>
                <<<bpg, tpb, 0, cuda_stream>>>(prev_len, r, eq_polys + eqpoly_bias - prev_len);
            RETURN_IF_CUDA_ERROR(cudaGetLastError());
        }
        else
        {
            get_lin_round_eqpoly<false>
                <<<bpg, tpb, 0, cuda_stream>>>(prev_len, r, eq_polys + eqpoly_bias - prev_len);
            RETURN_IF_CUDA_ERROR(cudaGetLastError());
        }
        prev_len *= 2;
        eqpoly_bias += prev_len;
    }
    return cudaGetLastError();
}

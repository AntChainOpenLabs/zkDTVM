#include "compact.cuh"

__global__ void compact_pack_kernel(const CompactColumn *columns,field::Field *out,
                                    unsigned log_n,unsigned count) {
    size_t gid=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    size_t n=size_t(1)<<log_n;
    if(gid >= n*count) return;
    const auto &c=columns[gid>>log_n];
    unsigned row=gid & (n-1);
    out[gid]=c.at(row);
}
extern "C" cudaError_t compact_pack_columns(const CompactColumn *columns,void *out,
                                             unsigned log_n,unsigned count,cudaStream_t stream) {
    size_t len=(size_t(1)<<log_n)*count;
    compact_pack_kernel<<<(len+255)/256,256,0,stream>>>(columns,(field::Field*)out,log_n,count);
    return cudaGetLastError();
}

template <bool HighP>
__global__ void compact_stride_dot_kernel(const OriginalColumn *columns,
                                          const field::QuinticExt *eq, field::QuinticExt *partial,
                                          unsigned rows, unsigned scalar_width,
                                          unsigned stride_bits) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    __shared__ field::QuinticExt sums[256];
    auto value = field::QuinticExt::zero();
    if (row < rows) {
        if constexpr (HighP) {
            // Six Ext5 columns, lane-major claims. Read each scalar once
            // and share a single EQ load and reduction across coefficients.
            const unsigned original = (row << 2) | (blockIdx.y / 6);
            #pragma unroll
            for (unsigned k = 0; k < 5; ++k)
                value.bases[k] = columns[(blockIdx.y % 6) * 5 + k].at(original);
            value = value * eq[row];
        } else {
            const auto column = columns[blockIdx.y % scalar_width];
            value = eq[row].mul_base(column.at((row << stride_bits) | (blockIdx.y / scalar_width)));
        }
    }
    sums[threadIdx.x] = value;
    __syncthreads();
    for (unsigned offset = 128; offset; offset >>= 1) {
        if (threadIdx.x < offset) {
            sums[threadIdx.x] = sums[threadIdx.x] + sums[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (!threadIdx.x) partial[size_t(blockIdx.y) * gridDim.x + blockIdx.x] = sums[0];
}

extern "C" cudaError_t compact_stride_dot(const void *columns, const void *eq, void *partial,
                                          unsigned rows, unsigned scalar_width,
                                          unsigned stride_bits, unsigned high_p,
                                          cudaStream_t stream) {
    if (high_p) {
        if (scalar_width != 30 || stride_bits != 2) return cudaErrorInvalidValue;
        compact_stride_dot_kernel<true><<<dim3((rows + 255) / 256, 24), 256, 0, stream>>>(
            static_cast<const OriginalColumn *>(columns), static_cast<const field::QuinticExt *>(eq),
            static_cast<field::QuinticExt *>(partial), rows, scalar_width, stride_bits);
        return cudaGetLastError();
    }
    compact_stride_dot_kernel<false>
        <<<dim3((rows + 255) / 256, scalar_width << stride_bits), 256, 0, stream>>>(
            static_cast<const OriginalColumn *>(columns),
            static_cast<const field::QuinticExt *>(eq), static_cast<field::QuinticExt *>(partial),
            rows, scalar_width, stride_bits);
    return cudaGetLastError();
}

__global__ void compact_gather_kernel(const field::Field *tile, const uint32_t *queries,
                                      field::Field *rows, size_t column_stride, unsigned count,
                                      unsigned query_count, unsigned row_width, unsigned offset) {
    unsigned gid = blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= query_count * count) return;
    // Parked subtree leaves feed a column-major absorber. Keep a warp on
    // consecutive queries so a complete bottom subtree reads coalesced.
    if (row_width == 0) {
        unsigned q = gid % query_count, c = gid / query_count;
        rows[size_t(offset + c) * query_count + q] = tile[size_t(c) * column_stride + queries[q]];
        return;
    }
    unsigned q = gid / count, c = gid % count;
    rows[size_t(q) * row_width + offset + c] = tile[size_t(c) * column_stride + queries[q]];
}
extern "C" cudaError_t compact_gather_columns(const void *tile,const uint32_t *queries,
                                               void *rows,size_t column_stride,unsigned count,
                                               unsigned query_count,unsigned row_width,
                                               unsigned offset,cudaStream_t stream) {
    unsigned len=query_count*count;
    compact_gather_kernel<<<(len+255)/256,256,0,stream>>>((const field::Field*)tile,queries,
        (field::Field*)rows,column_stride,count,query_count,row_width,offset);
    return cudaGetLastError();
}

__global__ void compact_accumulate_kernel(const CompactColumn *columns,
                                          const field::QuinticExt *weights,
                                          field::QuinticExt *aggregate,
                                          unsigned source_bits,unsigned aggregate_bits,
                                          unsigned count) {
    unsigned row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row >= (1u<<source_bits)) return;
    auto sum=field::QuinticExt::zero();
    for(unsigned c=0;c<count;c++)
        sum=sum+weights[c].mul_base(columns[c].at(row));
    const unsigned anchor=row<<(aggregate_bits-source_bits);
    aggregate[anchor]=aggregate[anchor]+sum;
}
extern "C" cudaError_t compact_accumulate_columns(const CompactColumn *columns,const void *weights,
                                                   void *aggregate,unsigned source_bits,
                                                   unsigned aggregate_bits,unsigned count,
                                                   cudaStream_t stream) {
    unsigned n=1u<<source_bits;
    compact_accumulate_kernel<<<(n+255)/256,256,0,stream>>>(columns,
        (const field::QuinticExt*)weights,(field::QuinticExt*)aggregate,source_bits,
        aggregate_bits,count);
    return cudaGetLastError();
}

__global__ void compact_lift_anchors_kernel(field::QuinticExt *aggregate,
                                            unsigned source_bits,unsigned target_bits,
                                            unsigned aggregate_bits) {
    const unsigned row=blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned added_bits=target_bits-source_bits;
    if(row >= (1u<<target_bits) || !(row & ((1u<<added_bits)-1))) return;
    // Existing anchors are live sources across blocks and must never be written.
    const unsigned source=(row>>added_bits)<<(aggregate_bits-source_bits);
    aggregate[row<<(aggregate_bits-target_bits)]=aggregate[source];
}
extern "C" cudaError_t compact_lift_anchors(void *aggregate,unsigned source_bits,
                                            unsigned target_bits,unsigned aggregate_bits,
                                            cudaStream_t stream) {
    const unsigned n=1u<<target_bits;
    compact_lift_anchors_kernel<<<(n+255)/256,256,0,stream>>>(
        (field::QuinticExt*)aggregate,source_bits,target_bits,aggregate_bits);
    return cudaGetLastError();
}

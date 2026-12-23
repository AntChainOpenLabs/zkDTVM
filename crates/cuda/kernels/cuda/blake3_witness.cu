// Raw compact records and native field planes deliberately use distinct ABIs.
#include "field.cuh"
#include "blake3.cuh"
#include "native_blake_layout.cuh"
#include <cstddef>

namespace {
using F = field::Field;
using Count = unsigned long long;
__device__ __forceinline__ void add_demand(Count *counts, unsigned slot, unsigned weight) {
    if (!counts) return;
    const Count key = (Count(slot) << 32) | weight;
    const unsigned peers = __match_any_sync(__activemask(), key);
    if ((threadIdx.x & 31) == unsigned(__ffs(peers) - 1))
        atomicAdd(counts + slot, Count(weight) * __popc(peers));
}
struct Source { uint32_t cv[8], message[16], counter, block_len, flags, count; };
static_assert(sizeof(Source) == 112 && alignof(Source) == 4);
static_assert(offsetof(Source, counter) == 96 && offsetof(Source, count) == 108);
static_assert(c_cv_low == 0 && c_width == c_multiplicity + 1);

__device__ __constant__ uint8_t indices[8][4] = {
    {0,4,8,12}, {1,5,9,13}, {2,6,10,14}, {3,7,11,15},
    {0,5,10,15}, {1,6,11,12}, {2,7,8,13}, {3,4,9,14},
};

struct Writer {
    unsigned char *output;
    unsigned row, stride;
    Count *xor_counts;
    unsigned weight;

    __device__ void put(unsigned column, uint32_t value) const {
        constexpr unsigned messages = c_cv_high + c_message;
        constexpr unsigned bytes_extra = c_cv_high + c_counter - c_message;
        if (column < c_cv_high) {
            reinterpret_cast<uint16_t*>(output)[size_t(column) * stride + row] = value;
        } else if (column < c_message) {
            output[size_t(column + c_cv_high) * stride + row] = value;
        } else if (column < c_counter) {
            auto words = reinterpret_cast<uint16_t*>(output + size_t(messages) * stride);
            words[size_t(column - c_message) * stride + row] = value;
        } else if (column < c_multiplicity) {
            output[size_t(column + bytes_extra) * stride + row] = value;
        } else {
            const size_t offset = (size_t(c_multiplicity + bytes_extra) * stride + 3) & ~size_t(3);
            reinterpret_cast<F*>(output + offset)[row] = F::from_u32_dynamic(value);
        }
    }

    __device__ void bytes(unsigned column, uint32_t value, unsigned mask = 255) const {
        for (unsigned i = 0; i < 4; ++i) put(column + i, (value >> (8*i)) & mask);
    }

    __device__ void request(uint32_t a, uint32_t b, unsigned projection) const {
        if (weight == 0) return;
        for (unsigned i = 0; i < 4; ++i) {
            const unsigned lhs = (a >> (8*i)) & 255, rhs = (b >> (8*i)) & 255;
            add_demand(xor_counts, (lhs*256 + rhs)*3 + projection, weight);
        }
    }
};

template<bool Collect>
__global__ void compression_rows(const Source *inputs, unsigned live, unsigned rows,
        unsigned padding, unsigned origin, unsigned stride, unsigned char *out, Count *xor_counts) {
    const unsigned row = blockIdx.x*blockDim.x + threadIdx.x;
    if (row >= rows) return;
    // One dummy supplies the padding row. It sends XOR requests on behalf
    // of the logical padding, while its outer compression count stays zero.
    const Source source = row < live ? inputs[row] : Source{};
    Writer w{out, origin + row, stride, xor_counts, Collect ? (row < live ? 1u : padding) : 0u};
    uint32_t v[16]{};
    for (unsigned i = 0; i < 8; ++i) {
        v[i] = source.cv[i];
        if (i < 4) {
            w.put(c_cv_low + 2*i, v[i] & 65535);
            w.put(c_cv_low + 2*i + 1, v[i] >> 16);
        } else w.bytes(c_cv_high + 4*(i-4), v[i]);
    }
    for (unsigned i = 0; i < 4; ++i) v[8+i] = witness_iv[i];
    v[12] = source.counter; v[14] = source.block_len; v[15] = source.flags;
    for (unsigned i = 0; i < 16; ++i) {
        w.put(c_message + 2*i, source.message[i] & 65535);
        w.put(c_message + 2*i + 1, source.message[i] >> 16);
    }
    w.bytes(c_counter, source.counter);
    w.put(c_block_len, source.block_len);
    w.put(c_flags, source.flags);
    for (unsigned round = 0; round < sizeof(round_message)/sizeof(round_message[0]); ++round) {
        for (unsigned g = 0; g < 8; ++g) {
            const auto ix = indices[g];
            auto &a = v[ix[0]], &b = v[ix[1]], &c = v[ix[2]], &d = v[ix[3]];
            const unsigned col = c_rounds + (round*8+g)*g_width;
            a += b + source.message[round_message[round][2*g]];
            w.bytes(col+g_a_mid, a); w.request(d,a,0);
            uint32_t z = d^a; w.bytes(col+g_d_mid,z); d=blake3::rotr(z,16);
            c += d; w.bytes(col+g_c_mid,c); w.request(b,c,1);
            z=b^c; w.bytes(col+g_b_mid+split_xor,z);
            w.bytes(col+g_b_mid+split_low,z,15); b=blake3::rotr(z,12);
            a += b + source.message[round_message[round][2*g+1]];
            w.bytes(col+g_a_out,a); w.request(d,a,0);
            z=d^a; w.bytes(col+g_d_out,z); d=blake3::rotr(z,8);
            c += d; w.bytes(col+g_c_out,c); w.request(b,c,2);
            z=b^c; w.bytes(col+g_b_out+split_xor,z);
            w.bytes(col+g_b_out+split_low,z,127); b=blake3::rotr(z,7);
        }
    }
    for (unsigned i = 0; i < 8; ++i) {
        w.request(v[i],v[i+8],0);
        w.bytes(c_output+4*i,v[i]^v[i+8]);
    }
    w.put(c_multiplicity, source.count);
}
}

EXTERN cudaError_t native_blake3_compression_rows(const Source *in, unsigned live,
        unsigned rows, unsigned padding, unsigned origin, unsigned stride, unsigned char *out, Count *xor_counts, cudaStream_t stream) {
    if (xor_counts)
        compression_rows<true><<<(rows+255)/256,256,0,stream>>>(in,live,rows,padding,origin,stride,out,xor_counts);
    else
        compression_rows<false><<<(rows+255)/256,256,0,stream>>>(in,live,rows,padding,origin,stride,out,nullptr);
    return cudaGetLastError();
}


namespace {
struct ControllerWriter {
    F *row;
    unsigned pitch;
    Count *xor_counts;
    __device__ void put(unsigned col, uint32_t value) const { field(col, F::from_u32_dynamic(value)); }
    __device__ void integer(unsigned col, uint32_t value) const { put(col,value); }
    __device__ void field(unsigned col, F value) const { if (row) row[size_t(col)*pitch] = value; }
    __device__ void bytes(unsigned col, uint32_t value) const {
        for(unsigned i=0;i<4;++i) put(col+i,(value>>(8*i))&255);
    }
};

__device__ void xor_byte(Count *counts, unsigned byte, unsigned projection, unsigned amount) {
    add_demand(counts, byte * 256 * 3 + projection, amount);
}
__device__ void mask_byte(Count *counts, unsigned cap, unsigned bits, unsigned byte,
    unsigned amount) { add_demand(counts, (cap == 8 ? 0 : 9*256) + 256*bits + byte, amount); }

__device__ void canonical(ControllerWriter &w, unsigned column, uint32_t value) {
    w.bytes(column+Canonical_bytes, value);
    const unsigned high = value >> 24;
    w.field(column+Canonical_high_inverse, F::zero()-F::from_u32_dynamic(127-high).inverse());
    for(unsigned i=0;i<4;++i) xor_byte(w.xor_counts,(value>>(8*i))&255,i==3?2:0,1);
}
__device__ void digest_limbs(ControllerWriter &w, unsigned column, const uint32_t *source) {
    for(unsigned i=0;i<8;++i) { w.put(column+2*i,source[i]&65535);
        w.put(column+2*i+1,source[i]>>16); }
}

__device__ void position(ControllerWriter &w,unsigned base,uint32_t offset,uint32_t end,uint32_t length) {
    const uint32_t pos=offset/64,remaining=length-end;
    const bool first=offset==0,last=end==length,start=pos%16==0,fifteen=pos%16==15;
    const bool multi=length>1024,chunk_end=last||fifteen;
    for(unsigned j=0;j<4;++j)w.integer(base+ChunkCols_block+j,(pos>>j)&1);
    const unsigned counter=offset/1024;
    unsigned counter_sum=0;
    for(unsigned j=0;j<3;++j) {
        const unsigned byte=(counter>>(8*j))&255;
        w.integer(base+ChunkCols_counter+j,byte);
        xor_byte(w.xor_counts,byte,0,1);
        counter_sum+=byte;
    }
    w.integer(base+ChunkCols_first,first);w.integer(base+ChunkCols_last,last);
    w.integer(base+ChunkCols_chunk_start,start);w.integer(base+ChunkCols_block_fifteen,fifteen);
    w.integer(base+ChunkCols_chunk_end,chunk_end);w.integer(base+ChunkCols_multi,multi);
    w.integer(base+ChunkCols_publish_cv,chunk_end&&multi);
    w.integer(base+ChunkCols_completion,last&&multi);
    w.integer(base+ChunkCols_short_root,last&&!multi);
    w.field(base+ChunkCols_first_inverse,F::from_u32_dynamic(__popc(pos&15)+counter_sum).inverse());
    w.field(base+ChunkCols_start_inverse,F::from_u32_dynamic(__popc(pos&15)).inverse());
    w.field(base+ChunkCols_fifteen_inverse,F::from_u32_dynamic(4-__popc(pos&15)).inverse());
    unsigned sum=0;for(unsigned j=0;j<4;++j)sum+=(remaining>>(8*j))&255;
    w.field(base+ChunkCols_last_inverse,F::from_u32_dynamic(sum).inverse());
    const unsigned delta=multi?length-1025:1024-length;
    w.bytes(base+ChunkCols_remaining,remaining);
    w.bytes(base+ChunkCols_length_delta,delta);
    for(unsigned j=0;j<4;++j) {
        xor_byte(w.xor_counts,(remaining>>(8*j))&255,0,1);
        xor_byte(w.xor_counts,(delta>>(8*j))&255,0,1);
    }
}
__device__ void uint21(ControllerWriter &w, unsigned col, uint32_t value) {
    w.put(col+Uint21_low,value&255);w.put(col+Uint21_low+1,(value>>8)&255);
    for(unsigned i=0;i<5;++i)w.put(col+Uint21_high+i,(value>>(16+i))&1);
}
template<bool Collect>
__global__ void blake_controller_rows(unsigned kind, const uint32_t *sources,
    unsigned count, unsigned padding, unsigned rows, F *output, unsigned origin, unsigned step, unsigned pitch,
    Count *xor_counts, Count *mask_counts, Count *initial_counts) {
    if constexpr (!Collect) {
        xor_counts = nullptr;
        mask_counts = nullptr;
    }
    const unsigned payload_width = kind==1?30:kind==2?59:44;
    const unsigned width = kind==0?BlockCols_width:kind==1?TranscriptStateCols_width:kind==2?TranscriptInputCols_width:MergeCols_width;
    for(unsigned row=blockIdx.x*blockDim.x+threadIdx.x;row<rows;row+=blockDim.x*gridDim.x) {
        if (!Collect && row == count) continue;
        const size_t target = step ? origin + size_t(row)*step : size_t(row)*width;
        ControllerWriter w{row < count ? output+target : nullptr, pitch, xor_counts};
        if (row < count) for(unsigned col=0;col<width;++col) w.put(col,0);
        if(row==count && kind!=3) {
            if(kind==0) { xor_byte(xor_counts,0,0,84*padding);xor_byte(xor_counts,0,2,3*padding); }
            if(kind==1) { xor_byte(xor_counts,0,2,padding);
                mask_byte(mask_counts,8,0,0,3*padding); mask_byte(mask_counts,6,0,0,padding); }
            if(kind==2) { xor_byte(xor_counts,0,0,68*padding); xor_byte(xor_counts,0,2,19*padding); }
            continue;
        }
        uint32_t dummy[44]{};dummy[10]=2;
        const uint32_t *s=row<count?sources+size_t(row)*payload_width:dummy;
        if(kind==0) {
            for(unsigned i=0;i<9;++i)w.put(BlockCols_scope+i,s[i]);
            w.put(BlockCols_active,1);
            canonical(w,BlockCols_offset,s[10]);canonical(w,BlockCols_end,s[10]+s[11]);
            canonical(w,BlockCols_length,s[9]);
            position(w,BlockCols_position,s[10],s[10]+s[11],s[9]);
            const unsigned groups=(s[11]+7)/8, tail=groups?s[11]-8*(groups-1):0;
            for(unsigned i=0;i<8;++i) {
                w.put(BlockCols_group_used+i,i<groups);
                w.put(BlockCols_tail_byte+i,i<tail);
            }
            for(unsigned i=0;i<64;++i) {
                const unsigned byte=(s[20+i/4]>>(8*(i%4)))&255;
                w.put(BlockCols_message+i,byte);xor_byte(xor_counts,byte,0,1);
            }
            digest_limbs(w,BlockCols_cv,s+12);digest_limbs(w,BlockCols_output,s+36);
            if(Collect&&s[10]%1024==0)atomicAdd(initial_counts+2*s[1],Count(1));
        } else if(kind==1) {
            const unsigned raw=s[4], high=(raw>>24)&127;
            const bool field=s[5]==0xffffffffu;
            const unsigned bits=field?0:s[5];
            unsigned low=0;
            for(unsigned j=0;j<3;++j) low+=(raw>>(8*j))&255;
            constexpr unsigned sample = TranscriptStateCols_sample;
            w.bytes(sample+Sample_raw,raw); w.put(sample+Sample_high7,high);
            w.field(sample+Sample_high_inverse,F::zero()-F::from_u32_dynamic(127-high).inverse());
            w.field(sample+Sample_low_inverse,F::from_u32_dynamic(low).inverse());
            const bool reject=(raw&0x7fffffffu)>=F::get_p();
            w.put(sample+Sample_raw_reject,reject); w.put(sample+Sample_is_field,field);
            w.put(sample+Sample_reject,field&&reject); w.put(sample+Sample_bits,bits);
            for(unsigned j=0;j<4;++j) {
                const unsigned b=bits>8*j?min(bits-8*j,8u):0;
                const unsigned byte=(raw>>(8*j))&255;
                w.put(sample+Sample_byte_bits+j,b); w.put(sample+Sample_masked+j,byte&((1u<<b)-1));
                mask_byte(mask_counts,j==3?6:8,b,byte,1);
            }
            const unsigned value=field?(raw&0x7fffffffu)%F::get_p():raw&((1u<<bits)-1);
            w.put(sample+Sample_value,value); xor_byte(xor_counts,raw>>24,2,1);
            w.put(TranscriptStateCols_proof_idx,s[0]);w.put(TranscriptStateCols_step,s[1]);
            w.put(TranscriptStateCols_tidx,s[2]);w.put(TranscriptStateCols_active,1);w.put(TranscriptStateCols_first,s[1]==0);
            w.put(TranscriptStateCols_last,s[3]);w.put(TranscriptStateCols_flush,s[6]);
            w.put(TranscriptStateCols_flush_idx,s[7]);w.put(TranscriptStateCols_observation_count,s[8]);
            w.field(TranscriptStateCols_observation_inverse,F::from_u32_dynamic(s[8]).inverse());
            w.put(TranscriptStateCols_pending_field,s[9]);w.put(TranscriptStateCols_have_seed,s[10]);
            w.put(TranscriptStateCols_lanes+s[11],1);digest_limbs(w,TranscriptStateCols_seed,s+12);
            w.put(TranscriptStateCols_next_lane,s[20]);w.put(TranscriptStateCols_next_have_seed,s[21]);
            digest_limbs(w,TranscriptStateCols_next_seed,s+22);
        } else if(kind==2) {
            const bool result=s[3]!=0;const unsigned length=s[58],offset=result?0:s[2]*64;
            for(unsigned i=0;i<16;++i)canonical(w,TranscriptInputCols_fields + Canonical_width*i,s[34+i]);
            canonical(w,TranscriptInputCols_offset,offset);canonical(w,TranscriptInputCols_end,s[7]);
            canonical(w,TranscriptInputCols_length,length);
            if(!result)position(w,TranscriptInputCols_position,offset,s[7],length);
            else {
                xor_byte(w.xor_counts,0,0,11);
            }
            w.put(TranscriptInputCols_proof_idx,s[0]);w.put(TranscriptInputCols_flush_idx,s[1]);
            w.put(TranscriptInputCols_active,!result);
            w.put(TranscriptInputCols_result,result);w.put(TranscriptInputCols_have_seed,s[4]);
            w.put(TranscriptInputCols_seed_row,!result&&s[4]&&s[2]==0);
            w.put(TranscriptInputCols_total_observations,s[5]);w.put(TranscriptInputCols_processed,s[6]);
            w.put(TranscriptInputCols_observe_start_tidx,s[9]);
            for(unsigned i=0;i<16;++i)w.put(TranscriptInputCols_observed+i,(s[8]>>i)&1);
            digest_limbs(w,TranscriptInputCols_old_seed,s+10);digest_limbs(w,TranscriptInputCols_before_h,s+18);
            digest_limbs(w,TranscriptInputCols_after_h,s+26);
            digest_limbs(w,TranscriptInputCols_first_message_limbs,s+50);
            if(Collect&&!result&&offset%1024==0)atomicAdd(initial_counts+2*transcript_purpose,Count(1));
        } else {
            const bool active=row<count,root=s[11]!=0;
            const unsigned start=s[9],chunks=s[10],exponent=31-__clz(chunks-1),split=1u<<exponent;
            for(unsigned i=0;i<9;++i)w.put(MergeCols_scope+i,s[i]);
            w.put(MergeCols_active,active);w.put(MergeCols_root,root);w.put(MergeCols_length,s[11]);
            w.put(MergeCols_exponent,exponent);w.put(MergeCols_split,split);
            const unsigned values[4]={start,chunks-1-split,2*split-chunks,(1u<<21)-start-chunks};
            const unsigned columns[4]={MergeCols_start,MergeCols_left_slack,MergeCols_right_slack,MergeCols_end_slack};
            for(unsigned i=0;i<4;++i) {
                uint21(w,columns[i],values[i]);
                xor_byte(xor_counts,values[i]&255,0,active?1:padding);
                xor_byte(xor_counts,(values[i]>>8)&255,0,active?1:padding);
            }
            digest_limbs(w,MergeCols_key,s+12);digest_limbs(w,MergeCols_left,s+20);
            digest_limbs(w,MergeCols_right,s+28);digest_limbs(w,MergeCols_output,s+36);
            if(Collect&&active) { atomicAdd(initial_counts+2*s[1],Count(1));atomicAdd(initial_counts+2*exponent+1,Count(1)); }

        }
    }
}

__global__ void blake_provider_rows(const uint32_t *counts, F *output, unsigned size, unsigned width, unsigned pitch) {
    const unsigned i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i < size) output[size_t(i%width)*pitch+i/width] = F::from_u32_dynamic(counts[i]);
}
__global__ void blake_pad_columns(F *output, const F *padding, unsigned pitch, unsigned width) {
    const size_t i = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    if (i < size_t(pitch)*width) output[i] = padding[i/pitch];
}
}

EXTERN cudaError_t native_blake3_controller_rows(unsigned kind, const uint32_t *sources,
        unsigned count, unsigned padding, unsigned rows, F *output,
        unsigned origin, unsigned step, unsigned pitch,
        Count *xor_counts, Count *mask_counts, Count *initial_counts, cudaStream_t stream) {
    if (xor_counts)
        blake_controller_rows<true><<<(rows+255)/256,256,0,stream>>>(kind,sources,count,padding,rows,output,
        origin,step,pitch,xor_counts,mask_counts,initial_counts);
    else
        blake_controller_rows<false><<<(rows+255)/256,256,0,stream>>>(kind,sources,count,padding,rows,output,
        origin,step,pitch,nullptr,nullptr,nullptr);
    return cudaGetLastError();
}

EXTERN cudaError_t native_blake3_provider_rows(const uint32_t *counts, F *output, unsigned size, unsigned width, unsigned pitch,
        cudaStream_t stream) {
    blake_provider_rows<<<(size+255)/256,256,0,stream>>>(counts,output,size,width,pitch);
    return cudaGetLastError();
}
EXTERN cudaError_t native_blake3_pad_columns(F *output, const F *padding, unsigned pitch, unsigned width, cudaStream_t stream) {
    blake_pad_columns<<<(size_t(pitch)*width+255)/256,256,0,stream>>>(output,padding,pitch,width);
    return cudaGetLastError();
}

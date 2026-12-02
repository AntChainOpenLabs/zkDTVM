#pragma once
#include <stdint.h>
#include <stddef.h>

// Keys arrive by value from prover-core's purpose owner. This header owns only
// standard compression and the bounded, column-major completed-chunk frontier.
namespace blake3 {
struct Key { uint32_t words[8]; };
static_assert(sizeof(Key) == 32);
constexpr unsigned START=1, END=2, PARENT=4, ROOT=8, MATERIAL=64;
__device__ __forceinline__ uint32_t rotr(uint32_t x,unsigned n) {
    return (x>>n)|(x<<(32-n));
}
__device__ __forceinline__ void g(uint32_t &a,uint32_t &b,uint32_t &c,uint32_t &d,
    uint32_t x,uint32_t y) {
    a+=b+x; d=rotr(d^a,16); c+=d; b=rotr(b^c,12);
    a+=b+y; d=rotr(d^a,8); c+=d; b=rotr(b^c,7);
}
template<unsigned R>
__device__ __forceinline__ void rounds(uint32_t (&v)[16],const uint32_t (&m)[16]) {
    constexpr uint8_t schedule[7][16]={
        {0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15},
        {2,6,3,10,7,0,4,13,1,11,12,5,9,14,15,8},
        {3,4,10,12,13,2,7,14,6,5,9,0,11,15,8,1},
        {10,7,12,9,14,3,13,15,4,0,11,2,5,8,1,6},
        {12,13,9,11,15,10,14,8,7,2,5,3,0,1,6,4},
        {9,14,11,5,8,12,15,1,13,3,0,10,2,6,4,7},
        {11,15,5,0,1,9,8,6,14,10,2,12,3,4,7,13}
    };
    g(v[0],v[4],v[8],v[12],m[schedule[R][0]],m[schedule[R][1]]);
    g(v[1],v[5],v[9],v[13],m[schedule[R][2]],m[schedule[R][3]]);
    g(v[2],v[6],v[10],v[14],m[schedule[R][4]],m[schedule[R][5]]);
    g(v[3],v[7],v[11],v[15],m[schedule[R][6]],m[schedule[R][7]]);
    g(v[0],v[5],v[10],v[15],m[schedule[R][8]],m[schedule[R][9]]);
    g(v[1],v[6],v[11],v[12],m[schedule[R][10]],m[schedule[R][11]]);
    g(v[2],v[7],v[8],v[13],m[schedule[R][12]],m[schedule[R][13]]);
    g(v[3],v[4],v[9],v[14],m[schedule[R][14]],m[schedule[R][15]]);
    if constexpr(R+1<7) rounds<R+1>(v,m);
}
__device__ __forceinline__ void initialize(uint32_t *cv,const Key &key) {
#pragma unroll
    for(unsigned i=0;i<8;i++) cv[i]=key.words[i];
}
__device__ __forceinline__ void compress(uint32_t *cv,const uint32_t (&m)[16],
    uint64_t counter,unsigned len,unsigned flags) {
    uint32_t v[16];
#pragma unroll
    for(unsigned i=0;i<8;i++) v[i]=cv[i];
    v[8]=0x6a09e667;v[9]=0xbb67ae85;v[10]=0x3c6ef372;v[11]=0xa54ff53a;
    v[12]=uint32_t(counter);v[13]=uint32_t(counter>>32);v[14]=len;v[15]=flags;
    rounds<0>(v,m);
#pragma unroll
    for(unsigned i=0;i<8;i++) cv[i]=v[i]^v[i+8];
}
__device__ __forceinline__ void parent(uint32_t *right,const uint32_t *left,
    size_t stride,const Key &key,bool root) {
    uint32_t m[16];
#pragma unroll
    for(unsigned i=0;i<8;i++) { m[i]=left[size_t(i)*stride];m[i+8]=right[i]; }
    initialize(right,key);
    compress(right,m,0,64,MATERIAL|PARENT|(root?ROOT:0));
}
__device__ __forceinline__ void finish_tree(uint32_t *cv,uint64_t left_chunks,
    const uint32_t *frontier,size_t stride,const Key &key) {
    unsigned level=0;
    while(left_chunks) {
        if(left_chunks&1) parent(cv,frontier+size_t(level)*8*stride,stride,key,left_chunks==1);
        left_chunks>>=1;
        level++;
    }
}
// Complete one known-length block. Final data compression retains ROOT
// semantics; only nonfinal completed chunks enter the frontier.
__device__ __forceinline__ void data(uint32_t *cv,const uint32_t (&m)[16],
    unsigned len,uint64_t offset,uint64_t total,const Key &key,
    uint32_t *frontier,size_t stride) {
    const uint64_t end=offset+len;
    const bool last=end==total;
    const bool chunk_end=last || end%1024==0;
    unsigned flags=MATERIAL|(offset%1024==0?START:0)|(chunk_end?END:0);
    if(last && total<=1024) flags|=ROOT;
    compress(cv,m,offset/1024,len,flags);
    if(last) {
        finish_tree(cv,offset/1024,frontier,stride,key);
    } else if(chunk_end) {
        uint64_t chunks=end/1024;
        unsigned level=0;
        while((chunks&1)==0) {
            parent(cv,frontier+size_t(level)*8*stride,stride,key,false);
            chunks>>=1;
            level++;
        }
#pragma unroll
        for(unsigned i=0;i<8;i++) frontier[(size_t(level)*8+i)*stride]=cv[i];
        initialize(cv,key);
    }
}

}

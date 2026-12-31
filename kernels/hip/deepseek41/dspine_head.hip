// DSpine2 b8 head for seven live slots. Split the vocabulary evenly and
// pack ordered FP16 keys for a deterministic two-pass radix selection.
#include "hix2_common.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"
using namespace hix2_kir;
namespace {
constexpr int D=5120,V=129280,K=1024,M=7,W=4,T=512;
struct Head {
    const float *base;
    const uint4 *head;
    unsigned *packed;
    unsigned short *keys;
    unsigned *ids;
    float *local;
    unsigned rank;
};
__device__ inline unsigned short key(float x) {
    unsigned short b=__builtin_bit_cast(unsigned short,(_Float16)x);
    return b^((b>>15)?0xffffu:0x8000u);
}
}
#define HEAD_OP(name,size) extern "C" __global__ __launch_bounds__(size) void name(Head a)
HEAD_OP(d7_pack,256) {
    int i=blockIdx.x*256+threadIdx.x;
    if(i<M*D/2) {
        if(a.local) {a.local[2*i]=a.base[2*i];a.local[2*i+1]=a.base[2*i+1];}
        unsigned x=__builtin_bit_cast(unsigned short,(_Float16)a.base[2*i]);
        unsigned y=__builtin_bit_cast(unsigned short,(_Float16)a.base[2*i+1]);
        a.packed[i]=x|(y<<16);
    }
}
HEAD_OP(d7_head,256) {
    const int lane=threadIdx.x%32,r=blockIdx.x*8+threadIdx.x/32;
    const uint4 *x=reinterpret_cast<const uint4*>(a.packed);
    float sums[M]={};
    #pragma unroll 2
    for(int i=lane;i<D/8;i+=32) {
        uint4 w=a.head[r*(D/8)+i];
        #pragma unroll
        for(int j=0;j<M;j++) sums[j]=kir_dot_u4_split_f16(x[j*(D/8)+i],w,sums[j]);
    }
    // Coalesce remote writes across rows.
    __shared__ unsigned short out[M*8];
    #pragma unroll
    for(int j=0;j<M;j++) {
        float s=wave_sum_f32_dpp(sums[j]);
        if(!lane)out[j*8+threadIdx.x/32]=key(s);
    }
    __syncthreads();
    if(threadIdx.x<8*M) {
        unsigned i=threadIdx.x;
        a.keys[(i/8)*V+a.rank*(V/W)+blockIdx.x*8+i%8]=out[i];
    }
}

HEAD_OP(d7_select,T) {
    unsigned t=threadIdx.x,slot=blockIdx.x;
    auto keys=a.keys+slot*V;
    auto ids=a.ids+slot*K;
    if(slot==0) {
        __shared__ float vals[T/32];
        __shared__ unsigned indices[T/32];
        unsigned id=t;
        float best=keys[t];
        for(unsigned i=t+T;i<V;i+=T)if(keys[i]>best){best=keys[i];id=i;}
        block_argmax<T>(best,id,t,vals,indices);
        if(!t) ids[0]=id;
        return;
    }
    __shared__ unsigned bins[16][257];
    __shared__ unsigned target,prefix;
    if(!t){target=K;prefix=0;}
    __syncthreads();
    #pragma unroll
    for(int shift=8;shift>=0;shift-=8) {
        for(int i=t;i<4096;i+=T)bins[i/256][i%256]=0;
        __syncthreads();
        for(unsigned i=t;i<V;i+=T) {
            unsigned k=keys[i];
            if(shift==8 || (k>>8)==(prefix>>8))
                atomicAdd(&bins[t/32][(k>>shift)&255],1u);
        }
        __syncthreads();
        if(t<256){
            unsigned n=0;
            for(int i=0;i<16;i++) n+=bins[i][t];
            bins[0][t]=n;
        }
        __syncthreads();
        if(!t){
            unsigned n=target;
            for(int i=255;i>=0;i--){
                if(n<=bins[0][i]){
                    prefix|=unsigned(i)<<shift;
                    target=n;
                    break;
                }
                n-=bins[0][i];
            }
        }
        __syncthreads();
    }
    // Compact all strict winners, then break boundary ties in fixed
    // thread/row order. No dependence on workgroup scheduling.
    unsigned count=0,ties=0;
    for(unsigned i=t;i<V;i+=T) {
        unsigned k=keys[i];
        count+=k>prefix;
        ties+=k==prefix;
    }
    __shared__ unsigned offsets[T];
    offsets[t]=count+(ties<<11);
    __syncthreads();
    for(int step=1;step<T;step*=2) {
        unsigned n=offsets[t]+(t>=step?offsets[t-step]:0);
        __syncthreads();
        offsets[t]=n;
        __syncthreads();
    }
    unsigned prior=t?offsets[t-1]:0;
    unsigned gt=prior&2047,eq=K-target+(prior>>11);
    for(unsigned i=t;i<V;i+=T) {
        unsigned k=keys[i];
        if(k>prefix)ids[gt++]=i;
        if(k==prefix && eq<K)ids[eq++]=i;
    }
}

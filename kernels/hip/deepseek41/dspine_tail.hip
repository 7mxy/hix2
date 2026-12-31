// DSpine2 b8 greedy tail. Slot zero is protected. The verifier consumes
// seven proposals, so slot seven and its embedding lookup are dead work.
#include "hix2_kir_math.h"
#include "hix2_kir_reduce.h"

namespace {
using namespace hix2_kir;
constexpr int D=5120, K=1024, T=256;
struct Tail {
    const float *base, *hn, *en, *scale;
    const _Float16 *embed, *head, *gate, *up, *down;
    const unsigned *shortlist;
    unsigned *ids;
    float *norm, *gu, *act, *corr, *scores;
    const float *proj;
    unsigned step;
};

template<typename Scalar>
__device__ inline void normalize(const Scalar *x,const float *w,float *out) {
    const int t=threadIdx.x;
    __shared__ float buf[T/32];
    float sum=0;
    for(int i=t;i<D;i+=T) sum=fmaf(float(x[i]),float(x[i]),sum);
    float inv=rsqrtf(block_sum_f32<T>(sum,t,buf)/D+1.e-20f);
    for(int i=t;i<D;i+=T) out[i]=float(x[i])*inv*w[i];
}

__device__ inline float dot(const _Float16 *w,const float *x) {
    float sum=0;
    #pragma unroll 16
    for(int i=threadIdx.x%32;i<D;i+=32) sum=fmaf(float(w[i]),x[i],sum);
    return wave_sum_f32_dpp(sum);
}
__device__ inline int row() {return (blockIdx.x*T+threadIdx.x)/32;}
}
#define D7_OP(name) extern "C" __global__ __launch_bounds__(T) void name(Tail a)

D7_OP(d7_hnorm) {
    int j=blockIdx.x;
    normalize(a.base+(j+1)*D,a.hn,a.norm+j*D);
}

// Stream the hidden half of each weight once across all six slots.
D7_OP(d7_hoist) {
    int r=row();
    const _Float16 *w=(r<D?a.gate:a.up)+(r%D)*2*D;
    float v[6]={};
    #pragma unroll 4
    for(int i=threadIdx.x%32;i<D;i+=32) {
        float wi=w[i];
        #pragma unroll
        for(int j=0;j<6;j++) v[j]=fmaf(wi,a.norm[j*D+i],v[j]);
    }
    #pragma unroll
    for(int j=0;j<6;j++) {
        float sum=wave_sum_f32_dpp(v[j]);
        if(threadIdx.x%32==0) a.gu[2*j*D+r]=sum;
    }
}
D7_OP(d7_enorm) {
    unsigned previous=a.step==1?a.shortlist[0]:a.ids[a.step-1];
    if(a.step==1&&!threadIdx.x)a.ids[0]=previous;
    normalize(a.embed+previous*D,a.en,a.norm);
}
D7_OP(d7_gate) {
    const int r=row(), off=(a.step-1)*2*D+r;
    float g=a.gu[off]+dot(a.gate+r*2*D+D,a.norm);
    float u=a.gu[off+D]+dot(a.up+r*2*D+D,a.norm);
    if(threadIdx.x%32==0) a.act[r]=silu_f32(g)*u;
}
// Optional FP32 projections of all vocabulary embeddings in pinned host RAM.
// Each dependent step pulls just one 40 KiB row. Weights never depend on
// request state, so the two embedding GEMVs can be removed from the loop.
D7_OP(d7_lookup) {
    const unsigned i=blockIdx.x*T+threadIdx.x;
    const unsigned off=(a.step-1)*2*D+i;
    // The shortlist becomes valid only after all four output shards finish.
    const unsigned previous=a.step==1?a.shortlist[0]:a.ids[a.step-1];
    if(a.step==1&&!i)a.ids[0]=previous;
    const float *row=a.proj+previous*2*D;
    float g=a.gu[off]+row[i];
    float u=a.gu[off+D]+row[D+i];
    a.act[i]=silu_f32(g)*u;
}
D7_OP(d7_down) {
    int r=row();
    float y=dot(a.down+r*D,a.act);
    if(threadIdx.x%32==0) a.corr[r]=a.base[a.step*D+r]+*a.scale*y;
}
D7_OP(d7_rescale) {
    __shared__ float buf[T/32];
    int t=threadIdx.x;
    float b=0,c=0;
    for(int i=t;i<D;i+=T) {
        float x=a.base[a.step*D+i],y=a.corr[i];
        b=fmaf(x,x,b);
        c=fmaf(y,y,c);
    }
    float rb=sqrtf(fmaxf(block_sum_f32<T>(b,t,buf)/D,1.e-8f));
    float rc=sqrtf(fmaxf(block_sum_f32<T>(c,t,buf)/D,1.e-8f));
    for(int i=t;i<D;i+=T) a.corr[i]*=rb/rc;
}
D7_OP(d7_score) {
    int r=row();
    float y=dot(a.head+a.shortlist[a.step*K+r]*D,a.corr);
    if(threadIdx.x%32==0) a.scores[r]=y;
}
template<bool Scored> __device__ inline void pick(Tail a) {
    __shared__ float vals[T/32];
    __shared__ unsigned indices[T/32];
    unsigned t=threadIdx.x,best=t;
    float val=a.scores[best];
    for(unsigned i=t+T;i<K;i+=T) if(a.scores[i]>val) {best=i;val=a.scores[i];}
    block_argmax<T>(val,best,t,vals,indices);
    if(!t) a.ids[a.step]=a.shortlist[a.step*K+best];
    if constexpr (Scored) {
        // Corrected logits are live only until the next draft step. Store
        // shortlist softmax confidence beside the seven IDs in the same DMA.
        float mass=0.f;
        for(unsigned i=t;i<K;i+=T) mass+=hw_exp2_f32((a.scores[i]-val)*kLog2e);
        mass=block_sum_f32<T>(mass,t,vals);
        if(!t) a.ids[6+a.step]=mass>=1.f ? unsigned(65535.f/mass+0.5f) : 0;
    }
}
D7_OP(d7_pick) { pick<false>(a); }
D7_OP(d7_pick_scored) { pick<true>(a); }

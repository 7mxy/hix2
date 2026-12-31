// Native DSpine2 b8 reference path. All reductions and residuals stay FP32.
#include "hix2_common.h"
#include "../quant/hix2_kir_mxfp.h"
#include "hix2_kir_math.h"
#include "hix2_kir_mma.h"
#include "hix2_kir_reduce.h"
#include "hix2_kir_rkv.h"
using namespace hix2_kir;
namespace {
constexpr int D=5120,B=8,T=256,I=2304;
struct Op {
    float *o;
    const float *x,*w,*z,*p,*q,*r,*s;
    unsigned n,k,m,flag;
};
__device__ inline unsigned tid(){return threadIdx.x;}
__device__ inline unsigned idx(){return blockIdx.x*T+tid();}
__device__ inline unsigned row(){return idx()/32;}
__device__ inline const _Float16 *halfptr(const float *w){return reinterpret_cast<const _Float16*>(w);}
__device__ inline const unsigned *ids(const float *p){return reinterpret_cast<const unsigned*>(p);}
__device__ inline float sum(float v){
    __shared__ float tmp[T/32];
    return block_sum_f32<T>(v,tid(),tmp);
}
__device__ inline float square(const float*x,unsigned k){
    float s=0;
    for(unsigned j=tid();j<k;j+=T)s=fmaf(x[j],x[j],s);
    return sum(s)/float(k);
}
__device__ inline float dot(const float*x,const float*w,unsigned k){
    float s=0;
    for(unsigned j=tid()%32;j<k;j+=32)s=fmaf(x[j],w[j],s);
    return wave_sum_f32_dpp(s);
}

}
#define OP(name) extern "C" __global__ __launch_bounds__(T) void d7_##name(Op a)
template<unsigned M> __device__ inline void project(Op a){
    // k input columns, n output rows, m tokens. Optional grouped block
    // diagonal projection uses a separate contiguous input per group.
    unsigned r=row();
    unsigned start=a.flag?(r/a.flag)*a.k:0;
    unsigned stride=a.flag?(a.n/a.flag)*a.k:a.k;
    auto w=halfptr(a.w)+r*a.k;
    float v[M]={};
    // Align coalesced reads to four channels, without casting inputs
    // to half precision. All supported projection strides divide by four.
    for(unsigned j=tid()%32;j<a.k/4;j+=32) {
        uint2 pair=reinterpret_cast<const uint2*>(w)[j];
        float lo=f16_bits_to_f32(pair.x&65535),hi=f16_bits_to_f32(pair.x>>16);
        float lo2=f16_bits_to_f32(pair.y&65535),hi2=f16_bits_to_f32(pair.y>>16);
        #pragma unroll
        for(int t=0;t<M;t++){
            float4 z=reinterpret_cast<const float4*>(a.x+t*stride+start)[j];
            v[t]=fmaf(lo,z.x,v[t]);
            v[t]=fmaf(hi,z.y,v[t]);
            v[t]=fmaf(lo2,z.z,v[t]);
            v[t]=fmaf(hi2,z.w,v[t]);
        }
    }
    #pragma unroll
    for(int t=0;t<M;t++){
        float y=wave_sum_f32_dpp(v[t]);
        if(tid()%32==0)a.o[t*a.n+r]=y;
    }
}
OP(linear){
    if(a.m==8)project<8>(a);
    else if(a.m==7)project<7>(a);
    else project<1>(a);
}
OP(norm){
    unsigned r=blockIdx.x;
    auto x=a.x+r*a.k;
    float inv=rsqrtf(square(x,a.k)+1.e-20f);
    for(unsigned j=tid();j<a.k;j+=T)a.o[r*a.k+j]=x[j]*inv*a.w[j];
}
OP(init_norm){
    unsigned t=blockIdx.x;
    auto embed=halfptr(a.p)+ids(a.z)[0]*D;
    float v=0;
    for(int j=tid();j<D;j+=T){
        float x=t%2?a.x[j]:float(embed[j]);
        v=fmaf(x,x,v);
    }
    float inv=rsqrtf(sum(v)/D+1.e-20f);
    auto w=(t%2?a.w:a.q)+(t/2)*D;
    for(int j=tid();j<D;j+=T)a.o[t*D+j]=(t%2?a.x[j]:float(embed[j]))*inv*w[j];
}
OP(slots){
    unsigned t=blockIdx.x;
    auto embed=halfptr(a.p)+ids(a.z)[0]*D;
    float v=0,h=0;
    for(int j=tid();j<D;j+=T){
        float e=embed[j],y=e+a.x[j]*a.w[j];
        v=fmaf(e,e,v);h=fmaf(y,y,h);
    }
    float er=sqrtf(fmaxf(sum(v)/D,1.e-6f));
    float hr=sqrtf(fmaxf(sum(h)/D,1.e-6f));
    for(int j=tid();j<D;j+=T){
        int off=(int(t)-1)*D+j;
        float y=t?a.q[j]+hr*a.r[off]+er*a.s[off]:float(embed[j])+a.x[j]*a.w[j];
        for(int i=0;i<4;i++)a.o[(t*4+i)*D+j]=y;
    }
}
OP(swiglu){
    unsigned j=idx();
    if(j>=a.n)return;
    float g=a.x[j],u=a.w?a.w[j]:1.f;
    if(a.flag){g=fminf(10.f,g);u=fminf(10.f,fmaxf(-10.f,u));}
    a.o[j]=silu_f32(g)*u;
}
OP(mhc_dot){
    // One full block for each of 24 outputs. Keep all 20480 input
    // components in the reduction and form the RMS denominator in FP32.
    unsigned t=blockIdx.x/24,i=blockIdx.x%24;
    auto x=a.x+t*4*D;
    auto w=a.w+i*4*D;
    float v=0,h=0;
    #pragma unroll 4
    for(unsigned j=tid();j<4*D;j+=T){
        float y=x[j];
        v=fmaf(w[j],y,v);h=fmaf(y,y,h);
    }
    float y=sum(v)*rsqrtf(sum(h)/(4*D)+1.e-20f);
    if(!tid())a.o[t*24+i]=y*a.z[i<4?0:i<8?1:2]+a.p[i];
}
OP(mhc_mix){
    // 16 entries in the 4x4 mixing matrix. Normalize rows and columns
    // with 20 Sinkhorn iterations, then retain the next collapse weights.
    unsigned t=blockIdx.x,i=tid();
    auto x=a.x+t*24;
    auto out=a.o+t*24;
    __shared__ float mat[16];
    __shared__ float tmp[16];
    if(i<4){out[i]=sigmoid_f32(x[i])+1.e-6f;out[i+4]=sigmoid_f32(x[i+4])*2.f;}
    if(i<16){
        unsigned r=i&12;
        float m=fmaxf(fmaxf(x[r+8],x[r+9]),fmaxf(x[r+10],x[r+11]));
        mat[i]=expf(x[i+8]-m);
    }
    for(int it=0;it<20;it++){
        __syncthreads();
        if(i<16){
            unsigned r=i&12;
            float d=mat[r]+mat[r+1]+mat[r+2]+mat[r+3];
            tmp[i]=it?mat[i]/(d+1.e-6f):mat[i]/d+1.e-6f;
        }
        __syncthreads();
        if(i<16){
            unsigned j=i%4;
            mat[i]=tmp[i]/(tmp[j]+tmp[j+4]+tmp[j+8]+tmp[j+12]+1.e-6f);
        }
    }
    if(i<16)out[i+8]=mat[i];
}
OP(collapse){
    unsigned u=idx(),t=u/D;
    auto x=a.x+t*4*D+u%D;
    if(!a.w){a.o[u]=x[0];return;}
    auto p=a.w+t*24;
    a.o[u]=p[0]*x[0]+p[1]*x[D]+p[2]*x[2*D]+p[3]*x[3*D];
}
OP(post){
    unsigned u=idx(),t=u/D;
    auto x=a.x+t*4*D+u%D;
    auto p=a.w+t*24;
    float v[4]={x[0],x[D],x[2*D],x[3*D]};
    #pragma unroll
    for(unsigned i=0;i<4;i++){
        float y=0;
        for(unsigned j=0;j<4;j++)y+=v[j]*p[8+4*j+i];
        a.o[(t*4+i)*D+u%D]=y+p[i+4]*a.z[u];
    }
}
// Packed expert matrices, three routes per token. Scales are UE8M0.
OP(route){
    unsigned t=blockIdx.x,i=tid();
    __shared__ float v[128];
    __shared__ float s[128];
    __shared__ float val[T/32];
    __shared__ unsigned id[T/32],pick[3];
    if(i<128) {
        s[i]=sqrtf(softplus_f32(a.x[t*128+i]));
        v[i]=s[i]+a.w[i];
    }
    __syncthreads();
    for(int j=0;j<3;j++) {
        unsigned r=i;
        float best=i<128?v[i]:-INFINITY;
        block_argmax<T>(best,r,i,val,id);
        if(!i){pick[j]=r;v[r]=-INFINITY;}
        __syncthreads();
    }
    if(i<3){
        reinterpret_cast<unsigned*>(a.o)[t*3+i]=pick[i];
        a.o[24+t*3+i]=1.5f*s[pick[i]]/(s[pick[0]]+s[pick[1]]+s[pick[2]]);
    }
}
OP(expert) {
    unsigned t=blockIdx.y,e=ids(a.p)[t],r=row();
    e-=a.flag&255u;
    if(e>=(a.flag>>8))return;
    // Decode every possible packed pair once per block, using the
    // canonical E2M1 codebook. Scale and accumulate in FP32.
    __shared__ unsigned pairs[256];
    unsigned decoded[4];
    mxfp4_dequant_8_f16(tid(),decoded);
    pairs[tid()]=decoded[0];
    __syncthreads();
    auto x=a.x+(t/a.m)*a.k;
    auto w=reinterpret_cast<const unsigned char*>(a.w)+(e*a.n+r)*(a.k/2);
    auto scale=reinterpret_cast<const unsigned char*>(a.z)+(e*a.n+r)*(a.k/32);
    float s=0;
    // One aligned 32-bit load per eight weights. Decode via HIX2's
    // shared E2M1 implementation, preserving the FP32 input and scale.
    #pragma unroll 2
    for(unsigned j=tid()%32;j<a.k/8;j+=32) {
        unsigned b=reinterpret_cast<const unsigned*>(w)[j];
        float f=bits_to_f32(unsigned(scale[j/4])<<23);

        #pragma unroll
        for(int l=0;l<4;l++){
            unsigned pair=pairs[(b>>(8*l))&255];
            float lo=f16_bits_to_f32(pair&65535u);
            float hi=f16_bits_to_f32(pair>>16);
            s=fmaf(f*lo,x[j*8+l*2],s);
            s=fmaf(f*hi,x[j*8+l*2+1],s);
        }
    }
    float y=wave_sum_f32_dpp(s);
    if(tid()%32==0)a.o[t*a.n+r]=y;
}
OP(combine){
    unsigned i=idx(),t=i/D;
    // Slot 7 cannot influence slots 0..6 through causal draft attention,
    // slot-local mHC, or either prefix hop. Never read unowned route rows.
    if(t==7){a.o[i]=a.z[i];return;}
    auto x=a.x+t*3*D+i%D;
    auto s=a.w+24+t*3;
    a.o[i]=x[0]*s[0]+x[D]*s[1]+x[2*D]*s[2]+a.z[i];
}
OP(rope){
    unsigned i=idx(),r=i/512;
    unsigned j=i%512;
    float y=a.x[i];
    if(j>=448){
        auto f=a.w+(r/a.m)*64+(j-448)/2*2;
        float s=(j%2?1.f:-1.f)*(a.flag?-f[1]:f[1]);
        y=y*f[0]+s*a.x[i^1];
    }
    if(a.m==1){
        float v=fmaxf(wave_max_f32_dpp(fabsf(y)),1.e-4f)/448.f;
        float scale=bits_to_f32((f32_to_bits(v)+0x7fffffu)&0x7f800000u);
        float b=fmaxf(-448.f,fminf(y/scale,448.f));
        float quantum=bits_to_f32((f32_to_bits(fmaxf(fabsf(b),0.015625f))&0x7f800000u)-(3u<<23));
        y=nearbyintf(b/quantum)*quantum*scale;
    }
    a.o[i]=y;
}
// Softmax inputs and values share the same [128 | 768 | 8] bank.
OP(att_score){
    // Compute eight heads for each key wave. Use the original per-lane
    // summation order and one bank lookup per group of heads.
    unsigned r=blockIdx.y*8,i=row();
    auto w=i<128?a.w+i*512:i<896?a.z+(i-128)*512:a.p+(i-896)*512;
    bool valid=(i<128+ids(a.q)[0]||i>=896)&&i<=896+r/16;
    float v[8]={};
    #pragma unroll 2
    for(unsigned col=tid()%32;col<512;col+=32) {
        float y=w[col];
        #pragma unroll
        for(int t=0;t<8;t++)v[t]=fmaf(y,a.x[(r+t)*512+col],v[t]);
    }
    #pragma unroll
    for(int t=0;t<8;t++){
        float s=wave_sum_f32_dpp(v[t])*0.04419417382415922f;
        if(tid()%32==0)a.o[(r+t)*904+i]=valid?s:-INFINITY;
    }
}
OP(att_prob){
    unsigned r=blockIdx.x;
    auto x=a.x+r*904;
    __shared__ float tmp[T/32];
    float m=a.w[r%16];
    for(unsigned j=tid();j<904;j+=T)m=fmaxf(m,x[j]);
    m=block_max_f32<T>(m,tid(),tmp);
    float s=0;
    for(unsigned j=tid();j<904;j+=T)s+=expf(x[j]-m);
    float z=sum(s)+expf(a.w[r%16]-m);
    for(unsigned j=tid();j<904;j+=T)a.o[r*904+j]=expf(x[j]-m)/z;
}
// Each workgroup shares the value reads between neighboring query heads.
OP(att_value){
    unsigned r=blockIdx.y*2,i=idx();
    if(r>=128)return;
    auto x=a.x+r*904;
    float p=0,q=0;
    #pragma unroll 4
    for(int j=0;j<128;j++){
        float v=a.w[j*512+i];
        p=fmaf(x[j],v,p);
        q=fmaf(x[904+j],v,q);
    }
    #pragma unroll 4
    for(int j=0;j<768;j++){
        float v=a.z[j*512+i];
        p=fmaf(x[128+j],v,p);
        q=fmaf(x[1032+j],v,q);
    }
    for(int j=0;j<8;j++){
        float v=a.p[j*512+i];
        p=fmaf(x[896+j],v,p);
        q=fmaf(x[1800+j],v,q);
    }
    a.o[r*512+i]=p;
    a.o[(r+1)*512+i]=q;
}
OP(core_pack){
    auto out=reinterpret_cast<unsigned*>(a.o);
    unsigned i=idx()*2;
    float scale=a.q[a.flag];
    unsigned lo=__builtin_bit_cast(unsigned short,(_Float16)(a.x[i]+scale*a.p[i]));
    unsigned hi=__builtin_bit_cast(unsigned short,(_Float16)(a.x[i+1]+scale*a.p[i+1]));
    out[i/2]=lo|(hi<<16);
}
OP(core){
    unsigned i=row();
    auto w=reinterpret_cast<const uint4*>(a.w)+i*(D/8);
    auto x=reinterpret_cast<const uint4*>(a.x);
    float v[7]={};
    #pragma unroll 2
    for(unsigned j=tid()%32;j<D/8;j+=32){
        uint4 y=w[j];
        #pragma unroll
        for(int t=0;t<7;t++) v[t]=kir_dot_u4_split_f16(x[t*(D/8)+j],y,v[t]);
    }
    #pragma unroll
    for(int t=0;t<7;t++){
        float y=wave_sum_f32_dpp(v[t]);
        if(tid()%32==0)a.o[t*8192+i]=float((_Float16)y);
    }
}
// Publish complete lexical rows without cross-rank reductions.
OP(core_out){
    unsigned i=idx(),j=(i/2048)*8192+i%2048;
    a.o[j]=a.x[j];
}
OP(soft_tokens){
    unsigned t=blockIdx.x;
    if(!t){
        auto e=halfptr(a.p)+ids(a.z)[0]*D;
        for(int i=tid();i<D;i+=T)a.o[i]=e[i];
        return;
    }
    auto x=a.x+(t-1)*8192;
    __shared__ float tmp[T/32],val[16];
    __shared__ unsigned inds[T/32],tok[16];
    float beta=0.5f+11.5f*sigmoid_f32(a.q[a.flag]);
    // Keep the 32 local candidates in registers.
    float scores[32];
    #pragma unroll
    for(int j=0;j<32;j++)scores[j]=x[tid()+j*T];
    for(int j=0;j<16;j++){
        float best=-INFINITY;
        unsigned index=tid();
        #pragma unroll
        for(int k=0;k<32;k++)if(scores[k]>best){best=scores[k];index=tid()+k*T;}
        block_argmax<T>(best,index,tid(),tmp,inds);
        #pragma unroll
        for(int k=0;k<32;k++)if(index==tid()+k*T)scores[k]=-INFINITY;
        if(tid()==0){tok[j]=index;val[j]=best*beta;}
    }
    __syncthreads();
    float den=0;
    for(int j=0;j<16;j++)den+=expf(val[j]-val[0]);
    for(unsigned i=tid();i<D;i+=T){
        float y=0;
        for(int j=0;j<16;j++){
            float prob=float((_Float16)(expf(val[j]-val[0])/den));
            y+=prob*float(halfptr(a.w)[tok[j]*D+i]);
        }
        a.o[t*D+i]=y;
    }
}
OP(message){
    unsigned t=blockIdx.x,h=blockIdx.y;
    auto query=a.x+t*512+h*64;
    __shared__ float prob[8];
    float score=dot(query,a.w+(tid()/32)*512+h*64,64)*0.125f;
    // The trained eight-head slopes have two unbiased heads.
    constexpr float slopes[8]={0.f,0.f,0.25f,0.5f,1.f,1.5f,2.5f,4.f};
    if(tid()%32==0)prob[tid()/32]=score-slopes[h]*float(int(t)-int(tid()/32));
    __syncthreads();
    if(tid()>=64)return;
    float maximum=prob[0];
    for(unsigned i=1;i<=t;i++)maximum=fmaxf(maximum,prob[i]);
    float y=0,s=0;
    for(unsigned i=0;i<=t;i++){
        float p=expf(prob[i]-maximum);
        y+=a.z[i*512+h*64+tid()]*p;
        s+=p;
    }
    unsigned j=t*512+h*64+tid();
    a.o[j]=y/s+(a.flag?sigmoid_f32(a.p[h*64+tid()])*a.o[j]:0.f);
}
OP(lift){
    unsigned t=blockIdx.x+1;
    auto p=a.w+t*24;
    float scale=sqrtf(fmaxf(square(a.x+t*D,D),1.e-6f))*a.p[a.flag];
    float d=fmaxf(p[0]+p[1]+p[2]+p[3],1.e-6f);
    for(unsigned j=tid();j<D;j+=T){
        float x=a.x[t*D+j];
        float delta=((x+scale*a.z[t*D+j])-x)/d;
        for(int i=0;i<4;i++)a.o[(t*4+i)*D+j]+=delta;
    }
}
// The input and the route table occupy one contiguous rank-zero slab.
// Transfer just one copy per rank before its three local projections.
OP(expert_in) {
    unsigned i=idx();
    if(a.n && i>=a.n)return;
    a.o[i]=a.x[i];
}
OP(expert_out) {
    unsigned i=idx();
    if(ids(a.p)[i/D]-(a.flag&255u)<(a.flag>>8))a.o[i]=a.x[i];
}

// Combine rank-local output projections in ascending TP rank order.
OP(att_reduce) {
    unsigned i=idx();
    float y=a.x[i];
    #pragma unroll
    for(int r=1;r<4;r++)y+=a.x[r*B*D+i];
    a.o[i]=y;
}

// Target adapter. Collapse four streams before feeding the auxiliary
// projection. The final target layer uses its learned four-way gates.
OP(target_norm) {
    unsigned t=blockIdx.x;
    auto x=a.x+t*4*D;
    auto g=a.z+t*24;
    float v[D/T],h=0;
    #pragma unroll
    for(unsigned i=0;i<D/T;i++) {
        unsigned j=tid()+T*i;
        float y=0;
        for(unsigned k=0;k<4;k++)y+=x[k*D+j]*(a.flag==4?g[k]:0.25f);
        v[i]=y;
        h=fmaf(y,y,h);
    }
    float inv=rsqrtf(sum(h)/D+1.e-20f);
    #pragma unroll
    for(unsigned i=0;i<D/T;i++){
        unsigned j=tid()+T*i;
        a.o[t*a.k+j]=v[i]*inv*a.w[j];
    }
}
OP(target_gate){
    unsigned i=idx();
    a.o[i]=silu_f32(a.x[i])*sigmoid_f32(a.w[i]+a.z[i%1024]);
}
OP(target_sum){
    unsigned i=idx();
    a.o[i]=a.x[i]+a.w[i];
}
OP(hybrid){
    unsigned t=blockIdx.x;
    auto x=a.x+t*512;
    auto f=a.z+t*64;
    auto w=halfptr(a.p)+t*512;
    float inv=rsqrtf(square(x,512)+1.e-20f);
    unsigned j=tid()*2;
    float u=x[j]*inv*a.w[j]*a.q[j],v=x[j+1]*inv*a.w[j+1]*a.q[j+1];
    if(j>=448){
        float c=f[j-448],s=f[j-447];
        float tmp=u*c-v*s;
        v=v*c+u*s;
        u=tmp;
    }
    a.o[t*512+j]=u+float(w[j]);
    a.o[t*512+j+1]=v+float(w[j+1]);
}
// Stable L36 union L32, excluding rejected or future KV. Preserve the
// first occurrence even when L32 and L36 overlap or contain padding.
OP(union){
    // At most 1024 distinct rows. Use a half-full hash table for exact
    // membership and atomicMin for stable ordering independent of waves.
    __shared__ unsigned table[2048];
    __shared__ unsigned first[2048];
    __shared__ unsigned scan[T];
    unsigned t=tid(),id[4],slot[4];
    for(unsigned i=t;i<2048;i+=T)table[i]=first[i]=~0u;
    __syncthreads();
    #pragma unroll
    for(unsigned j=0;j<4;j++){
        unsigned i=t*4+j;
        unsigned v=ids(i<512?a.x:a.w)[i%512];
        id[j]=v;
        unsigned h=(v*2654435761u)>>21;
        if(v<a.n){
            for(;;){
                unsigned found=atomicCAS(&table[h],~0u,v);
                if(found==~0u||found==v)break;
                h=(h+1)&2047;
            }
            atomicMin(&first[h],i);
        }
        slot[j]=h;
    }
    __syncthreads();
    unsigned n=0;
    bool keep[4];
    #pragma unroll
    for(unsigned j=0;j<4;j++){
        keep[j]=id[j]<a.n && first[slot[j]]==t*4+j;
        n+=keep[j];
    }
    scan[t]=n;
    __syncthreads();
    for(unsigned step=1;step<T;step*=2){
        unsigned y=scan[t]+(t>=step?scan[t-step]:0);
        __syncthreads();
        scan[t]=y;
        __syncthreads();
    }
    auto out=reinterpret_cast<unsigned*>(a.o);
    if(!t)out[0]=scan[T-1]<768?scan[T-1]:768;
    unsigned pos=scan[t]-n;
    #pragma unroll
    for(unsigned j=0;j<4;j++)if(keep[j]&&pos<768)out[++pos]=id[j];
}
OP(global_kv){
    unsigned i=idx(),r=i/512;
    auto indices=ids(a.x);
    a.o[i]=r<indices[0]?float(halfptr(a.w)[indices[1+r]*512+i%512]):0.f;
}
OP(global_kv_rkv){
    const unsigned r=blockIdx.x;
    const unsigned g=blockIdx.y*8u+(tid()>>5);
    const unsigned lane=tid()&31u;
    const unsigned d=g*32u+lane;
    auto indices=ids(a.x);
    if(r>=indices[0]){a.o[r*512u+d]=0.f;return;}
    const unsigned crow=indices[1u+r];
    if(a.p!=0&&crow<a.m){
        a.o[r*512u+d]=float(halfptr(a.p)[crow*512u+d]);
        return;
    }
    G_CPTR(uint8_t) rec=reinterpret_cast<G_CPTR(uint8_t)>(reinterpret_cast<uint64_t>(a.w))+static_cast<uint64_t>(crow)*a.k;
    if(g<14u){
        const float y=rkv_decode_group32(lane,g,448u,a.flag,rec);
        a.o[r*512u+d]=rkv_fwht32_inv(y,lane,g);
    }else{
        a.o[r*512u+d]=float(reinterpret_cast<G_CPTR(_Float16)>(rec+480u)[(g-14u)*32u+lane]);
    }
}

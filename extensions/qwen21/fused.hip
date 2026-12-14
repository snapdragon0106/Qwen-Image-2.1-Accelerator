// UC Q8_0 SwiGLU for gfx1200. Keep the FP16 decode, BF16 conversions and
// native K traversal. Each wave produces a 64x32 tile of the final product.
// A complete workgroup owns four such tiles. The packed gate and up tiles
// alternate within a 16-column WMMA iteration to avoid storing two projections.
using halfp=_Float16;
using w=unsigned short;
using w8=short __attribute__((ext_vector_type(8)));
using f8=float __attribute__((ext_vector_type(8)));
__device__ inline __attribute__((always_inline)) w round_bf(float v){
    unsigned bits=__builtin_bit_cast(unsigned,v);
    if((bits&0x7fffffffU)>0x7f800000U)return 0x7fc0;
    return (bits+0x7fff+((bits>>16)&1))>>16;
}
__device__ inline float to_float(w v){
    return __builtin_bit_cast(float, unsigned(v)<<16);
}
extern "C" __global__ void pack_inputs(const w8* __restrict__ x, w8* __restrict__ dst, unsigned m) {
    unsigned tid=threadIdx.x, g=blockIdx.y, z=blockIdx.x;
    unsigned i=g*64+((tid>>5)&3)*16+(tid&15);
    w8 row={};
    if (i<m) row=x[i*512+4*z+2*(tid>>7)+((tid>>4)&1)];
    dst[(g*128+z)*256+tid]=row;
}
__device__ inline __attribute__((always_inline))
w8 unpack_eight(const w* p,unsigned q){
    halfp s=__builtin_bit_cast(halfp,p[0]);
    w8 r;
    #pragma unroll
    for(unsigned j=0;j<4;++j){
        w data=p[1+4*q+j];
        halfp a=halfp((signed char)data);
        halfp b=halfp((signed char)(data>>8));
        r[2*j]=round_bf(float(halfp(a*s)));
        r[2*j+1]=round_bf(float(halfp(b*s)));
    }
    return r;
}

// 34 bytes per 32-element GGUF block. Each lane emits eight BF16 values.
extern "C" __global__ void unpack_weights(const w* gate,const w* up, w8* __restrict__ fused) {
    unsigned id=threadIdx.x;
    const unsigned n=blockIdx.y, k=blockIdx.x;
    unsigned i=n*32+((id>>5)&1)*16+(id&15);
    unsigned q=2*(id>>7)+((id>>4)&1);
    const w* p=(id&64?up:gate)+(i*128+k)*17;
    fused[(n*128+k)*256+id]=unpack_eight(p,q);
}

__device__ inline __attribute__((always_inline))
f8 madd(w8 a,w8 b,f8 c){
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a,b,c);
}

template<int GX,int GY,int Order,bool QKV=false>
__device__ inline __attribute__((always_inline))
void combine(const w8* __restrict__ inputs, const w8* __restrict__ weights, const w* __restrict__ act,
             w8* __restrict__ output, unsigned m) {
    const unsigned lane=threadIdx.x%32, wave=threadIdx.x/32;
    unsigned gy=blockIdx.y,gx=blockIdx.x;
    // Keep a complete panel of rows on the same weight tile. The final
    // incomplete panel uses its ordinary coordinates.
    if((gy/Order+1)*Order<=gridDim.y) {
        unsigned id=gy%Order*gridDim.x+gx;
        gx=id/Order;
        gy=gy/Order*Order+id%Order;
    }
    // The tile indices are uniform inside each 32-lane wave. Keep the
    // base addresses in scalar registers and use one per-lane offset.
    const unsigned hm=__builtin_amdgcn_readfirstlane(gy*GY+wave/GX);
    const unsigned hn=__builtin_amdgcn_readfirstlane(gx*GX+wave%GX);
    if(hm*64>=m) return;
    // For the three supported shapes, rocBLAS staggers every 128 rows
    // by 8 K tiles. Changing this order changes BF16 rounding at the output.
    unsigned begin=(hm/2*8)&255;
    const w8* px=inputs+hm*256*128;
    const w8* pw=weights+hn*256*128;
    f8 acc[4][4]={};
    #pragma unroll 1
    for(unsigned u=0;u<256;++u) {
        unsigned off=((u+begin)&255)*128+lane;
        w8 a[4],b[4];
        #pragma unroll
        for(unsigned i=0;i<4;++i) a[i]=px[off+i*32];
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for(unsigned i=0;i<4;++i) b[i]=pw[off+i*32];
        #pragma unroll
        for(unsigned i=0;i<4;++i)
            #pragma unroll
            for(unsigned j=0;j<4;++j)
                acc[i][j]=madd(b[j],a[i],acc[i][j]);
    }
    #pragma unroll
    for(unsigned i=0;i<4;++i) {
        unsigned row=hm*64+i*16+lane%16;
        if(row>=m)continue;
        if constexpr (QKV) {
            #pragma unroll
            for(unsigned j=0;j<4;++j) {
                w8 result;
                #pragma unroll
                for(unsigned e=0;e<8;++e)result[e]=round_bf(acc[i][j][e]);
                output[((hn/64)*m+row)*512+(hn%64)*8+j*2+lane/16]=result;
            }
        } else {
            #pragma unroll
            for(unsigned j=0;j<2;++j) {
                w8 result;
                #pragma unroll
                for(unsigned e=0;e<8;++e) {
                    w gv=round_bf(acc[i][j][e]), uv=round_bf(acc[i][j+2][e]);
                    result[e]=round_bf(to_float(act[gv])*to_float(uv));
                }
                output[row*1536+hn*4+j*2+lane/16]=result;
            }
        }
    }
}


extern "C" __global__ void fused_gate(const w8* x,const w8* weight,const w* table,w8* out,unsigned m) {
    combine<4,1,32>(x,weight,table,out,m);
}
extern "C" __global__ void fused_gate_small(const w8* x,const w8* weight,const w* table,w8* out,unsigned m) {
    combine<2,2,8>(x,weight,table,out,m);
}

// One 32-lane wave per head. Reduce the two parity chains separately,
// round after RMS normalization, then rotate adjacent values.
using w2=w __attribute__((ext_vector_type(2)));
using f4=float __attribute__((ext_vector_type(4)));
__device__ inline __attribute__((always_inline))
void twist(const w2* src,const w2* scale,const f4* pe,w2* out,unsigned offset,unsigned lane) {
    w2 a=src[offset],b=src[offset+32];
    float ev=__builtin_fmaf(to_float(b[0]),to_float(b[0]),to_float(a[0])*to_float(a[0]));
    float od=__builtin_fmaf(to_float(b[1]),to_float(b[1]),to_float(a[1])*to_float(a[1]));
    #pragma unroll
    for(unsigned stride=16;stride;stride>>=1){
        ev+=__shfl_xor(ev,stride);
        od+=__shfl_xor(od,stride);
    }
    float inv=rsqrtf((ev+od)*(1.0f/128)+1.e-6f);
    #pragma unroll
    for(unsigned i=0;i<2;++i){
        w2 val=i?b:a;
        w2 s=scale[lane+32*i];
        f4 rot=pe[lane+32*i];
        float x=to_float(round_bf(to_float(val[0])*(inv*to_float(s[0]))));
        float y=to_float(round_bf(to_float(val[1])*(inv*to_float(s[1]))));
        out[offset+32*i]=w2{round_bf(__builtin_fmaf(rot[1],y,rot[0]*x)),
                            round_bf(__builtin_fmaf(rot[3],y,rot[2]*x))};
    }
}
extern "C" __global__ void rotate_all(const w2* __restrict__ q,const w2* __restrict__ k,const f4* __restrict__ pe,
                const w2* __restrict__ qs,const w2* __restrict__ ks,w2* __restrict__ rq,w2* __restrict__ rk){
    unsigned head=blockIdx.x*8+threadIdx.x/32;
    unsigned lane=threadIdx.x%32;
    unsigned off=head*64+lane;
    const f4* freq=pe+(head/32)*64;
    twist(q,qs,freq,rq,off,lane);
    twist(k,ks,freq,rk,off,lane);
}


// Each group unpacks 64 channels from one of the three square projections.
extern "C" __global__ void unpack_qkv(const w* q,const w* k,const w* v,w8* __restrict__ out) {
    unsigned id=threadIdx.x;
    const unsigned n=blockIdx.y, z=blockIdx.x;
    unsigned i=(n%64)*64+((id>>5)&3)*16+(id&15);
    unsigned pair=2*(id>>7)+((id>>4)&1);
    const w* p=(n<64?q:n<128?k:v)+(i*128+z)*17;
    out[(n*128+z)*256+id]=unpack_eight(p,pair);
}
extern "C" __global__ void project_qkv(const w8* x,const w8* weight,w8* out,unsigned m) {
    combine<4,1,32,true>(x,weight,nullptr,out,m);
}
extern "C" __global__ void project_qkv_small(const w8* x,const w8* weight,w8* out,unsigned m) {
    combine<2,2,8,true>(x,weight,nullptr,out,m);
}

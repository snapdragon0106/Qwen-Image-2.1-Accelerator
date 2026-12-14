// RX 9060 XT (gfx1200), wave32. Inputs and outputs store raw BF16 bits.
// The first kernel prepares a 256 x 32 output-channel tile for GEMM.
// Each Q8_0 group has a half scale followed by 32 signed bytes.
using word = unsigned short;
using fp16 = _Float16;
using words = word __attribute__((ext_vector_type(8)));
using i8 = short __attribute__((ext_vector_type(8)));
using f8 = float __attribute__((ext_vector_type(8)));
using u8 = unsigned __attribute__((ext_vector_type(8)));

__device__ inline short to_bf(float v) {
    unsigned b = __builtin_bit_cast(unsigned, v);
    if ((b & 0x7fffffffU) > 0x7f800000U) return short(0x7fc0);
    return short((b + 0x7fffu + ((b >> 16) & 1u)) >> 16);
}

extern "C" __global__ void q8_tile(const word* src, words* out) {
    // Adjacent workgroups now write consecutive channels of the same
    // transposed output rows. Keep each workgroup's arithmetic unchanged.
    __shared__ unsigned tile[256][17];
    const unsigned id = threadIdx.x;
    #pragma unroll
    for (unsigned i = 0; i < 256; i += 16) {
        unsigned row = (id >> 4) + i;
        unsigned block = (blockIdx.x * 256 + row) * gridDim.y + blockIdx.y;
        const word* p = src + block * 17;
        fp16 scale = __builtin_bit_cast(fp16, p[0]);
        word pair = p[1 + id % 16];
        // Match GGUF's FP16 multiply, then round each weight to BF16.
        word a = to_bf(float(fp16(scale * fp16((signed char)pair))));
        word b = to_bf(float(fp16(scale * fp16((signed char)(pair >> 8)))));
        tile[row][id % 16] = unsigned(a) | (unsigned(b) << 16);
    }
    __syncthreads();
    for (unsigned j = id; j < 512; j += 256) {
        unsigned low = j % 32, high = j / 32;
        words a, b;
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            unsigned v = tile[low * 8 + i][high];
            a[i] = v;
            b[i] = v >> 16;
        }
        unsigned stride = gridDim.x * 32;
        unsigned index = (blockIdx.y * 32 + 2 * high) * stride + blockIdx.x * 32 + low;
        out[index] = a;
        out[index + stride] = b;
    }
}

// Dispatch neighboring heads along X to read adjacent regions of each token.
// Keep the head-major output layout and both WMMA lane orders unchanged.
// Fill the last tile with zeros. Attention masks the extra keys before softmax.
extern "C" __global__ void pack_kv(const i8* pk, const i8* pv, const i8* k, const i8* v,
                                   i8* keys, i8* values, unsigned count, unsigned tokens) {
    __shared__ i8 tile[16][17];
    unsigned id = threadIdx.x, row = id / 16, col = id % 16;
    unsigned token = blockIdx.y * 16 + row;
    unsigned offset = (blockIdx.x * gridDim.y + blockIdx.y) * 256;
    i8 key = {}, value = {};
    if (token < tokens) {
        bool prefix = token < count;
        unsigned index = ((prefix ? token : token - count) * 32 + blockIdx.x) * 16 + col;
        key = prefix ? pk[index] : k[index];
        value = prefix ? pv[index] : v[index];
    }
    keys[offset + col * 16 + row] = key;
    tile[row][col] = value;
    __syncthreads();
    i8 packed;
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j)
        packed[j] = tile[(row % 2) * 8 + j][(row / 2) * 2 + col / 8][col % 8];
    values[offset + id] = packed;
}

// Match the reference GPU exponential, including the underflow range.
__device__ inline float raw_exp(float x) {
    float result;
    asm("v_exp_f32 %0, %1" : "=v"(result) : "v"(x));
    return result;
}
__device__ inline float paired(float v) {
    // Both halves of the wave participate, even in the masked tail. Keep
    // the identity selectors in scalar registers, without a tied destination.
    int dst, bits = __builtin_bit_cast(int, v);
    asm("v_permlanex16_b32 %0, %1, %2, %3" : "=v"(dst)
        : "v"(bits), "s"(0x76543210), "s"(0xfedcba98));
    return __builtin_bit_cast(float, dst);
}
__device__ inline f8 dot(i8 a, i8 b, f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a,b,c);
}
template <bool Tail, bool Vector>
__device__ inline __attribute__((always_inline))
void update(const i8 (&query)[8], const short* __restrict__ k,
                              const short* __restrict__ v, unsigned remain, unsigned col, unsigned first,
                              float &best, float &denom, f8 (&acc)[8]) {
    constexpr float scale = 0.12751743082459868f;  // log2(e) / sqrt(128)
    // Issue all eight loads before the dependent WMMA chain. This is a
    // compile-time scheduling barrier, not a workgroup synchronisation.
    i8 keys[8];
    #pragma unroll
    for (unsigned d=0; d<8; ++d)
        keys[d] = *reinterpret_cast<const i8*>(k+d*256+first*16+col*8);
    __builtin_amdgcn_sched_barrier(0);
    f8 scores = {};
    #pragma unroll
    for (unsigned d=0; d<8; ++d) {
        scores = dot(keys[d],query[d],scores);
    }
    float mx = best;
    #pragma unroll
    for (unsigned j=0; j<8; ++j) {
        scores[j] = (!Tail || first+j < remain) ? scores[j] * scale : -__builtin_inff();
        mx = __builtin_fmaxf(mx, scores[j]);
    }
    // Each half starts with the previous shared maximum. A wave-wide vote
    // before the exchange avoids it only when neither half found a new max.
    const bool changed = !Vector || __builtin_amdgcn_ballot_w32(mx != best) != 0;
    float next = changed ? __builtin_fmaxf(mx,paired(mx)) : best;
    float correction = changed ? raw_exp(best-next) : 1.0f;
    best=next;
    f8 p;
    i8 bf;
    #pragma unroll
    for (unsigned j=0; j<8; ++j) {
        p[j] = raw_exp(scores[j]-next);
        if (!Vector) bf[j] = to_bf(p[j]);
    }
    if (Vector) {
        // Round all eight probabilities to nearest-even. Keep p in FP32 for the
        // denominator. Any NaN there is canonicalized by to_bf at the final store.
        u8 bits = __builtin_bit_cast(u8, p);
        bf = __builtin_convertvector((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16, i8);
    }
    // Same butterfly as Triton when one row spans 16 lanes: XOR 8,4,2,1.
    #pragma unroll
    for (unsigned j=0; j<8; ++j) p[j] += paired(p[j]);
    const float sum = ((p[0]+p[4])+(p[2]+p[6])) + ((p[1]+p[5])+(p[3]+p[7]));
    denom = __builtin_fmaf(denom,correction,sum);
    if (Vector && changed) {
        #pragma unroll
        for (unsigned d=0; d<8; ++d) acc[d] *= correction;
    }
    #pragma unroll
    for (unsigned d=0; d<8; ++d) {
        i8 values = *reinterpret_cast<const i8*>(v+d*256+first*16+col*8);
        acc[d] = dot(values,bf,Vector ? acc[d] : acc[d]*correction);
    }
}

// One wave computes sixteen full queries, advancing K and V in token order.
template <bool Vector>
__device__ inline __attribute__((always_inline))
void attend_impl(const short* __restrict__ q, const short* __restrict__ k,
                 const short* __restrict__ v, short* __restrict__ out, unsigned n) {
    const unsigned lane = threadIdx.x, col = lane % 16, first = (lane / 16) * 8;
    const unsigned row = blockIdx.x * 16 + col, h = blockIdx.y;
    const unsigned qoff = (row * 32 + h) * 128 + first;
    const unsigned kvbase = h * ((n+15)&~15u) * 128;
    i8 query[8];
    f8 acc[8] = {};
    #pragma unroll
    for (unsigned d=0; d<8; ++d) query[d] = *reinterpret_cast<const i8*>(q + qoff + d*16);
    float best = -__builtin_inff(), denom = 0;
    unsigned start=0;
    #pragma unroll 1
    for (;start+16<=n;start+=16) {
        unsigned pos=kvbase+start*128;
        update<false,Vector>(query,k+pos,v+pos,n-start,col,first,best,denom,acc);
    }
    if (start<n) {
        unsigned pos=kvbase+start*128;
        update<true,Vector>(query,k+pos,v+pos,n-start,col,first,best,denom,acc);
    }
    const float inv = 1.0f / denom;
    #pragma unroll
    for (unsigned d=0; d<8; ++d) {
        i8 o;
        #pragma unroll
        for (unsigned j=0; j<8; ++j)
            o[j] = to_bf(acc[d][j] * inv);
        *reinterpret_cast<i8*>(out + qoff + d*16) = o;
    }
}

extern "C" __global__ void attend(const short* q, const short* k, const short* v, short* out, unsigned n) {
    attend_impl<false>(q,k,v,out,n);
}

extern "C" __global__ void attend_vector(const short* q, const short* k, const short* v,
                                         short* out, unsigned n) {
    attend_impl<true>(q,k,v,out,n);
}

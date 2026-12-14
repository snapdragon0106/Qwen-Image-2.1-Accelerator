// gfx1200, FP32 only. Transpose into consecutive groups of 128 outputs.
// Adjacent waves reuse packed weights even when the matrix exceeds L2.
using vec = float __attribute__((ext_vector_type(4)));
using bytes4 = signed char __attribute__((ext_vector_type(4)));

// Undo four radix-4 passes on each 256-element ConvRot group. The sequence
// of FP32 additions and subtractions matters, including the fourth lane.
__device__ inline vec mix4(float a, float b, float c, float d) {
    return vec{((a+b)+c)-d, ((a+b)-c)+d, ((a-b)+c)+d, ((b-a)+c)+d};
}

template<unsigned Step>
__device__ inline void transform4(const float* src, float* dst) {
    unsigned i = threadIdx.x / Step * (4*Step) + threadIdx.x % Step;
    vec result = mix4(src[i], src[i+Step], src[i+2*Step], src[i+3*Step]);
    #pragma unroll
    for (unsigned j = 0; j < 4; ++j)
        dst[i+j*Step] = Step == 64 ? result[j] * (1.0f/16) : result[j];
}

extern "C" __global__ void convrot(const bytes4* q, const float* scales, float* out, unsigned k) {
    __shared__ float a[512], b[512];
    unsigned base = blockIdx.y * k + blockIdx.x * 512;
    vec v = __builtin_convertvector(q[base/4 + threadIdx.x], vec) * scales[blockIdx.y];
    reinterpret_cast<vec*>(a)[threadIdx.x] = mix4(v[0], v[1], v[2], v[3]);
    __syncthreads();
    transform4<4>(a, b);
    __syncthreads();
    transform4<16>(b, a);
    __syncthreads();
    transform4<64>(a, out + base);
}

extern "C" __global__ void pack(const float* w, float* dst, unsigned n, unsigned k) {
    __shared__ float tile[32][33];
    unsigned x = threadIdx.x % 32, y = threadIdx.x / 32;
    unsigned row = blockIdx.y * 32, col = blockIdx.x * 32;
    #pragma unroll
    for (unsigned j = y; j < 32; j += 8) {
        tile[j][x] = row+j < n && col+x < k ? w[(row+j)*k + col+x] : 0;
    }
    __syncthreads();
    #pragma unroll
    for (unsigned j = y; j < 32; j += 8) {
        if (col+j < k)
            dst[((row/128)*k + col+j)*128 + row%128+x] = tile[x][j];
    }
}

// On the verified PyTorch build, successive groups of eight rows rotate
// the FP32 dot product by 64 elements. Rows 256 apart use the same order.
// Keep one accumulator per output and round once per FMA. No split-K.
template<unsigned Rows, unsigned Groups, bool MidPrompt=false>
__device__ inline __attribute__((always_inline))
void multiply(const float* __restrict__ x, const vec* __restrict__ w,
                                vec* __restrict__ y, unsigned m, unsigned n, unsigned k) {
    unsigned row = (blockIdx.x%32)*8 + (blockIdx.x/32)*Rows*32;
    if constexpr (MidPrompt) row = blockIdx.x*Rows;
    if (row >= m) return;
    unsigned start = (blockIdx.x % (k == 1152 || k == 1536 ? 16 : 32))*64;
    if constexpr (MidPrompt) {
        // This is a standalone text projection. The native kernel uses a
        // different K rotation for a same-length suffix of an image prompt.
        const unsigned width = m > 320 && m <= 384 ? 8 : 16;
        start = ((row/width) % 32)*64;
    }
    unsigned base = blockIdx.y*Groups;
    vec acc[Rows][Groups] = {};
    #pragma unroll 1
    for (unsigned z = 0; z < k; z += 4) {
        unsigned off = z+start;
        if (off >= k) off -= k;
        vec b[4][Groups];
        #pragma unroll
        for (unsigned h = 0; h < 4; ++h)
            #pragma unroll
            for (unsigned c = 0; c < Groups; ++c)
                b[h][c] = w[((base+c)*k + off+h)*32 + threadIdx.x];
        #pragma unroll
        for (unsigned i = 0; i < Rows; ++i) {
            unsigned line = MidPrompt ? row+i : row + i%8 + (i/8)*256;
            vec a = *reinterpret_cast<const vec*>(x + (line<m ? line : 0)*k + off);
            #pragma unroll
            for (unsigned h = 0; h < 4; ++h)
                #pragma unroll
                for (unsigned c = 0; c < Groups; ++c)
                    #pragma unroll
                    for (unsigned d = 0; d < 4; ++d)
                        acc[i][c][d] = __builtin_fmaf(a[h], b[h][c][d], acc[i][c][d]);
        }
    }
    #pragma unroll
    for (unsigned i = 0; i < Rows; ++i) {
        unsigned line = MidPrompt ? row+i : row + i%8 + (i/8)*256;
        #pragma unroll
        for (unsigned c = 0; c < Groups; ++c) {
            unsigned column = (base+c)*32 + threadIdx.x;
            if (line < m && column < n/4)
                y[line*(n/4) + column] = acc[i][c];
        }
    }
}

extern "C" __global__ void prompt4(const float* x, const vec* w, vec* y, unsigned m, unsigned n, unsigned k) {
    multiply<4,1,true>(x,w,y,m,n,k);
}
extern "C" __global__ void prompt8(const float* x, const vec* w, vec* y, unsigned m, unsigned n, unsigned k) {
    multiply<8,2,true>(x,w,y,m,n,k);
}
extern "C" __global__ void single(const float* x, const vec* w, vec* y, unsigned m, unsigned n, unsigned k) {
    multiply<8,1>(x,w,y,m,n,k);
}
extern "C" __global__ void pair(const float* x, const vec* w, vec* y, unsigned m, unsigned n, unsigned k) {
    if (n == 12288 && k == 4096) multiply<16,2>(x,w,y,m,n,4096);
    else multiply<16,2>(x,w,y,m,n,k);
}
extern "C" __global__ void triple(const float* x, const vec* w, vec* y, unsigned m, unsigned n, unsigned k) {
    multiply<8,3>(x,w,y,m,n,k);
}
// Keep the vision down projection separate so its register allocation does not
// limit occupancy in the much more frequent text and vision up projections.
extern "C" __global__ void vision_down(const float* x, const vec* w, vec* y, unsigned m, unsigned n, unsigned k) {
    if (k == 4304) multiply<8,3>(x,w,y,m,n,4304);
}
extern "C" __global__ void wide(const float* x, const vec* w, vec* y, unsigned m, unsigned n, unsigned k) {
    if (k == 12288) multiply<8,4>(x,w,y,m,n,12288);
}

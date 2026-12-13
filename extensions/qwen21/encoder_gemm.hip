// gfx1200, FP32 only. Transpose into consecutive groups of 128 outputs.
// Adjacent waves reuse packed weights even when the matrix exceeds L2.
using vec = float __attribute__((ext_vector_type(4)));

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
template<unsigned Rows, unsigned Groups>
__device__ inline void multiply(const float* __restrict__ x, const vec* __restrict__ w,
                                vec* __restrict__ y, unsigned m, unsigned n, unsigned k) {
    unsigned row = (blockIdx.x%32)*8 + (blockIdx.x/32)*Rows*32;
    if (row >= m) return;
    unsigned start = (blockIdx.x % (k == 1152 ? 16 : 32))*64;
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
            unsigned line = row + i%8 + (i/8)*256;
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
        unsigned line = row + i%8 + (i/8)*256;
        #pragma unroll
        for (unsigned c = 0; c < Groups; ++c) {
            unsigned column = (base+c)*32 + threadIdx.x;
            if (line < m && column < n/4)
                y[line*(n/4) + column] = acc[i][c];
        }
    }
}

extern "C" __global__ void narrow(const float* x, const vec* w, vec* y, unsigned m, unsigned n, unsigned k) {
    multiply<24,1>(x,w,y,m,n,k);
}
extern "C" __global__ void wide(const float* x, const vec* w, vec* y, unsigned m, unsigned n, unsigned k) {
    multiply<16,2>(x,w,y,m,n,k);
}

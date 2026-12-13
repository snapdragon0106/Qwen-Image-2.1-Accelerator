// Each row-major workgroup expands one K super-block or eight Q8_0 blocks.
// Match ComfyUI-GGUF's default FP16 intermediates, including separate
// product and subtraction rounding. Compile without contraction or fast math.
using byte = unsigned char;
using word = unsigned short;
using fp16 = _Float16;

__device__ inline fp16 load16(const byte* p) {
    word bits = word(p[0]) | (word(p[1]) << 8);
    return __builtin_bit_cast(fp16, bits);
}

__device__ inline word bf16(fp16 h) {
    unsigned bits = __builtin_bit_cast(unsigned, float(h));
    // Round to nearest even. No NaN values occur in valid model weights.
    return word((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

__device__ inline word value4(const byte* b, unsigned t) {
    const byte* scales = b + 4;
    const unsigned g = t >> 5;
    const unsigned j = g & 3u;
    const unsigned a = scales[j], m = scales[4 + j], hi = scales[8 + j];
    const unsigned scale = g < 4 ? (a & 63) : ((hi & 15) | ((a >> 6) << 4));
    const unsigned minimum = g < 4 ? (m & 63) : ((hi >> 4) | ((m >> 6) << 4));
    const unsigned packed = b[16 + (g >> 1) * 32 + (t & 31)];
    const unsigned q = (packed >> ((g & 1) * 4)) & 15;
    fp16 d = fp16(load16(b) * fp16(scale));
    fp16 dm = fp16(load16(b + 2) * fp16(minimum));
    fp16 value = fp16(d * fp16(q));
    return bf16(fp16(value - dm));
}

__device__ inline word value6(const byte* b, unsigned t) {
    const unsigned half_block = t >> 7;
    const unsigned lo = b[half_block * 64 + (t & 63)];
    const unsigned hi = b[128 + half_block * 32 + (t & 31)];
    const unsigned low4 = (lo >> (((t >> 6) & 1) * 4)) & 15;
    const unsigned high2 = (hi >> (((t >> 5) & 3) * 2)) & 3;
    const int q = int(low4 | (high2 << 4)) - 32;
    const signed char scale = static_cast<signed char>(b[192 + (t >> 4)]);
    fp16 d = fp16(load16(b + 208) * fp16(scale));
    return bf16(fp16(d * fp16(q)));
}

__device__ inline word value8(const byte* b, unsigned t) {
    const signed char q = static_cast<signed char>(b[2u + t]);
    return bf16(fp16(load16(b) * fp16(q)));
}

extern "C" __global__ void unpack4(const byte* __restrict__ src, word* __restrict__ out) {
    out[blockIdx.x * 256u + threadIdx.x] = value4(src + blockIdx.x * 144u, threadIdx.x);
}

extern "C" __global__ void unpack6(const byte* __restrict__ src, word* __restrict__ out) {
    out[blockIdx.x * 256u + threadIdx.x] = value6(src + blockIdx.x * 210u, threadIdx.x);
}

extern "C" __global__ void unpack8(const byte* __restrict__ src, word* __restrict__ out, unsigned blocks) {
    const unsigned i = blockIdx.x * 256u + threadIdx.x;
    const unsigned block = i >> 5;
    if (block < blocks) out[i] = value8(src + block * 34u, i & 31u);
}

// Decode a 32-row by 64-column tile. Neighbouring lanes read adjacent GGUF
// bytes and write adjacent rows of the column-major destination. The extra
// LDS column keeps successive rows on different banks during the transpose.
template<unsigned bits>
__device__ inline void unpack_tile(const byte* __restrict__ src, word* __restrict__ out) {
    __shared__ unsigned tile[32][33];
    const unsigned lane = threadIdx.x & 31u;
    const unsigned group = threadIdx.x >> 5;
    const unsigned row0 = blockIdx.y * 32u;
    const unsigned t = (blockIdx.x & 3u) * 64u + lane;
    const unsigned row_blocks = gridDim.x >> 2;
    const unsigned rows = gridDim.y * 32u;
    #pragma unroll
    for (unsigned i = 0; i < 32; i += 8) {
        const unsigned r = group + i;
        unsigned first, second;
        if (bits == 8) {
            // Two complete 32-value blocks, each with its own FP16 scale.
            const unsigned block = ((row0 + r) * gridDim.x + blockIdx.x) * 2u;
            const byte* b = src + block * 34u;
            first = value8(b, lane);
            second = value8(b + 34u, lane);
        } else {
            const unsigned block = (row0 + r) * row_blocks + (blockIdx.x >> 2);
            const byte* b = src + block * (bits == 6 ? 210u : 144u);
            first = bits == 6 ? value6(b, t) : value4(b, t);
            second = bits == 6 ? value6(b, t + 32u) : value4(b, t + 32u);
        }
        tile[r][lane] = first | (second << 16);
    }
    __syncthreads();
    #pragma unroll
    for (unsigned i = 0; i < 32; i += 8) {
        const unsigned c = group + i;
        const unsigned pair = tile[lane][c];
        const unsigned pos = (blockIdx.x * 64u + c) * rows + row0 + lane;
        out[pos] = word(pair);
        out[pos + 32u * rows] = word(pair >> 16);
    }
}

extern "C" __global__ void unpack4_transposed(const byte* __restrict__ src, word* __restrict__ out) {
    unpack_tile<4>(src, out);
}

extern "C" __global__ void unpack6_transposed(const byte* __restrict__ src, word* __restrict__ out) {
    unpack_tile<6>(src, out);
}

extern "C" __global__ void unpack8_transposed(const byte* __restrict__ src, word* __restrict__ out) {
    unpack_tile<8>(src, out);
}

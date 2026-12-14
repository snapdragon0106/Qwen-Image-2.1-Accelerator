// Four raw BF16 values per thread. One wave covers the 128 channels of a head.
using word = unsigned short;
using vec = word __attribute__((ext_vector_type(4)));

extern "C" __global__ void join_tokens(const vec* __restrict__ prefix,
                                       const vec* __restrict__ current,
                                       vec* __restrict__ dst, unsigned count) {
    const unsigned i = blockIdx.x * 256 + threadIdx.x;
    const unsigned row = i / 1024;
    const unsigned head = i / 32 % 32;
    const unsigned target = (head * (count + 4128) + row) * 32 + i % 32;
    dst[target] = row < count ? prefix[i] : current[i - count * 1024];
}

__device__ inline float widen(word value) {
    return __builtin_bit_cast(float, unsigned(value) << 16);
}

__device__ inline word narrow(float value) {
    const unsigned bits = __builtin_bit_cast(unsigned, value);
    if ((bits & 0x7fffffffu) > 0x7f800000u) return 0x7fc0;
    return word((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

// table is F.silu evaluated by PyTorch for every BF16 input bit pattern.
// Preserve the intermediate BF16 rounding before multiplying in FP32.
extern "C" __global__ void silu_product(const vec* __restrict__ gate,
                                        const vec* __restrict__ up,
                                        const word* __restrict__ table,
                                        vec* __restrict__ dst) {
    const unsigned i = blockIdx.x * 256 + threadIdx.x;
    const vec a = gate[i], b = up[i];
    vec out;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        out[j] = narrow(widen(table[a[j]]) * widen(b[j]));
    dst[i] = out;
}

// Retain the native 256 independent FP32 sums and their reduction order.
// The last five levels fit in a single wave. A distinct mailbox for each
// moment allows every wave to consume the first result independently.
__device__ inline float row_average(float part, float* mailbox) {
    unsigned i = threadIdx.x;
    mailbox[i] = part;
    __syncthreads();
    if (i < 128) mailbox[i] = part += mailbox[i + 128];
    __syncthreads();
    if (i < 64) mailbox[i] = part += mailbox[i + 64];
    __syncthreads();
    if (i < 32) {
        part += mailbox[i + 32];
        #pragma unroll
        for (unsigned stride = 16; stride; stride >>= 1)
            part += __shfl_xor(part, stride);
        if (!i) mailbox[0] = part;
    }
    __syncthreads();
    return mailbox[0] * (1.0f / 4096);
}

// One workgroup handles one full Qwen row. Keep the 16 values per lane
// in registers through both moments. No change of precision or epsilon.
extern "C" __global__ void norm4096(const word* __restrict__ src,
                                     const word* __restrict__ scale,
                                     const word* __restrict__ shift,
                                     word* __restrict__ out) {
    __shared__ float first[256], second[256];
    const unsigned base = blockIdx.x * 4096 + threadIdx.x;
    float values[16], partial = 0;
    #pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
        values[j] = widen(src[base + j * 256]);
        partial += values[j];
    }
    float mean = row_average(partial, first);
    float variance = 0;
    #pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
        values[j] -= mean;
        variance = __builtin_fmaf(values[j], values[j], variance);
    }
    float inv = rsqrtf(row_average(variance, second) + 1.e-6f);
    #pragma unroll
    for (unsigned j = 0; j < 16; ++j) {
        unsigned offset = threadIdx.x + 256 * j;
        float z = values[j] * inv;
        float s = 1.0f + widen(scale[offset]);
        out[base + 256 * j] = narrow(__builtin_fmaf(z, s, widen(shift[offset])));
    }
}

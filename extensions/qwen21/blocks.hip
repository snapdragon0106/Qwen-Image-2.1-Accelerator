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

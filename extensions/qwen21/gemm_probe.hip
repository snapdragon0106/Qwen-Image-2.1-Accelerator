// Standalone projection experiment. Never loaded by the ComfyUI integration.
// RDNA 4 wave32. X[M,4096], W[4096,4096], and Y[M,4096] are row-major.
// Each lane contributes one contiguous group of 8 BF16 values to a dot.
// Source of the lane mapping: AMD, RDNA4 dense WMMA builtins.
using b8 = short __attribute__((ext_vector_type(8)));
using f8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ f8 dot16(b8 a, b8 b, f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

__device__ __forceinline__ short to_bf(float value) {
    const unsigned u = __builtin_bit_cast(unsigned, value);
    return (u & 0x7fffffffu) > 0x7f800000u ? 0x7fc0
           : (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ b8 rounded(f8 c) {
    b8 out;
    #pragma unroll
    for (unsigned j = 0; j < 8; ++j)
        out[j] = to_bf(c[j]);
    return out;
}

// One independent wave per 32 x 16 tile. No K-split reduction.
extern "C" __global__ void tail32(const b8* __restrict__ x, const b8* __restrict__ w,
                                   b8* __restrict__ out) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned row = blockIdx.y * 32 + (lane & 15);
    const unsigned col = (blockIdx.x * 4 + threadIdx.x / 32) * 16;
    const unsigned half = lane >> 4;
    f8 c0 = {}, c1 = {};
    #pragma unroll 8
    for (unsigned k = 0; k < 512; k += 2) {
        b8 b = w[(col + (lane & 15)) * 512 + k + half];
        b8 a0 = x[row * 512 + k + half];
        b8 a1 = x[(row + 16) * 512 + k + half];
        c0 = dot16(b, a0, c0);
        c1 = dot16(b, a1, c1);
    }
    out[row * 512 + col / 8 + half] = rounded(c0);
    out[(row + 16) * 512 + col / 8 + half] = rounded(c1);
}

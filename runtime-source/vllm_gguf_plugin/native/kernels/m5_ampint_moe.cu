// SPDX-License-Identifier: Apache-2.0
// Native CUDA kernels for llamAmpere / ATX-AI4 Mistral 5 MoE cold experts:
//   - GGML_TYPE_AIF25_V3     (type 155, SPAN=256, H256, 1,312 B / 16x256 slab, 2.5625 bpw)
//   - GGML_TYPE_AIF25_V3_128 (type 156, SPAN=128, H128,   672 B / 16x128 slab, 2.6250 bpw)
//
// Format math & wire layout follow JakeATX/llamAmpere (`ggml/include/ggml-aif25v3.h`,
// `ggml/src/ggml-aif25v3.c`):
//   - Rotated basis along K: x_rot = (1/sqrt(SPAN)) * H_SPAN * diag(sign) * x
//     with fixed AI+ 256-bit sign vector `c_ai4_sign_bits`.
//   - Since R = (1/sqrt(SPAN)) H_SPAN D is orthogonal, W_orig @ x == W_rot @ x_rot.
//   - Rotating activations once per token/route eliminates all inverse FWHT transforms
//     from both decode GEMV and prefill weight dequantization.
//   - Self-contained C++17 / extern "C" ABI (zero PyTorch header dependency),
//     100% zero-host-sync & CUDA-graph safe, portable sm_75..sm_121.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#ifdef _WIN32
#define AMPINT_API __declspec(dllexport)
#else
#define AMPINT_API
#endif

namespace {

constexpr uint32_t AIF25_V3_IH3_MUL = 0x87D8D12Du;
constexpr float AIF25_V3_IH3_BIAS = 22.5f;
constexpr float AI4_NORM_256 = 0.0625f;              // 1 / sqrt(256)
constexpr float AI4_NORM_128 = 0.08838834764831845f; // 1 / sqrt(128)

__constant__ static const uint32_t c_ai4_sign_bits[8] = {
    0x9e3779b9u, 0x7f4a7c15u, 0xf39cc060u, 0x5ced2a1bu,
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au
};

// ====================================================================================================
// Common scalar / vector conversion & warp reduction helpers (sm_75..sm_121 safe)
// ====================================================================================================

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16u);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits(float f) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat16 b = __float2bfloat16_rn(f);
    return *reinterpret_cast<const uint16_t*>(&b);
#else
    const uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16u) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16u) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16u);
#endif
}

__device__ __forceinline__ float f16_bits_to_f32(uint16_t h) {
    __half v = *reinterpret_cast<const __half*>(&h);
    return __half2float(v);
}

struct ActBF16 {};
struct ActF16 {};
struct ActF32 {};

template <typename Tag>
struct ActTraits;

template <>
struct ActTraits<ActBF16> {
    using Storage = uint16_t;
    __device__ __forceinline__ static void load8(const Storage* p, size_t idx, float (&v)[8]) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(p + idx));
        v[0] = bf16_bits_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        v[1] = bf16_bits_to_f32(static_cast<uint16_t>(raw.x >> 16u));
        v[2] = bf16_bits_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
        v[3] = bf16_bits_to_f32(static_cast<uint16_t>(raw.y >> 16u));
        v[4] = bf16_bits_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu));
        v[5] = bf16_bits_to_f32(static_cast<uint16_t>(raw.z >> 16u));
        v[6] = bf16_bits_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu));
        v[7] = bf16_bits_to_f32(static_cast<uint16_t>(raw.w >> 16u));
    }
    __device__ __forceinline__ static void store4(Storage* p, size_t idx, float v0, float v1, float v2, float v3) {
        uint2 raw;
        raw.x = static_cast<uint32_t>(f32_to_bf16_bits(v0)) |
                (static_cast<uint32_t>(f32_to_bf16_bits(v1)) << 16u);
        raw.y = static_cast<uint32_t>(f32_to_bf16_bits(v2)) |
                (static_cast<uint32_t>(f32_to_bf16_bits(v3)) << 16u);
        *reinterpret_cast<uint2*>(p + idx) = raw;
    }
    __device__ __forceinline__ static void store8(Storage* p, size_t idx, const float (&v)[8]) {
        uint4 raw;
        raw.x = static_cast<uint32_t>(f32_to_bf16_bits(v[0])) |
                (static_cast<uint32_t>(f32_to_bf16_bits(v[1])) << 16u);
        raw.y = static_cast<uint32_t>(f32_to_bf16_bits(v[2])) |
                (static_cast<uint32_t>(f32_to_bf16_bits(v[3])) << 16u);
        raw.z = static_cast<uint32_t>(f32_to_bf16_bits(v[4])) |
                (static_cast<uint32_t>(f32_to_bf16_bits(v[5])) << 16u);
        raw.w = static_cast<uint32_t>(f32_to_bf16_bits(v[6])) |
                (static_cast<uint32_t>(f32_to_bf16_bits(v[7])) << 16u);
        *reinterpret_cast<uint4*>(p + idx) = raw;
    }
};

template <>
struct ActTraits<ActF16> {
    using Storage = uint16_t;
    __device__ __forceinline__ static void load8(const Storage* p, size_t idx, float (&v)[8]) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(p + idx));
        const __half2* h = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h[i]);
            v[2 * i] = f.x;
            v[2 * i + 1] = f.y;
        }
    }
    __device__ __forceinline__ static void store4(Storage* p, size_t idx, float v0, float v1, float v2, float v3) {
        __half2 h[2];
        h[0] = __floats2half2_rn(v0, v1);
        h[1] = __floats2half2_rn(v2, v3);
        *reinterpret_cast<uint2*>(p + idx) = *reinterpret_cast<const uint2*>(h);
    }
    __device__ __forceinline__ static void store8(Storage* p, size_t idx, const float (&v)[8]) {
        __half2 h[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            h[i] = __floats2half2_rn(v[2 * i], v[2 * i + 1]);
        }
        *reinterpret_cast<uint4*>(p + idx) = *reinterpret_cast<const uint4*>(h);
    }
};

template <>
struct ActTraits<ActF32> {
    using Storage = float;
    __device__ __forceinline__ static void load8(const Storage* p, size_t idx, float (&v)[8]) {
        const float4 f0 = __ldg(reinterpret_cast<const float4*>(p + idx));
        const float4 f1 = __ldg(reinterpret_cast<const float4*>(p + idx + 4u));
        v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w;
        v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
    }
    __device__ __forceinline__ static void store4(Storage* p, size_t idx, float v0, float v1, float v2, float v3) {
        *reinterpret_cast<float4*>(p + idx) = make_float4(v0, v1, v2, v3);
    }
    __device__ __forceinline__ static void store8(Storage* p, size_t idx, const float (&v)[8]) {
        *reinterpret_cast<float4*>(p + idx) = make_float4(v[0], v[1], v[2], v[3]);
        *reinterpret_cast<float4*>(p + idx + 4u) = make_float4(v[4], v[5], v[6], v[7]);
    }
};

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t funnel_r(uint32_t lo, uint32_t hi, uint32_t sh) {
    return (sh == 0u) ? lo : ((lo >> sh) | (hi << (32u - sh)));
}

__device__ __forceinline__ void extract_t_windows(int t, const uint32_t* __restrict__ rp, uint32_t (&f)[4]) {
    const uint32_t sh0 = (t & 1) ? 16u : 0u;
    const int w_base = (t * 5) >> 1;
    const uint32_t wa = __ldg(rp + w_base);
    const uint32_t wb = __ldg(rp + w_base + 1);
    const uint32_t wc = __ldg(rp + w_base + 2);
    const uint32_t wd = __ldg(rp + ((w_base + 3 == 10) ? 0 : (w_base + 3)));
    const uint32_t u0 = funnel_r(wa, wb, sh0);
    const uint32_t u1 = funnel_r(wb, wc, sh0);
    const uint32_t u2 = funnel_r(wc, wd, sh0);
    f[0] = u0;
    f[1] = funnel_r(u0, u1, 20u);
    f[2] = funnel_r(u1, u2, 8u);
    f[3] = funnel_r(u1, u2, 28u);
}

__device__ __forceinline__ void decode_state_u32(uint32_t s, uint32_t& u0, uint32_t& u1) {
    const uint32_t p = (s & 0xFFFFu) * AIF25_V3_IH3_MUL;
    const uint32_t b3 = p >> 24;
    const uint32_t b2 = (p >> 16) & 0xFFu;
    const uint32_t b1 = (p >> 8) & 0xFFu;
    u0 = (b3 & 15u) + (b3 >> 4) + (b1 & 15u);
    u1 = (b2 & 15u) + (b2 >> 4) + (b1 >> 4);
}

// ====================================================================================================
// Section 1: Zero-SMEM Warp-Level Activation Rotation (H_SPAN * diag(sign) / sqrt(SPAN))
//   SPAN=256: 1 warp (32 lanes) x 8 elems/lane = 256 elems.
//   SPAN=128: 1 half-warp (16 lanes) x 8 elems/lane = 128 elems.
// ====================================================================================================

template <typename InTag, typename OutTag, int SPAN, int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS)
ampint_rotate_x_kernel(
    const typename ActTraits<InTag>::Storage* __restrict__ x_in,
    const int32_t* __restrict__ ids_opt,
    typename ActTraits<OutTag>::Storage* __restrict__ x_out,
    int n_rows,
    int K) {
    static_assert(SPAN == 256 || SPAN == 128, "SPAN must be 256 or 128");
    constexpr int GROUP_LANES = SPAN / 8; // 32 for SPAN=256, 16 for SPAN=128
    constexpr float NORM = (SPAN == 256) ? AI4_NORM_256 : AI4_NORM_128;

    const int n_blocks_per_row = K / SPAN;
    const int tid = static_cast<int>(threadIdx.x);
    const int group_in_cta = tid / GROUP_LANES;
    const int sublane = tid & (GROUP_LANES - 1);
    const int groups_per_cta = BLOCK_THREADS / GROUP_LANES;
    const int global_group = static_cast<int>(blockIdx.x) * groups_per_cta + group_in_cta;
    const int total_groups = n_rows * n_blocks_per_row;
    if (global_group >= total_groups) return;

    const int row = global_group / n_blocks_per_row;
    if (ids_opt != nullptr && __ldg(ids_opt + row) < 0) {
        return;
    }
    const int blk = global_group - row * n_blocks_per_row;
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(K) +
                        static_cast<size_t>(blk) * static_cast<size_t>(SPAN) +
                        static_cast<size_t>(sublane) * 8u;

    float v[8];
    ActTraits<InTag>::load8(x_in, base, v);

    // Apply AI+ sign flip D
    const uint32_t sw = c_ai4_sign_bits[sublane >> 2];
    const int bit_base = (sublane & 3) << 3;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        if ((sw >> (bit_base + j)) & 1u) {
            v[j] = -v[j];
        }
    }

    // In-register FWHT butterflies: h = 1, 2, 4
    {
        float a0 = v[0], b0 = v[1], a1 = v[2], b1 = v[3];
        float a2 = v[4], b2 = v[5], a3 = v[6], b3 = v[7];
        v[0] = a0 + b0; v[1] = a0 - b0;
        v[2] = a1 + b1; v[3] = a1 - b1;
        v[4] = a2 + b2; v[5] = a2 - b2;
        v[6] = a3 + b3; v[7] = a3 - b3;
    }
    {
        float a0 = v[0], b0 = v[2], a1 = v[1], b1 = v[3];
        float a2 = v[4], b2 = v[6], a3 = v[5], b3 = v[7];
        v[0] = a0 + b0; v[2] = a0 - b0;
        v[1] = a1 + b1; v[3] = a1 - b1;
        v[4] = a2 + b2; v[6] = a2 - b2;
        v[5] = a3 + b3; v[7] = a3 - b3;
    }
    {
        float a0 = v[0], b0 = v[4], a1 = v[1], b1 = v[5];
        float a2 = v[2], b2 = v[6], a3 = v[3], b3 = v[7];
        v[0] = a0 + b0; v[4] = a0 - b0;
        v[1] = a1 + b1; v[5] = a1 - b1;
        v[2] = a2 + b2; v[6] = a2 - b2;
        v[3] = a3 + b3; v[7] = a3 - b3;
    }

    // Warp-shuffle FWHT butterflies: h = 8..SPAN/2 (xor_mask = 1..GROUP_LANES/2)
    // For SPAN=128, two half-warps in one warp may map to different rows (or exit independently),
    // so scope the sync mask strictly to this lane's active half-warp.
    const uint32_t sync_mask = (SPAN == 256) ? 0xFFFFFFFFu : ((tid & 16) ? 0xFFFF0000u : 0x0000FFFFu);
#pragma unroll
    for (int xor_mask = 1; xor_mask < GROUP_LANES; xor_mask <<= 1) {
        const bool hi = (sublane & xor_mask) != 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float other = __shfl_xor_sync(sync_mask, v[j], xor_mask);
            v[j] = hi ? (other - v[j]) : (v[j] + other);
        }
    }

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] *= NORM;
    }
    ActTraits<OutTag>::store8(x_out, base, v);
}

template <typename InTag, typename OutTag>
static cudaError_t launch_rotate_x(
    const void* x_in,
    const int32_t* ids_opt,
    void* x_out,
    int n_rows,
    int K,
    int span,
    cudaStream_t stream) {
    if (n_rows <= 0 || K <= 0) return cudaSuccess;
    constexpr int BLOCK_THREADS = 128;
    const auto* xin = reinterpret_cast<const typename ActTraits<InTag>::Storage*>(x_in);
    auto* xout = reinterpret_cast<typename ActTraits<OutTag>::Storage*>(x_out);
    if (span == 256) {
        if ((K & 255) != 0) return cudaErrorInvalidValue;
        const int total_groups = n_rows * (K >> 8);
        const int groups_per_cta = BLOCK_THREADS / 32;
        const int grid = (total_groups + groups_per_cta - 1) / groups_per_cta;
        ampint_rotate_x_kernel<InTag, OutTag, 256, BLOCK_THREADS><<<grid, BLOCK_THREADS, 0, stream>>>(
            xin, ids_opt, xout, n_rows, K);
    } else if (span == 128) {
        if ((K & 127) != 0) return cudaErrorInvalidValue;
        const int total_groups = n_rows * (K >> 7);
        const int groups_per_cta = BLOCK_THREADS / 16;
        const int grid = (total_groups + groups_per_cta - 1) / groups_per_cta;
        ampint_rotate_x_kernel<InTag, OutTag, 128, BLOCK_THREADS><<<grid, BLOCK_THREADS, 0, stream>>>(
            xin, ids_opt, xout, n_rows, K);
    } else {
        return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

// ====================================================================================================
// Section 2: Decode GEMV (1 warp per output row, 4 lanes per 128-col chunk, skips e < 0 immediately)
// ====================================================================================================

template <int WARPS, int SPAN>
__global__ void __launch_bounds__(WARPS * 32)
ampint_155_moe_gemv_rot_kernel(
    const float* __restrict__ x_rot,
    const uint8_t* __restrict__ w,
    const int32_t* __restrict__ ids,
    float* __restrict__ y_out,
    int R,
    int act_div,
    int rows,
    int K) {
    constexpr int SC_N = SPAN / 128;
    constexpr size_t BLK_BYTES = 32u + static_cast<size_t>(SC_N) * 640u;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.x) * WARPS + warp;
    const int route = static_cast<int>(blockIdx.y);
    if (r >= rows || route >= R) return;

    const int32_t e = __ldg(ids + route);
    if (e < 0) {
        if (lane == 0) {
            y_out[static_cast<size_t>(route) * static_cast<size_t>(rows) + static_cast<size_t>(r)] = 0.0f;
        }
        return;
    }

    const int g = r >> 4;
    const int r_in = r & 15;
    const int n_spans = K / SPAN;
    const int n_chunks = K >> 7;
    const size_t slab_bytes = static_cast<size_t>(n_spans) * BLK_BYTES;
    const size_t exp_bytes = static_cast<size_t>(rows >> 4) * slab_bytes;
    const uint8_t* slab = w + static_cast<size_t>(e) * exp_bytes + static_cast<size_t>(g) * slab_bytes;

    const int x_row_idx = (act_div > 1) ? (route / act_div) : route;
    const float* xrow = x_rot + static_cast<size_t>(x_row_idx) * static_cast<size_t>(K);

    const int c_off = lane >> 2; // 0..7 (8 chunks = 1024 cols per warp iteration)
    const int t = lane & 3;      // 0..3

    float acc = 0.0f;
    for (int ch_idx = c_off; ch_idx < n_chunks; ch_idx += 8) {
        const int sp = (SPAN == 256) ? (ch_idx >> 1) : ch_idx;
        const int ch = (SPAN == 256) ? (ch_idx & 1) : 0;
        const uint8_t* blk = slab + static_cast<size_t>(sp) * BLK_BYTES;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk + static_cast<size_t>(r_in) * 2u));
        const float d = f16_bits_to_f32(dh);
        if (d == 0.0f) continue;

        const uint32_t* rp = reinterpret_cast<const uint32_t*>(
            blk + 32u + static_cast<size_t>(ch) * 640u + static_cast<size_t>(r_in) * 40u);
        uint32_t f[4];
        extract_t_windows(t, rp, f);

        const float* xch = xrow + static_cast<size_t>(ch_idx) * 128u;
        float dot_u = 0.0f;
        float sum_x = 0.0f;
#pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            const uint32_t fw = f[kg];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int c_base = kg * 32 + h * 16 + t * 4;
                const float4 xv = __ldg(reinterpret_cast<const float4*>(xch + c_base));
                uint32_t u0, u1, u2, u3;
                decode_state_u32((fw >> (10 * h)) & 0xFFFFu, u0, u1);
                decode_state_u32((fw >> (10 * h + 5)) & 0xFFFFu, u2, u3);
                dot_u = fmaf(static_cast<float>(u0), xv.x, dot_u);
                dot_u = fmaf(static_cast<float>(u1), xv.y, dot_u);
                dot_u = fmaf(static_cast<float>(u2), xv.z, dot_u);
                dot_u = fmaf(static_cast<float>(u3), xv.w, dot_u);
                sum_x += (xv.x + xv.y) + (xv.z + xv.w);
            }
        }
        acc = fmaf(d, fmaf(-AIF25_V3_IH3_BIAS, sum_x, dot_u), acc);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y_out[static_cast<size_t>(route) * static_cast<size_t>(rows) + static_cast<size_t>(r)] = acc;
    }
}

// ====================================================================================================
// Section 3: Expert-Grouped BM=4 GEMV (shares weight decode across <=4 routed slots per expert)
// ====================================================================================================

template <int WARPS, int BM, int SPAN>
__global__ void __launch_bounds__(WARPS * 32)
ampint_155_moe_gemv_grouped_rot_kernel(
    const float* __restrict__ x_rot,
    const uint8_t* __restrict__ w,
    const int32_t* __restrict__ perm,
    const int32_t* __restrict__ tile_row0,
    const int32_t* __restrict__ tile_row_end,
    const int32_t* __restrict__ tile_expert,
    float* __restrict__ y_out,
    int max_tiles,
    int act_div,
    int rows,
    int K) {
    constexpr int SC_N = SPAN / 128;
    constexpr size_t BLK_BYTES = 32u + static_cast<size_t>(SC_N) * 640u;

    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= max_tiles) return;
    const int32_t e = __ldg(tile_expert + tile);
    if (e < 0) return;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r = static_cast<int>(blockIdx.x) * WARPS + warp;
    if (r >= rows) return;

    const int row0 = __ldg(tile_row0 + tile);
    const int cnt = __ldg(tile_row_end + tile) - row0;
    if (cnt <= 0) return;

    int32_t ridx[BM];
    const float* xptr[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < cnt) {
            ridx[m] = __ldg(perm + row0 + m);
            const int x_row_idx = (act_div > 1) ? (ridx[m] / act_div) : ridx[m];
            xptr[m] = x_rot + static_cast<size_t>(x_row_idx) * static_cast<size_t>(K);
        } else {
            ridx[m] = 0;
            xptr[m] = x_rot;
        }
    }

    const int g = r >> 4;
    const int r_in = r & 15;
    const int n_spans = K / SPAN;
    const int n_chunks = K >> 7;
    const size_t slab_bytes = static_cast<size_t>(n_spans) * BLK_BYTES;
    const size_t exp_bytes = static_cast<size_t>(rows >> 4) * slab_bytes;
    const uint8_t* slab = w + static_cast<size_t>(e) * exp_bytes + static_cast<size_t>(g) * slab_bytes;

    const int c_off = lane >> 2;
    const int t = lane & 3;

    float acc[BM];
#pragma unroll
    for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

    for (int ch_idx = c_off; ch_idx < n_chunks; ch_idx += 8) {
        const int sp = (SPAN == 256) ? (ch_idx >> 1) : ch_idx;
        const int ch = (SPAN == 256) ? (ch_idx & 1) : 0;
        const uint8_t* blk = slab + static_cast<size_t>(sp) * BLK_BYTES;
        const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk + static_cast<size_t>(r_in) * 2u));
        const float d = f16_bits_to_f32(dh);
        if (d == 0.0f) continue;

        const uint32_t* rp = reinterpret_cast<const uint32_t*>(
            blk + 32u + static_cast<size_t>(ch) * 640u + static_cast<size_t>(r_in) * 40u);
        uint32_t f[4];
        extract_t_windows(t, rp, f);

        float dot_u[BM];
        float sum_x[BM];
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            dot_u[m] = 0.0f;
            sum_x[m] = 0.0f;
        }

#pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
            const uint32_t fw = f[kg];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t u0, u1, u2, u3;
                decode_state_u32((fw >> (10 * h)) & 0xFFFFu, u0, u1);
                decode_state_u32((fw >> (10 * h + 5)) & 0xFFFFu, u2, u3);
                const float f0 = static_cast<float>(u0);
                const float f1 = static_cast<float>(u1);
                const float f2 = static_cast<float>(u2);
                const float f3 = static_cast<float>(u3);
                const size_t x_off = static_cast<size_t>(ch_idx) * 128u +
                                     static_cast<size_t>(kg * 32 + h * 16 + t * 4);
#pragma unroll
                for (int m = 0; m < BM; ++m) {
                    if (m < cnt) {
                        const float4 xv = __ldg(reinterpret_cast<const float4*>(xptr[m] + x_off));
                        dot_u[m] = fmaf(f0, xv.x, dot_u[m]);
                        dot_u[m] = fmaf(f1, xv.y, dot_u[m]);
                        dot_u[m] = fmaf(f2, xv.z, dot_u[m]);
                        dot_u[m] = fmaf(f3, xv.w, dot_u[m]);
                        sum_x[m] += (xv.x + xv.y) + (xv.z + xv.w);
                    }
                }
            }
        }
#pragma unroll
        for (int m = 0; m < BM; ++m) {
            if (m < cnt) {
                acc[m] = fmaf(d, fmaf(-AIF25_V3_IH3_BIAS, sum_x[m], dot_u[m]), acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < BM; ++m) {
        if (m < cnt) {
            const float tot = warp_reduce_sum(acc[m]);
            if (lane == 0) {
                y_out[static_cast<size_t>(ridx[m]) * static_cast<size_t>(rows) + static_cast<size_t>(r)] = tot;
            }
        }
    }
}

// ====================================================================================================
// Section 4: Chunked Active-Expert Rotated-Basis Dequant (for grouped_moe_triton prefill)
//   SPAN=256: 128 threads/CTA = 16 rows x 2 chunks x 4 t-groups (zero SMEM, coalesced store4).
//   SPAN=128:  64 threads/CTA = 16 rows x 1 chunk  x 4 t-groups (zero SMEM, coalesced store4).
// ====================================================================================================

template <typename OutTag, int SPAN>
__global__ void __launch_bounds__((SPAN == 256) ? 128 : 64)
ampint_155_moe_dequant_rot_kernel(
    const uint8_t* __restrict__ w,
    const int32_t* __restrict__ expert_offs,
    typename ActTraits<OutTag>::Storage* __restrict__ out,
    int e_start,
    int e_count,
    int rows,
    int K) {
    constexpr int SC_N = SPAN / 128;
    constexpr size_t BLK_BYTES = 32u + static_cast<size_t>(SC_N) * 640u;

    const int le = static_cast<int>(blockIdx.y);
    if (le >= e_count) return;
    const int e = e_start + le;
    if (expert_offs != nullptr) {
        const int prev = (e > 0) ? __ldg(expert_offs + e - 1) : 0;
        if (__ldg(expert_offs + e) == prev) return;
    }

    const int n_spans = K / SPAN;
    const int g = static_cast<int>(blockIdx.x) / n_spans;
    const int sp = static_cast<int>(blockIdx.x) - g * n_spans;
    if ((g << 4) >= rows) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int r_in = (SPAN == 256) ? (tid >> 3) : (tid >> 2);
    const int ch = (SPAN == 256) ? ((tid >> 2) & 1) : 0;
    const int t = tid & 3;
    const int r = (g << 4) + r_in;

    const size_t slab_bytes = static_cast<size_t>(n_spans) * BLK_BYTES;
    const size_t exp_bytes = static_cast<size_t>(rows >> 4) * slab_bytes;
    const uint8_t* blk = w + static_cast<size_t>(e) * exp_bytes +
                         static_cast<size_t>(g) * slab_bytes +
                         static_cast<size_t>(sp) * BLK_BYTES;

    const uint16_t dh = __ldg(reinterpret_cast<const uint16_t*>(blk + static_cast<size_t>(r_in) * 2u));
    const float d = f16_bits_to_f32(dh);
    const size_t out_ch_base =
        (static_cast<size_t>(le) * static_cast<size_t>(rows) + static_cast<size_t>(r)) * static_cast<size_t>(K) +
        static_cast<size_t>(sp) * static_cast<size_t>(SPAN) +
        static_cast<size_t>(ch) * 128u;

    if (d == 0.0f) {
#pragma unroll
        for (int kg = 0; kg < 4; ++kg) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                ActTraits<OutTag>::store4(out, out_ch_base + static_cast<size_t>(kg * 32 + h * 16 + t * 4),
                                          0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    const uint32_t* rp = reinterpret_cast<const uint32_t*>(
        blk + 32u + static_cast<size_t>(ch) * 640u + static_cast<size_t>(r_in) * 40u);
    uint32_t f[4];
    extract_t_windows(t, rp, f);

#pragma unroll
    for (int kg = 0; kg < 4; ++kg) {
        const uint32_t fw = f[kg];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            uint32_t u0, u1, u2, u3;
            decode_state_u32((fw >> (10 * h)) & 0xFFFFu, u0, u1);
            decode_state_u32((fw >> (10 * h + 5)) & 0xFFFFu, u2, u3);
            const float w0 = d * (static_cast<float>(u0) - AIF25_V3_IH3_BIAS);
            const float w1 = d * (static_cast<float>(u1) - AIF25_V3_IH3_BIAS);
            const float w2 = d * (static_cast<float>(u2) - AIF25_V3_IH3_BIAS);
            const float w3 = d * (static_cast<float>(u3) - AIF25_V3_IH3_BIAS);
            ActTraits<OutTag>::store4(
                out, out_ch_base + static_cast<size_t>(kg * 32 + h * 16 + t * 4), w0, w1, w2, w3);
        }
    }
}

template <typename ActTag>
static int launch_moe_gemv(
    const void* x,
    const void* w,
    const void* ids,
    void* x_rot_f32,
    void* y_out,
    int R,
    int act_div,
    int rows,
    int K,
    int span,
    void* stream_ptr) {
    if (R <= 0 || rows <= 0 || K <= 0) return 0;
    if ((rows & 15) != 0 || (span != 256 && span != 128) || (K % span) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const auto* ids_i32 = reinterpret_cast<const int32_t*>(ids);
    const int n_rot_rows = (act_div > 1) ? (R / act_div) : R;
    const int32_t* rot_ids = (act_div > 1) ? nullptr : ids_i32;

    cudaError_t err = launch_rotate_x<ActTag, ActF32>(x, rot_ids, x_rot_f32, n_rot_rows, K, span, stream);
    if (err != cudaSuccess) return static_cast<int>(err);

    constexpr int WARPS = 4;
    const dim3 grid((rows + WARPS - 1) / WARPS, R, 1);
    const dim3 block(WARPS * 32, 1, 1);
    const auto* xr = reinterpret_cast<const float*>(x_rot_f32);
    const auto* wp = reinterpret_cast<const uint8_t*>(w);
    auto* yp = reinterpret_cast<float*>(y_out);
    if (span == 256) {
        ampint_155_moe_gemv_rot_kernel<WARPS, 256><<<grid, block, 0, stream>>>(
            xr, wp, ids_i32, yp, R, act_div, rows, K);
    } else {
        ampint_155_moe_gemv_rot_kernel<WARPS, 128><<<grid, block, 0, stream>>>(
            xr, wp, ids_i32, yp, R, act_div, rows, K);
    }
    return static_cast<int>(cudaGetLastError());
}

template <typename ActTag>
static int launch_moe_gemv_grouped(
    const void* x,
    const void* w,
    const void* ids,
    const void* perm,
    const void* tile_row0,
    const void* tile_row_end,
    const void* tile_expert,
    void* x_rot_f32,
    void* y_out,
    int R,
    int max_tiles,
    int act_div,
    int rows,
    int K,
    int span,
    void* stream_ptr) {
    if (R <= 0 || max_tiles <= 0 || rows <= 0 || K <= 0) return 0;
    if ((rows & 15) != 0 || (span != 256 && span != 128) || (K % span) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const auto* ids_i32 = reinterpret_cast<const int32_t*>(ids);
    const int n_rot_rows = (act_div > 1) ? (R / act_div) : R;
    const int32_t* rot_ids = (act_div > 1) ? nullptr : ids_i32;

    cudaError_t err = launch_rotate_x<ActTag, ActF32>(x, rot_ids, x_rot_f32, n_rot_rows, K, span, stream);
    if (err != cudaSuccess) return static_cast<int>(err);

    constexpr int WARPS = 4;
    constexpr int BM = 4;
    const dim3 grid((rows + WARPS - 1) / WARPS, max_tiles, 1);
    const dim3 block(WARPS * 32, 1, 1);
    const auto* xr = reinterpret_cast<const float*>(x_rot_f32);
    const auto* wp = reinterpret_cast<const uint8_t*>(w);
    auto* yp = reinterpret_cast<float*>(y_out);
    if (span == 256) {
        ampint_155_moe_gemv_grouped_rot_kernel<WARPS, BM, 256><<<grid, block, 0, stream>>>(
            xr, wp,
            reinterpret_cast<const int32_t*>(perm),
            reinterpret_cast<const int32_t*>(tile_row0),
            reinterpret_cast<const int32_t*>(tile_row_end),
            reinterpret_cast<const int32_t*>(tile_expert),
            yp, max_tiles, act_div, rows, K);
    } else {
        ampint_155_moe_gemv_grouped_rot_kernel<WARPS, BM, 128><<<grid, block, 0, stream>>>(
            xr, wp,
            reinterpret_cast<const int32_t*>(perm),
            reinterpret_cast<const int32_t*>(tile_row0),
            reinterpret_cast<const int32_t*>(tile_row_end),
            reinterpret_cast<const int32_t*>(tile_expert),
            yp, max_tiles, act_div, rows, K);
    }
    return static_cast<int>(cudaGetLastError());
}

template <typename OutTag>
static int launch_moe_dequant(
    const void* w,
    const void* expert_offs,
    void* out,
    int e_start,
    int e_count,
    int rows,
    int K,
    int span,
    void* stream_ptr) {
    if (e_count <= 0 || rows <= 0 || K <= 0) return 0;
    if ((rows & 15) != 0 || (span != 256 && span != 128) || (K % span) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    const int n_slabs = rows >> 4;
    const int n_spans = K / span;
    const dim3 grid(n_slabs * n_spans, e_count, 1);
    const auto* wp = reinterpret_cast<const uint8_t*>(w);
    const auto* offs_i32 = reinterpret_cast<const int32_t*>(expert_offs);
    auto* op = reinterpret_cast<typename ActTraits<OutTag>::Storage*>(out);
    if (span == 256) {
        ampint_155_moe_dequant_rot_kernel<OutTag, 256><<<grid, 128, 0, stream>>>(
            wp, offs_i32, op, e_start, e_count, rows, K);
    } else {
        ampint_155_moe_dequant_rot_kernel<OutTag, 128><<<grid, 64, 0, stream>>>(
            wp, offs_i32, op, e_start, e_count, rows, K);
    }
    return static_cast<int>(cudaGetLastError());
}

} // namespace

extern "C" {

AMPINT_API int ampint_155_rotate_x_bf16_to_bf16(
    const void* x_in, const void* ids_opt, void* x_out, int n_rows, int K, int span, void* stream) {
    return static_cast<int>(launch_rotate_x<ActBF16, ActBF16>(
        x_in, reinterpret_cast<const int32_t*>(ids_opt), x_out, n_rows, K, span,
        reinterpret_cast<cudaStream_t>(stream)));
}

AMPINT_API int ampint_155_rotate_x_f16_to_f16(
    const void* x_in, const void* ids_opt, void* x_out, int n_rows, int K, int span, void* stream) {
    return static_cast<int>(launch_rotate_x<ActF16, ActF16>(
        x_in, reinterpret_cast<const int32_t*>(ids_opt), x_out, n_rows, K, span,
        reinterpret_cast<cudaStream_t>(stream)));
}

AMPINT_API int ampint_155_rotate_x_f32_to_f32(
    const void* x_in, const void* ids_opt, void* x_out, int n_rows, int K, int span, void* stream) {
    return static_cast<int>(launch_rotate_x<ActF32, ActF32>(
        x_in, reinterpret_cast<const int32_t*>(ids_opt), x_out, n_rows, K, span,
        reinterpret_cast<cudaStream_t>(stream)));
}

AMPINT_API int ampint_155_moe_gemv_bf16(
    const void* x, const void* w, const void* ids, void* x_rot_f32, void* y_out,
    int R, int act_div, int rows, int K, int span, void* stream) {
    return launch_moe_gemv<ActBF16>(x, w, ids, x_rot_f32, y_out, R, act_div, rows, K, span, stream);
}

AMPINT_API int ampint_155_moe_gemv_f16(
    const void* x, const void* w, const void* ids, void* x_rot_f32, void* y_out,
    int R, int act_div, int rows, int K, int span, void* stream) {
    return launch_moe_gemv<ActF16>(x, w, ids, x_rot_f32, y_out, R, act_div, rows, K, span, stream);
}

AMPINT_API int ampint_155_moe_gemv_f32(
    const void* x, const void* w, const void* ids, void* x_rot_f32, void* y_out,
    int R, int act_div, int rows, int K, int span, void* stream) {
    return launch_moe_gemv<ActF32>(x, w, ids, x_rot_f32, y_out, R, act_div, rows, K, span, stream);
}

AMPINT_API int ampint_155_moe_gemv_grouped_bf16(
    const void* x, const void* w, const void* ids,
    const void* perm, const void* tile_row0, const void* tile_row_end, const void* tile_expert,
    void* x_rot_f32, void* y_out,
    int R, int max_tiles, int act_div, int rows, int K, int span, void* stream) {
    return launch_moe_gemv_grouped<ActBF16>(
        x, w, ids, perm, tile_row0, tile_row_end, tile_expert, x_rot_f32, y_out,
        R, max_tiles, act_div, rows, K, span, stream);
}

AMPINT_API int ampint_155_moe_gemv_grouped_f16(
    const void* x, const void* w, const void* ids,
    const void* perm, const void* tile_row0, const void* tile_row_end, const void* tile_expert,
    void* x_rot_f32, void* y_out,
    int R, int max_tiles, int act_div, int rows, int K, int span, void* stream) {
    return launch_moe_gemv_grouped<ActF16>(
        x, w, ids, perm, tile_row0, tile_row_end, tile_expert, x_rot_f32, y_out,
        R, max_tiles, act_div, rows, K, span, stream);
}

AMPINT_API int ampint_155_moe_gemv_grouped_f32(
    const void* x, const void* w, const void* ids,
    const void* perm, const void* tile_row0, const void* tile_row_end, const void* tile_expert,
    void* x_rot_f32, void* y_out,
    int R, int max_tiles, int act_div, int rows, int K, int span, void* stream) {
    return launch_moe_gemv_grouped<ActF32>(
        x, w, ids, perm, tile_row0, tile_row_end, tile_expert, x_rot_f32, y_out,
        R, max_tiles, act_div, rows, K, span, stream);
}

AMPINT_API int ampint_155_moe_dequant_bf16(
    const void* w, const void* expert_offs, void* out,
    int e_start, int e_count, int rows, int K, int span, void* stream) {
    return launch_moe_dequant<ActBF16>(w, expert_offs, out, e_start, e_count, rows, K, span, stream);
}

AMPINT_API int ampint_155_moe_dequant_f16(
    const void* w, const void* expert_offs, void* out,
    int e_start, int e_count, int rows, int K, int span, void* stream) {
    return launch_moe_dequant<ActF16>(w, expert_offs, out, e_start, e_count, rows, K, span, stream);
}

AMPINT_API int ampint_155_moe_dequant_f32(
    const void* w, const void* expert_offs, void* out,
    int e_start, int e_count, int rows, int K, int span, void* stream) {
    return launch_moe_dequant<ActF32>(w, expert_offs, out, e_start, e_count, rows, K, span, stream);
}

} // extern "C"

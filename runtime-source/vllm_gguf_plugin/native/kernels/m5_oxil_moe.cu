// SPDX-License-Identifier: Apache-2.0
// Native CUDA kernels for Mistral 5 OXIL checkpoints:
//   - OCP MXFP8 (FP8 E4M3FN + UE8M0 block-32) trunk linear dequant & decode GEMV
//   - OXIL-Q3 (3-bit LSB-first affine, group_size=64, BF16/F16 scales+biases) MoE GEMV & dequant
//   - OXIL-FITQ v1.0 / oQh v2 (all 8 trellis codes t1p5, t2..t6, Sylvester FWHT + signs) MoE GEMV & dequant
//
// Self-contained C++17 / extern "C" ABI (zero PyTorch header dependency), portable sm_75..sm_121.
// FITQ v1.0 trellis math & repacked column-group tile layout follow https://github.com/zach0028/oxil
// (Apache-2.0) and FITQ Specification v1.0 §6-§7.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <math.h>

#ifdef _WIN32
#define OXIL_API __declspec(dllexport)
#else
#define OXIL_API
#endif

namespace {

// ====================================================================================================
// Common scalar / vector conversion and warp reduction helpers (sm_75..sm_121 safe)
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

__device__ __forceinline__ uint16_t f32_to_f16_bits(float f) {
    __half v = __float2half_rn(f);
    return *reinterpret_cast<const uint16_t*>(&v);
}

struct ActBF16 {};
struct ActF16 {};
struct ActF32 {};

template <typename Tag>
struct ActTraits;

template <>
struct ActTraits<ActBF16> {
    using Storage = uint16_t;
    __device__ __forceinline__ static float load1(const Storage* p, size_t idx) {
        return bf16_bits_to_f32(__ldg(p + idx));
    }
    __device__ __forceinline__ static void load4(const Storage* p, size_t idx, float (&v)[4]) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(p + idx));
        v[0] = bf16_bits_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu));
        v[1] = bf16_bits_to_f32(static_cast<uint16_t>(raw.x >> 16u));
        v[2] = bf16_bits_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu));
        v[3] = bf16_bits_to_f32(static_cast<uint16_t>(raw.y >> 16u));
    }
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
    __device__ __forceinline__ static void store1(Storage* p, size_t idx, float f) {
        p[idx] = f32_to_bf16_bits(f);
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
    __device__ __forceinline__ static float load1(const Storage* p, size_t idx) {
        return f16_bits_to_f32(__ldg(p + idx));
    }
    __device__ __forceinline__ static void load4(const Storage* p, size_t idx, float (&v)[4]) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(p + idx));
        const __half2* h = reinterpret_cast<const __half2*>(&raw);
        float2 f0 = __half22float2(h[0]);
        float2 f1 = __half22float2(h[1]);
        v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
    }
    __device__ __forceinline__ static void load8(const Storage* p, size_t idx, float (&v)[8]) {
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(p + idx));
        const __half2* h = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 f = __half22float2(h[i]);
            v[2 * i] = f.x;
            v[2 * i + 1] = f.y;
        }
    }
    __device__ __forceinline__ static void store1(Storage* p, size_t idx, float f) {
        p[idx] = f32_to_f16_bits(f);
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
    __device__ __forceinline__ static float load1(const Storage* p, size_t idx) {
        return __ldg(p + idx);
    }
    __device__ __forceinline__ static void load4(const Storage* p, size_t idx, float (&v)[4]) {
        const float4 f = __ldg(reinterpret_cast<const float4*>(p + idx));
        v[0] = f.x; v[1] = f.y; v[2] = f.z; v[3] = f.w;
    }
    __device__ __forceinline__ static void load8(const Storage* p, size_t idx, float (&v)[8]) {
        const float4 f0 = __ldg(reinterpret_cast<const float4*>(p + idx));
        const float4 f1 = __ldg(reinterpret_cast<const float4*>(p + idx + 4u));
        v[0] = f0.x; v[1] = f0.y; v[2] = f0.z; v[3] = f0.w;
        v[4] = f1.x; v[5] = f1.y; v[6] = f1.z; v[7] = f1.w;
    }
    __device__ __forceinline__ static void store1(Storage* p, size_t idx, float f) {
        p[idx] = f;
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

// ====================================================================================================
// Section 1: OCP MXFP8 (FP8 E4M3FN + UE8M0 per 32 elements)
// ====================================================================================================

__device__ __forceinline__ float ue8m0_to_f32(uint8_t e) {
    // Matches OXIL & OCP MXFP8: e=0 or 255 -> 0.0f; e in 1..254 -> 2^(e - 127).
    return (e == 0u || e == 255u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e) << 23u);
}

__device__ __forceinline__ float fp8_e4m3fn_to_f32(uint8_t b) {
    // Branchless OCP FP8 E4M3FN (1 sign, 4 exp bias 7, 3 mant; 0x7F/0xFF -> 0.0f guard).
    const uint32_t u = static_cast<uint32_t>(b);
    const uint32_t s = (u & 0x80u) << 24u;
    const uint32_t em = u & 0x7Fu;
    if (em == 0x7Fu) return 0.0f;
    if (em < 8u) {
        const float mag = static_cast<float>(em) * (1.0f / 512.0f);
        return (s != 0u) ? -mag : mag;
    }
    return __uint_as_float(s | ((em + 960u) << 20u));
}

template <typename OutTag>
__global__ void mxfp8_dequant_kernel(
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scale,
    typename ActTraits<OutTag>::Storage* __restrict__ out,
    int rows,
    int cols) {
    const int n_vec8 = cols >> 3;
    const size_t total_v8 = static_cast<size_t>(rows) * static_cast<size_t>(n_vec8);
    const size_t idx = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    if (idx >= total_v8) return;

    const size_t r = idx / static_cast<size_t>(n_vec8);
    const size_t c8 = idx - r * static_cast<size_t>(n_vec8);
    const size_t blk = c8 >> 2u;  // 4 groups of 8 = 32 elements per UE8M0 scale
    const size_t n_blks = static_cast<size_t>(cols >> 5);

    const float sc = ue8m0_to_f32(__ldg(scale + r * n_blks + blk));
    const uint2 packed = __ldg(reinterpret_cast<const uint2*>(w + idx * 8u));
    float vals[8];
    vals[0] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(packed.x & 0xFFu)) * sc;
    vals[1] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed.x >> 8u) & 0xFFu)) * sc;
    vals[2] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed.x >> 16u) & 0xFFu)) * sc;
    vals[3] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed.x >> 24u) & 0xFFu)) * sc;
    vals[4] = fp8_e4m3fn_to_f32(static_cast<uint8_t>(packed.y & 0xFFu)) * sc;
    vals[5] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed.y >> 8u) & 0xFFu)) * sc;
    vals[6] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed.y >> 16u) & 0xFFu)) * sc;
    vals[7] = fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed.y >> 24u) & 0xFFu)) * sc;
    ActTraits<OutTag>::store8(out, idx * 8u, vals);
}

template <typename ActTag, typename OutTag, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
mxfp8_gemv_kernel(
    const typename ActTraits<ActTag>::Storage* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scale,
    typename ActTraits<OutTag>::Storage* __restrict__ out,
    int M,
    int rows,
    int cols) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * WARPS + warp;
    const int m = blockIdx.y;
    if (r >= rows || m >= M) return;

    const int n_vec8 = cols >> 3;
    const int n_blks = cols >> 5;
    const uint8_t* w_row = w + static_cast<size_t>(r) * static_cast<size_t>(cols);
    const uint8_t* s_row = scale + static_cast<size_t>(r) * static_cast<size_t>(n_blks);
    const typename ActTraits<ActTag>::Storage* x_row =
        x + static_cast<size_t>(m) * static_cast<size_t>(cols);

    float acc = 0.0f;
    for (int i8 = lane; i8 < n_vec8; i8 += 32) {
        const float sc = ue8m0_to_f32(__ldg(s_row + (i8 >> 2)));
        const uint2 packed = __ldg(reinterpret_cast<const uint2*>(w_row + static_cast<size_t>(i8) * 8u));
        float xv[8];
        ActTraits<ActTag>::load8(x_row, static_cast<size_t>(i8) * 8u, xv);
        float bsum = 0.0f;
        bsum = fmaf(fp8_e4m3fn_to_f32(static_cast<uint8_t>(packed.x & 0xFFu)), xv[0], bsum);
        bsum = fmaf(fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed.x >> 8u) & 0xFFu)), xv[1], bsum);
        bsum = fmaf(fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed.x >> 16u) & 0xFFu)), xv[2], bsum);
        bsum = fmaf(fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed.x >> 24u) & 0xFFu)), xv[3], bsum);
        bsum = fmaf(fp8_e4m3fn_to_f32(static_cast<uint8_t>(packed.y & 0xFFu)), xv[4], bsum);
        bsum = fmaf(fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed.y >> 8u) & 0xFFu)), xv[5], bsum);
        bsum = fmaf(fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed.y >> 16u) & 0xFFu)), xv[6], bsum);
        bsum = fmaf(fp8_e4m3fn_to_f32(static_cast<uint8_t>((packed.y >> 24u) & 0xFFu)), xv[7], bsum);
        acc = fmaf(bsum, sc, acc);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        ActTraits<OutTag>::store1(out, static_cast<size_t>(m) * static_cast<size_t>(rows) + static_cast<size_t>(r), acc);
    }
}

// ====================================================================================================
// Section 2: OXIL-Q3 3-bit LSB-first affine MoE kernels (group_size=64 default, BF16/F16 scales+biases)
// Layout per expert:
//   qweight: U8   [E, rows, cols * 3 / 8]  (3 bytes per 8 weights, LSB-first: q[j] = (u24 >> (3*j)) & 7)
//   scales:  BF16/F16 [E, rows, cols / group_size]
//   biases:  BF16/F16 [E, rows, cols / group_size]
//   w = float(q) * scale + bias
// ====================================================================================================

__device__ __forceinline__ float load_sb(const uint16_t* p, size_t idx, int sb_is_f16) {
    const uint16_t raw = __ldg(p + idx);
    return sb_is_f16 ? f16_bits_to_f32(raw) : bf16_bits_to_f32(raw);
}

template <typename ActTag, int WARPS>
__global__ void __launch_bounds__(WARPS * 32)
oxil_q3_moe_gemv_kernel(
    const typename ActTraits<ActTag>::Storage* __restrict__ x,
    const uint8_t* __restrict__ qweight,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ biases,
    const int32_t* __restrict__ ids,
    float* __restrict__ y_out,
    int R,
    int act_div,
    int rows,
    int cols,
    int group_size,
    int sb_is_f16) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.x * WARPS + warp;
    const int route = blockIdx.y;
    if (r >= rows || route >= R) return;

    const int32_t e = __ldg(ids + route);
    if (e < 0) {
        if (lane == 0) {
            y_out[static_cast<size_t>(route) * static_cast<size_t>(rows) + static_cast<size_t>(r)] = 0.0f;
        }
        return;
    }

    const int n_triplets = cols >> 3;
    const int n_groups = cols / group_size;
    const int triplets_per_group = group_size >> 3;
    const size_t row_bytes = static_cast<size_t>(n_triplets) * 3u;
    const size_t exp_q_off =
        (static_cast<size_t>(e) * static_cast<size_t>(rows) + static_cast<size_t>(r)) * row_bytes;
    const size_t exp_sb_off =
        (static_cast<size_t>(e) * static_cast<size_t>(rows) + static_cast<size_t>(r)) *
        static_cast<size_t>(n_groups);

    const uint8_t* qr = qweight + exp_q_off;
    const uint16_t* sr = scales + exp_sb_off;
    const uint16_t* br = biases + exp_sb_off;

    const int x_row_idx = (act_div > 1) ? (route / act_div) : route;
    const typename ActTraits<ActTag>::Storage* xr =
        x + static_cast<size_t>(x_row_idx) * static_cast<size_t>(cols);

    float acc = 0.0f;
    for (int i8 = lane; i8 < n_triplets; i8 += 32) {
        const uint8_t* p = qr + static_cast<size_t>(i8) * 3u;
        const uint32_t u24 = static_cast<uint32_t>(__ldg(p)) |
                             (static_cast<uint32_t>(__ldg(p + 1)) << 8u) |
                             (static_cast<uint32_t>(__ldg(p + 2)) << 16u);
        const int g = i8 / triplets_per_group;
        const float sc = load_sb(sr, static_cast<size_t>(g), sb_is_f16);
        const float bi = load_sb(br, static_cast<size_t>(g), sb_is_f16);

        float xv[8];
        ActTraits<ActTag>::load8(xr, static_cast<size_t>(i8) * 8u, xv);

        float sqx = 0.0f;
        float sx = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float qv = static_cast<float>((u24 >> (j * 3)) & 7u);
            sqx = fmaf(qv, xv[j], sqx);
            sx += xv[j];
        }
        acc += fmaf(sqx, sc, sx * bi);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        y_out[static_cast<size_t>(route) * static_cast<size_t>(rows) + static_cast<size_t>(r)] = acc;
    }
}

template <typename OutTag>
__global__ void oxil_q3_moe_dequant_kernel(
    const uint8_t* __restrict__ qweight,
    const uint16_t* __restrict__ scales,
    const uint16_t* __restrict__ biases,
    const int32_t* __restrict__ expert_ids,
    typename ActTraits<OutTag>::Storage* __restrict__ out,
    int n_active,
    int rows,
    int cols,
    int group_size,
    int sb_is_f16) {
    const int a = blockIdx.y;
    if (a >= n_active) return;
    const int n_triplets = cols >> 3;
    const size_t total_t = static_cast<size_t>(rows) * static_cast<size_t>(n_triplets);
    const size_t tid = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(blockDim.x) +
                       static_cast<size_t>(threadIdx.x);
    if (tid >= total_t) return;

    const size_t r = tid / static_cast<size_t>(n_triplets);
    const size_t i8 = tid - r * static_cast<size_t>(n_triplets);
    const size_t dst_idx = (static_cast<size_t>(a) * static_cast<size_t>(rows) + r) *
                               static_cast<size_t>(cols) +
                           i8 * 8u;

    const int32_t e = __ldg(expert_ids + a);
    if (e < 0) {
        float zeros[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        ActTraits<OutTag>::store8(out, dst_idx, zeros);
        return;
    }

    const int n_groups = cols / group_size;
    const int triplets_per_group = group_size >> 3;
    const size_t row_bytes = static_cast<size_t>(n_triplets) * 3u;
    const uint8_t* p = qweight +
                       (static_cast<size_t>(e) * static_cast<size_t>(rows) + r) * row_bytes +
                       i8 * 3u;
    const uint32_t u24 = static_cast<uint32_t>(__ldg(p)) |
                         (static_cast<uint32_t>(__ldg(p + 1)) << 8u) |
                         (static_cast<uint32_t>(__ldg(p + 2)) << 16u);
    const size_t sb_idx = (static_cast<size_t>(e) * static_cast<size_t>(rows) + r) *
                              static_cast<size_t>(n_groups) +
                          (i8 / static_cast<size_t>(triplets_per_group));
    const float sc = load_sb(scales, sb_idx, sb_is_f16);
    const float bi = load_sb(biases, sb_idx, sb_is_f16);

    float vals[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const float qv = static_cast<float>((u24 >> (j * 3)) & 7u);
        vals[j] = fmaf(qv, sc, bi);
    }
    ActTraits<OutTag>::store8(out, dst_idx, vals);
}

// ====================================================================================================
// Section 3: OXIL FITQ v1.0 / oQh v2 Trellis MoE Kernels
// Code IDs: 0=t2(16w), 1=t2p5(20w), 2=t3(24w), 3=t3p5(28w), 4=t4(32w), 5=t5(40w), 6=t6(48w), 7=t1p5(12w)
// Words layout: oQh v2 pre-repacked column-group tile order (matching fitq::code::repack_tile_words).
// ====================================================================================================

__device__ __constant__ uint32_t FITQ_SYAV_K[4] = {
    0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu
};
__device__ __constant__ uint32_t FITQ_STEP_K0[4] = {
    0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u
};
__device__ __constant__ uint32_t FITQ_STEP_K1[4] = {
    0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u
};

template <int CODE>
__device__ __forceinline__ constexpr int fitq_tile_words() {
    if constexpr (CODE == 0) return 16;
    else if constexpr (CODE == 1) return 20;
    else if constexpr (CODE == 2) return 24;
    else if constexpr (CODE == 3) return 28;
    else if constexpr (CODE == 4) return 32;
    else if constexpr (CODE == 5) return 40;
    else if constexpr (CODE == 6) return 48;
    else return 12;  // CODE == 7 (t1p5)
}

__device__ __forceinline__ int fitq_tile_words_dyn(int code) {
    constexpr int tbl[8] = {16, 20, 24, 28, 32, 40, 48, 12};
    return tbl[code & 7];
}

template <int CODE>
__device__ __forceinline__ constexpr float fitq_centre_f32() {
    if constexpr (CODE <= 2 || CODE == 7) return 126.35546875f;  // 32347 / 256 exact
    else if constexpr (CODE == 3) return 21.0f;
    else if constexpr (CODE == 4) return 28.5f;
    else if constexpr (CODE == 5) return 114.5f;
    else return 112.5f;
}

struct FitqGroupWords {
    uint32_t c[7];
    uint32_t f[8];
};

// Loads coarse + fine words for quad group g (0..3) of tile tc (0..gw-1) from coalesced column-group grp_u4.
template <int CODE>
__device__ __forceinline__ void fitq_load_group_words(
    const uint4* __restrict__ grp_u4, uint32_t gw, uint32_t tc, uint32_t g, FitqGroupWords& w) {
    if constexpr (CODE == 7) {
        // t1p5 (W=12): 3 uint4 planes hold coarse[0..11]
        if (g == 0u) {
            const uint4 c0 = __ldg(grp_u4 + 0u * static_cast<size_t>(gw) + tc);
            const uint32_t* c2p = reinterpret_cast<const uint32_t*>(
                grp_u4 + 2u * static_cast<size_t>(gw) + tc);
            w.c[0] = __ldg(c2p + 3); w.c[1] = c0.x; w.c[2] = c0.y; w.c[3] = c0.z;
        } else if (g == 1u) {
            const uint4 c0 = __ldg(grp_u4 + 0u * static_cast<size_t>(gw) + tc);
            const uint4 c1 = __ldg(grp_u4 + 1u * static_cast<size_t>(gw) + tc);
            w.c[0] = c0.z; w.c[1] = c0.w; w.c[2] = c1.x; w.c[3] = c1.y;
        } else if (g == 2u) {
            const uint4 c1 = __ldg(grp_u4 + 1u * static_cast<size_t>(gw) + tc);
            const uint4 c2 = __ldg(grp_u4 + 2u * static_cast<size_t>(gw) + tc);
            w.c[0] = c1.y; w.c[1] = c1.z; w.c[2] = c1.w; w.c[3] = c2.x;
        } else {
            const uint4 c2 = __ldg(grp_u4 + 2u * static_cast<size_t>(gw) + tc);
            w.c[0] = c2.x; w.c[1] = c2.y; w.c[2] = c2.z; w.c[3] = c2.w;
        }
        return;
    }
    const uint4 lead = __ldg(grp_u4 + static_cast<size_t>(g) * static_cast<size_t>(gw) + tc);
    if constexpr (CODE == 0) {
        // t2 (W=16)
        const uint32_t prev_g = (g + 3u) & 3u;
        const uint32_t* prev_p = reinterpret_cast<const uint32_t*>(
            grp_u4 + static_cast<size_t>(prev_g) * static_cast<size_t>(gw) + tc);
        w.c[0] = __ldg(prev_p + 3);
        w.c[1] = lead.x; w.c[2] = lead.y; w.c[3] = lead.z; w.c[4] = lead.w;
    } else if constexpr (CODE == 1) {
        // t2p5 (W=20): qg 4 holds (w[4], w[9], w[14], w[19])
        const uint4 e4 = __ldg(grp_u4 + 4u * static_cast<size_t>(gw) + tc);
        const uint32_t prev = (g == 0u) ? e4.w : ((g == 1u) ? e4.x : ((g == 2u) ? e4.y : e4.z));
        const uint32_t cur5 = (g == 0u) ? e4.x : ((g == 1u) ? e4.y : ((g == 2u) ? e4.z : e4.w));
        w.c[0] = prev;
        w.c[1] = lead.x; w.c[2] = lead.y; w.c[3] = lead.z; w.c[4] = lead.w; w.c[5] = cur5;
    } else if constexpr (CODE == 2) {
        // t3 (W=24)
        const uint4 e_cur = __ldg(grp_u4 + static_cast<size_t>(4u + (g >> 1u)) * static_cast<size_t>(gw) + tc);
        const uint4 e_prv = __ldg(grp_u4 + static_cast<size_t>(4u + (((g + 3u) & 3u) >> 1u)) * static_cast<size_t>(gw) + tc);
        w.c[0] = ((g & 1u) == 0u) ? e_prv.w : e_prv.y;
        w.c[1] = lead.x; w.c[2] = lead.y; w.c[3] = lead.z; w.c[4] = lead.w;
        w.c[5] = ((g & 1u) == 0u) ? e_cur.x : e_cur.z;
        w.c[6] = ((g & 1u) == 0u) ? e_cur.y : e_cur.w;
    } else if constexpr (CODE == 3) {
        // t3p5 (W=28): lead = fine[4g..+3]; qg 4..6 hold coarse[0..11]
        w.f[0] = lead.x; w.f[1] = lead.y; w.f[2] = lead.z; w.f[3] = lead.w;
        if (g == 0u) {
            const uint4 c0 = __ldg(grp_u4 + 4u * static_cast<size_t>(gw) + tc);
            const uint32_t* c2p = reinterpret_cast<const uint32_t*>(
                grp_u4 + 6u * static_cast<size_t>(gw) + tc);
            w.c[0] = __ldg(c2p + 3); w.c[1] = c0.x; w.c[2] = c0.y; w.c[3] = c0.z;
        } else if (g == 1u) {
            const uint4 c0 = __ldg(grp_u4 + 4u * static_cast<size_t>(gw) + tc);
            const uint4 c1 = __ldg(grp_u4 + 5u * static_cast<size_t>(gw) + tc);
            w.c[0] = c0.z; w.c[1] = c0.w; w.c[2] = c1.x; w.c[3] = c1.y;
        } else if (g == 2u) {
            const uint4 c1 = __ldg(grp_u4 + 5u * static_cast<size_t>(gw) + tc);
            const uint4 c2 = __ldg(grp_u4 + 6u * static_cast<size_t>(gw) + tc);
            w.c[0] = c1.y; w.c[1] = c1.z; w.c[2] = c1.w; w.c[3] = c2.x;
        } else {
            const uint4 c2 = __ldg(grp_u4 + 6u * static_cast<size_t>(gw) + tc);
            w.c[0] = c2.x; w.c[1] = c2.y; w.c[2] = c2.z; w.c[3] = c2.w;
        }
    } else if constexpr (CODE == 4) {
        // t4 (W=32)
        w.f[0] = lead.x; w.f[1] = lead.y; w.f[2] = lead.z; w.f[3] = lead.w;
        const uint4 cg = __ldg(grp_u4 + static_cast<size_t>(4u + g) * static_cast<size_t>(gw) + tc);
        const uint32_t* pr_p = reinterpret_cast<const uint32_t*>(
            grp_u4 + static_cast<size_t>(4u + ((g + 3u) & 3u)) * static_cast<size_t>(gw) + tc);
        w.c[0] = __ldg(pr_p + 3); w.c[1] = cg.x; w.c[2] = cg.y; w.c[3] = cg.z; w.c[4] = cg.w;
    } else if constexpr (CODE == 5) {
        // t5 (W=40)
        w.f[0] = lead.x; w.f[1] = lead.y; w.f[2] = lead.z; w.f[3] = lead.w;
        if (g == 0u) {
            const uint4 a = __ldg(grp_u4 + 4u * static_cast<size_t>(gw) + tc);
            const uint4 b = __ldg(grp_u4 + 5u * static_cast<size_t>(gw) + tc);
            const uint32_t* p9 = reinterpret_cast<const uint32_t*>(
                grp_u4 + 9u * static_cast<size_t>(gw) + tc);
            w.f[4] = a.x; w.f[5] = a.y;
            w.c[0] = __ldg(p9 + 3); w.c[1] = a.z; w.c[2] = a.w; w.c[3] = b.x; w.c[4] = b.y;
        } else if (g == 1u) {
            const uint4 a = __ldg(grp_u4 + 5u * static_cast<size_t>(gw) + tc);
            const uint4 b = __ldg(grp_u4 + 6u * static_cast<size_t>(gw) + tc);
            w.f[4] = a.z; w.f[5] = a.w;
            w.c[0] = a.y; w.c[1] = b.x; w.c[2] = b.y; w.c[3] = b.z; w.c[4] = b.w;
        } else if (g == 2u) {
            const uint4 a = __ldg(grp_u4 + 7u * static_cast<size_t>(gw) + tc);
            const uint4 b = __ldg(grp_u4 + 8u * static_cast<size_t>(gw) + tc);
            const uint32_t* p6 = reinterpret_cast<const uint32_t*>(
                grp_u4 + 6u * static_cast<size_t>(gw) + tc);
            w.f[4] = a.x; w.f[5] = a.y;
            w.c[0] = __ldg(p6 + 3); w.c[1] = a.z; w.c[2] = a.w; w.c[3] = b.x; w.c[4] = b.y;
        } else {
            const uint4 a = __ldg(grp_u4 + 8u * static_cast<size_t>(gw) + tc);
            const uint4 b = __ldg(grp_u4 + 9u * static_cast<size_t>(gw) + tc);
            w.f[4] = a.z; w.f[5] = a.w;
            w.c[0] = a.y; w.c[1] = b.x; w.c[2] = b.y; w.c[3] = b.z; w.c[4] = b.w;
        }
    } else {
        // t6 (W=48)
        const uint4 fhi = __ldg(grp_u4 + static_cast<size_t>(4u + 2u * g) * static_cast<size_t>(gw) + tc);
        const uint4 cg = __ldg(grp_u4 + static_cast<size_t>(5u + 2u * g) * static_cast<size_t>(gw) + tc);
        const uint32_t* pr_p = reinterpret_cast<const uint32_t*>(
            grp_u4 + static_cast<size_t>(5u + 2u * ((g + 3u) & 3u)) * static_cast<size_t>(gw) + tc);
        w.f[0] = lead.x; w.f[1] = lead.y; w.f[2] = lead.z; w.f[3] = lead.w;
        w.f[4] = fhi.x; w.f[5] = fhi.y; w.f[6] = fhi.z; w.f[7] = fhi.w;
        w.c[0] = __ldg(pr_p + 3); w.c[1] = cg.x; w.c[2] = cg.y; w.c[3] = cg.z; w.c[4] = cg.w;
    }
}

// Decodes packed 4-byte step s (0..15) of a quad group into 4 uint8 codes (FITQ §6.2-§6.6).
template <int CODE>
__device__ __forceinline__ uint32_t fitq_step_d(const FitqGroupWords& w, uint32_t s) {
    const uint32_t p = s & 3u;
    if constexpr (CODE == 0) {
        const uint32_t wi = (s + 1u) >> 2u;
        const uint32_t sh = ((s + 1u) & 3u) * 8u;
        const uint32_t win = (sh == 0u) ? w.c[wi] : ((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh)));
        const uint32_t r1 = win * FITQ_SYAV_K[p];
        const uint32_t y = r1 & 0x87878787u;
        return (y + (y << 4u)) + r1;
    } else if constexpr (CODE == 1) {
        const uint32_t bit = 10u * (s + 1u);
        const uint32_t wi = bit >> 5u;
        const uint32_t sh = bit & 31u;
        const uint32_t win = (sh == 0u) ? w.c[wi] : ((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh)));
        const uint32_t r1 = win * FITQ_SYAV_K[p];
        const uint32_t y = r1 & 0x87878787u;
        return (y + (y << 4u)) + r1;
    } else if constexpr (CODE == 2) {
        const uint32_t bit = 12u * (s + 1u);
        const uint32_t wi = bit >> 5u;
        const uint32_t sh = bit & 31u;
        const uint32_t win = (sh == 0u) ? w.c[wi] : ((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh)));
        const uint32_t r1 = win * FITQ_SYAV_K[p];
        const uint32_t y = r1 & 0x87878787u;
        return (y + (y << 4u)) + r1;
    } else if constexpr (CODE == 3) {
        const uint32_t bit = 8u + 6u * (s + 1u);
        const uint32_t wi = bit >> 5u;
        const uint32_t sh = bit & 31u;
        const uint32_t win = (sh <= 8u)
            ? ((w.c[wi] >> (8u - sh)) & 0x00FFFFFFu)
            : (((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh))) >> 8u);
        const uint32_t a = win * FITQ_STEP_K0[p];
        const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu);
        const uint32_t fv = (w.f[s >> 2u] >> (2u * p)) & 0x03030303u;
        return cv + (fv << 2u);
    } else if constexpr (CODE == 4) {
        const uint32_t wi = (s + 1u) >> 2u;
        const uint32_t sh = ((s + 1u) & 3u) * 8u;
        const uint32_t win = (sh == 0u) ? w.c[wi] : ((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh)));
        const uint32_t a = win * FITQ_STEP_K0[p];
        const uint32_t b = win * FITQ_STEP_K1[p];
        const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
        const uint32_t fv = (w.f[s >> 2u] >> (2u * p)) & 0x03030303u;
        return cv + (fv << 2u);
    } else if constexpr (CODE == 5) {
        const uint32_t wi = (s + 1u) >> 2u;
        const uint32_t sh = ((s + 1u) & 3u) * 8u;
        const uint32_t win = (sh == 0u) ? w.c[wi] : ((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh)));
        const uint32_t a = win * FITQ_STEP_K0[p];
        const uint32_t b = win * FITQ_STEP_K1[p];
        const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
        const uint32_t fb = (s < 8u) ? 0u : 3u;
        const uint32_t u0 = w.f[fb], u1 = w.f[fb + 1u], u2 = w.f[fb + 2u];
        const uint32_t m = s & 7u;
        uint32_t fv;
        if (m == 0u) fv = u0 & 0x07070707u;
        else if (m == 1u) fv = (u0 >> 3u) & 0x07070707u;
        else if (m == 2u) fv = u1 & 0x07070707u;
        else if (m == 3u) fv = (u1 >> 3u) & 0x07070707u;
        else if (m == 4u) fv = u2 & 0x07070707u;
        else if (m == 5u) fv = (u2 >> 3u) & 0x07070707u;
        else if (m == 6u) fv = ((u0 >> 6u) & 0x03030303u) | ((u1 >> 4u) & 0x04040404u);
        else fv = ((u1 >> 7u) & 0x01010101u) | ((u2 >> 5u) & 0x06060606u);
        return (cv << 2u) + ((fv << 3u) - fv);
    } else if constexpr (CODE == 7) {
        const uint32_t bit = 8u + 6u * (s + 1u);
        const uint32_t wi = bit >> 5u;
        const uint32_t sh = bit & 31u;
        const uint32_t win = (sh <= 8u)
            ? ((w.c[wi] >> (8u - sh)) & 0x00FFFFFFu)
            : (((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh))) >> 8u);
        const uint32_t r1 = win * FITQ_SYAV_K[p];
        const uint32_t y = r1 & 0x87878787u;
        return (y + (y << 4u)) + r1;
    } else {
        // CODE == 6 (t6)
        const uint32_t wi = (s + 1u) >> 2u;
        const uint32_t sh = ((s + 1u) & 3u) * 8u;
        const uint32_t win = (sh == 0u) ? w.c[wi] : ((w.c[wi] << sh) | (w.c[wi + 1u] >> (32u - sh)));
        const uint32_t a = win * FITQ_STEP_K0[p];
        const uint32_t b = win * FITQ_STEP_K1[p];
        const uint32_t cv = (a & 0x0F0F0F0Fu) + ((a >> 4u) & 0x0F0F0F0Fu) + (b & 0x0F0F0F0Fu);
        const uint32_t fv = (w.f[s >> 1u] >> (4u * (s & 1u))) & 0x0F0F0F0Fu;
        return (cv << 2u) + fv + (fv << 1u);
    }
}

// Applies 4 consecutive LSB-first sign bits starting at bit_base (bit_base % 4 == 0).
// Bit 1 -> negate, bit 0 -> keep (FITQ §5.5).
__device__ __forceinline__ void fitq_apply_sign4(
    const uint32_t* __restrict__ signs, size_t bit_base,
    float& v0, float& v1, float& v2, float& v3) {
    const uint32_t w = __ldg(signs + (bit_base >> 5u));
    const uint32_t sh = static_cast<uint32_t>(bit_base & 31u);
    const uint32_t nib = (w >> sh) & 0xFu;
    if (nib & 1u) v0 = -v0;
    if (nib & 2u) v1 = -v1;
    if (nib & 4u) v2 = -v2;
    if (nib & 8u) v3 = -v3;
}

// Normalized in-register Sylvester FWHT for ROT in {1, 16, 32, 64, 128} (4 floats/lane across 1 warp).
template <int ROT, bool NORMALIZE = true>
__device__ __forceinline__ void fitq_fwht_warp_v4(
    float& v0, float& v1, float& v2, float& v3, uint32_t lane) {
    if constexpr (ROT == 1) {
        return;
    } else {
        const float a0 = v0 + v1, a1 = v0 - v1;
        const float a2 = v2 + v3, a3 = v2 - v3;
        v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
        constexpr uint32_t MAX_S =
            (ROT == 16) ? 2u : ((ROT == 32) ? 4u : ((ROT == 64) ? 8u : 16u));
#pragma unroll
        for (uint32_t s = 1u; s <= MAX_S; s <<= 1u) {
            const float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, static_cast<int>(s));
            const float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, static_cast<int>(s));
            const float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, static_cast<int>(s));
            const float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, static_cast<int>(s));
            const bool hi = (lane & s) != 0u;
            v0 = hi ? (p0 - v0) : (v0 + p0);
            v1 = hi ? (p1 - v1) : (v1 + p1);
            v2 = hi ? (p2 - v2) : (v2 + p2);
            v3 = hi ? (p3 - v3) : (v3 + p3);
        }
        if constexpr (NORMALIZE) {
            constexpr float SC = (ROT == 16) ? 0.25f :
                                 ((ROT == 32) ? 0.17677669529663688f :
                                 ((ROT == 64) ? 0.125f : 0.08838834764831844f));
            v0 *= SC; v1 *= SC; v2 *= SC; v3 *= SC;
        }
    }
}

__device__ __forceinline__ void fitq_fwht_warp_v4_dyn(
    int rot, float& v0, float& v1, float& v2, float& v3, uint32_t lane) {
    if (rot <= 1) return;
    if (rot == 16) { fitq_fwht_warp_v4<16, true>(v0, v1, v2, v3, lane); return; }
    if (rot == 32) { fitq_fwht_warp_v4<32, true>(v0, v1, v2, v3, lane); return; }
    if (rot == 64) { fitq_fwht_warp_v4<64, true>(v0, v1, v2, v3, lane); return; }
    fitq_fwht_warp_v4<128, true>(v0, v1, v2, v3, lane);
}

// Unnormalized in-register Sylvester FWHT for G in {2, 4, 8, 16, 32} (1 value per lane).
__device__ __forceinline__ float fitq_fwht_warp_g(float v, uint32_t g_size, uint32_t lane) {
    for (uint32_t s = 1u; s < g_size; s <<= 1u) {
        const float p = __shfl_xor_sync(0xFFFFFFFFu, v, static_cast<int>(s));
        v = ((lane & s) != 0u) ? (p - v) : (v + p);
    }
    return v;
}

// Input rotation kernel: applies diag(isign) then H_{rot_in} to x -> x_rot.
// 1 block of 256 threads (8 warps) per output row m (m in 0..n_rot_rows-1).
// Supports rot_in in {1, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096}.
template <typename InTag, typename OutTag>
__global__ void __launch_bounds__(256)
oxil_fitq_rotate_in_kernel(
    const typename ActTraits<InTag>::Storage* __restrict__ x,
    const uint32_t* __restrict__ isign,
    const int32_t* __restrict__ ids,
    typename ActTraits<OutTag>::Storage* __restrict__ x_rot,
    int n_rot_rows,
    int act_div,
    int K,
    int rot_in,
    int shared_isign,
    int has_isign) {
    const int m = blockIdx.x;
    if (m >= n_rot_rows) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    int32_t eid = 0;
    if (shared_isign == 0 && has_isign != 0 && rot_in > 1) {
        eid = __ldg(ids + m);
        if (eid < 0) {
            typename ActTraits<OutTag>::Storage* dst =
                x_rot + static_cast<size_t>(m) * static_cast<size_t>(K);
            for (int c = static_cast<int>(tid); c < K; c += 256) {
                ActTraits<OutTag>::store1(dst, static_cast<size_t>(c), 0.0f);
            }
            return;
        }
    }

    const int src_row = (act_div > 1) ? (m / act_div) : m;
    const typename ActTraits<InTag>::Storage* x_row =
        x + static_cast<size_t>(src_row) * static_cast<size_t>(K);
    typename ActTraits<OutTag>::Storage* out_row =
        x_rot + static_cast<size_t>(m) * static_cast<size_t>(K);

    const bool use_sign = (has_isign != 0) && (rot_in > 1);
    const size_t isign_words_per_exp = static_cast<size_t>((K + 31) >> 5);
    const uint32_t* sig_row = use_sign
        ? (isign + (shared_isign != 0 ? 0u : static_cast<size_t>(eid) * isign_words_per_exp))
        : nullptr;

    if (rot_in <= 1) {
        for (int c = static_cast<int>(tid); c < K; c += 256) {
            ActTraits<OutTag>::store1(out_row, static_cast<size_t>(c), ActTraits<InTag>::load1(x_row, static_cast<size_t>(c)));
        }
        return;
    }

    if (rot_in <= 128) {
        for (uint32_t chunk = warp * 128u; chunk < static_cast<uint32_t>(K); chunk += 1024u) {
            const uint32_t c_base = chunk + lane * 4u;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (c_base < static_cast<uint32_t>(K)) {
                float tmp[4];
                ActTraits<InTag>::load4(x_row, static_cast<size_t>(c_base), tmp);
                v0 = tmp[0]; v1 = tmp[1]; v2 = tmp[2]; v3 = tmp[3];
                if (use_sign) {
                    fitq_apply_sign4(sig_row, static_cast<size_t>(c_base), v0, v1, v2, v3);
                }
            }
            fitq_fwht_warp_v4_dyn(rot_in, v0, v1, v2, v3, lane);
            if (c_base < static_cast<uint32_t>(K)) {
                ActTraits<OutTag>::store4(out_row, static_cast<size_t>(c_base), v0, v1, v2, v3);
            }
        }
        return;
    }

    // rot_in in {256, 512, 1024, 2048, 4096}: 2-stage bank-conflict-free shared-memory FWHT.
    // Max smem = 32 * 129 * 4 = 16,512 bytes (fits in default 48 KB static smem on all GPUs).
    __shared__ float smem[32 * 129];
    const uint32_t G = static_cast<uint32_t>(rot_in) >> 7u;  // 2..32
    const float inv_sqrt = rsqrtf(static_cast<float>(rot_in));
    const uint32_t subs_per_warp = 32u / G;
    const uint32_t sub_in_warp = lane / G;
    const uint32_t k_idx = lane & (G - 1u);
    const uint32_t n_blocks = static_cast<uint32_t>(K) / static_cast<uint32_t>(rot_in);

    for (uint32_t blk = 0u; blk < n_blocks; ++blk) {
        const uint32_t blk_off = blk * static_cast<uint32_t>(rot_in);
        for (uint32_t g_idx = warp; g_idx < G; g_idx += 8u) {
            const uint32_t col_base = blk_off + g_idx * 128u + lane * 4u;
            float tmp[4];
            ActTraits<InTag>::load4(x_row, static_cast<size_t>(col_base), tmp);
            float v0 = tmp[0], v1 = tmp[1], v2 = tmp[2], v3 = tmp[3];
            if (use_sign) {
                fitq_apply_sign4(sig_row, static_cast<size_t>(col_base), v0, v1, v2, v3);
            }
            fitq_fwht_warp_v4<128, false>(v0, v1, v2, v3, lane);
            const uint32_t s_off = g_idx * 129u + lane * 4u;
            smem[s_off] = v0;
            smem[s_off + 1u] = v1;
            smem[s_off + 2u] = v2;
            smem[s_off + 3u] = v3;
        }
        __syncthreads();

        for (uint32_t sub_base = warp * subs_per_warp; sub_base < 128u; sub_base += 8u * subs_per_warp) {
            const uint32_t sub = sub_base + sub_in_warp;
            float v = smem[k_idx * 129u + sub];
            v = fitq_fwht_warp_g(v, G, lane) * inv_sqrt;
            smem[k_idx * 129u + sub] = v;
        }
        __syncthreads();

        for (uint32_t i = tid * 4u; i < static_cast<uint32_t>(rot_in); i += 1024u) {
            const uint32_t k_slice = i >> 7u;
            const uint32_t sub = i & 127u;
            const uint32_t s_off = k_slice * 129u + sub;
            ActTraits<OutTag>::store4(
                out_row, static_cast<size_t>(blk_off + i),
                smem[s_off], smem[s_off + 1u], smem[s_off + 2u], smem[s_off + 3u]);
        }
        if (blk + 1u < n_blocks) {
            __syncthreads();
        }
    }
}

// Output rotation kernel (used after prefill GEMM): applies H_{rot_out} then diag(osign) to FP32 [R, rows].
// Grid: (ceil(rows / 128), R, 1), Block: (32, 1, 1) — 1 warp handles 128 output rows (4/lane).
__global__ void __launch_bounds__(32)
oxil_fitq_rotate_out_f32_kernel(
    const float* __restrict__ y_in,
    const uint32_t* __restrict__ osign,
    const int32_t* __restrict__ ids,
    float* __restrict__ y_out,
    int R,
    int rows,
    int rot_out,
    int has_osign) {
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x);
    const uint32_t blk = static_cast<uint32_t>(blockIdx.x);
    const int route = static_cast<int>(blockIdx.y);
    if (route >= R) return;

    const uint32_t col_base = blk * 128u + lane * 4u;
    const size_t row_off = static_cast<size_t>(route) * static_cast<size_t>(rows);
    const int32_t e = __ldg(ids + route);
    if (e < 0) {
        if (col_base + 3u < static_cast<uint32_t>(rows)) {
            *reinterpret_cast<float4*>(y_out + row_off + col_base) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        } else {
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (col_base + j < static_cast<uint32_t>(rows)) {
                    y_out[row_off + col_base + j] = 0.0f;
                }
            }
        }
        return;
    }

    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    if (col_base + 3u < static_cast<uint32_t>(rows)) {
        const float4 f = __ldg(reinterpret_cast<const float4*>(y_in + row_off + col_base));
        v0 = f.x; v1 = f.y; v2 = f.z; v3 = f.w;
    } else {
        if (col_base < static_cast<uint32_t>(rows)) v0 = __ldg(y_in + row_off + col_base);
        if (col_base + 1u < static_cast<uint32_t>(rows)) v1 = __ldg(y_in + row_off + col_base + 1u);
        if (col_base + 2u < static_cast<uint32_t>(rows)) v2 = __ldg(y_in + row_off + col_base + 2u);
    }

    fitq_fwht_warp_v4_dyn(rot_out, v0, v1, v2, v3, lane);

    if (has_osign != 0 && rot_out > 1 && col_base < static_cast<uint32_t>(rows)) {
        const size_t os_words = static_cast<size_t>((rows + 31) >> 5);
        const uint32_t* os_exp = osign + static_cast<size_t>(e) * os_words;
        fitq_apply_sign4(os_exp, static_cast<size_t>(col_base), v0, v1, v2, v3);
    }

    if (col_base + 3u < static_cast<uint32_t>(rows)) {
        *reinterpret_cast<float4*>(y_out + row_off + col_base) = make_float4(v0, v1, v2, v3);
    } else {
        if (col_base < static_cast<uint32_t>(rows)) y_out[row_off + col_base] = v0;
        if (col_base + 1u < static_cast<uint32_t>(rows)) y_out[row_off + col_base + 1u] = v1;
        if (col_base + 2u < static_cast<uint32_t>(rows)) y_out[row_off + col_base + 2u] = v2;
    }
}

// Single quad-group (4 rows) trellis dot product against FP32 x_rot across all k_tiles.
template <int CODE>
__device__ __forceinline__ void fitq_qg_dot_f32(
    const uint32_t* __restrict__ w_exp,
    uint32_t tr,
    uint32_t g,
    uint32_t k_tiles,
    uint32_t n_col_groups,
    const float4* __restrict__ x_row_f4,
    uint32_t lane,
    const float* __restrict__ rs_row,
    float* smem,
    uint32_t loc_base) {
    constexpr uint32_t W = static_cast<uint32_t>(fitq_tile_words<CODE>());
    constexpr float CENTRE = fitq_centre_f32<CODE>();
    const size_t tr_base = static_cast<size_t>(tr) * static_cast<size_t>(k_tiles) * static_cast<size_t>(W);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t cg = 0u; cg < n_col_groups; ++cg) {
        const uint32_t tile_off = cg << 5u;
        const uint32_t gw = (k_tiles - tile_off < 32u) ? (k_tiles - tile_off) : 32u;
        if (lane < gw) {
            const uint4* grp_u4 =
                reinterpret_cast<const uint4*>(w_exp + tr_base + static_cast<size_t>(tile_off) * static_cast<size_t>(W));
            FitqGroupWords fw;
            fitq_load_group_words<CODE>(grp_u4, gw, lane, g, fw);
            const size_t base_v4 = static_cast<size_t>(tile_off + lane) * 4u;
#pragma unroll
            for (uint32_t cq = 0u; cq < 4u; ++cq) {
                const float4 xv = __ldg(x_row_f4 + base_v4 + static_cast<size_t>(cq));
                uint32_t d;
                d = fitq_step_d<CODE>(fw, cq);
                a0 = fmaf(static_cast<float>(d & 0xFFu) - CENTRE, xv.x, a0);
                a0 = fmaf(static_cast<float>((d >> 8u) & 0xFFu) - CENTRE, xv.y, a0);
                a0 = fmaf(static_cast<float>((d >> 16u) & 0xFFu) - CENTRE, xv.z, a0);
                a0 = fmaf(static_cast<float>((d >> 24u) & 0xFFu) - CENTRE, xv.w, a0);

                d = fitq_step_d<CODE>(fw, 4u + cq);
                a1 = fmaf(static_cast<float>(d & 0xFFu) - CENTRE, xv.x, a1);
                a1 = fmaf(static_cast<float>((d >> 8u) & 0xFFu) - CENTRE, xv.y, a1);
                a1 = fmaf(static_cast<float>((d >> 16u) & 0xFFu) - CENTRE, xv.z, a1);
                a1 = fmaf(static_cast<float>((d >> 24u) & 0xFFu) - CENTRE, xv.w, a1);

                d = fitq_step_d<CODE>(fw, 8u + cq);
                a2 = fmaf(static_cast<float>(d & 0xFFu) - CENTRE, xv.x, a2);
                a2 = fmaf(static_cast<float>((d >> 8u) & 0xFFu) - CENTRE, xv.y, a2);
                a2 = fmaf(static_cast<float>((d >> 16u) & 0xFFu) - CENTRE, xv.z, a2);
                a2 = fmaf(static_cast<float>((d >> 24u) & 0xFFu) - CENTRE, xv.w, a2);

                d = fitq_step_d<CODE>(fw, 12u + cq);
                a3 = fmaf(static_cast<float>(d & 0xFFu) - CENTRE, xv.x, a3);
                a3 = fmaf(static_cast<float>((d >> 8u) & 0xFFu) - CENTRE, xv.y, a3);
                a3 = fmaf(static_cast<float>((d >> 16u) & 0xFFu) - CENTRE, xv.z, a3);
                a3 = fmaf(static_cast<float>((d >> 24u) & 0xFFu) - CENTRE, xv.w, a3);
            }
        }
    }

    a0 = warp_reduce_sum(a0);
    a1 = warp_reduce_sum(a1);
    a2 = warp_reduce_sum(a2);
    a3 = warp_reduce_sum(a3);
    if (lane == 0u) {
        smem[loc_base] = a0 * __ldg(rs_row);
        smem[loc_base + 1u] = a1 * __ldg(rs_row + 1u);
        smem[loc_base + 2u] = a2 * __ldg(rs_row + 2u);
        smem[loc_base + 3u] = a3 * __ldg(rs_row + 3u);
    }
}

__device__ __forceinline__ void fitq_qg_dot_f32_dyn(
    int code,
    const uint32_t* __restrict__ w_exp,
    uint32_t tr,
    uint32_t g,
    uint32_t k_tiles,
    uint32_t n_col_groups,
    const float4* __restrict__ x_row_f4,
    uint32_t lane,
    const float* __restrict__ rs_row,
    float* smem,
    uint32_t loc_base) {
    switch (code) {
        case 0: fitq_qg_dot_f32<0>(w_exp, tr, g, k_tiles, n_col_groups, x_row_f4, lane, rs_row, smem, loc_base); break;
        case 1: fitq_qg_dot_f32<1>(w_exp, tr, g, k_tiles, n_col_groups, x_row_f4, lane, rs_row, smem, loc_base); break;
        case 2: fitq_qg_dot_f32<2>(w_exp, tr, g, k_tiles, n_col_groups, x_row_f4, lane, rs_row, smem, loc_base); break;
        case 3: fitq_qg_dot_f32<3>(w_exp, tr, g, k_tiles, n_col_groups, x_row_f4, lane, rs_row, smem, loc_base); break;
        case 4: fitq_qg_dot_f32<4>(w_exp, tr, g, k_tiles, n_col_groups, x_row_f4, lane, rs_row, smem, loc_base); break;
        case 5: fitq_qg_dot_f32<5>(w_exp, tr, g, k_tiles, n_col_groups, x_row_f4, lane, rs_row, smem, loc_base); break;
        case 6: fitq_qg_dot_f32<6>(w_exp, tr, g, k_tiles, n_col_groups, x_row_f4, lane, rs_row, smem, loc_base); break;
        default: fitq_qg_dot_f32<7>(w_exp, tr, g, k_tiles, n_col_groups, x_row_f4, lane, rs_row, smem, loc_base); break;
    }
}

// Fused FITQ MoE GEMV + rscale + H_{rot_out} + osign epilogue.
// Grid: (rows / BLK, R, 1), Block: (256, 1, 1) (8 warps), BLK = max(rot_out, 16) in {16, 32, 64, 128}.
__global__ void __launch_bounds__(256)
oxil_fitq_moe_gemv_epilogue_kernel(
    const float* __restrict__ x_rot,
    const uint32_t* __restrict__ words,
    const float* __restrict__ rscale,
    const uint32_t* __restrict__ osign,
    const uint8_t* __restrict__ expert_codes,
    const int64_t* __restrict__ word_offsets,
    const int32_t* __restrict__ ids,
    float* __restrict__ y_out,
    int R,
    int rot_act_div,
    int rows,
    int cols,
    int uniform_code,
    int rot_out,
    int has_osign) {
    const uint32_t BLK = (rot_out > 16) ? static_cast<uint32_t>(rot_out) : 16u;
    const uint32_t blk_row0 = static_cast<uint32_t>(blockIdx.x) * BLK;
    const int route = static_cast<int>(blockIdx.y);
    if (blk_row0 >= static_cast<uint32_t>(rows) || route >= R) return;

    const uint32_t tid = static_cast<uint32_t>(threadIdx.x);
    const uint32_t warp = tid >> 5u;
    const uint32_t lane = tid & 31u;

    const int32_t e = __ldg(ids + route);
    if (e < 0) {
        if (warp == 0u) {
            const uint32_t c_loc = lane * 4u;
            if (c_loc < BLK) {
                float* dst = y_out + static_cast<size_t>(route) * static_cast<size_t>(rows) +
                             static_cast<size_t>(blk_row0 + c_loc);
                *reinterpret_cast<float4*>(dst) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    const uint32_t k_tiles = static_cast<uint32_t>(cols) >> 4u;
    const uint32_t n_col_groups = (k_tiles + 31u) >> 5u;
    const int code = (uniform_code >= 0) ? uniform_code : static_cast<int>(__ldg(expert_codes + e));
    const size_t exp_word_off = (uniform_code >= 0)
        ? (static_cast<size_t>(e) * static_cast<size_t>(rows >> 4) * static_cast<size_t>(k_tiles) *
           static_cast<size_t>(fitq_tile_words_dyn(code)))
        : static_cast<size_t>(__ldg(word_offsets + e));

    const uint32_t* w_exp = words + exp_word_off;
    const float* rs_exp = rscale + static_cast<size_t>(e) * static_cast<size_t>(rows) + static_cast<size_t>(blk_row0);
    const int x_row_idx = (rot_act_div > 1) ? (route / rot_act_div) : route;
    const float4* x_row_f4 =
        reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(x_row_idx) * static_cast<size_t>(cols));

    __shared__ float smem[128];
    const uint32_t n_qgs = BLK >> 2u;
    const uint32_t tr_base = blk_row0 >> 4u;

    for (uint32_t qg = warp; qg < n_qgs; qg += 8u) {
        const uint32_t tr = tr_base + (qg >> 2u);
        const uint32_t g = qg & 3u;
        const uint32_t loc = qg * 4u;
        fitq_qg_dot_f32_dyn(
            code, w_exp, tr, g, k_tiles, n_col_groups, x_row_f4, lane, rs_exp + loc, smem, loc);
    }
    __syncthreads();

    if (warp == 0u) {
        const uint32_t c_loc = lane * 4u;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (c_loc < BLK) {
            v0 = smem[c_loc];
            v1 = smem[c_loc + 1u];
            v2 = smem[c_loc + 2u];
            v3 = smem[c_loc + 3u];
        }
        // All 32 lanes execute warp FWHT unconditionally (no warp divergence).
        fitq_fwht_warp_v4_dyn(rot_out, v0, v1, v2, v3, lane);
        if (c_loc < BLK) {
            if (has_osign != 0 && rot_out > 1) {
                const size_t os_words = static_cast<size_t>((rows + 31) >> 5);
                const uint32_t* os_exp = osign + static_cast<size_t>(e) * os_words;
                fitq_apply_sign4(os_exp, static_cast<size_t>(blk_row0 + c_loc), v0, v1, v2, v3);
            }
            float* dst = y_out + static_cast<size_t>(route) * static_cast<size_t>(rows) +
                         static_cast<size_t>(blk_row0 + c_loc);
            *reinterpret_cast<float4*>(dst) = make_float4(v0, v1, v2, v3);
        }
    }
}

// Active-expert W_tilde dequantizer: decodes (float(q) - centre) * rscale[row] into [n_active, rows, cols].
// Grid: (n_col_groups, n_tiles, n_active), Block: (128, 1, 1) (4 warps = 4 quad-groups of 16x16 tile).
template <int CODE, typename OutTag>
__device__ __forceinline__ void fitq_dequant_tile_group(
    const uint32_t* __restrict__ w_exp,
    const float* __restrict__ rs_exp,
    typename ActTraits<OutTag>::Storage* __restrict__ out_exp,
    uint32_t tr,
    uint32_t cg,
    uint32_t g,
    uint32_t lane,
    uint32_t k_tiles,
    int cols) {
    constexpr uint32_t W = static_cast<uint32_t>(fitq_tile_words<CODE>());
    constexpr float CENTRE = fitq_centre_f32<CODE>();
    const uint32_t tile_off = cg << 5u;
    const uint32_t gw = (k_tiles - tile_off < 32u) ? (k_tiles - tile_off) : 32u;
    if (lane >= gw) return;

    const size_t tr_base = static_cast<size_t>(tr) * static_cast<size_t>(k_tiles) * static_cast<size_t>(W);
    const uint4* grp_u4 =
        reinterpret_cast<const uint4*>(w_exp + tr_base + static_cast<size_t>(tile_off) * static_cast<size_t>(W));
    FitqGroupWords fw;
    fitq_load_group_words<CODE>(grp_u4, gw, lane, g, fw);

    const uint32_t col_tile_base = (tile_off + lane) << 4u;
#pragma unroll
    for (uint32_t r_in_qg = 0u; r_in_qg < 4u; ++r_in_qg) {
        const uint32_t row = (tr << 4u) + (g << 2u) + r_in_qg;
        const float rs = __ldg(rs_exp + row);
        const size_t dst_row = static_cast<size_t>(row) * static_cast<size_t>(cols) +
                               static_cast<size_t>(col_tile_base);
#pragma unroll
        for (uint32_t cq = 0u; cq < 4u; ++cq) {
            const uint32_t d = fitq_step_d<CODE>(fw, r_in_qg * 4u + cq);
            const float v0 = (static_cast<float>(d & 0xFFu) - CENTRE) * rs;
            const float v1 = (static_cast<float>((d >> 8u) & 0xFFu) - CENTRE) * rs;
            const float v2 = (static_cast<float>((d >> 16u) & 0xFFu) - CENTRE) * rs;
            const float v3 = (static_cast<float>((d >> 24u) & 0xFFu) - CENTRE) * rs;
            ActTraits<OutTag>::store4(out_exp, dst_row + static_cast<size_t>(cq) * 4u, v0, v1, v2, v3);
        }
    }
}

template <typename OutTag>
__global__ void __launch_bounds__(128)
oxil_fitq_moe_dequant_kernel(
    const uint32_t* __restrict__ words,
    const float* __restrict__ rscale,
    const uint8_t* __restrict__ expert_codes,
    const int64_t* __restrict__ word_offsets,
    const int32_t* __restrict__ expert_ids,
    typename ActTraits<OutTag>::Storage* __restrict__ out,
    int n_active,
    int rows,
    int cols,
    int uniform_code) {
    const uint32_t cg = static_cast<uint32_t>(blockIdx.x);
    const uint32_t tr = static_cast<uint32_t>(blockIdx.y);
    const int a = static_cast<int>(blockIdx.z);
    const uint32_t n_tiles = static_cast<uint32_t>(rows) >> 4u;
    const uint32_t k_tiles = static_cast<uint32_t>(cols) >> 4u;
    const uint32_t n_col_groups = (k_tiles + 31u) >> 5u;
    if (a >= n_active || tr >= n_tiles || cg >= n_col_groups) return;

    const uint32_t g = static_cast<uint32_t>(threadIdx.x) >> 5u;
    const uint32_t lane = static_cast<uint32_t>(threadIdx.x) & 31u;
    typename ActTraits<OutTag>::Storage* out_exp =
        out + static_cast<size_t>(a) * static_cast<size_t>(rows) * static_cast<size_t>(cols);

    const int32_t e = __ldg(expert_ids + a);
    if (e < 0) {
        const uint32_t tile_off = cg << 5u;
        const uint32_t gw = (k_tiles - tile_off < 32u) ? (k_tiles - tile_off) : 32u;
        if (lane < gw) {
            const uint32_t col_tile_base = (tile_off + lane) << 4u;
            for (uint32_t r_in_qg = 0u; r_in_qg < 4u; ++r_in_qg) {
                const uint32_t row = (tr << 4u) + (g << 2u) + r_in_qg;
                const size_t dst_row = static_cast<size_t>(row) * static_cast<size_t>(cols) +
                                       static_cast<size_t>(col_tile_base);
                for (uint32_t cq = 0u; cq < 4u; ++cq) {
                    ActTraits<OutTag>::store4(out_exp, dst_row + static_cast<size_t>(cq) * 4u, 0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
        }
        return;
    }

    const int code = (uniform_code >= 0) ? uniform_code : static_cast<int>(__ldg(expert_codes + e));
    const size_t exp_word_off = (uniform_code >= 0)
        ? (static_cast<size_t>(e) * static_cast<size_t>(n_tiles) * static_cast<size_t>(k_tiles) *
           static_cast<size_t>(fitq_tile_words_dyn(code)))
        : static_cast<size_t>(__ldg(word_offsets + e));
    const uint32_t* w_exp = words + exp_word_off;
    const float* rs_exp = rscale + static_cast<size_t>(e) * static_cast<size_t>(rows);

    switch (code) {
        case 0: fitq_dequant_tile_group<0, OutTag>(w_exp, rs_exp, out_exp, tr, cg, g, lane, k_tiles, cols); break;
        case 1: fitq_dequant_tile_group<1, OutTag>(w_exp, rs_exp, out_exp, tr, cg, g, lane, k_tiles, cols); break;
        case 2: fitq_dequant_tile_group<2, OutTag>(w_exp, rs_exp, out_exp, tr, cg, g, lane, k_tiles, cols); break;
        case 3: fitq_dequant_tile_group<3, OutTag>(w_exp, rs_exp, out_exp, tr, cg, g, lane, k_tiles, cols); break;
        case 4: fitq_dequant_tile_group<4, OutTag>(w_exp, rs_exp, out_exp, tr, cg, g, lane, k_tiles, cols); break;
        case 5: fitq_dequant_tile_group<5, OutTag>(w_exp, rs_exp, out_exp, tr, cg, g, lane, k_tiles, cols); break;
        case 6: fitq_dequant_tile_group<6, OutTag>(w_exp, rs_exp, out_exp, tr, cg, g, lane, k_tiles, cols); break;
        default: fitq_dequant_tile_group<7, OutTag>(w_exp, rs_exp, out_exp, tr, cg, g, lane, k_tiles, cols); break;
    }
}

template <typename InTag>
int launch_fitq_moe_gemv(
    const void* x,
    const uint32_t* words,
    const float* rscale,
    const uint32_t* isign,
    const uint32_t* osign,
    const uint8_t* expert_codes,
    const int64_t* word_offsets,
    const int32_t* ids,
    float* x_rot_scratch,
    float* y_out,
    int R,
    int act_div,
    int rows,
    int cols,
    int uniform_code,
    int rot_in,
    int rot_out,
    int shared_isign,
    int has_isign,
    int has_osign,
    cudaStream_t stream) {
    if (R <= 0 || rows <= 0 || cols <= 0) return 0;
    const int eff_shared = (shared_isign != 0 || rot_in <= 1 || has_isign == 0) ? 1 : 0;
    const int n_rot_rows = (eff_shared != 0 && act_div > 1) ? (R / act_div) : R;
    const int rot_in_act_div = (eff_shared != 0 && act_div > 1) ? 1 : act_div;
    const int gemv_act_div = (eff_shared != 0 && act_div > 1) ? act_div : 1;

    oxil_fitq_rotate_in_kernel<InTag, ActF32><<<n_rot_rows, 256, 0, stream>>>(
        static_cast<const typename ActTraits<InTag>::Storage*>(x),
        isign,
        ids,
        x_rot_scratch,
        n_rot_rows,
        rot_in_act_div,
        cols,
        rot_in,
        eff_shared,
        has_isign);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return static_cast<int>(err);

    const int blk = (rot_out > 16) ? rot_out : 16;
    const dim3 grid(rows / blk, R, 1);
    oxil_fitq_moe_gemv_epilogue_kernel<<<grid, 256, 0, stream>>>(
        x_rot_scratch,
        words,
        rscale,
        osign,
        expert_codes,
        word_offsets,
        ids,
        y_out,
        R,
        gemv_act_div,
        rows,
        cols,
        uniform_code,
        rot_out,
        has_osign);
    return static_cast<int>(cudaGetLastError());
}

}  // namespace

extern "C" {

// ---- MXFP8 exports --------------------------------------------------------------------------------

OXIL_API int mxfp8_dequant_bf16(
    const uint8_t* w, const uint8_t* scale, void* out_bf16,
    int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return 0;
    const size_t total_v8 = static_cast<size_t>(rows) * static_cast<size_t>(cols >> 3);
    const int grid = static_cast<int>((total_v8 + 255u) / 256u);
    mxfp8_dequant_kernel<ActBF16><<<grid, 256, 0, stream>>>(
        w, scale, static_cast<uint16_t*>(out_bf16), rows, cols);
    return static_cast<int>(cudaGetLastError());
}

OXIL_API int mxfp8_dequant_f16(
    const uint8_t* w, const uint8_t* scale, void* out_f16,
    int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return 0;
    const size_t total_v8 = static_cast<size_t>(rows) * static_cast<size_t>(cols >> 3);
    const int grid = static_cast<int>((total_v8 + 255u) / 256u);
    mxfp8_dequant_kernel<ActF16><<<grid, 256, 0, stream>>>(
        w, scale, static_cast<uint16_t*>(out_f16), rows, cols);
    return static_cast<int>(cudaGetLastError());
}

OXIL_API int mxfp8_dequant_fp32(
    const uint8_t* w, const uint8_t* scale, float* out_fp32,
    int rows, int cols, cudaStream_t stream) {
    if (rows <= 0 || cols <= 0) return 0;
    const size_t total_v8 = static_cast<size_t>(rows) * static_cast<size_t>(cols >> 3);
    const int grid = static_cast<int>((total_v8 + 255u) / 256u);
    mxfp8_dequant_kernel<ActF32><<<grid, 256, 0, stream>>>(
        w, scale, out_fp32, rows, cols);
    return static_cast<int>(cudaGetLastError());
}

OXIL_API int mxfp8_gemv_bf16(
    const void* x_bf16, const uint8_t* w, const uint8_t* scale, void* out,
    int M, int rows, int cols, int out_fp32, cudaStream_t stream) {
    if (M <= 0 || rows <= 0 || cols <= 0) return 0;
    constexpr int WARPS = 4;
    const dim3 grid((rows + WARPS - 1) / WARPS, M, 1);
    if (out_fp32 != 0) {
        mxfp8_gemv_kernel<ActBF16, ActF32, WARPS><<<grid, WARPS * 32, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), w, scale, static_cast<float*>(out), M, rows, cols);
    } else {
        mxfp8_gemv_kernel<ActBF16, ActBF16, WARPS><<<grid, WARPS * 32, 0, stream>>>(
            static_cast<const uint16_t*>(x_bf16), w, scale, static_cast<uint16_t*>(out), M, rows, cols);
    }
    return static_cast<int>(cudaGetLastError());
}

OXIL_API int mxfp8_gemv_f16(
    const void* x_f16, const uint8_t* w, const uint8_t* scale, void* out,
    int M, int rows, int cols, int out_fp32, cudaStream_t stream) {
    if (M <= 0 || rows <= 0 || cols <= 0) return 0;
    constexpr int WARPS = 4;
    const dim3 grid((rows + WARPS - 1) / WARPS, M, 1);
    if (out_fp32 != 0) {
        mxfp8_gemv_kernel<ActF16, ActF32, WARPS><<<grid, WARPS * 32, 0, stream>>>(
            static_cast<const uint16_t*>(x_f16), w, scale, static_cast<float*>(out), M, rows, cols);
    } else {
        mxfp8_gemv_kernel<ActF16, ActF16, WARPS><<<grid, WARPS * 32, 0, stream>>>(
            static_cast<const uint16_t*>(x_f16), w, scale, static_cast<uint16_t*>(out), M, rows, cols);
    }
    return static_cast<int>(cudaGetLastError());
}

OXIL_API int mxfp8_gemv_fp32(
    const float* x_fp32, const uint8_t* w, const uint8_t* scale, float* out_fp32,
    int M, int rows, int cols, cudaStream_t stream) {
    if (M <= 0 || rows <= 0 || cols <= 0) return 0;
    constexpr int WARPS = 4;
    const dim3 grid((rows + WARPS - 1) / WARPS, M, 1);
    mxfp8_gemv_kernel<ActF32, ActF32, WARPS><<<grid, WARPS * 32, 0, stream>>>(
        x_fp32, w, scale, out_fp32, M, rows, cols);
    return static_cast<int>(cudaGetLastError());
}

// ---- OXIL-Q3 MoE exports --------------------------------------------------------------------------

OXIL_API int oxil_q3_moe_gemv_bf16(
    const void* x_bf16, const uint8_t* qweight, const void* scales, const void* biases,
    const int32_t* ids, float* y_out,
    int R, int act_div, int rows, int cols, int group_size, int sb_is_f16, cudaStream_t stream) {
    if (R <= 0 || rows <= 0 || cols <= 0) return 0;
    constexpr int WARPS = 4;
    const dim3 grid((rows + WARPS - 1) / WARPS, R, 1);
    oxil_q3_moe_gemv_kernel<ActBF16, WARPS><<<grid, WARPS * 32, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16), qweight,
        static_cast<const uint16_t*>(scales), static_cast<const uint16_t*>(biases),
        ids, y_out, R, act_div, rows, cols, group_size, sb_is_f16);
    return static_cast<int>(cudaGetLastError());
}

OXIL_API int oxil_q3_moe_gemv_f16(
    const void* x_f16, const uint8_t* qweight, const void* scales, const void* biases,
    const int32_t* ids, float* y_out,
    int R, int act_div, int rows, int cols, int group_size, int sb_is_f16, cudaStream_t stream) {
    if (R <= 0 || rows <= 0 || cols <= 0) return 0;
    constexpr int WARPS = 4;
    const dim3 grid((rows + WARPS - 1) / WARPS, R, 1);
    oxil_q3_moe_gemv_kernel<ActF16, WARPS><<<grid, WARPS * 32, 0, stream>>>(
        static_cast<const uint16_t*>(x_f16), qweight,
        static_cast<const uint16_t*>(scales), static_cast<const uint16_t*>(biases),
        ids, y_out, R, act_div, rows, cols, group_size, sb_is_f16);
    return static_cast<int>(cudaGetLastError());
}

OXIL_API int oxil_q3_moe_gemv_f32(
    const float* x_f32, const uint8_t* qweight, const void* scales, const void* biases,
    const int32_t* ids, float* y_out,
    int R, int act_div, int rows, int cols, int group_size, int sb_is_f16, cudaStream_t stream) {
    if (R <= 0 || rows <= 0 || cols <= 0) return 0;
    constexpr int WARPS = 4;
    const dim3 grid((rows + WARPS - 1) / WARPS, R, 1);
    oxil_q3_moe_gemv_kernel<ActF32, WARPS><<<grid, WARPS * 32, 0, stream>>>(
        x_f32, qweight,
        static_cast<const uint16_t*>(scales), static_cast<const uint16_t*>(biases),
        ids, y_out, R, act_div, rows, cols, group_size, sb_is_f16);
    return static_cast<int>(cudaGetLastError());
}

OXIL_API int oxil_q3_moe_dequant_bf16(
    const uint8_t* qweight, const void* scales, const void* biases,
    const int32_t* expert_ids, void* out_bf16,
    int n_active, int rows, int cols, int group_size, int sb_is_f16, cudaStream_t stream) {
    if (n_active <= 0 || rows <= 0 || cols <= 0) return 0;
    const size_t total_t = static_cast<size_t>(rows) * static_cast<size_t>(cols >> 3);
    const dim3 grid(static_cast<unsigned int>((total_t + 255u) / 256u), n_active, 1);
    oxil_q3_moe_dequant_kernel<ActBF16><<<grid, 256, 0, stream>>>(
        qweight, static_cast<const uint16_t*>(scales), static_cast<const uint16_t*>(biases),
        expert_ids, static_cast<uint16_t*>(out_bf16), n_active, rows, cols, group_size, sb_is_f16);
    return static_cast<int>(cudaGetLastError());
}

OXIL_API int oxil_q3_moe_dequant_f16(
    const uint8_t* qweight, const void* scales, const void* biases,
    const int32_t* expert_ids, void* out_f16,
    int n_active, int rows, int cols, int group_size, int sb_is_f16, cudaStream_t stream) {
    if (n_active <= 0 || rows <= 0 || cols <= 0) return 0;
    const size_t total_t = static_cast<size_t>(rows) * static_cast<size_t>(cols >> 3);
    const dim3 grid(static_cast<unsigned int>((total_t + 255u) / 256u), n_active, 1);
    oxil_q3_moe_dequant_kernel<ActF16><<<grid, 256, 0, stream>>>(
        qweight, static_cast<const uint16_t*>(scales), static_cast<const uint16_t*>(biases),
        expert_ids, static_cast<uint16_t*>(out_f16), n_active, rows, cols, group_size, sb_is_f16);
    return static_cast<int>(cudaGetLastError());
}

// ---- OXIL-FITQ MoE exports ------------------------------------------------------------------------

OXIL_API int oxil_fitq_rotate_in_bf16_to_bf16(
    const void* x_bf16, const uint32_t* isign, const int32_t* ids, void* x_rot_bf16,
    int n_rot_rows, int act_div, int K, int rot_in, int shared_isign, int has_isign, cudaStream_t stream) {
    if (n_rot_rows <= 0 || K <= 0) return 0;
    oxil_fitq_rotate_in_kernel<ActBF16, ActBF16><<<n_rot_rows, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_bf16), isign, ids, static_cast<uint16_t*>(x_rot_bf16),
        n_rot_rows, act_div, K, rot_in, shared_isign, has_isign);
    return static_cast<int>(cudaGetLastError());
}

OXIL_API int oxil_fitq_rotate_in_f16_to_f16(
    const void* x_f16, const uint32_t* isign, const int32_t* ids, void* x_rot_f16,
    int n_rot_rows, int act_div, int K, int rot_in, int shared_isign, int has_isign, cudaStream_t stream) {
    if (n_rot_rows <= 0 || K <= 0) return 0;
    oxil_fitq_rotate_in_kernel<ActF16, ActF16><<<n_rot_rows, 256, 0, stream>>>(
        static_cast<const uint16_t*>(x_f16), isign, ids, static_cast<uint16_t*>(x_rot_f16),
        n_rot_rows, act_div, K, rot_in, shared_isign, has_isign);
    return static_cast<int>(cudaGetLastError());
}

OXIL_API int oxil_fitq_rotate_in_f32_to_f32(
    const float* x_f32, const uint32_t* isign, const int32_t* ids, float* x_rot_f32,
    int n_rot_rows, int act_div, int K, int rot_in, int shared_isign, int has_isign, cudaStream_t stream) {
    if (n_rot_rows <= 0 || K <= 0) return 0;
    oxil_fitq_rotate_in_kernel<ActF32, ActF32><<<n_rot_rows, 256, 0, stream>>>(
        x_f32, isign, ids, x_rot_f32, n_rot_rows, act_div, K, rot_in, shared_isign, has_isign);
    return static_cast<int>(cudaGetLastError());
}

OXIL_API int oxil_fitq_rotate_out_f32(
    const float* y_in, const uint32_t* osign, const int32_t* ids, float* y_out,
    int R, int rows, int rot_out, int has_osign, cudaStream_t stream) {
    if (R <= 0 || rows <= 0) return 0;
    const dim3 grid((rows + 127) / 128, R, 1);
    oxil_fitq_rotate_out_f32_kernel<<<grid, 32, 0, stream>>>(
        y_in, osign, ids, y_out, R, rows, rot_out, has_osign);
    return static_cast<int>(cudaGetLastError());
}

OXIL_API int oxil_fitq_moe_gemv_bf16(
    const void* x_bf16, const uint32_t* words, const float* rscale,
    const uint32_t* isign, const uint32_t* osign,
    const uint8_t* expert_codes, const int64_t* word_offsets,
    const int32_t* ids, float* x_rot_scratch, float* y_out,
    int R, int act_div, int rows, int cols, int uniform_code,
    int rot_in, int rot_out, int shared_isign, int has_isign, int has_osign, cudaStream_t stream) {
    return launch_fitq_moe_gemv<ActBF16>(
        x_bf16, words, rscale, isign, osign, expert_codes, word_offsets, ids, x_rot_scratch, y_out,
        R, act_div, rows, cols, uniform_code, rot_in, rot_out, shared_isign, has_isign, has_osign, stream);
}

OXIL_API int oxil_fitq_moe_gemv_f16(
    const void* x_f16, const uint32_t* words, const float* rscale,
    const uint32_t* isign, const uint32_t* osign,
    const uint8_t* expert_codes, const int64_t* word_offsets,
    const int32_t* ids, float* x_rot_scratch, float* y_out,
    int R, int act_div, int rows, int cols, int uniform_code,
    int rot_in, int rot_out, int shared_isign, int has_isign, int has_osign, cudaStream_t stream) {
    return launch_fitq_moe_gemv<ActF16>(
        x_f16, words, rscale, isign, osign, expert_codes, word_offsets, ids, x_rot_scratch, y_out,
        R, act_div, rows, cols, uniform_code, rot_in, rot_out, shared_isign, has_isign, has_osign, stream);
}

OXIL_API int oxil_fitq_moe_gemv_f32(
    const float* x_f32, const uint32_t* words, const float* rscale,
    const uint32_t* isign, const uint32_t* osign,
    const uint8_t* expert_codes, const int64_t* word_offsets,
    const int32_t* ids, float* x_rot_scratch, float* y_out,
    int R, int act_div, int rows, int cols, int uniform_code,
    int rot_in, int rot_out, int shared_isign, int has_isign, int has_osign, cudaStream_t stream) {
    return launch_fitq_moe_gemv<ActF32>(
        x_f32, words, rscale, isign, osign, expert_codes, word_offsets, ids, x_rot_scratch, y_out,
        R, act_div, rows, cols, uniform_code, rot_in, rot_out, shared_isign, has_isign, has_osign, stream);
}

OXIL_API int oxil_fitq_moe_dequant_bf16(
    const uint32_t* words, const float* rscale,
    const uint8_t* expert_codes, const int64_t* word_offsets,
    const int32_t* expert_ids, void* out_bf16,
    int n_active, int rows, int cols, int uniform_code, cudaStream_t stream) {
    if (n_active <= 0 || rows <= 0 || cols <= 0) return 0;
    const int n_tiles = rows >> 4;
    const int k_tiles = cols >> 4;
    const int n_col_groups = (k_tiles + 31) >> 5;
    const dim3 grid(n_col_groups, n_tiles, n_active);
    oxil_fitq_moe_dequant_kernel<ActBF16><<<grid, 128, 0, stream>>>(
        words, rscale, expert_codes, word_offsets, expert_ids,
        static_cast<uint16_t*>(out_bf16), n_active, rows, cols, uniform_code);
    return static_cast<int>(cudaGetLastError());
}

OXIL_API int oxil_fitq_moe_dequant_f16(
    const uint32_t* words, const float* rscale,
    const uint8_t* expert_codes, const int64_t* word_offsets,
    const int32_t* expert_ids, void* out_f16,
    int n_active, int rows, int cols, int uniform_code, cudaStream_t stream) {
    if (n_active <= 0 || rows <= 0 || cols <= 0) return 0;
    const int n_tiles = rows >> 4;
    const int k_tiles = cols >> 4;
    const int n_col_groups = (k_tiles + 31) >> 5;
    const dim3 grid(n_col_groups, n_tiles, n_active);
    oxil_fitq_moe_dequant_kernel<ActF16><<<grid, 128, 0, stream>>>(
        words, rscale, expert_codes, word_offsets, expert_ids,
        static_cast<uint16_t*>(out_f16), n_active, rows, cols, uniform_code);
    return static_cast<int>(cudaGetLastError());
}

OXIL_API int oxil_fitq_moe_dequant_f32(
    const uint32_t* words, const float* rscale,
    const uint8_t* expert_codes, const int64_t* word_offsets,
    const int32_t* expert_ids, float* out_f32,
    int n_active, int rows, int cols, int uniform_code, cudaStream_t stream) {
    if (n_active <= 0 || rows <= 0 || cols <= 0) return 0;
    const int n_tiles = rows >> 4;
    const int k_tiles = cols >> 4;
    const int n_col_groups = (k_tiles + 31) >> 5;
    const dim3 grid(n_col_groups, n_tiles, n_active);
    oxil_fitq_moe_dequant_kernel<ActF32><<<grid, 128, 0, stream>>>(
        words, rscale, expert_codes, word_offsets, expert_ids,
        out_f32, n_active, rows, cols, uniform_code);
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"

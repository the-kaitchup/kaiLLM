// SPDX-License-Identifier: Apache-2.0
// Native EXL3 (QTIP bitshift trellis + 128-point Sylvester Hadamard) CUDA kernels v4 for kaiLLM.
// Pure C++17 / extern "C" ABI compiled via kaiLLM's relocation-safe cuda_toolchain (zero PyTorch
// C++ header / ninja dependency). Supports integer K=1..8 and half-integer K=1.5..7.5 bitrates,
// all 3 codebooks (0=3inst, 1=mcg, 2=mul1), FP16 & BF16 activations, in-register sm_80+ Tensor-Core
// mma.sync.m16n8k16 GEMM with fused 128-pt Hadamard epilogue (single-part, fused QKV/gate_up multi,
// grouped MoE prefill & CUDA-graph-safe grouped MoE decode), across sm_75..sm_121 (Linux & Windows).

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <math.h>

#ifdef _WIN32
#define EXL3_API __declspec(dllexport)
#else
#define EXL3_API
#endif

namespace {

constexpr float INV_SQRT_128 = 0.08838834764831845f;  // 1.0 / sqrt(128.0)

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <typename T>
__device__ __forceinline__ T from_f32(float v);

template <>
__device__ __forceinline__ __half from_f32<__half>(float v) {
    return __float2half_rn(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

// Bit-exact EXL3 procedural codebook decode (templated CB: 0=3inst, 1=mcg, 2=mul1).
template <int CB>
__device__ __forceinline__ __half exl3_decode_h_t(uint32_t idx) {
    idx &= 0xFFFFu;
    if constexpr (CB == 0) {
        uint32_t x = idx * 89226354u + 64248484u;
        x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
        __half2 h2 = *reinterpret_cast<const __half2*>(&x);
        return __hadd(__low2half(h2), __high2half(h2));
    } else if constexpr (CB == 1) {
        uint32_t x = idx * 0xCBAC1FEDu;
        x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
        __half2 h2 = *reinterpret_cast<const __half2*>(&x);
        return __hadd(__low2half(h2), __high2half(h2));
    } else {
        uint32_t x = idx * 0x83DCD12Du;
        uint32_t sum = __dp4a(x, 0x01010101u, 0x6400u);
        __half h = __ushort_as_half(static_cast<uint16_t>(sum));
        __half k_inv = __ushort_as_half(0x1EEEu);
        __half k_bias = __ushort_as_half(0xC931u);
        return __hfma(h, k_inv, k_bias);
    }
}

template <int CB>
__device__ __forceinline__ float exl3_decode_f_t(uint32_t idx) {
    return __half2float(exl3_decode_h_t<CB>(idx));
}

__device__ __forceinline__ float exl3_decode_f(uint32_t idx, int cb) {
    if (cb == 0) return exl3_decode_f_t<0>(idx);
    if (cb == 1) return exl3_decode_f_t<1>(idx);
    return exl3_decode_f_t<2>(idx);
}

// Extract 16-bit codeword at ring position pos (0..255) from a 16x16 packed tile stored
// as W = 4 * k_half2 uint32 words (k_half2 = round(2 * K), 2..16).
__device__ __forceinline__ uint32_t exl3_extract_window(
    const uint32_t* __restrict__ tile_u32,
    int pos,
    int k_half2
) {
    const int W = k_half2 << 2;
    const int R = k_half2 << 7;
    const int ka = k_half2 >> 1;
    const int p1 = pos + 1;
    const int s_end = (k_half2 & 1) ? (p1 * ka + (p1 >> 1)) : (p1 * ka);
    const int b_end = s_end + R;
    const int b_start = b_end - 16;
    int i0 = b_start >> 5;
    int i1 = (b_end - 1) >> 5;
    if (i0 >= W) i0 -= W;
    if (i1 >= W) i1 -= W;
    const int shift = (-b_end) & 31;
    return __funnelshift_r(tile_u32[i1], tile_u32[i0], shift) & 0xFFFFu;
}

// 128-point Sylvester Hadamard / sqrt(128) in-register across 1 warp (4 floats/lane).
__device__ __forceinline__ void hadamard_128_warp(
    float& v0, float& v1, float& v2, float& v3, int lane
) {
    float a0 = v0 + v1;
    float a1 = v0 - v1;
    float a2 = v2 + v3;
    float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
#pragma unroll
    for (int mask = 1; mask < 32; mask <<= 1) {
        const float sign = (lane & mask) ? -1.0f : 1.0f;
        v0 = fmaf(v0, sign, __shfl_xor_sync(0xFFFFFFFFu, v0, mask));
        v1 = fmaf(v1, sign, __shfl_xor_sync(0xFFFFFFFFu, v1, mask));
        v2 = fmaf(v2, sign, __shfl_xor_sync(0xFFFFFFFFu, v2, mask));
        v3 = fmaf(v3, sign, __shfl_xor_sync(0xFFFFFFFFu, v3, mask));
    }
    v0 *= INV_SQRT_128;
    v1 *= INV_SQRT_128;
    v2 *= INV_SQRT_128;
    v3 *= INV_SQRT_128;
}

__device__ __forceinline__ float apply_act_f32(float g, float u, int act_kind) {
    if (act_kind == 0) {
        // SiLU(g) * u
        return (g / (1.0f + __expf(-g))) * u;
    } else if (act_kind == 2) {
        // GELU(tanh approx)(g) * u
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoeff = 0.044715f;
        float inner = kSqrt2OverPi * (g + kCoeff * g * g * g);
        return (0.5f * g * (1.0f + tanhf(inner))) * u;
    } else {
        // Exact GELU(g) * u
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        return (0.5f * g * (1.0f + erff(g * kInvSqrt2))) * u;
    }
}

template <typename InT, typename OutT>
__global__ void exl3_had_128_kernel(
    const InT* __restrict__ x,
    OutT* __restrict__ y,
    const __half* __restrict__ pre_scale,
    const __half* __restrict__ post_scale,
    const OutT* __restrict__ bias,
    int M,
    int in_dim,
    int out_dim,
    int out_stride
) {
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;

    const InT* x_row = x + (size_t)row * (size_t)in_dim;
    float v0, v1, v2, v3;
    if constexpr (sizeof(InT) == 4) {
        v0 = (base + 0 < in_dim) ? static_cast<float>(x_row[base + 0]) : 0.0f;
        v1 = (base + 1 < in_dim) ? static_cast<float>(x_row[base + 1]) : 0.0f;
        v2 = (base + 2 < in_dim) ? static_cast<float>(x_row[base + 2]) : 0.0f;
        v3 = (base + 3 < in_dim) ? static_cast<float>(x_row[base + 3]) : 0.0f;
    } else {
        v0 = (base + 0 < in_dim) ? to_f32(x_row[base + 0]) : 0.0f;
        v1 = (base + 1 < in_dim) ? to_f32(x_row[base + 1]) : 0.0f;
        v2 = (base + 2 < in_dim) ? to_f32(x_row[base + 2]) : 0.0f;
        v3 = (base + 3 < in_dim) ? to_f32(x_row[base + 3]) : 0.0f;
    }

    if (pre_scale != nullptr) {
        v0 *= __half2float(pre_scale[base + 0]);
        v1 *= __half2float(pre_scale[base + 1]);
        v2 *= __half2float(pre_scale[base + 2]);
        v3 *= __half2float(pre_scale[base + 3]);
    }

    hadamard_128_warp(v0, v1, v2, v3, lane);

    if (post_scale != nullptr) {
        v0 *= __half2float(post_scale[base + 0]);
        v1 *= __half2float(post_scale[base + 1]);
        v2 *= __half2float(post_scale[base + 2]);
        v3 *= __half2float(post_scale[base + 3]);
    }
    if (bias != nullptr) {
        if (base + 0 < out_dim) v0 += to_f32(bias[base + 0]);
        if (base + 1 < out_dim) v1 += to_f32(bias[base + 1]);
        if (base + 2 < out_dim) v2 += to_f32(bias[base + 2]);
        if (base + 3 < out_dim) v3 += to_f32(bias[base + 3]);
    }

    OutT* y_row = y + (size_t)row * (size_t)out_stride;
    if (base + 0 < out_dim) y_row[base + 0] = from_f32<OutT>(v0);
    if (base + 1 < out_dim) y_row[base + 1] = from_f32<OutT>(v1);
    if (base + 2 < out_dim) y_row[base + 2] = from_f32<OutT>(v2);
    if (base + 3 < out_dim) y_row[base + 3] = from_f32<OutT>(v3);
}

// Vectorized 4-warp/block EXL3 weight reconstruction with uint4 __ldg loads & templated CB.
template <typename OutT, int CB>
__global__ void exl3_reconstruct_vec_kernel(
    const uint16_t* __restrict__ trellis,
    OutT* __restrict__ out_w,
    int tk_count,
    int tn_total,
    int tn_start,
    int tn_slice,
    int k_half2
) {
    const int warp = threadIdx.y;
    const int tn_local = blockIdx.x * 4 + warp;
    const int tk = blockIdx.y;
    if (tn_local >= tn_slice || tk >= tk_count) return;
    const int tn = tn_start + tn_local;
    const int lane = threadIdx.x;

    const size_t tile_stride_u16 = (size_t)(k_half2 << 3);
    const uint4* tile_ptr4 = reinterpret_cast<const uint4*>(
        trellis + ((size_t)tk * (size_t)tn_total + (size_t)tn) * tile_stride_u16
    );

    __shared__ uint4 s_tile4[4][16];
    if (lane < k_half2) {
        s_tile4[warp][lane] = __ldg(tile_ptr4 + lane);
    }
    __syncwarp();
    const uint32_t* s_tile_u32 = reinterpret_cast<const uint32_t*>(s_tile4[warp]);

    const int r_base = (lane & 3) * 2;
    const int c0 = lane >> 2;
    const int c1 = c0 + 8;
    const int n_stride = tn_slice * 16;
    const int k0 = tk * 16;
    const int n0 = tn_local * 16;

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t w = exl3_extract_window(s_tile_u32, lane * 8 + j, k_half2);
        const float val = exl3_decode_f_t<CB>(w);
        const int r = r_base + (j & 1) + ((j & 2) ? 8 : 0);
        const int c = (j & 4) ? c1 : c0;
        out_w[(size_t)(k0 + r) * (size_t)n_stride + (size_t)(n0 + c)] = from_f32<OutT>(val);
    }
}

// Batched multi-expert reconstruction: reconstructs `num_active` experts into [num_active, K_pad, N_pad] in 1 launch.
template <typename OutT, int CB_CONST>
__global__ void exl3_reconstruct_batch_kernel(
    const int64_t* __restrict__ trellis_ptrs,
    const int32_t* __restrict__ k_half2_arr,
    const int32_t* __restrict__ cb_arr,
    const int32_t* __restrict__ expert_ids,
    OutT* __restrict__ out_w,
    int num_active,
    int tk_count,
    int tn_count
) {
    const int warp = threadIdx.y;
    const int tn = blockIdx.x * 4 + warp;
    const int tk = blockIdx.y;
    const int slot = blockIdx.z;
    if (tn >= tn_count || tk >= tk_count || slot >= num_active) return;

    const int e = expert_ids[slot];
    const uint16_t* trellis = reinterpret_cast<const uint16_t*>(trellis_ptrs[e]);
    const int k_half2 = k_half2_arr[e];
    const int cb = (CB_CONST >= 0) ? CB_CONST : cb_arr[e];
    const int lane = threadIdx.x;

    const size_t tile_stride_u16 = (size_t)(k_half2 << 3);
    const uint4* tile_ptr4 = reinterpret_cast<const uint4*>(
        trellis + ((size_t)tk * (size_t)tn_count + (size_t)tn) * tile_stride_u16
    );

    __shared__ uint4 s_tile4[4][16];
    if (lane < k_half2) {
        s_tile4[warp][lane] = __ldg(tile_ptr4 + lane);
    }
    __syncwarp();
    const uint32_t* s_tile_u32 = reinterpret_cast<const uint32_t*>(s_tile4[warp]);

    const int r_base = (lane & 3) * 2;
    const int c0 = lane >> 2;
    const int c1 = c0 + 8;
    const int K_pad = tk_count * 16;
    const int N_pad = tn_count * 16;
    OutT* dst_mat = out_w + (size_t)slot * (size_t)K_pad * (size_t)N_pad;
    const int k0 = tk * 16;
    const int n0 = tn * 16;

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t w = exl3_extract_window(s_tile_u32, lane * 8 + j, k_half2);
        float val;
        if constexpr (CB_CONST >= 0) {
            val = exl3_decode_f_t<CB_CONST>(w);
        } else {
            val = exl3_decode_f(w, cb);
        }
        const int r = r_base + (j & 1) + ((j & 2) ? 8 : 0);
        const int c = (j & 4) ? c1 : c0;
        dst_mat[(size_t)(k0 + r) * (size_t)N_pad + (size_t)(n0 + c)] = from_f32<OutT>(val);
    }
}

template <typename ActT, int MAX_M, int CB, bool SPLIT_K>
__global__ void exl3_gemv_f32_kernel(
    const ActT* __restrict__ x_h,
    const uint16_t* __restrict__ trellis,
    float* __restrict__ y_f32,
    int M,
    int tk_count,
    int tn_count,
    int k_half2,
    int split_k
) {
    const int tn = blockIdx.x;
    const int sk = blockIdx.y;
    if (tn >= tn_count || sk >= split_k) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    constexpr int NWARPS = 8;

    const int K_pad = tk_count * 16;
    const int N_pad = tn_count * 16;
    const size_t tile_stride_u16 = (size_t)(k_half2 << 3);

    __shared__ uint4 s_tile4[NWARPS][16];
    __shared__ float s_x[NWARPS][MAX_M][16];
    __shared__ float s_reduce[NWARPS][MAX_M][16];

    float acc0[MAX_M];
    float acc1[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    const int r0 = (lane & 3) * 2;
    const int r1 = r0 + 1;
    const int r2 = r0 + 8;
    const int r3 = r0 + 9;

    const int tk_per_split = (tk_count + split_k - 1) / split_k;
    const int tk_begin = sk * tk_per_split;
    const int tk_end = min(tk_count, tk_begin + tk_per_split);
    const uint32_t* s_tile_u32 = reinterpret_cast<const uint32_t*>(s_tile4[warp]);

    for (int tk = tk_begin + warp; tk < tk_end; tk += NWARPS) {
        const uint4* tile_ptr4 = reinterpret_cast<const uint4*>(
            trellis + ((size_t)tk * (size_t)tn_count + (size_t)tn) * tile_stride_u16
        );
        if (lane < k_half2) {
            s_tile4[warp][lane] = __ldg(tile_ptr4 + lane);
        }
        for (int idx = lane; idx < M * 16; idx += 32) {
            const int m = idx >> 4;
            const int rk = idx & 15;
            s_x[warp][m][rk] = to_f32(x_h[(size_t)m * (size_t)K_pad + (size_t)(tk * 16 + rk)]);
        }
        __syncwarp();

        const float w0 = exl3_decode_f_t<CB>(exl3_extract_window(s_tile_u32, lane * 8 + 0, k_half2));
        const float w1 = exl3_decode_f_t<CB>(exl3_extract_window(s_tile_u32, lane * 8 + 1, k_half2));
        const float w2 = exl3_decode_f_t<CB>(exl3_extract_window(s_tile_u32, lane * 8 + 2, k_half2));
        const float w3 = exl3_decode_f_t<CB>(exl3_extract_window(s_tile_u32, lane * 8 + 3, k_half2));
        const float w4 = exl3_decode_f_t<CB>(exl3_extract_window(s_tile_u32, lane * 8 + 4, k_half2));
        const float w5 = exl3_decode_f_t<CB>(exl3_extract_window(s_tile_u32, lane * 8 + 5, k_half2));
        const float w6 = exl3_decode_f_t<CB>(exl3_extract_window(s_tile_u32, lane * 8 + 6, k_half2));
        const float w7 = exl3_decode_f_t<CB>(exl3_extract_window(s_tile_u32, lane * 8 + 7, k_half2));

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const float x0 = s_x[warp][m][r0];
                const float x1 = s_x[warp][m][r1];
                const float x2 = s_x[warp][m][r2];
                const float x3 = s_x[warp][m][r3];
                acc0[m] = fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, fmaf(w3, x3, acc0[m]))));
                acc1[m] = fmaf(w4, x0, fmaf(w5, x1, fmaf(w6, x2, fmaf(w7, x3, acc1[m]))));
            }
        }
    }

    const int c0 = lane >> 2;
    const int c1 = c0 + 8;
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v0 = acc0[m];
            float v1 = acc1[m];
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 1);
            v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, 2);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 1);
            v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, 2);
            if ((lane & 3) == 0) {
                s_reduce[warp][m][c0] = v0;
                s_reduce[warp][m][c1] = v1;
            }
        }
    }
    __syncthreads();

    if (warp == 0) {
        for (int idx = lane; idx < M * 16; idx += 32) {
            const int m = idx >> 4;
            const int c = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < NWARPS; ++w) {
                sum += s_reduce[w][m][c];
            }
            float* dst = y_f32 + (size_t)m * (size_t)N_pad + (size_t)(tn * 16 + c);
            if constexpr (SPLIT_K) {
                atomicAdd(dst, sum);
            } else {
                *dst = sum;
            }
        }
    }
}

template <typename ActT, int MAX_M, int CB>
static void launch_exl3_gemv_cb(
    const ActT* xp, const uint16_t* tp, float* yp,
    int M, int tk_count, int tn_count, int k_half2, int split_k, cudaStream_t stream
) {
    dim3 grid(static_cast<unsigned>(tn_count), static_cast<unsigned>(split_k), 1);
    dim3 block(32, 8, 1);
    if (split_k > 1) {
        exl3_gemv_f32_kernel<ActT, MAX_M, CB, true><<<grid, block, 0, stream>>>(
            xp, tp, yp, M, tk_count, tn_count, k_half2, split_k
        );
    } else {
        exl3_gemv_f32_kernel<ActT, MAX_M, CB, false><<<grid, block, 0, stream>>>(
            xp, tp, yp, M, tk_count, tn_count, k_half2, 1
        );
    }
}

template <typename ActT, int MAX_M>
static void launch_exl3_gemv_m(
    const ActT* xp, const uint16_t* tp, float* yp,
    int M, int tk_count, int tn_count, int k_half2, int cb, int split_k, cudaStream_t stream
) {
    if (cb == 0) {
        launch_exl3_gemv_cb<ActT, MAX_M, 0>(xp, tp, yp, M, tk_count, tn_count, k_half2, split_k, stream);
    } else if (cb == 1) {
        launch_exl3_gemv_cb<ActT, MAX_M, 1>(xp, tp, yp, M, tk_count, tn_count, k_half2, split_k, stream);
    } else {
        launch_exl3_gemv_cb<ActT, MAX_M, 2>(xp, tp, yp, M, tk_count, tn_count, k_half2, split_k, stream);
    }
}

template <typename ActT>
static void launch_exl3_gemv_f32_t(
    const void* x_h, const void* trellis, void* y_f32,
    int M, int tk_count, int tn_count, int k_half2, int cb, cudaStream_t stream
) {
    int split_k = 1;
    if (tn_count < 1024 && tk_count >= 16) {
        int want = (1024 + tn_count - 1) / tn_count;
        int max_sk = tk_count / 8;
        split_k = want;
        if (split_k > max_sk) split_k = max_sk;
        if (split_k > 8) split_k = 8;
        if (split_k < 1) split_k = 1;
    }
    if (split_k > 1) {
        cudaMemsetAsync(y_f32, 0, (size_t)M * (size_t)(tn_count * 16) * sizeof(float), stream);
    }
    const ActT* xp = reinterpret_cast<const ActT*>(x_h);
    const uint16_t* tp = reinterpret_cast<const uint16_t*>(trellis);
    float* yp = reinterpret_cast<float*>(y_f32);
    if (M <= 1) {
        launch_exl3_gemv_m<ActT, 1>(xp, tp, yp, M, tk_count, tn_count, k_half2, cb, split_k, stream);
    } else if (M <= 4) {
        launch_exl3_gemv_m<ActT, 4>(xp, tp, yp, M, tk_count, tn_count, k_half2, cb, split_k, stream);
    } else if (M <= 8) {
        launch_exl3_gemv_m<ActT, 8>(xp, tp, yp, M, tk_count, tn_count, k_half2, cb, split_k, stream);
    } else {
        launch_exl3_gemv_m<ActT, 16>(xp, tp, yp, M, tk_count, tn_count, k_half2, cb, split_k, stream);
    }
}

template <typename ActT>
__global__ void exl3_moe_had_in_kernel(
    const ActT* __restrict__ x,
    ActT* __restrict__ x_h,
    const int64_t* __restrict__ suh_ptrs,
    const int32_t* __restrict__ topk_ids,
    int num_pairs,
    int top_k,
    int num_experts,
    int in_dim,
    int K_pad,
    int share_input
) {
    const int pair = blockIdx.x;
    const int blk = blockIdx.y;
    if (pair >= num_pairs) return;
    const int e = topk_ids[pair];
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;
    ActT* out_row = x_h + (size_t)pair * (size_t)K_pad;
    if (e < 0 || e >= num_experts) {
        out_row[base + 0] = from_f32<ActT>(0.0f);
        out_row[base + 1] = from_f32<ActT>(0.0f);
        out_row[base + 2] = from_f32<ActT>(0.0f);
        out_row[base + 3] = from_f32<ActT>(0.0f);
        return;
    }
    const int src_row = share_input ? (pair / top_k) : pair;
    const ActT* x_row = x + (size_t)src_row * (size_t)in_dim;
    const __half* suh = reinterpret_cast<const __half*>(suh_ptrs[e]);
    float v0 = ((base + 0 < in_dim) ? to_f32(x_row[base + 0]) : 0.0f) * __half2float(suh[base + 0]);
    float v1 = ((base + 1 < in_dim) ? to_f32(x_row[base + 1]) : 0.0f) * __half2float(suh[base + 1]);
    float v2 = ((base + 2 < in_dim) ? to_f32(x_row[base + 2]) : 0.0f) * __half2float(suh[base + 2]);
    float v3 = ((base + 3 < in_dim) ? to_f32(x_row[base + 3]) : 0.0f) * __half2float(suh[base + 3]);
    hadamard_128_warp(v0, v1, v2, v3, lane);
    out_row[base + 0] = from_f32<ActT>(v0);
    out_row[base + 1] = from_f32<ActT>(v1);
    out_row[base + 2] = from_f32<ActT>(v2);
    out_row[base + 3] = from_f32<ActT>(v3);
}

// Compile-time templated codebook MoE GEMV (CB_CONST = 0,1,2 for uniform codebook, -1 for mixed).
template <typename ActT, int CB_CONST, bool SPLIT_K>
__global__ void exl3_moe_gemv_kernel(
    const ActT* __restrict__ x_h,
    const int64_t* __restrict__ trellis_ptrs,
    const int32_t* __restrict__ k_half2_arr,
    const int32_t* __restrict__ cb_arr,
    const int32_t* __restrict__ topk_ids,
    float* __restrict__ y_f32,
    int num_pairs,
    int num_experts,
    int tk_count,
    int tn_count,
    int split_k
) {
    const int tn = blockIdx.x;
    const int pair = blockIdx.y;
    const int sk = blockIdx.z;
    if (tn >= tn_count || pair >= num_pairs || sk >= split_k) return;
    const int e = topk_ids[pair];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    constexpr int NWARPS = 8;
    const int N_pad = tn_count * 16;

    if (e < 0 || e >= num_experts) {
        if constexpr (!SPLIT_K) {
            if (warp == 0 && lane < 16) {
                y_f32[(size_t)pair * (size_t)N_pad + (size_t)(tn * 16 + lane)] = 0.0f;
            }
        }
        return;
    }

    const uint16_t* trellis = reinterpret_cast<const uint16_t*>(trellis_ptrs[e]);
    const int k_half2 = k_half2_arr[e];
    const int cb = (CB_CONST >= 0) ? CB_CONST : cb_arr[e];
    const int K_pad = tk_count * 16;
    const size_t tile_stride_u16 = (size_t)(k_half2 << 3);

    __shared__ uint4 s_tile4[NWARPS][16];
    __shared__ float s_x[NWARPS][16];
    __shared__ float s_reduce[NWARPS][16];

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int r0 = (lane & 3) * 2;
    const int r1 = r0 + 1;
    const int r2 = r0 + 8;
    const int r3 = r0 + 9;
    const ActT* x_row = x_h + (size_t)pair * (size_t)K_pad;
    const uint32_t* s_tile_u32 = reinterpret_cast<const uint32_t*>(s_tile4[warp]);

    const int tk_per_split = (tk_count + split_k - 1) / split_k;
    const int tk_begin = sk * tk_per_split;
    const int tk_end = min(tk_count, tk_begin + tk_per_split);

    for (int tk = tk_begin + warp; tk < tk_end; tk += NWARPS) {
        const uint4* tile_ptr4 = reinterpret_cast<const uint4*>(
            trellis + ((size_t)tk * (size_t)tn_count + (size_t)tn) * tile_stride_u16
        );
        if (lane < k_half2) {
            s_tile4[warp][lane] = __ldg(tile_ptr4 + lane);
        }
        if (lane < 16) {
            s_x[warp][lane] = to_f32(x_row[tk * 16 + lane]);
        }
        __syncwarp();

        const float x0 = s_x[warp][r0];
        const float x1 = s_x[warp][r1];
        const float x2 = s_x[warp][r2];
        const float x3 = s_x[warp][r3];
        float w0, w1, w2, w3, w4, w5, w6, w7;
        if constexpr (CB_CONST >= 0) {
            w0 = exl3_decode_f_t<CB_CONST>(exl3_extract_window(s_tile_u32, lane * 8 + 0, k_half2));
            w1 = exl3_decode_f_t<CB_CONST>(exl3_extract_window(s_tile_u32, lane * 8 + 1, k_half2));
            w2 = exl3_decode_f_t<CB_CONST>(exl3_extract_window(s_tile_u32, lane * 8 + 2, k_half2));
            w3 = exl3_decode_f_t<CB_CONST>(exl3_extract_window(s_tile_u32, lane * 8 + 3, k_half2));
            w4 = exl3_decode_f_t<CB_CONST>(exl3_extract_window(s_tile_u32, lane * 8 + 4, k_half2));
            w5 = exl3_decode_f_t<CB_CONST>(exl3_extract_window(s_tile_u32, lane * 8 + 5, k_half2));
            w6 = exl3_decode_f_t<CB_CONST>(exl3_extract_window(s_tile_u32, lane * 8 + 6, k_half2));
            w7 = exl3_decode_f_t<CB_CONST>(exl3_extract_window(s_tile_u32, lane * 8 + 7, k_half2));
        } else {
            w0 = exl3_decode_f(exl3_extract_window(s_tile_u32, lane * 8 + 0, k_half2), cb);
            w1 = exl3_decode_f(exl3_extract_window(s_tile_u32, lane * 8 + 1, k_half2), cb);
            w2 = exl3_decode_f(exl3_extract_window(s_tile_u32, lane * 8 + 2, k_half2), cb);
            w3 = exl3_decode_f(exl3_extract_window(s_tile_u32, lane * 8 + 3, k_half2), cb);
            w4 = exl3_decode_f(exl3_extract_window(s_tile_u32, lane * 8 + 4, k_half2), cb);
            w5 = exl3_decode_f(exl3_extract_window(s_tile_u32, lane * 8 + 5, k_half2), cb);
            w6 = exl3_decode_f(exl3_extract_window(s_tile_u32, lane * 8 + 6, k_half2), cb);
            w7 = exl3_decode_f(exl3_extract_window(s_tile_u32, lane * 8 + 7, k_half2), cb);
        }

        acc0 = fmaf(w0, x0, fmaf(w1, x1, fmaf(w2, x2, fmaf(w3, x3, acc0))));
        acc1 = fmaf(w4, x0, fmaf(w5, x1, fmaf(w6, x2, fmaf(w7, x3, acc1))));
    }

    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 1);
    acc0 += __shfl_xor_sync(0xFFFFFFFFu, acc0, 2);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 1);
    acc1 += __shfl_xor_sync(0xFFFFFFFFu, acc1, 2);
    if ((lane & 3) == 0) {
        const int c0 = lane >> 2;
        s_reduce[warp][c0] = acc0;
        s_reduce[warp][c0 + 8] = acc1;
    }
    __syncthreads();

    if (warp == 0 && lane < 16) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            sum += s_reduce[w][lane];
        }
        float* dst = y_f32 + (size_t)pair * (size_t)N_pad + (size_t)(tn * 16 + lane);
        if constexpr (SPLIT_K) {
            atomicAdd(dst, sum);
        } else {
            *dst = sum;
        }
    }
}

// Fused MoE middle kernel:
//   g = Had128(g_in) * svh_g
//   u = Had128(u_in) * svh_u
//   m = (idx < inter_dim ? act(g, u) : 0) * suh_d
//   mid_h = Had128(m)
// Eliminates 3 intermediate global memory round-trips in both MoE decode and prefill.
template <typename InT, typename OutT>
__global__ void exl3_moe_mid_act_had_kernel(
    const InT* __restrict__ g_in,
    const InT* __restrict__ u_in,
    OutT* __restrict__ mid_h,
    const int64_t* __restrict__ svh_g_ptrs,
    const int64_t* __restrict__ svh_u_ptrs,
    const int64_t* __restrict__ suh_d_ptrs,
    const int32_t* __restrict__ expert_ids,
    int num_pairs,
    int num_experts,
    int inter_pad,
    int inter_dim,
    int act_kind
) {
    const int pair = blockIdx.x;
    const int blk = blockIdx.y;
    if (pair >= num_pairs) return;
    const int e = expert_ids[pair];
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;
    OutT* out_row = mid_h + (size_t)pair * (size_t)inter_pad;
    if (e < 0 || e >= num_experts) {
        out_row[base + 0] = from_f32<OutT>(0.0f);
        out_row[base + 1] = from_f32<OutT>(0.0f);
        out_row[base + 2] = from_f32<OutT>(0.0f);
        out_row[base + 3] = from_f32<OutT>(0.0f);
        return;
    }
    const InT* g_row = g_in + (size_t)pair * (size_t)inter_pad;
    const InT* u_row = u_in + (size_t)pair * (size_t)inter_pad;
    float g0, g1, g2, g3, u0, u1, u2, u3;
    if constexpr (sizeof(InT) == 4) {
        g0 = static_cast<float>(g_row[base + 0]);
        g1 = static_cast<float>(g_row[base + 1]);
        g2 = static_cast<float>(g_row[base + 2]);
        g3 = static_cast<float>(g_row[base + 3]);
        u0 = static_cast<float>(u_row[base + 0]);
        u1 = static_cast<float>(u_row[base + 1]);
        u2 = static_cast<float>(u_row[base + 2]);
        u3 = static_cast<float>(u_row[base + 3]);
    } else {
        g0 = to_f32(g_row[base + 0]);
        g1 = to_f32(g_row[base + 1]);
        g2 = to_f32(g_row[base + 2]);
        g3 = to_f32(g_row[base + 3]);
        u0 = to_f32(u_row[base + 0]);
        u1 = to_f32(u_row[base + 1]);
        u2 = to_f32(u_row[base + 2]);
        u3 = to_f32(u_row[base + 3]);
    }
    hadamard_128_warp(g0, g1, g2, g3, lane);
    hadamard_128_warp(u0, u1, u2, u3, lane);

    const __half* svh_g = reinterpret_cast<const __half*>(svh_g_ptrs[e]);
    const __half* svh_u = reinterpret_cast<const __half*>(svh_u_ptrs[e]);
    const __half* suh_d = reinterpret_cast<const __half*>(suh_d_ptrs[e]);
    g0 *= __half2float(svh_g[base + 0]);
    g1 *= __half2float(svh_g[base + 1]);
    g2 *= __half2float(svh_g[base + 2]);
    g3 *= __half2float(svh_g[base + 3]);
    u0 *= __half2float(svh_u[base + 0]);
    u1 *= __half2float(svh_u[base + 1]);
    u2 *= __half2float(svh_u[base + 2]);
    u3 *= __half2float(svh_u[base + 3]);

    float m0 = (base + 0 < inter_dim) ? apply_act_f32(g0, u0, act_kind) : 0.0f;
    float m1 = (base + 1 < inter_dim) ? apply_act_f32(g1, u1, act_kind) : 0.0f;
    float m2 = (base + 2 < inter_dim) ? apply_act_f32(g2, u2, act_kind) : 0.0f;
    float m3 = (base + 3 < inter_dim) ? apply_act_f32(g3, u3, act_kind) : 0.0f;

    m0 *= __half2float(suh_d[base + 0]);
    m1 *= __half2float(suh_d[base + 1]);
    m2 *= __half2float(suh_d[base + 2]);
    m3 *= __half2float(suh_d[base + 3]);

    hadamard_128_warp(m0, m1, m2, m3, lane);
    out_row[base + 0] = from_f32<OutT>(m0);
    out_row[base + 1] = from_f32<OutT>(m1);
    out_row[base + 2] = from_f32<OutT>(m2);
    out_row[base + 3] = from_f32<OutT>(m3);
}

template <typename InT, typename OutT>
__global__ void exl3_moe_had_out_kernel(
    const InT* __restrict__ y_in,
    OutT* __restrict__ y_out,
    const int64_t* __restrict__ svh_ptrs,
    const float* __restrict__ weights_f32,
    const int32_t* __restrict__ topk_ids,
    int num_pairs,
    int num_experts,
    int N_pad,
    int out_dim
) {
    const int pair = blockIdx.x;
    const int blk = blockIdx.y;
    if (pair >= num_pairs) return;
    const int e = topk_ids[pair];
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;
    OutT* out_row = y_out + (size_t)pair * (size_t)out_dim;
    if (e < 0 || e >= num_experts) {
        if (base + 0 < out_dim) out_row[base + 0] = from_f32<OutT>(0.0f);
        if (base + 1 < out_dim) out_row[base + 1] = from_f32<OutT>(0.0f);
        if (base + 2 < out_dim) out_row[base + 2] = from_f32<OutT>(0.0f);
        if (base + 3 < out_dim) out_row[base + 3] = from_f32<OutT>(0.0f);
        return;
    }
    const InT* in_row = y_in + (size_t)pair * (size_t)N_pad;
    const __half* svh = reinterpret_cast<const __half*>(svh_ptrs[e]);
    float v0, v1, v2, v3;
    if constexpr (sizeof(InT) == 4) {
        v0 = static_cast<float>(in_row[base + 0]);
        v1 = static_cast<float>(in_row[base + 1]);
        v2 = static_cast<float>(in_row[base + 2]);
        v3 = static_cast<float>(in_row[base + 3]);
    } else {
        v0 = to_f32(in_row[base + 0]);
        v1 = to_f32(in_row[base + 1]);
        v2 = to_f32(in_row[base + 2]);
        v3 = to_f32(in_row[base + 3]);
    }
    hadamard_128_warp(v0, v1, v2, v3, lane);
    const float w_scale = (weights_f32 != nullptr) ? weights_f32[pair] : 1.0f;
    if (base + 0 < out_dim) out_row[base + 0] = from_f32<OutT>(v0 * __half2float(svh[base + 0]) * w_scale);
    if (base + 1 < out_dim) out_row[base + 1] = from_f32<OutT>(v1 * __half2float(svh[base + 1]) * w_scale);
    if (base + 2 < out_dim) out_row[base + 2] = from_f32<OutT>(v2 * __half2float(svh[base + 2]) * w_scale);
    if (base + 3 < out_dim) out_row[base + 3] = from_f32<OutT>(v3 * __half2float(svh[base + 3]) * w_scale);
}

template <typename ActT, int CB_CONST>
static void launch_moe_gemv_cb(
    const ActT* x_h, const int64_t* trellis_ptrs, const int32_t* k_half2_arr,
    const int32_t* cb_arr, const int32_t* topk_ids, float* y_f32,
    int num_pairs, int num_experts, int tk_count, int tn_count, int split_k, cudaStream_t stream
) {
    if (split_k > 1) {
        exl3_moe_gemv_kernel<ActT, CB_CONST, true><<<dim3(tn_count, num_pairs, split_k), dim3(32, 8, 1), 0, stream>>>(
            x_h, trellis_ptrs, k_half2_arr, cb_arr, topk_ids, y_f32,
            num_pairs, num_experts, tk_count, tn_count, split_k
        );
    } else {
        exl3_moe_gemv_kernel<ActT, CB_CONST, false><<<dim3(tn_count, num_pairs, 1), dim3(32, 8, 1), 0, stream>>>(
            x_h, trellis_ptrs, k_half2_arr, cb_arr, topk_ids, y_f32,
            num_pairs, num_experts, tk_count, tn_count, 1
        );
    }
}

template <typename ActT>
static void launch_moe_gemv_dispatch(
    const ActT* x_h, const int64_t* trellis_ptrs, const int32_t* k_half2_arr,
    const int32_t* cb_arr, const int32_t* topk_ids, float* y_f32,
    int num_pairs, int num_experts, int tk_count, int tn_count, int uniform_cb, cudaStream_t stream
) {
    const int N_pad = tn_count * 16;
    int split_k = 1;
    int total_blks = tn_count * num_pairs;
    if (total_blks < 1024 && tk_count >= 16) {
        int want = (1024 + total_blks - 1) / total_blks;
        int max_sk = tk_count / 8;
        split_k = want;
        if (split_k > max_sk) split_k = max_sk;
        if (split_k > 4) split_k = 4;
        if (split_k < 1) split_k = 1;
    }
    if (split_k > 1) {
        cudaMemsetAsync(y_f32, 0, (size_t)num_pairs * (size_t)N_pad * sizeof(float), stream);
    }
    if (uniform_cb == 0) {
        launch_moe_gemv_cb<ActT, 0>(x_h, trellis_ptrs, k_half2_arr, cb_arr, topk_ids, y_f32, num_pairs, num_experts, tk_count, tn_count, split_k, stream);
    } else if (uniform_cb == 1) {
        launch_moe_gemv_cb<ActT, 1>(x_h, trellis_ptrs, k_half2_arr, cb_arr, topk_ids, y_f32, num_pairs, num_experts, tk_count, tn_count, split_k, stream);
    } else if (uniform_cb == 2) {
        launch_moe_gemv_cb<ActT, 2>(x_h, trellis_ptrs, k_half2_arr, cb_arr, topk_ids, y_f32, num_pairs, num_experts, tk_count, tn_count, split_k, stream);
    } else {
        launch_moe_gemv_cb<ActT, -1>(x_h, trellis_ptrs, k_half2_arr, cb_arr, topk_ids, y_f32, num_pairs, num_experts, tk_count, tn_count, split_k, stream);
    }
}

template <typename ActT>
static void launch_exl3_moe_t(
    const void* x, void* x_h, void* y_f32, void* y_out,
    const int64_t* trellis_ptrs, const int64_t* suh_ptrs, const int64_t* svh_ptrs,
    const int32_t* k_half2_arr, const int32_t* cb_arr, const int32_t* topk_ids,
    int num_pairs, int top_k, int num_experts,
    int in_dim, int tk_count, int tn_count, int out_dim, int share_input,
    cudaStream_t stream
) {
    const int K_pad = tk_count * 16;
    const int N_pad = tn_count * 16;
    exl3_moe_had_in_kernel<ActT><<<dim3(num_pairs, K_pad / 128, 1), dim3(32, 1, 1), 0, stream>>>(
        reinterpret_cast<const ActT*>(x), reinterpret_cast<ActT*>(x_h),
        suh_ptrs, topk_ids, num_pairs, top_k, num_experts, in_dim, K_pad, share_input
    );
    launch_moe_gemv_dispatch<ActT>(
        reinterpret_cast<const ActT*>(x_h), trellis_ptrs, k_half2_arr, cb_arr, topk_ids,
        reinterpret_cast<float*>(y_f32), num_pairs, num_experts, tk_count, tn_count, -1, stream
    );
    exl3_moe_had_out_kernel<float, ActT><<<dim3(num_pairs, N_pad / 128, 1), dim3(32, 1, 1), 0, stream>>>(
        reinterpret_cast<const float*>(y_f32), reinterpret_cast<ActT*>(y_out),
        svh_ptrs, nullptr, topk_ids, num_pairs, num_experts, N_pad, out_dim
    );
}

// ============================================================================
// EXL3 v4: In-Register Tensor-Core mma.sync.m16n8k16 Kernels (sm_80+)
// Zero W_hat global HBM traffic; optional in-smem 128-pt Hadamard Out fusion.
// ============================================================================

template <typename ActT>
__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
);

template <>
__device__ __forceinline__ void mma_m16n8k16_f32<__nv_bfloat16>(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template <>
__device__ __forceinline__ void mma_m16n8k16_f32<__half>(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template <typename ActT>
__device__ __forceinline__ uint32_t pack_h_pair_for_mma(__half h0, __half h1);

template <>
__device__ __forceinline__ uint32_t pack_h_pair_for_mma<__nv_bfloat16>(__half h0, __half h1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat162 b2 = __floats2bfloat162_rn(__half2float(h0), __half2float(h1));
    return *reinterpret_cast<const uint32_t*>(&b2);
#else
    uint16_t b0 = __bfloat16_as_ushort(__float2bfloat16_rn(__half2float(h0)));
    uint16_t b1 = __bfloat16_as_ushort(__float2bfloat16_rn(__half2float(h1)));
    return static_cast<uint32_t>(b0) | (static_cast<uint32_t>(b1) << 16);
#endif
}

template <>
__device__ __forceinline__ uint32_t pack_h_pair_for_mma<__half>(__half h0, __half h1) {
    __half2 h2 = __halves2half2(h0, h1);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

template <typename ActT, int CB_CONST>
__device__ __forceinline__ void decode_trellis_mma_b(
    const uint32_t* __restrict__ s_tile_u32,
    int lane,
    int k_half2,
    int cb_runtime,
    uint32_t& b0L, uint32_t& b1L, uint32_t& b0R, uint32_t& b1R
) {
    const int p0 = lane * 8;
    __half h[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t w = exl3_extract_window(s_tile_u32, p0 + j, k_half2);
        if constexpr (CB_CONST >= 0) {
            h[j] = exl3_decode_h_t<CB_CONST>(w);
        } else {
            if (cb_runtime == 0) h[j] = exl3_decode_h_t<0>(w);
            else if (cb_runtime == 1) h[j] = exl3_decode_h_t<1>(w);
            else h[j] = exl3_decode_h_t<2>(w);
        }
    }
    b0L = pack_h_pair_for_mma<ActT>(h[0], h[1]);
    b1L = pack_h_pair_for_mma<ActT>(h[2], h[3]);
    b0R = pack_h_pair_for_mma<ActT>(h[4], h[5]);
    b1R = pack_h_pair_for_mma<ActT>(h[6], h[7]);
}

// ============================================================================
// EXL3 v4.1 Decode / Low-Batch MMA (M <= 32):
// Zero-barrier BN=16, KW=8 L1-__ldg Tensor-Core MMA!
// 8 warps per 16-col trellis slice split K (tk += 8) with ZERO __syncthreads()
// inside the K-loop, 8x more blocks than BN=128, and a single 256-thread
// warp-reduction epilogue into coalesced FP32 (L2-resident for Hadamard Out).
// ============================================================================
template <typename ActT, int BM, int CB, bool SPLIT_K>
__global__ void exl3_mma_kw8_kernel(
    const ActT* __restrict__ x_h,
    const uint16_t* __restrict__ trellis,
    float* __restrict__ y_f32,
    int M,
    int tk_count,
    int tn_count,
    int k_half2,
    int split_k
) {
    constexpr int M_TILES = BM / 16;
    const int tn = blockIdx.x;
    const int m0 = blockIdx.y * BM;
    const int sk = blockIdx.z;
    if (tn >= tn_count || m0 >= M || sk >= split_k) return;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid_flat = warp * 32 + lane;
    const int groupID = lane >> 2;
    const int tid = lane & 3;

    const int K_pad = tk_count * 16;
    const int N_pad = tn_count * 16;
    const size_t tile_stride_u16 = (size_t)(k_half2 << 3);

    __shared__ __align__(16) uint4 s_tile4[8][16];
    __shared__ float s_red[8][16][17];
    const uint32_t* s_tile_u32 = reinterpret_cast<const uint32_t*>(s_tile4[warp]);

    float acc[M_TILES][2][4];
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
#pragma unroll
        for (int hn = 0; hn < 2; ++hn)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[mi][hn][r] = 0.0f;

    const int tk_per_split = (tk_count + split_k - 1) / split_k;
    const int tk_begin = sk * tk_per_split;
    const int tk_end = min(tk_count, tk_begin + tk_per_split);

    for (int tk = tk_begin + warp; tk < tk_end; tk += 8) {
        const uint4* tile_ptr4 = reinterpret_cast<const uint4*>(
            trellis + ((size_t)tk * (size_t)tn_count + (size_t)tn) * tile_stride_u16
        );
        if (lane < k_half2) {
            s_tile4[warp][lane] = __ldg(tile_ptr4 + lane);
        }
        __syncwarp();

        uint32_t b0L, b1L, b0R, b1R;
        decode_trellis_mma_b<ActT, CB>(s_tile_u32, lane, k_half2, CB, b0L, b1L, b0R, b1R);

        const int k_base = tk * 16 + tid * 2;
#pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            const int r0 = m0 + mi * 16 + groupID;
            const int r1 = r0 + 8;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (r0 < M) {
                const ActT* rp0 = x_h + (size_t)r0 * (size_t)K_pad + (size_t)k_base;
                a0 = __ldg(reinterpret_cast<const uint32_t*>(rp0));
                a2 = __ldg(reinterpret_cast<const uint32_t*>(rp0 + 8));
            }
            if (r1 < M) {
                const ActT* rp1 = x_h + (size_t)r1 * (size_t)K_pad + (size_t)k_base;
                a1 = __ldg(reinterpret_cast<const uint32_t*>(rp1));
                a3 = __ldg(reinterpret_cast<const uint32_t*>(rp1 + 8));
            }
            mma_m16n8k16_f32<ActT>(
                acc[mi][0][0], acc[mi][0][1], acc[mi][0][2], acc[mi][0][3],
                a0, a1, a2, a3, b0L, b1L
            );
            mma_m16n8k16_f32<ActT>(
                acc[mi][1][0], acc[mi][1][1], acc[mi][1][2], acc[mi][1][3],
                a0, a1, a2, a3, b0R, b1R
            );
        }
    }

    const int rr = tid_flat >> 4;
    const int cc = tid_flat & 15;
    const int col = tn * 16 + cc;
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        s_red[warp][groupID][tid * 2 + 0] = acc[mi][0][0];
        s_red[warp][groupID][tid * 2 + 1] = acc[mi][0][1];
        s_red[warp][groupID + 8][tid * 2 + 0] = acc[mi][0][2];
        s_red[warp][groupID + 8][tid * 2 + 1] = acc[mi][0][3];
        s_red[warp][groupID][8 + tid * 2 + 0] = acc[mi][1][0];
        s_red[warp][groupID][8 + tid * 2 + 1] = acc[mi][1][1];
        s_red[warp][groupID + 8][8 + tid * 2 + 0] = acc[mi][1][2];
        s_red[warp][groupID + 8][8 + tid * 2 + 1] = acc[mi][1][3];
        __syncthreads();

        const int row = m0 + mi * 16 + rr;
        if (row < M) {
            float sum = s_red[0][rr][cc] + s_red[1][rr][cc] + s_red[2][rr][cc] + s_red[3][rr][cc]
                      + s_red[4][rr][cc] + s_red[5][rr][cc] + s_red[6][rr][cc] + s_red[7][rr][cc];
            float* dst = y_f32 + (size_t)row * (size_t)N_pad + (size_t)col;
            if constexpr (SPLIT_K) {
                atomicAdd(dst, sum);
            } else {
                *dst = sum;
            }
        }
        if (mi + 1 < M_TILES) __syncthreads();
    }
}

// ============================================================================
// EXL3 v4.1 Prefill MMA (M > 32):
// Zero-barrier BN=128, NW=4, KW=2, BM=64 L1-__ldg Tensor-Core MMA with
// Fused In-Smem 128-pt Hadamard Out (zero W_hat, zero y_f32, zero K-barriers!).
// ============================================================================
template <typename ActT, int BM, int CB>
__global__ void exl3_mma_prefill_kw2_kernel(
    const ActT* __restrict__ x_h,
    const uint16_t* __restrict__ trellis,
    ActT* __restrict__ y_out,
    const __half* __restrict__ svh,
    const ActT* __restrict__ bias,
    int M,
    int tk_count,
    int tn_count,
    int k_half2,
    int out_dim,
    int out_stride
) {
    constexpr int M_TILES = BM / 16;
    const int n_blk = blockIdx.x;
    const int m0 = blockIdx.y * BM;
    if (m0 >= M || (n_blk * 8) >= tn_count) return;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int nw = warp & 3;
    const int kw = warp >> 2;
    const int groupID = lane >> 2;
    const int tid = lane & 3;

    const int K_pad = tk_count * 16;
    const int tn_block = n_blk * 8;
    const int col_block = n_blk * 128;
    const size_t tile_stride_u16 = (size_t)(k_half2 << 3);

    __shared__ __align__(16) uint4 s_tile4[8][16];
    __shared__ float s_out[16][132];
    const uint32_t* s_tile_u32 = reinterpret_cast<const uint32_t*>(s_tile4[warp]);

    float acc[M_TILES][2][2][4];
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int hn = 0; hn < 2; ++hn)
#pragma unroll
                for (int r = 0; r < 4; ++r) acc[mi][ni][hn][r] = 0.0f;

    for (int tk = kw; tk < tk_count; tk += 2) {
        const int k_base = tk * 16 + tid * 2;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int tn = tn_block + nw * 2 + ni;
            const uint4* tile_ptr4 = reinterpret_cast<const uint4*>(
                trellis + ((size_t)tk * (size_t)tn_count + (size_t)tn) * tile_stride_u16
            );
            if (lane < k_half2) {
                s_tile4[warp][lane] = __ldg(tile_ptr4 + lane);
            }
            __syncwarp();

            uint32_t b0L, b1L, b0R, b1R;
            decode_trellis_mma_b<ActT, CB>(s_tile_u32, lane, k_half2, CB, b0L, b1L, b0R, b1R);

#pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int r0 = m0 + mi * 16 + groupID;
                const int r1 = r0 + 8;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                if (r0 < M) {
                    const ActT* rp0 = x_h + (size_t)r0 * (size_t)K_pad + (size_t)k_base;
                    a0 = __ldg(reinterpret_cast<const uint32_t*>(rp0));
                    a2 = __ldg(reinterpret_cast<const uint32_t*>(rp0 + 8));
                }
                if (r1 < M) {
                    const ActT* rp1 = x_h + (size_t)r1 * (size_t)K_pad + (size_t)k_base;
                    a1 = __ldg(reinterpret_cast<const uint32_t*>(rp1));
                    a3 = __ldg(reinterpret_cast<const uint32_t*>(rp1 + 8));
                }
                mma_m16n8k16_f32<ActT>(
                    acc[mi][ni][0][0], acc[mi][ni][0][1], acc[mi][ni][0][2], acc[mi][ni][0][3],
                    a0, a1, a2, a3, b0L, b1L
                );
                mma_m16n8k16_f32<ActT>(
                    acc[mi][ni][1][0], acc[mi][ni][1][1], acc[mi][ni][1][2], acc[mi][ni][1][3],
                    a0, a1, a2, a3, b0R, b1R
                );
            }
        }
    }

#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        if (kw == 0) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni)
#pragma unroll
                for (int hn = 0; hn < 2; ++hn) {
                    const int cl = nw * 32 + ni * 16 + hn * 8 + tid * 2;
                    s_out[groupID][cl + 0] = acc[mi][ni][hn][0];
                    s_out[groupID][cl + 1] = acc[mi][ni][hn][1];
                    s_out[groupID + 8][cl + 0] = acc[mi][ni][hn][2];
                    s_out[groupID + 8][cl + 1] = acc[mi][ni][hn][3];
                }
        }
        __syncthreads();
        if (kw == 1) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni)
#pragma unroll
                for (int hn = 0; hn < 2; ++hn) {
                    const int cl = nw * 32 + ni * 16 + hn * 8 + tid * 2;
                    s_out[groupID][cl + 0] += acc[mi][ni][hn][0];
                    s_out[groupID][cl + 1] += acc[mi][ni][hn][1];
                    s_out[groupID + 8][cl + 0] += acc[mi][ni][hn][2];
                    s_out[groupID + 8][cl + 1] += acc[mi][ni][hn][3];
                }
        }
        __syncthreads();
#pragma unroll
        for (int r = warp; r < 16; r += 8) {
            const int row = m0 + mi * 16 + r;
            if (row < M) {
                const int lb = lane * 4;
                float v0 = s_out[r][lb + 0];
                float v1 = s_out[r][lb + 1];
                float v2 = s_out[r][lb + 2];
                float v3 = s_out[r][lb + 3];
                hadamard_128_warp(v0, v1, v2, v3, lane);
                const int cbase = col_block + lb;
                if (svh != nullptr) {
                    v0 *= __half2float(svh[cbase + 0]);
                    v1 *= __half2float(svh[cbase + 1]);
                    v2 *= __half2float(svh[cbase + 2]);
                    v3 *= __half2float(svh[cbase + 3]);
                }
                if (bias != nullptr) {
                    if (cbase + 0 < out_dim) v0 += to_f32(bias[cbase + 0]);
                    if (cbase + 1 < out_dim) v1 += to_f32(bias[cbase + 1]);
                    if (cbase + 2 < out_dim) v2 += to_f32(bias[cbase + 2]);
                    if (cbase + 3 < out_dim) v3 += to_f32(bias[cbase + 3]);
                }
                ActT* y_row = y_out + (size_t)row * (size_t)out_stride;
                if (cbase + 0 < out_dim) y_row[cbase + 0] = from_f32<ActT>(v0);
                if (cbase + 1 < out_dim) y_row[cbase + 1] = from_f32<ActT>(v1);
                if (cbase + 2 < out_dim) y_row[cbase + 2] = from_f32<ActT>(v2);
                if (cbase + 3 < out_dim) y_row[cbase + 3] = from_f32<ActT>(v3);
            }
        }
        if (mi + 1 < M_TILES) __syncthreads();
    }
}

struct Exl3MultiPartDesc {
    const uint16_t* trellis[3];
    const __half* svh[3];
    int k_half2[3];
    int cb[3];
    int tn_count[3];
    int out_dim[3];
    int out_col_off[3];
    int tn_end[3];
    int had_end[3];
    int npad_off[3];
    int num_parts;
    int total_n_pad;
};

// Low-batch multi-projection zero-barrier BN=16, KW=8 Tensor-Core MMA -> y_f32.
template <typename ActT, int BM, int CB_CONST>
__global__ void exl3_mma_multi_kw8_kernel(
    const ActT* __restrict__ x_h,
    float* __restrict__ y_f32,
    Exl3MultiPartDesc desc,
    int M,
    int tk_count
) {
    constexpr int M_TILES = BM / 16;
    const int bx = blockIdx.x;
    const int m0 = blockIdx.y * BM;
    if (m0 >= M) return;

    int part = 0;
    int local_tn = bx;
    if (bx < desc.tn_end[0]) {
        part = 0;
        local_tn = bx;
    } else if (desc.num_parts > 1 && bx < desc.tn_end[1]) {
        part = 1;
        local_tn = bx - desc.tn_end[0];
    } else if (desc.num_parts > 2 && bx < desc.tn_end[2]) {
        part = 2;
        local_tn = bx - desc.tn_end[1];
    } else {
        return;
    }

    const uint16_t* trellis = desc.trellis[part];
    const int k_half2 = desc.k_half2[part];
    const int cb_rt = (CB_CONST >= 0) ? CB_CONST : desc.cb[part];
    const int tn_count = desc.tn_count[part];
    const int npad_off = desc.npad_off[part];
    const int total_n_pad = desc.total_n_pad;

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid_flat = warp * 32 + lane;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int K_pad = tk_count * 16;
    const size_t tile_stride_u16 = (size_t)(k_half2 << 3);

    __shared__ __align__(16) uint4 s_tile4[8][16];
    __shared__ float s_red[8][16][17];
    const uint32_t* s_tile_u32 = reinterpret_cast<const uint32_t*>(s_tile4[warp]);

    float acc[M_TILES][2][4];
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
#pragma unroll
        for (int hn = 0; hn < 2; ++hn)
#pragma unroll
            for (int r = 0; r < 4; ++r) acc[mi][hn][r] = 0.0f;

    for (int tk = warp; tk < tk_count; tk += 8) {
        const uint4* tile_ptr4 = reinterpret_cast<const uint4*>(
            trellis + ((size_t)tk * (size_t)tn_count + (size_t)local_tn) * tile_stride_u16
        );
        if (lane < k_half2) {
            s_tile4[warp][lane] = __ldg(tile_ptr4 + lane);
        }
        __syncwarp();

        uint32_t b0L, b1L, b0R, b1R;
        decode_trellis_mma_b<ActT, CB_CONST>(s_tile_u32, lane, k_half2, cb_rt, b0L, b1L, b0R, b1R);

        const int k_base = tk * 16 + tid * 2;
#pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            const int r0 = m0 + mi * 16 + groupID;
            const int r1 = r0 + 8;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (r0 < M) {
                const ActT* rp0 = x_h + (size_t)r0 * (size_t)K_pad + (size_t)k_base;
                a0 = __ldg(reinterpret_cast<const uint32_t*>(rp0));
                a2 = __ldg(reinterpret_cast<const uint32_t*>(rp0 + 8));
            }
            if (r1 < M) {
                const ActT* rp1 = x_h + (size_t)r1 * (size_t)K_pad + (size_t)k_base;
                a1 = __ldg(reinterpret_cast<const uint32_t*>(rp1));
                a3 = __ldg(reinterpret_cast<const uint32_t*>(rp1 + 8));
            }
            mma_m16n8k16_f32<ActT>(
                acc[mi][0][0], acc[mi][0][1], acc[mi][0][2], acc[mi][0][3],
                a0, a1, a2, a3, b0L, b1L
            );
            mma_m16n8k16_f32<ActT>(
                acc[mi][1][0], acc[mi][1][1], acc[mi][1][2], acc[mi][1][3],
                a0, a1, a2, a3, b0R, b1R
            );
        }
    }

    const int rr = tid_flat >> 4;
    const int cc = tid_flat & 15;
    const int col = npad_off + local_tn * 16 + cc;
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        s_red[warp][groupID][tid * 2 + 0] = acc[mi][0][0];
        s_red[warp][groupID][tid * 2 + 1] = acc[mi][0][1];
        s_red[warp][groupID + 8][tid * 2 + 0] = acc[mi][0][2];
        s_red[warp][groupID + 8][tid * 2 + 1] = acc[mi][0][3];
        s_red[warp][groupID][8 + tid * 2 + 0] = acc[mi][1][0];
        s_red[warp][groupID][8 + tid * 2 + 1] = acc[mi][1][1];
        s_red[warp][groupID + 8][8 + tid * 2 + 0] = acc[mi][1][2];
        s_red[warp][groupID + 8][8 + tid * 2 + 1] = acc[mi][1][3];
        __syncthreads();

        const int row = m0 + mi * 16 + rr;
        if (row < M) {
            float sum = s_red[0][rr][cc] + s_red[1][rr][cc] + s_red[2][rr][cc] + s_red[3][rr][cc]
                      + s_red[4][rr][cc] + s_red[5][rr][cc] + s_red[6][rr][cc] + s_red[7][rr][cc];
            y_f32[(size_t)row * (size_t)total_n_pad + (size_t)col] = sum;
        }
        if (mi + 1 < M_TILES) __syncthreads();
    }
}

// Single-launch fused multi-part Hadamard Out + svh from L2-resident y_f32 -> y_out.
template <typename ActT>
__global__ void exl3_had_128_f32_multi_out_kernel(
    const float* __restrict__ y_f32,
    ActT* __restrict__ y_out,
    Exl3MultiPartDesc desc,
    int M,
    int out_stride
) {
    const int bx = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= M) return;

    int part = 0;
    int local_hb = bx;
    if (bx < desc.had_end[0]) {
        part = 0;
        local_hb = bx;
    } else if (desc.num_parts > 1 && bx < desc.had_end[1]) {
        part = 1;
        local_hb = bx - desc.had_end[0];
    } else if (desc.num_parts > 2 && bx < desc.had_end[2]) {
        part = 2;
        local_hb = bx - desc.had_end[1];
    } else {
        return;
    }

    const int lane = threadIdx.x;
    const int cbase = local_hb * 128 + lane * 4;
    const float* src = y_f32 + (size_t)row * (size_t)desc.total_n_pad + (size_t)(desc.npad_off[part] + cbase);
    float v0 = src[0];
    float v1 = src[1];
    float v2 = src[2];
    float v3 = src[3];
    hadamard_128_warp(v0, v1, v2, v3, lane);

    const __half* svh = desc.svh[part];
    if (svh != nullptr) {
        v0 *= __half2float(svh[cbase + 0]);
        v1 *= __half2float(svh[cbase + 1]);
        v2 *= __half2float(svh[cbase + 2]);
        v3 *= __half2float(svh[cbase + 3]);
    }
    const int out_dim = desc.out_dim[part];
    ActT* dst = y_out + (size_t)row * (size_t)out_stride + (size_t)desc.out_col_off[part];
    if (cbase + 0 < out_dim) dst[cbase + 0] = from_f32<ActT>(v0);
    if (cbase + 1 < out_dim) dst[cbase + 1] = from_f32<ActT>(v1);
    if (cbase + 2 < out_dim) dst[cbase + 2] = from_f32<ActT>(v2);
    if (cbase + 3 < out_dim) dst[cbase + 3] = from_f32<ActT>(v3);
}

// Prefill multi-projection zero-barrier BN=128, NW=4, KW=2, BM=64 + Fused Hadamard Out!
template <typename ActT, int BM, int CB_CONST>
__global__ void exl3_mma_multi_prefill_kw2_kernel(
    const ActT* __restrict__ x_h,
    ActT* __restrict__ y_out,
    Exl3MultiPartDesc desc,
    int M,
    int tk_count,
    int out_stride
) {
    constexpr int M_TILES = BM / 16;
    const int bx = blockIdx.x;
    const int m0 = blockIdx.y * BM;
    if (m0 >= M) return;

    int part = 0;
    int local_n_blk = bx;
    if (bx < desc.had_end[0]) {
        part = 0;
        local_n_blk = bx;
    } else if (desc.num_parts > 1 && bx < desc.had_end[1]) {
        part = 1;
        local_n_blk = bx - desc.had_end[0];
    } else if (desc.num_parts > 2 && bx < desc.had_end[2]) {
        part = 2;
        local_n_blk = bx - desc.had_end[1];
    } else {
        return;
    }

    const uint16_t* trellis = desc.trellis[part];
    const __half* svh = desc.svh[part];
    const int k_half2 = desc.k_half2[part];
    const int cb_rt = (CB_CONST >= 0) ? CB_CONST : desc.cb[part];
    const int tn_count = desc.tn_count[part];
    const int out_dim = desc.out_dim[part];
    const int out_col_off = desc.out_col_off[part];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int nw = warp & 3;
    const int kw = warp >> 2;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int K_pad = tk_count * 16;
    const int tn_block = local_n_blk * 8;
    const int col_block = local_n_blk * 128;
    const size_t tile_stride_u16 = (size_t)(k_half2 << 3);

    __shared__ __align__(16) uint4 s_tile4[8][16];
    __shared__ float s_out[16][132];
    const uint32_t* s_tile_u32 = reinterpret_cast<const uint32_t*>(s_tile4[warp]);

    float acc[M_TILES][2][2][4];
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi)
#pragma unroll
        for (int ni = 0; ni < 2; ++ni)
#pragma unroll
            for (int hn = 0; hn < 2; ++hn)
#pragma unroll
                for (int r = 0; r < 4; ++r) acc[mi][ni][hn][r] = 0.0f;

    for (int tk = kw; tk < tk_count; tk += 2) {
        const int k_base = tk * 16 + tid * 2;
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int tn = tn_block + nw * 2 + ni;
            const uint4* tile_ptr4 = reinterpret_cast<const uint4*>(
                trellis + ((size_t)tk * (size_t)tn_count + (size_t)tn) * tile_stride_u16
            );
            if (lane < k_half2) {
                s_tile4[warp][lane] = __ldg(tile_ptr4 + lane);
            }
            __syncwarp();

            uint32_t b0L, b1L, b0R, b1R;
            decode_trellis_mma_b<ActT, CB_CONST>(s_tile_u32, lane, k_half2, cb_rt, b0L, b1L, b0R, b1R);

#pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                const int r0 = m0 + mi * 16 + groupID;
                const int r1 = r0 + 8;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                if (r0 < M) {
                    const ActT* rp0 = x_h + (size_t)r0 * (size_t)K_pad + (size_t)k_base;
                    a0 = __ldg(reinterpret_cast<const uint32_t*>(rp0));
                    a2 = __ldg(reinterpret_cast<const uint32_t*>(rp0 + 8));
                }
                if (r1 < M) {
                    const ActT* rp1 = x_h + (size_t)r1 * (size_t)K_pad + (size_t)k_base;
                    a1 = __ldg(reinterpret_cast<const uint32_t*>(rp1));
                    a3 = __ldg(reinterpret_cast<const uint32_t*>(rp1 + 8));
                }
                mma_m16n8k16_f32<ActT>(
                    acc[mi][ni][0][0], acc[mi][ni][0][1], acc[mi][ni][0][2], acc[mi][ni][0][3],
                    a0, a1, a2, a3, b0L, b1L
                );
                mma_m16n8k16_f32<ActT>(
                    acc[mi][ni][1][0], acc[mi][ni][1][1], acc[mi][ni][1][2], acc[mi][ni][1][3],
                    a0, a1, a2, a3, b0R, b1R
                );
            }
        }
    }

#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        if (kw == 0) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni)
#pragma unroll
                for (int hn = 0; hn < 2; ++hn) {
                    const int cl = nw * 32 + ni * 16 + hn * 8 + tid * 2;
                    s_out[groupID][cl + 0] = acc[mi][ni][hn][0];
                    s_out[groupID][cl + 1] = acc[mi][ni][hn][1];
                    s_out[groupID + 8][cl + 0] = acc[mi][ni][hn][2];
                    s_out[groupID + 8][cl + 1] = acc[mi][ni][hn][3];
                }
        }
        __syncthreads();
        if (kw == 1) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni)
#pragma unroll
                for (int hn = 0; hn < 2; ++hn) {
                    const int cl = nw * 32 + ni * 16 + hn * 8 + tid * 2;
                    s_out[groupID][cl + 0] += acc[mi][ni][hn][0];
                    s_out[groupID][cl + 1] += acc[mi][ni][hn][1];
                    s_out[groupID + 8][cl + 0] += acc[mi][ni][hn][2];
                    s_out[groupID + 8][cl + 1] += acc[mi][ni][hn][3];
                }
        }
        __syncthreads();
#pragma unroll
        for (int r = warp; r < 16; r += 8) {
            const int row = m0 + mi * 16 + r;
            if (row < M) {
                const int lb = lane * 4;
                float v0 = s_out[r][lb + 0];
                float v1 = s_out[r][lb + 1];
                float v2 = s_out[r][lb + 2];
                float v3 = s_out[r][lb + 3];
                hadamard_128_warp(v0, v1, v2, v3, lane);
                const int cbase = col_block + lb;
                if (svh != nullptr) {
                    v0 *= __half2float(svh[cbase + 0]);
                    v1 *= __half2float(svh[cbase + 1]);
                    v2 *= __half2float(svh[cbase + 2]);
                    v3 *= __half2float(svh[cbase + 3]);
                }
                ActT* y_row = y_out + (size_t)row * (size_t)out_stride + (size_t)out_col_off;
                if (cbase + 0 < out_dim) y_row[cbase + 0] = from_f32<ActT>(v0);
                if (cbase + 1 < out_dim) y_row[cbase + 1] = from_f32<ActT>(v1);
                if (cbase + 2 < out_dim) y_row[cbase + 2] = from_f32<ActT>(v2);
                if (cbase + 3 < out_dim) y_row[cbase + 3] = from_f32<ActT>(v3);
            }
        }
        if (mi + 1 < M_TILES) __syncthreads();
    }
}

// Single-launch zero-W_hat zero-barrier BN=16, KW=8 Tensor-Core MoE prefill kernel!
// tile_meta: [num_m_tiles, 3] int32 = (expert_id, row_start, row_end), row_end - row_start <= 32.
template <typename ActT, int CB_CONST>
__global__ void exl3_moe_mma_grouped_kernel(
    const ActT* __restrict__ x_h,
    const int64_t* __restrict__ trellis_ptrs,
    const int32_t* __restrict__ k_half2_arr,
    const int32_t* __restrict__ cb_arr,
    const int32_t* __restrict__ tile_meta,
    ActT* __restrict__ y_out,
    int num_m_tiles,
    int tk_count,
    int tn_count
) {
    const int tn = blockIdx.x;
    const int mt = blockIdx.y;
    if (mt >= num_m_tiles || tn >= tn_count) return;

    const int e = tile_meta[mt * 3 + 0];
    const int row_start = tile_meta[mt * 3 + 1];
    const int row_end = tile_meta[mt * 3 + 2];
    const int m_len = row_end - row_start;
    if (e < 0 || m_len <= 0) return;

    const uint16_t* trellis = reinterpret_cast<const uint16_t*>(trellis_ptrs[e]);
    const int k_half2 = k_half2_arr[e];
    const int cb_rt = (CB_CONST >= 0) ? CB_CONST : cb_arr[e];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid_flat = warp * 32 + lane;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int K_pad = tk_count * 16;
    const int N_pad = tn_count * 16;
    const size_t tile_stride_u16 = (size_t)(k_half2 << 3);

    __shared__ __align__(16) uint4 s_tile4[8][16];
    __shared__ float s_red[8][16][17];
    const uint32_t* s_tile_u32 = reinterpret_cast<const uint32_t*>(s_tile4[warp]);

    float acc0[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    float acc1[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
    const bool has_m1 = (m_len > 16);

    for (int tk = warp; tk < tk_count; tk += 8) {
        const uint4* tile_ptr4 = reinterpret_cast<const uint4*>(
            trellis + ((size_t)tk * (size_t)tn_count + (size_t)tn) * tile_stride_u16
        );
        if (lane < k_half2) {
            s_tile4[warp][lane] = __ldg(tile_ptr4 + lane);
        }
        __syncwarp();

        uint32_t b0L, b1L, b0R, b1R;
        decode_trellis_mma_b<ActT, CB_CONST>(s_tile_u32, lane, k_half2, cb_rt, b0L, b1L, b0R, b1R);

        const int k_base = tk * 16 + tid * 2;
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (groupID < m_len) {
            const ActT* rp0 = x_h + (size_t)(row_start + groupID) * (size_t)K_pad + (size_t)k_base;
            a0 = __ldg(reinterpret_cast<const uint32_t*>(rp0));
            a2 = __ldg(reinterpret_cast<const uint32_t*>(rp0 + 8));
        }
        if (groupID + 8 < m_len) {
            const ActT* rp1 = x_h + (size_t)(row_start + groupID + 8) * (size_t)K_pad + (size_t)k_base;
            a1 = __ldg(reinterpret_cast<const uint32_t*>(rp1));
            a3 = __ldg(reinterpret_cast<const uint32_t*>(rp1 + 8));
        }
        mma_m16n8k16_f32<ActT>(acc0[0][0], acc0[0][1], acc0[0][2], acc0[0][3], a0, a1, a2, a3, b0L, b1L);
        mma_m16n8k16_f32<ActT>(acc0[1][0], acc0[1][1], acc0[1][2], acc0[1][3], a0, a1, a2, a3, b0R, b1R);

        if (has_m1) {
            uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u;
            if (16 + groupID < m_len) {
                const ActT* rq0 = x_h + (size_t)(row_start + 16 + groupID) * (size_t)K_pad + (size_t)k_base;
                c0 = __ldg(reinterpret_cast<const uint32_t*>(rq0));
                c2 = __ldg(reinterpret_cast<const uint32_t*>(rq0 + 8));
            }
            if (24 + groupID < m_len) {
                const ActT* rq1 = x_h + (size_t)(row_start + 24 + groupID) * (size_t)K_pad + (size_t)k_base;
                c1 = __ldg(reinterpret_cast<const uint32_t*>(rq1));
                c3 = __ldg(reinterpret_cast<const uint32_t*>(rq1 + 8));
            }
            mma_m16n8k16_f32<ActT>(acc1[0][0], acc1[0][1], acc1[0][2], acc1[0][3], c0, c1, c2, c3, b0L, b1L);
            mma_m16n8k16_f32<ActT>(acc1[1][0], acc1[1][1], acc1[1][2], acc1[1][3], c0, c1, c2, c3, b0R, b1R);
        }
    }

    const int rr = tid_flat >> 4;
    const int cc = tid_flat & 15;
    const int col = tn * 16 + cc;

    s_red[warp][groupID][tid * 2 + 0] = acc0[0][0];
    s_red[warp][groupID][tid * 2 + 1] = acc0[0][1];
    s_red[warp][groupID + 8][tid * 2 + 0] = acc0[0][2];
    s_red[warp][groupID + 8][tid * 2 + 1] = acc0[0][3];
    s_red[warp][groupID][8 + tid * 2 + 0] = acc0[1][0];
    s_red[warp][groupID][8 + tid * 2 + 1] = acc0[1][1];
    s_red[warp][groupID + 8][8 + tid * 2 + 0] = acc0[1][2];
    s_red[warp][groupID + 8][8 + tid * 2 + 1] = acc0[1][3];
    __syncthreads();

    if (rr < m_len) {
        float sum = s_red[0][rr][cc] + s_red[1][rr][cc] + s_red[2][rr][cc] + s_red[3][rr][cc]
                  + s_red[4][rr][cc] + s_red[5][rr][cc] + s_red[6][rr][cc] + s_red[7][rr][cc];
        y_out[(size_t)(row_start + rr) * (size_t)N_pad + (size_t)col] = from_f32<ActT>(sum);
    }

    if (has_m1) {
        __syncthreads();
        s_red[warp][groupID][tid * 2 + 0] = acc1[0][0];
        s_red[warp][groupID][tid * 2 + 1] = acc1[0][1];
        s_red[warp][groupID + 8][tid * 2 + 0] = acc1[0][2];
        s_red[warp][groupID + 8][tid * 2 + 1] = acc1[0][3];
        s_red[warp][groupID][8 + tid * 2 + 0] = acc1[1][0];
        s_red[warp][groupID][8 + tid * 2 + 1] = acc1[1][1];
        s_red[warp][groupID + 8][8 + tid * 2 + 0] = acc1[1][2];
        s_red[warp][groupID + 8][8 + tid * 2 + 1] = acc1[1][3];
        __syncthreads();

        if (16 + rr < m_len) {
            float sum = s_red[0][rr][cc] + s_red[1][rr][cc] + s_red[2][rr][cc] + s_red[3][rr][cc]
                      + s_red[4][rr][cc] + s_red[5][rr][cc] + s_red[6][rr][cc] + s_red[7][rr][cc];
            y_out[(size_t)(row_start + 16 + rr) * (size_t)N_pad + (size_t)col] = from_f32<ActT>(sum);
        }
    }
}

// CUDA-graph-safe 1-block grouping kernel for MoE decode (eliminates duplicate expert weight reads).
__global__ void exl3_moe_build_groups_kernel(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ group_expert,
    int32_t* __restrict__ group_count,
    int32_t* __restrict__ group_pairs,
    int num_pairs,
    int num_experts
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    int n_groups = 0;
    for (int g = 0; g < num_pairs; ++g) {
        group_expert[g] = -1;
        group_count[g] = 0;
    }
    for (int p = 0; p < num_pairs; ++p) {
        const int e = topk_ids[p];
        if (e < 0 || e >= num_experts) continue;
        int found = -1;
        for (int g = 0; g < n_groups; ++g) {
            if (group_expert[g] == e && group_count[g] < 16) {
                found = g;
                break;
            }
        }
        if (found < 0) {
            found = n_groups++;
            group_expert[found] = e;
            group_count[found] = 0;
        }
        const int slot = group_count[found]++;
        group_pairs[found * 16 + slot] = p;
    }
}

// CUDA-graph-safe grouped zero-barrier BN=16, KW=8 Tensor-Core MoE decode!
// Reads each active expert's trellis weights ONCE across the batch with 8x more
// blocks than BN=128 and literally ONE __syncthreads() in the entire kernel.
template <typename ActT, int CB_CONST>
__global__ void exl3_moe_mma_decode_grouped_kernel(
    const ActT* __restrict__ x_h,
    const int64_t* __restrict__ trellis_ptrs,
    const int32_t* __restrict__ k_half2_arr,
    const int32_t* __restrict__ cb_arr,
    const int32_t* __restrict__ group_expert,
    const int32_t* __restrict__ group_count,
    const int32_t* __restrict__ group_pairs,
    float* __restrict__ y_f32,
    int num_groups_cap,
    int tk_count,
    int tn_count
) {
    const int tn = blockIdx.x;
    const int g = blockIdx.y;
    if (g >= num_groups_cap || tn >= tn_count) return;

    const int e = __ldg(&group_expert[g]);
    if (e < 0) return;
    const int m_len = __ldg(&group_count[g]);
    if (m_len <= 0) return;

    const uint16_t* trellis = reinterpret_cast<const uint16_t*>(trellis_ptrs[e]);
    const int k_half2 = k_half2_arr[e];
    const int cb_rt = (CB_CONST >= 0) ? CB_CONST : cb_arr[e];

    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid_flat = warp * 32 + lane;
    const int groupID = lane >> 2;
    const int tid = lane & 3;
    const int K_pad = tk_count * 16;
    const int N_pad = tn_count * 16;
    const size_t tile_stride_u16 = (size_t)(k_half2 << 3);

    // Pair indices held in registers — zero s_pairs smem & zero entry barrier!
    const int p0 = (groupID < m_len) ? __ldg(&group_pairs[g * 16 + groupID]) : -1;
    const int p1 = (groupID + 8 < m_len) ? __ldg(&group_pairs[g * 16 + groupID + 8]) : -1;
    const bool has_hi = (m_len > 8);

    __shared__ __align__(16) uint4 s_tile4[8][16];
    __shared__ float s_red[8][16][17];
    const uint32_t* s_tile_u32 = reinterpret_cast<const uint32_t*>(s_tile4[warp]);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float bcc0 = 0.0f, bcc1 = 0.0f, bcc2 = 0.0f, bcc3 = 0.0f;

    for (int tk = warp; tk < tk_count; tk += 8) {
        const uint4* tile_ptr4 = reinterpret_cast<const uint4*>(
            trellis + ((size_t)tk * (size_t)tn_count + (size_t)tn) * tile_stride_u16
        );
        if (lane < k_half2) {
            s_tile4[warp][lane] = __ldg(tile_ptr4 + lane);
        }
        __syncwarp();

        uint32_t b0L, b1L, b0R, b1R;
        decode_trellis_mma_b<ActT, CB_CONST>(s_tile_u32, lane, k_half2, cb_rt, b0L, b1L, b0R, b1R);

        const int k_base = tk * 16 + tid * 2;
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (p0 >= 0) {
            const ActT* rp0 = x_h + (size_t)p0 * (size_t)K_pad + (size_t)k_base;
            a0 = __ldg(reinterpret_cast<const uint32_t*>(rp0));
            a2 = __ldg(reinterpret_cast<const uint32_t*>(rp0 + 8));
        }
        if (has_hi && p1 >= 0) {
            const ActT* rp1 = x_h + (size_t)p1 * (size_t)K_pad + (size_t)k_base;
            a1 = __ldg(reinterpret_cast<const uint32_t*>(rp1));
            a3 = __ldg(reinterpret_cast<const uint32_t*>(rp1 + 8));
        }
        mma_m16n8k16_f32<ActT>(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0L, b1L);
        mma_m16n8k16_f32<ActT>(bcc0, bcc1, bcc2, bcc3, a0, a1, a2, a3, b0R, b1R);
    }

    s_red[warp][groupID][tid * 2 + 0] = acc0;
    s_red[warp][groupID][tid * 2 + 1] = acc1;
    s_red[warp][groupID + 8][tid * 2 + 0] = acc2;
    s_red[warp][groupID + 8][tid * 2 + 1] = acc3;
    s_red[warp][groupID][8 + tid * 2 + 0] = bcc0;
    s_red[warp][groupID][8 + tid * 2 + 1] = bcc1;
    s_red[warp][groupID + 8][8 + tid * 2 + 0] = bcc2;
    s_red[warp][groupID + 8][8 + tid * 2 + 1] = bcc3;
    __syncthreads();

    const int rr = tid_flat >> 4;
    const int cc = tid_flat & 15;
    if (rr < m_len) {
        const int pr = __ldg(&group_pairs[g * 16 + rr]);
        if (pr >= 0) {
            float sum = s_red[0][rr][cc] + s_red[1][rr][cc] + s_red[2][rr][cc] + s_red[3][rr][cc]
                      + s_red[4][rr][cc] + s_red[5][rr][cc] + s_red[6][rr][cc] + s_red[7][rr][cc];
            y_f32[(size_t)pr * (size_t)N_pad + (size_t)(tn * 16 + cc)] = sum;
        }
    }
}

template <typename ActT, int BM, int CB>
static void launch_exl3_mma_kw8_cb(
    const ActT* xp, const uint16_t* tp, float* yf,
    int M, int tk_count, int tn_count, int k_half2, int split_k, cudaStream_t stream
) {
    dim3 grid(static_cast<unsigned>(tn_count), static_cast<unsigned>((M + BM - 1) / BM), static_cast<unsigned>(split_k));
    dim3 block(32, 8, 1);
    if (split_k > 1) {
        exl3_mma_kw8_kernel<ActT, BM, CB, true><<<grid, block, 0, stream>>>(
            xp, tp, yf, M, tk_count, tn_count, k_half2, split_k
        );
    } else {
        exl3_mma_kw8_kernel<ActT, BM, CB, false><<<grid, block, 0, stream>>>(
            xp, tp, yf, M, tk_count, tn_count, k_half2, 1
        );
    }
}

template <typename ActT, int BM>
static void launch_exl3_mma_kw8_bm(
    const ActT* xp, const uint16_t* tp, float* yf,
    int M, int tk_count, int tn_count, int k_half2, int cb, int split_k, cudaStream_t stream
) {
    if (cb == 0) launch_exl3_mma_kw8_cb<ActT, BM, 0>(xp, tp, yf, M, tk_count, tn_count, k_half2, split_k, stream);
    else if (cb == 1) launch_exl3_mma_kw8_cb<ActT, BM, 1>(xp, tp, yf, M, tk_count, tn_count, k_half2, split_k, stream);
    else launch_exl3_mma_kw8_cb<ActT, BM, 2>(xp, tp, yf, M, tk_count, tn_count, k_half2, split_k, stream);
}

template <typename ActT>
static void launch_exl3_mma_prefill_t(
    const ActT* xp, const uint16_t* tp, ActT* yd, const __half* svp, const ActT* bp,
    int M, int tk_count, int tn_count, int k_half2, int cb, int out_dim, int out_stride, cudaStream_t stream
) {
    dim3 grid(static_cast<unsigned>(tn_count / 8), static_cast<unsigned>((M + 63) / 64), 1);
    dim3 block(32, 8, 1);
    if (cb == 0) {
        exl3_mma_prefill_kw2_kernel<ActT, 64, 0><<<grid, block, 0, stream>>>(
            xp, tp, yd, svp, bp, M, tk_count, tn_count, k_half2, out_dim, out_stride
        );
    } else if (cb == 1) {
        exl3_mma_prefill_kw2_kernel<ActT, 64, 1><<<grid, block, 0, stream>>>(
            xp, tp, yd, svp, bp, M, tk_count, tn_count, k_half2, out_dim, out_stride
        );
    } else {
        exl3_mma_prefill_kw2_kernel<ActT, 64, 2><<<grid, block, 0, stream>>>(
            xp, tp, yd, svp, bp, M, tk_count, tn_count, k_half2, out_dim, out_stride
        );
    }
}

template <typename ActT>
static void launch_exl3_mma_t(
    const void* x_h, const void* trellis, void* y_dst, const void* svh, const void* bias,
    int M, int tk_count, int tn_count, int k_half2, int cb, int out_dim, int out_stride,
    int fuse_had, int split_k, cudaStream_t stream
) {
    const auto* xp = reinterpret_cast<const ActT*>(x_h);
    const auto* tp = reinterpret_cast<const uint16_t*>(trellis);
    if (fuse_had) {
        const auto* svp = reinterpret_cast<const __half*>(svh);
        const auto* bp = reinterpret_cast<const ActT*>(bias);
        launch_exl3_mma_prefill_t<ActT>(
            xp, tp, reinterpret_cast<ActT*>(y_dst), svp, bp,
            M, tk_count, tn_count, k_half2, cb, out_dim, out_stride, stream
        );
        return;
    }
    auto* yf = reinterpret_cast<float*>(y_dst);
    const int bm = (M <= 16) ? 16 : 32;
    int eff_sk = split_k;
    if (eff_sk <= 0) {
        const int grid_xy = tn_count * ((M + bm - 1) / bm);
        eff_sk = 1;
        if (grid_xy < 384 && tk_count >= 32) {
            int want = (512 + grid_xy - 1) / grid_xy;
            int max_sk = tk_count / 16;
            eff_sk = want;
            if (eff_sk > max_sk) eff_sk = max_sk;
            if (eff_sk > 4) eff_sk = 4;
            if (eff_sk < 1) eff_sk = 1;
        }
    }
    if (eff_sk > 1) {
        cudaMemsetAsync(yf, 0, (size_t)M * (size_t)(tn_count * 16) * sizeof(float), stream);
    }
    if (bm == 16) {
        launch_exl3_mma_kw8_bm<ActT, 16>(xp, tp, yf, M, tk_count, tn_count, k_half2, cb, eff_sk, stream);
    } else {
        launch_exl3_mma_kw8_bm<ActT, 32>(xp, tp, yf, M, tk_count, tn_count, k_half2, cb, eff_sk, stream);
    }
}

template <typename ActT>
static void launch_exl3_mma_multi_t(
    const ActT* xp, ActT* yd, float* yf, const Exl3MultiPartDesc& desc,
    int M, int tk_count, int out_stride, int uniform_cb, cudaStream_t stream
) {
    const int total_had_blks = desc.had_end[desc.num_parts - 1];
    if (M > 32 && yf == nullptr) {
        dim3 grid(static_cast<unsigned>(total_had_blks), static_cast<unsigned>((M + 63) / 64), 1);
        dim3 block(32, 8, 1);
        if (uniform_cb == 0) exl3_mma_multi_prefill_kw2_kernel<ActT, 64, 0><<<grid, block, 0, stream>>>(xp, yd, desc, M, tk_count, out_stride);
        else if (uniform_cb == 1) exl3_mma_multi_prefill_kw2_kernel<ActT, 64, 1><<<grid, block, 0, stream>>>(xp, yd, desc, M, tk_count, out_stride);
        else if (uniform_cb == 2) exl3_mma_multi_prefill_kw2_kernel<ActT, 64, 2><<<grid, block, 0, stream>>>(xp, yd, desc, M, tk_count, out_stride);
        else exl3_mma_multi_prefill_kw2_kernel<ActT, 64, -1><<<grid, block, 0, stream>>>(xp, yd, desc, M, tk_count, out_stride);
        return;
    }
    const int total_tn = desc.tn_end[desc.num_parts - 1];
    const int bm = (M <= 16) ? 16 : 32;
    dim3 grid(static_cast<unsigned>(total_tn), static_cast<unsigned>((M + bm - 1) / bm), 1);
    dim3 block(32, 8, 1);
    if (bm == 16) {
        if (uniform_cb == 0) exl3_mma_multi_kw8_kernel<ActT, 16, 0><<<grid, block, 0, stream>>>(xp, yf, desc, M, tk_count);
        else if (uniform_cb == 1) exl3_mma_multi_kw8_kernel<ActT, 16, 1><<<grid, block, 0, stream>>>(xp, yf, desc, M, tk_count);
        else if (uniform_cb == 2) exl3_mma_multi_kw8_kernel<ActT, 16, 2><<<grid, block, 0, stream>>>(xp, yf, desc, M, tk_count);
        else exl3_mma_multi_kw8_kernel<ActT, 16, -1><<<grid, block, 0, stream>>>(xp, yf, desc, M, tk_count);
    } else {
        if (uniform_cb == 0) exl3_mma_multi_kw8_kernel<ActT, 32, 0><<<grid, block, 0, stream>>>(xp, yf, desc, M, tk_count);
        else if (uniform_cb == 1) exl3_mma_multi_kw8_kernel<ActT, 32, 1><<<grid, block, 0, stream>>>(xp, yf, desc, M, tk_count);
        else if (uniform_cb == 2) exl3_mma_multi_kw8_kernel<ActT, 32, 2><<<grid, block, 0, stream>>>(xp, yf, desc, M, tk_count);
        else exl3_mma_multi_kw8_kernel<ActT, 32, -1><<<grid, block, 0, stream>>>(xp, yf, desc, M, tk_count);
    }
    exl3_had_128_f32_multi_out_kernel<ActT><<<dim3(static_cast<unsigned>(total_had_blks), static_cast<unsigned>(M), 1), dim3(32, 1, 1), 0, stream>>>(
        yf, yd, desc, M, out_stride
    );
}

}  // namespace

extern "C" {

EXL3_API int exl3_had_128_c(
    const void* x,
    void* y,
    const void* pre_scale,
    const void* post_scale,
    const void* bias,
    int M,
    int in_dim,
    int pad_dim,
    int out_dim,
    int out_stride,
    int is_bf16,
    void* stream_ptr
) {
    if (M <= 0 || pad_dim <= 0 || (pad_dim % 128) != 0) return 0;
    const int eff_stride = (out_stride > 0) ? out_stride : out_dim;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned>(pad_dim / 128), static_cast<unsigned>(M), 1);
    dim3 block(32, 1, 1);
    const __half* pre_p = reinterpret_cast<const __half*>(pre_scale);
    const __half* post_p = reinterpret_cast<const __half*>(post_scale);
    if (is_bf16) {
        exl3_had_128_kernel<__nv_bfloat16, __nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<__nv_bfloat16*>(y),
            pre_p, post_p, reinterpret_cast<const __nv_bfloat16*>(bias),
            M, in_dim, out_dim, eff_stride
        );
    } else {
        exl3_had_128_kernel<__half, __half><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<__half*>(y),
            pre_p, post_p, reinterpret_cast<const __half*>(bias),
            M, in_dim, out_dim, eff_stride
        );
    }
    return static_cast<int>(cudaGetLastError());
}

EXL3_API int exl3_had_128_f32_out_c(
    const void* x_f32,
    void* y,
    const void* post_scale,
    const void* bias,
    int M,
    int pad_dim,
    int out_dim,
    int out_stride,
    int is_bf16,
    void* stream_ptr
) {
    if (M <= 0 || pad_dim <= 0 || (pad_dim % 128) != 0) return 0;
    const int eff_stride = (out_stride > 0) ? out_stride : out_dim;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned>(pad_dim / 128), static_cast<unsigned>(M), 1);
    dim3 block(32, 1, 1);
    const __half* post_p = reinterpret_cast<const __half*>(post_scale);
    if (is_bf16) {
        exl3_had_128_kernel<float, __nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const float*>(x_f32),
            reinterpret_cast<__nv_bfloat16*>(y),
            nullptr, post_p, reinterpret_cast<const __nv_bfloat16*>(bias),
            M, pad_dim, out_dim, eff_stride
        );
    } else {
        exl3_had_128_kernel<float, __half><<<grid, block, 0, stream>>>(
            reinterpret_cast<const float*>(x_f32),
            reinterpret_cast<__half*>(y),
            nullptr, post_p, reinterpret_cast<const __half*>(bias),
            M, pad_dim, out_dim, eff_stride
        );
    }
    return static_cast<int>(cudaGetLastError());
}

EXL3_API int exl3_reconstruct_c(
    const void* trellis,
    void* out_w,
    int tk_count,
    int tn_total,
    int tn_start,
    int tn_slice,
    int k_half2,
    int cb,
    int is_bf16,
    void* stream_ptr
) {
    if (tk_count <= 0 || tn_slice <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned>((tn_slice + 3) / 4), static_cast<unsigned>(tk_count), 1);
    dim3 block(32, 4, 1);
    const uint16_t* tp = reinterpret_cast<const uint16_t*>(trellis);
    if (is_bf16) {
        auto* op = reinterpret_cast<__nv_bfloat16*>(out_w);
        if (cb == 0) {
            exl3_reconstruct_vec_kernel<__nv_bfloat16, 0><<<grid, block, 0, stream>>>(tp, op, tk_count, tn_total, tn_start, tn_slice, k_half2);
        } else if (cb == 1) {
            exl3_reconstruct_vec_kernel<__nv_bfloat16, 1><<<grid, block, 0, stream>>>(tp, op, tk_count, tn_total, tn_start, tn_slice, k_half2);
        } else {
            exl3_reconstruct_vec_kernel<__nv_bfloat16, 2><<<grid, block, 0, stream>>>(tp, op, tk_count, tn_total, tn_start, tn_slice, k_half2);
        }
    } else {
        auto* op = reinterpret_cast<__half*>(out_w);
        if (cb == 0) {
            exl3_reconstruct_vec_kernel<__half, 0><<<grid, block, 0, stream>>>(tp, op, tk_count, tn_total, tn_start, tn_slice, k_half2);
        } else if (cb == 1) {
            exl3_reconstruct_vec_kernel<__half, 1><<<grid, block, 0, stream>>>(tp, op, tk_count, tn_total, tn_start, tn_slice, k_half2);
        } else {
            exl3_reconstruct_vec_kernel<__half, 2><<<grid, block, 0, stream>>>(tp, op, tk_count, tn_total, tn_start, tn_slice, k_half2);
        }
    }
    return static_cast<int>(cudaGetLastError());
}

EXL3_API int exl3_reconstruct_batch_c(
    const void* trellis_ptrs,
    const void* k_half2_arr,
    const void* cb_arr,
    const void* expert_ids,
    void* out_w,
    int num_active,
    int tk_count,
    int tn_count,
    int uniform_cb,
    int is_bf16,
    void* stream_ptr
) {
    if (num_active <= 0 || tk_count <= 0 || tn_count <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned>((tn_count + 3) / 4), static_cast<unsigned>(tk_count), static_cast<unsigned>(num_active));
    dim3 block(32, 4, 1);
    const auto* tp = reinterpret_cast<const int64_t*>(trellis_ptrs);
    const auto* kh = reinterpret_cast<const int32_t*>(k_half2_arr);
    const auto* cb = reinterpret_cast<const int32_t*>(cb_arr);
    const auto* eids = reinterpret_cast<const int32_t*>(expert_ids);
    if (is_bf16) {
        auto* op = reinterpret_cast<__nv_bfloat16*>(out_w);
        if (uniform_cb == 0) exl3_reconstruct_batch_kernel<__nv_bfloat16, 0><<<grid, block, 0, stream>>>(tp, kh, cb, eids, op, num_active, tk_count, tn_count);
        else if (uniform_cb == 1) exl3_reconstruct_batch_kernel<__nv_bfloat16, 1><<<grid, block, 0, stream>>>(tp, kh, cb, eids, op, num_active, tk_count, tn_count);
        else if (uniform_cb == 2) exl3_reconstruct_batch_kernel<__nv_bfloat16, 2><<<grid, block, 0, stream>>>(tp, kh, cb, eids, op, num_active, tk_count, tn_count);
        else exl3_reconstruct_batch_kernel<__nv_bfloat16, -1><<<grid, block, 0, stream>>>(tp, kh, cb, eids, op, num_active, tk_count, tn_count);
    } else {
        auto* op = reinterpret_cast<__half*>(out_w);
        if (uniform_cb == 0) exl3_reconstruct_batch_kernel<__half, 0><<<grid, block, 0, stream>>>(tp, kh, cb, eids, op, num_active, tk_count, tn_count);
        else if (uniform_cb == 1) exl3_reconstruct_batch_kernel<__half, 1><<<grid, block, 0, stream>>>(tp, kh, cb, eids, op, num_active, tk_count, tn_count);
        else if (uniform_cb == 2) exl3_reconstruct_batch_kernel<__half, 2><<<grid, block, 0, stream>>>(tp, kh, cb, eids, op, num_active, tk_count, tn_count);
        else exl3_reconstruct_batch_kernel<__half, -1><<<grid, block, 0, stream>>>(tp, kh, cb, eids, op, num_active, tk_count, tn_count);
    }
    return static_cast<int>(cudaGetLastError());
}

EXL3_API int exl3_gemv_c(
    const void* x_h,
    const void* trellis,
    void* y_h,
    int M,
    int tk_count,
    int tn_count,
    int k_half2,
    int cb,
    int is_bf16,
    void* stream_ptr
) {
    if (M <= 0 || tk_count <= 0 || tn_count <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (is_bf16) {
        launch_exl3_gemv_f32_t<__nv_bfloat16>(x_h, trellis, y_h, M, tk_count, tn_count, k_half2, cb, stream);
    } else {
        launch_exl3_gemv_f32_t<__half>(x_h, trellis, y_h, M, tk_count, tn_count, k_half2, cb, stream);
    }
    return static_cast<int>(cudaGetLastError());
}

EXL3_API int exl3_moe_had_in_c(
    const void* x,
    void* x_h,
    const void* suh_ptrs,
    const void* expert_ids,
    int num_pairs,
    int top_k,
    int num_experts,
    int in_dim,
    int K_pad,
    int share_input,
    int is_bf16,
    void* stream_ptr
) {
    if (num_pairs <= 0 || K_pad <= 0 || (K_pad % 128) != 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned>(num_pairs), static_cast<unsigned>(K_pad / 128), 1);
    dim3 block(32, 1, 1);
    if (is_bf16) {
        exl3_moe_had_in_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<__nv_bfloat16*>(x_h),
            reinterpret_cast<const int64_t*>(suh_ptrs),
            reinterpret_cast<const int32_t*>(expert_ids),
            num_pairs, top_k, num_experts, in_dim, K_pad, share_input
        );
    } else {
        exl3_moe_had_in_kernel<__half><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<__half*>(x_h),
            reinterpret_cast<const int64_t*>(suh_ptrs),
            reinterpret_cast<const int32_t*>(expert_ids),
            num_pairs, top_k, num_experts, in_dim, K_pad, share_input
        );
    }
    return static_cast<int>(cudaGetLastError());
}

EXL3_API int exl3_moe_gemv_f32_c(
    const void* x_h,
    const void* trellis_ptrs,
    const void* k_half2_arr,
    const void* cb_arr,
    const void* expert_ids,
    void* y_f32,
    int num_pairs,
    int num_experts,
    int tk_count,
    int tn_count,
    int uniform_cb,
    int is_bf16,
    void* stream_ptr
) {
    if (num_pairs <= 0 || tk_count <= 0 || tn_count <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (is_bf16) {
        launch_moe_gemv_dispatch<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x_h),
            reinterpret_cast<const int64_t*>(trellis_ptrs),
            reinterpret_cast<const int32_t*>(k_half2_arr),
            reinterpret_cast<const int32_t*>(cb_arr),
            reinterpret_cast<const int32_t*>(expert_ids),
            reinterpret_cast<float*>(y_f32),
            num_pairs, num_experts, tk_count, tn_count, uniform_cb, stream
        );
    } else {
        launch_moe_gemv_dispatch<__half>(
            reinterpret_cast<const __half*>(x_h),
            reinterpret_cast<const int64_t*>(trellis_ptrs),
            reinterpret_cast<const int32_t*>(k_half2_arr),
            reinterpret_cast<const int32_t*>(cb_arr),
            reinterpret_cast<const int32_t*>(expert_ids),
            reinterpret_cast<float*>(y_f32),
            num_pairs, num_experts, tk_count, tn_count, uniform_cb, stream
        );
    }
    return static_cast<int>(cudaGetLastError());
}

EXL3_API int exl3_moe_mid_act_had_c(
    const void* g_in,
    const void* u_in,
    void* mid_h,
    const void* svh_g_ptrs,
    const void* svh_u_ptrs,
    const void* suh_d_ptrs,
    const void* expert_ids,
    int num_pairs,
    int num_experts,
    int inter_pad,
    int inter_dim,
    int act_kind,
    int in_is_f32,
    int is_bf16,
    void* stream_ptr
) {
    if (num_pairs <= 0 || inter_pad <= 0 || (inter_pad % 128) != 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned>(num_pairs), static_cast<unsigned>(inter_pad / 128), 1);
    dim3 block(32, 1, 1);
    const auto* svg = reinterpret_cast<const int64_t*>(svh_g_ptrs);
    const auto* svu = reinterpret_cast<const int64_t*>(svh_u_ptrs);
    const auto* sud = reinterpret_cast<const int64_t*>(suh_d_ptrs);
    const auto* eids = reinterpret_cast<const int32_t*>(expert_ids);
    if (is_bf16) {
        if (in_is_f32) {
            exl3_moe_mid_act_had_kernel<float, __nv_bfloat16><<<grid, block, 0, stream>>>(
                reinterpret_cast<const float*>(g_in), reinterpret_cast<const float*>(u_in),
                reinterpret_cast<__nv_bfloat16*>(mid_h),
                svg, svu, sud, eids, num_pairs, num_experts, inter_pad, inter_dim, act_kind
            );
        } else {
            exl3_moe_mid_act_had_kernel<__nv_bfloat16, __nv_bfloat16><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(g_in), reinterpret_cast<const __nv_bfloat16*>(u_in),
                reinterpret_cast<__nv_bfloat16*>(mid_h),
                svg, svu, sud, eids, num_pairs, num_experts, inter_pad, inter_dim, act_kind
            );
        }
    } else {
        if (in_is_f32) {
            exl3_moe_mid_act_had_kernel<float, __half><<<grid, block, 0, stream>>>(
                reinterpret_cast<const float*>(g_in), reinterpret_cast<const float*>(u_in),
                reinterpret_cast<__half*>(mid_h),
                svg, svu, sud, eids, num_pairs, num_experts, inter_pad, inter_dim, act_kind
            );
        } else {
            exl3_moe_mid_act_had_kernel<__half, __half><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __half*>(g_in), reinterpret_cast<const __half*>(u_in),
                reinterpret_cast<__half*>(mid_h),
                svg, svu, sud, eids, num_pairs, num_experts, inter_pad, inter_dim, act_kind
            );
        }
    }
    return static_cast<int>(cudaGetLastError());
}

EXL3_API int exl3_moe_had_out_c(
    const void* y_in,
    void* y_out,
    const void* svh_ptrs,
    const void* weights_f32,
    const void* expert_ids,
    int num_pairs,
    int num_experts,
    int N_pad,
    int out_dim,
    int in_is_f32,
    int is_bf16,
    void* stream_ptr
) {
    if (num_pairs <= 0 || N_pad <= 0 || (N_pad % 128) != 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned>(num_pairs), static_cast<unsigned>(N_pad / 128), 1);
    dim3 block(32, 1, 1);
    const auto* svp = reinterpret_cast<const int64_t*>(svh_ptrs);
    const auto* wp = reinterpret_cast<const float*>(weights_f32);
    const auto* eids = reinterpret_cast<const int32_t*>(expert_ids);
    if (is_bf16) {
        if (in_is_f32) {
            exl3_moe_had_out_kernel<float, __nv_bfloat16><<<grid, block, 0, stream>>>(
                reinterpret_cast<const float*>(y_in), reinterpret_cast<__nv_bfloat16*>(y_out),
                svp, wp, eids, num_pairs, num_experts, N_pad, out_dim
            );
        } else {
            exl3_moe_had_out_kernel<__nv_bfloat16, __nv_bfloat16><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(y_in), reinterpret_cast<__nv_bfloat16*>(y_out),
                svp, wp, eids, num_pairs, num_experts, N_pad, out_dim
            );
        }
    } else {
        if (in_is_f32) {
            exl3_moe_had_out_kernel<float, __half><<<grid, block, 0, stream>>>(
                reinterpret_cast<const float*>(y_in), reinterpret_cast<__half*>(y_out),
                svp, wp, eids, num_pairs, num_experts, N_pad, out_dim
            );
        } else {
            exl3_moe_had_out_kernel<__half, __half><<<grid, block, 0, stream>>>(
                reinterpret_cast<const __half*>(y_in), reinterpret_cast<__half*>(y_out),
                svp, wp, eids, num_pairs, num_experts, N_pad, out_dim
            );
        }
    }
    return static_cast<int>(cudaGetLastError());
}

EXL3_API int exl3_moe_proj_c(
    const void* x,
    void* x_h,
    void* y_h,
    void* y_out,
    const void* trellis_ptrs,
    const void* suh_ptrs,
    const void* svh_ptrs,
    const void* k_half2_arr,
    const void* cb_arr,
    const void* topk_ids,
    int num_pairs,
    int top_k,
    int num_experts,
    int in_dim,
    int tk_count,
    int tn_count,
    int out_dim,
    int share_input,
    int is_bf16,
    void* stream_ptr
) {
    if (num_pairs <= 0 || tk_count <= 0 || tn_count <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (is_bf16) {
        launch_exl3_moe_t<__nv_bfloat16>(
            x, x_h, y_h, y_out,
            reinterpret_cast<const int64_t*>(trellis_ptrs),
            reinterpret_cast<const int64_t*>(suh_ptrs),
            reinterpret_cast<const int64_t*>(svh_ptrs),
            reinterpret_cast<const int32_t*>(k_half2_arr),
            reinterpret_cast<const int32_t*>(cb_arr),
            reinterpret_cast<const int32_t*>(topk_ids),
            num_pairs, top_k, num_experts, in_dim, tk_count, tn_count, out_dim, share_input, stream
        );
    } else {
        launch_exl3_moe_t<__half>(
            x, x_h, y_h, y_out,
            reinterpret_cast<const int64_t*>(trellis_ptrs),
            reinterpret_cast<const int64_t*>(suh_ptrs),
            reinterpret_cast<const int64_t*>(svh_ptrs),
            reinterpret_cast<const int32_t*>(k_half2_arr),
            reinterpret_cast<const int32_t*>(cb_arr),
            reinterpret_cast<const int32_t*>(topk_ids),
            num_pairs, top_k, num_experts, in_dim, tk_count, tn_count, out_dim, share_input, stream
        );
    }
    return static_cast<int>(cudaGetLastError());
}

EXL3_API int exl3_mma_c(
    const void* x_h,
    const void* trellis,
    void* y_dst,
    const void* svh,
    const void* bias,
    int M,
    int tk_count,
    int tn_count,
    int k_half2,
    int cb,
    int out_dim,
    int out_stride,
    int fuse_had,
    int split_k,
    int is_bf16,
    void* stream_ptr
) {
    if (M <= 0 || tk_count <= 0 || tn_count <= 0) return 0;
    if (fuse_had && ((tn_count & 7) != 0 || split_k > 1)) return -2;
    const int eff_stride = (out_stride > 0) ? out_stride : out_dim;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (is_bf16) {
        launch_exl3_mma_t<__nv_bfloat16>(
            x_h, trellis, y_dst, svh, bias, M, tk_count, tn_count, k_half2, cb,
            out_dim, eff_stride, fuse_had, split_k, stream
        );
    } else {
        launch_exl3_mma_t<__half>(
            x_h, trellis, y_dst, svh, bias, M, tk_count, tn_count, k_half2, cb,
            out_dim, eff_stride, fuse_had, split_k, stream
        );
    }
    return static_cast<int>(cudaGetLastError());
}

EXL3_API int exl3_mma_multi_c(
    const void* x_h,
    void* y_dst,
    void* y_f32,
    int num_parts,
    const void* t0, const void* svh0, int kh0, int cb0, int tn0, int od0, int col0,
    const void* t1, const void* svh1, int kh1, int cb1, int tn1, int od1, int col1,
    const void* t2, const void* svh2, int kh2, int cb2, int tn2, int od2, int col2,
    int M,
    int tk_count,
    int out_stride,
    int is_bf16,
    void* stream_ptr
) {
    if (M <= 0 || tk_count <= 0 || num_parts <= 0 || num_parts > 3) return 0;
    if ((tn0 & 7) != 0 || (num_parts > 1 && (tn1 & 7) != 0) || (num_parts > 2 && (tn2 & 7) != 0)) {
        return -2;
    }
    Exl3MultiPartDesc desc{};
    desc.num_parts = num_parts;
    desc.trellis[0] = reinterpret_cast<const uint16_t*>(t0);
    desc.svh[0] = reinterpret_cast<const __half*>(svh0);
    desc.k_half2[0] = kh0; desc.cb[0] = cb0; desc.tn_count[0] = tn0;
    desc.out_dim[0] = od0; desc.out_col_off[0] = col0;
    desc.tn_end[0] = tn0;
    desc.had_end[0] = tn0 / 8;
    desc.npad_off[0] = 0;

    desc.trellis[1] = reinterpret_cast<const uint16_t*>(t1);
    desc.svh[1] = reinterpret_cast<const __half*>(svh1);
    desc.k_half2[1] = kh1; desc.cb[1] = cb1; desc.tn_count[1] = tn1;
    desc.out_dim[1] = od1; desc.out_col_off[1] = col1;
    desc.tn_end[1] = desc.tn_end[0] + (num_parts > 1 ? tn1 : 0);
    desc.had_end[1] = desc.had_end[0] + (num_parts > 1 ? (tn1 / 8) : 0);
    desc.npad_off[1] = desc.tn_end[0] * 16;

    desc.trellis[2] = reinterpret_cast<const uint16_t*>(t2);
    desc.svh[2] = reinterpret_cast<const __half*>(svh2);
    desc.k_half2[2] = kh2; desc.cb[2] = cb2; desc.tn_count[2] = tn2;
    desc.out_dim[2] = od2; desc.out_col_off[2] = col2;
    desc.tn_end[2] = desc.tn_end[1] + (num_parts > 2 ? tn2 : 0);
    desc.had_end[2] = desc.had_end[1] + (num_parts > 2 ? (tn2 / 8) : 0);
    desc.npad_off[2] = desc.tn_end[1] * 16;
    desc.total_n_pad = desc.tn_end[num_parts - 1] * 16;

    if (desc.total_n_pad <= 0) return 0;
    if (y_f32 == nullptr && M <= 32) return -2;

    int uniform_cb = cb0;
    if (num_parts > 1 && cb1 != uniform_cb) uniform_cb = -1;
    if (num_parts > 2 && cb2 != uniform_cb) uniform_cb = -1;

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    float* yf = reinterpret_cast<float*>(y_f32);
    if (is_bf16) {
        launch_exl3_mma_multi_t<__nv_bfloat16>(
            reinterpret_cast<const __nv_bfloat16*>(x_h),
            reinterpret_cast<__nv_bfloat16*>(y_dst),
            yf, desc, M, tk_count, out_stride, uniform_cb, stream
        );
    } else {
        launch_exl3_mma_multi_t<__half>(
            reinterpret_cast<const __half*>(x_h),
            reinterpret_cast<__half*>(y_dst),
            yf, desc, M, tk_count, out_stride, uniform_cb, stream
        );
    }
    return static_cast<int>(cudaGetLastError());
}

EXL3_API int exl3_moe_mma_grouped_c(
    const void* x_h,
    const void* trellis_ptrs,
    const void* k_half2_arr,
    const void* cb_arr,
    const void* tile_meta,
    void* y_out,
    int num_m_tiles,
    int tk_count,
    int tn_count,
    int uniform_cb,
    int is_bf16,
    void* stream_ptr
) {
    if (num_m_tiles <= 0 || tk_count <= 0 || tn_count <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned>(tn_count), static_cast<unsigned>(num_m_tiles), 1);
    dim3 block(32, 8, 1);
    const auto* tp = reinterpret_cast<const int64_t*>(trellis_ptrs);
    const auto* kh = reinterpret_cast<const int32_t*>(k_half2_arr);
    const auto* cb = reinterpret_cast<const int32_t*>(cb_arr);
    const auto* tm = reinterpret_cast<const int32_t*>(tile_meta);
    if (is_bf16) {
        const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_h);
        auto* yp = reinterpret_cast<__nv_bfloat16*>(y_out);
        if (uniform_cb == 0) exl3_moe_mma_grouped_kernel<__nv_bfloat16, 0><<<grid, block, 0, stream>>>(xp, tp, kh, cb, tm, yp, num_m_tiles, tk_count, tn_count);
        else if (uniform_cb == 1) exl3_moe_mma_grouped_kernel<__nv_bfloat16, 1><<<grid, block, 0, stream>>>(xp, tp, kh, cb, tm, yp, num_m_tiles, tk_count, tn_count);
        else if (uniform_cb == 2) exl3_moe_mma_grouped_kernel<__nv_bfloat16, 2><<<grid, block, 0, stream>>>(xp, tp, kh, cb, tm, yp, num_m_tiles, tk_count, tn_count);
        else exl3_moe_mma_grouped_kernel<__nv_bfloat16, -1><<<grid, block, 0, stream>>>(xp, tp, kh, cb, tm, yp, num_m_tiles, tk_count, tn_count);
    } else {
        const auto* xp = reinterpret_cast<const __half*>(x_h);
        auto* yp = reinterpret_cast<__half*>(y_out);
        if (uniform_cb == 0) exl3_moe_mma_grouped_kernel<__half, 0><<<grid, block, 0, stream>>>(xp, tp, kh, cb, tm, yp, num_m_tiles, tk_count, tn_count);
        else if (uniform_cb == 1) exl3_moe_mma_grouped_kernel<__half, 1><<<grid, block, 0, stream>>>(xp, tp, kh, cb, tm, yp, num_m_tiles, tk_count, tn_count);
        else if (uniform_cb == 2) exl3_moe_mma_grouped_kernel<__half, 2><<<grid, block, 0, stream>>>(xp, tp, kh, cb, tm, yp, num_m_tiles, tk_count, tn_count);
        else exl3_moe_mma_grouped_kernel<__half, -1><<<grid, block, 0, stream>>>(xp, tp, kh, cb, tm, yp, num_m_tiles, tk_count, tn_count);
    }
    return static_cast<int>(cudaGetLastError());
}

EXL3_API int exl3_moe_build_groups_c(
    const void* topk_ids,
    void* group_expert,
    void* group_count,
    void* group_pairs,
    int num_pairs,
    int num_experts,
    void* stream_ptr
) {
    if (num_pairs <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    exl3_moe_build_groups_kernel<<<1, 1, 0, stream>>>(
        reinterpret_cast<const int32_t*>(topk_ids),
        reinterpret_cast<int32_t*>(group_expert),
        reinterpret_cast<int32_t*>(group_count),
        reinterpret_cast<int32_t*>(group_pairs),
        num_pairs, num_experts
    );
    return static_cast<int>(cudaGetLastError());
}

EXL3_API int exl3_moe_mma_decode_grouped_c(
    const void* x_h,
    const void* trellis_ptrs,
    const void* k_half2_arr,
    const void* cb_arr,
    const void* group_expert,
    const void* group_count,
    const void* group_pairs,
    void* y_f32,
    int num_groups_cap,
    int tk_count,
    int tn_count,
    int uniform_cb,
    int is_bf16,
    void* stream_ptr
) {
    if (num_groups_cap <= 0 || tk_count <= 0 || tn_count <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned>(tn_count), static_cast<unsigned>(num_groups_cap), 1);
    dim3 block(32, 8, 1);
    const auto* tp = reinterpret_cast<const int64_t*>(trellis_ptrs);
    const auto* kh = reinterpret_cast<const int32_t*>(k_half2_arr);
    const auto* cb = reinterpret_cast<const int32_t*>(cb_arr);
    const auto* ge = reinterpret_cast<const int32_t*>(group_expert);
    const auto* gc = reinterpret_cast<const int32_t*>(group_count);
    const auto* gp = reinterpret_cast<const int32_t*>(group_pairs);
    auto* yp = reinterpret_cast<float*>(y_f32);
    if (is_bf16) {
        const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x_h);
        if (uniform_cb == 0) exl3_moe_mma_decode_grouped_kernel<__nv_bfloat16, 0><<<grid, block, 0, stream>>>(xp, tp, kh, cb, ge, gc, gp, yp, num_groups_cap, tk_count, tn_count);
        else if (uniform_cb == 1) exl3_moe_mma_decode_grouped_kernel<__nv_bfloat16, 1><<<grid, block, 0, stream>>>(xp, tp, kh, cb, ge, gc, gp, yp, num_groups_cap, tk_count, tn_count);
        else if (uniform_cb == 2) exl3_moe_mma_decode_grouped_kernel<__nv_bfloat16, 2><<<grid, block, 0, stream>>>(xp, tp, kh, cb, ge, gc, gp, yp, num_groups_cap, tk_count, tn_count);
        else exl3_moe_mma_decode_grouped_kernel<__nv_bfloat16, -1><<<grid, block, 0, stream>>>(xp, tp, kh, cb, ge, gc, gp, yp, num_groups_cap, tk_count, tn_count);
    } else {
        const auto* xp = reinterpret_cast<const __half*>(x_h);
        if (uniform_cb == 0) exl3_moe_mma_decode_grouped_kernel<__half, 0><<<grid, block, 0, stream>>>(xp, tp, kh, cb, ge, gc, gp, yp, num_groups_cap, tk_count, tn_count);
        else if (uniform_cb == 1) exl3_moe_mma_decode_grouped_kernel<__half, 1><<<grid, block, 0, stream>>>(xp, tp, kh, cb, ge, gc, gp, yp, num_groups_cap, tk_count, tn_count);
        else if (uniform_cb == 2) exl3_moe_mma_decode_grouped_kernel<__half, 2><<<grid, block, 0, stream>>>(xp, tp, kh, cb, ge, gc, gp, yp, num_groups_cap, tk_count, tn_count);
        else exl3_moe_mma_decode_grouped_kernel<__half, -1><<<grid, block, 0, stream>>>(xp, tp, kh, cb, ge, gc, gp, yp, num_groups_cap, tk_count, tn_count);
    }
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"

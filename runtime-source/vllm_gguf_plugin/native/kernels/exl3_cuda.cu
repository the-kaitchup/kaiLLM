// SPDX-License-Identifier: Apache-2.0
// Native EXL3 (QTIP bitshift trellis + 128-point Sylvester Hadamard) CUDA kernels for kaiLLM.
// Pure C++17 / extern "C" ABI compiled via kaiLLM's relocation-safe cuda_toolchain (zero PyTorch
// C++ header / ninja dependency). Supports integer K=1..8 and half-integer K=1.5..7.5 bitrates,
// all 3 codebooks (0=3inst, 1=mcg, 2=mul1), FP16 & BF16 activations, dense linear & routed MoE,
// across sm_75..sm_121.

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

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

// Bit-exact EXL3 procedural codebook decode (cb: 0=3inst, 1=mcg, 2=mul1).
__device__ __forceinline__ __half exl3_decode_h(uint32_t idx, int cb) {
    idx &= 0xFFFFu;
    if (cb == 0) {
        uint32_t x = idx * 89226354u + 64248484u;
        x = (x & 0x8FFF8FFFu) ^ 0x3B603B60u;
        __half2 h2 = *reinterpret_cast<const __half2*>(&x);
        return __hadd(__low2half(h2), __high2half(h2));
    } else if (cb == 1) {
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

__device__ __forceinline__ float exl3_decode_f(uint32_t idx, int cb) {
    return __half2float(exl3_decode_h(idx, cb));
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

template <typename ActT>
__global__ void exl3_had_128_kernel(
    const ActT* __restrict__ x,
    ActT* __restrict__ y,
    const __half* __restrict__ pre_scale,
    const __half* __restrict__ post_scale,
    const ActT* __restrict__ bias,
    int M,
    int in_dim,
    int out_dim
) {
    const int blk = blockIdx.x;
    const int row = blockIdx.y;
    if (row >= M) return;
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;

    const ActT* x_row = x + (size_t)row * (size_t)in_dim;
    float v0 = (base + 0 < in_dim) ? to_f32(x_row[base + 0]) : 0.0f;
    float v1 = (base + 1 < in_dim) ? to_f32(x_row[base + 1]) : 0.0f;
    float v2 = (base + 2 < in_dim) ? to_f32(x_row[base + 2]) : 0.0f;
    float v3 = (base + 3 < in_dim) ? to_f32(x_row[base + 3]) : 0.0f;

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

    ActT* y_row = y + (size_t)row * (size_t)out_dim;
    if (base + 0 < out_dim) y_row[base + 0] = from_f32<ActT>(v0);
    if (base + 1 < out_dim) y_row[base + 1] = from_f32<ActT>(v1);
    if (base + 2 < out_dim) y_row[base + 2] = from_f32<ActT>(v2);
    if (base + 3 < out_dim) y_row[base + 3] = from_f32<ActT>(v3);
}

template <typename OutT>
__global__ void exl3_reconstruct_kernel(
    const uint16_t* __restrict__ trellis,
    OutT* __restrict__ out_w,
    int tk_count,
    int tn_total,
    int tn_start,
    int tn_slice,
    int k_half2,
    int cb
) {
    const int tn_local = blockIdx.x;
    const int tk = blockIdx.y;
    if (tn_local >= tn_slice || tk >= tk_count) return;
    const int tn = tn_start + tn_local;
    const int lane = threadIdx.x;

    const int words_u32 = k_half2 << 2;
    const size_t tile_stride_u16 = (size_t)(k_half2 << 3);
    const uint32_t* tile_ptr = reinterpret_cast<const uint32_t*>(
        trellis + ((size_t)tk * (size_t)tn_total + (size_t)tn) * tile_stride_u16
    );

    __shared__ uint32_t s_tile[64];
    for (int i = lane; i < words_u32; i += 32) {
        s_tile[i] = tile_ptr[i];
    }
    __syncwarp();

    const int r_base = (lane & 3) * 2;
    const int c0 = lane >> 2;
    const int c1 = c0 + 8;
    const int n_stride = tn_slice * 16;
    const int k0 = tk * 16;
    const int n0 = tn_local * 16;

#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t w = exl3_extract_window(s_tile, lane * 8 + j, k_half2);
        const float val = exl3_decode_f(w, cb);
        const int r = r_base + (j & 1) + ((j & 2) ? 8 : 0);
        const int c = (j & 4) ? c1 : c0;
        out_w[(size_t)(k0 + r) * (size_t)n_stride + (size_t)(n0 + c)] = from_f32<OutT>(val);
    }
}

template <typename ActT, int MAX_M>
__global__ void exl3_gemv_kernel(
    const ActT* __restrict__ x_h,
    const uint16_t* __restrict__ trellis,
    ActT* __restrict__ y_h,
    int M,
    int tk_count,
    int tn_count,
    int k_half2,
    int cb
) {
    const int tn = blockIdx.x;
    if (tn >= tn_count) return;
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;

    const int K_pad = tk_count * 16;
    const int N_pad = tn_count * 16;
    const int words_u32 = k_half2 << 2;
    const size_t tile_stride_u16 = (size_t)(k_half2 << 3);

    __shared__ uint32_t s_tile[4][64];
    __shared__ float s_x[4][MAX_M][16];
    __shared__ float s_reduce[4][MAX_M][16];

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

    for (int tk = warp; tk < tk_count; tk += 4) {
        const uint32_t* tile_ptr = reinterpret_cast<const uint32_t*>(
            trellis + ((size_t)tk * (size_t)tn_count + (size_t)tn) * tile_stride_u16
        );
        for (int i = lane; i < words_u32; i += 32) {
            s_tile[warp][i] = tile_ptr[i];
        }
        for (int idx = lane; idx < M * 16; idx += 32) {
            const int m = idx >> 4;
            const int rk = idx & 15;
            s_x[warp][m][rk] = to_f32(x_h[(size_t)m * (size_t)K_pad + (size_t)(tk * 16 + rk)]);
        }
        __syncwarp();

        const float w0 = exl3_decode_f(exl3_extract_window(s_tile[warp], lane * 8 + 0, k_half2), cb);
        const float w1 = exl3_decode_f(exl3_extract_window(s_tile[warp], lane * 8 + 1, k_half2), cb);
        const float w2 = exl3_decode_f(exl3_extract_window(s_tile[warp], lane * 8 + 2, k_half2), cb);
        const float w3 = exl3_decode_f(exl3_extract_window(s_tile[warp], lane * 8 + 3, k_half2), cb);
        const float w4 = exl3_decode_f(exl3_extract_window(s_tile[warp], lane * 8 + 4, k_half2), cb);
        const float w5 = exl3_decode_f(exl3_extract_window(s_tile[warp], lane * 8 + 5, k_half2), cb);
        const float w6 = exl3_decode_f(exl3_extract_window(s_tile[warp], lane * 8 + 6, k_half2), cb);
        const float w7 = exl3_decode_f(exl3_extract_window(s_tile[warp], lane * 8 + 7, k_half2), cb);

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
            const float sum = s_reduce[0][m][c] + s_reduce[1][m][c] + s_reduce[2][m][c] + s_reduce[3][m][c];
            y_h[(size_t)m * (size_t)N_pad + (size_t)(tn * 16 + c)] = from_f32<ActT>(sum);
        }
    }
}

template <typename ActT>
static void launch_exl3_gemv_t(
    const void* x_h, const void* trellis, void* y_h,
    int M, int tk_count, int tn_count, int k_half2, int cb, cudaStream_t stream
) {
    dim3 grid(static_cast<unsigned>(tn_count), 1, 1);
    dim3 block(32, 4, 1);
    const ActT* xp = reinterpret_cast<const ActT*>(x_h);
    const uint16_t* tp = reinterpret_cast<const uint16_t*>(trellis);
    ActT* yp = reinterpret_cast<ActT*>(y_h);
    if (M <= 1) {
        exl3_gemv_kernel<ActT, 1><<<grid, block, 0, stream>>>(xp, tp, yp, M, tk_count, tn_count, k_half2, cb);
    } else if (M <= 4) {
        exl3_gemv_kernel<ActT, 4><<<grid, block, 0, stream>>>(xp, tp, yp, M, tk_count, tn_count, k_half2, cb);
    } else if (M <= 8) {
        exl3_gemv_kernel<ActT, 8><<<grid, block, 0, stream>>>(xp, tp, yp, M, tk_count, tn_count, k_half2, cb);
    } else {
        exl3_gemv_kernel<ActT, 16><<<grid, block, 0, stream>>>(xp, tp, yp, M, tk_count, tn_count, k_half2, cb);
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
    const int blk = blockIdx.x;
    const int pair = blockIdx.y;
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

template <typename ActT>
__global__ void exl3_moe_gemv_kernel(
    const ActT* __restrict__ x_h,
    const int64_t* __restrict__ trellis_ptrs,
    const int32_t* __restrict__ k_half2_arr,
    const int32_t* __restrict__ cb_arr,
    const int32_t* __restrict__ topk_ids,
    ActT* __restrict__ y_h,
    int num_pairs,
    int num_experts,
    int tk_count,
    int tn_count
) {
    const int tn = blockIdx.x;
    const int pair = blockIdx.y;
    if (tn >= tn_count || pair >= num_pairs) return;
    const int e = topk_ids[pair];
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int N_pad = tn_count * 16;

    if (e < 0 || e >= num_experts) {
        if (warp == 0 && lane < 16) {
            y_h[(size_t)pair * (size_t)N_pad + (size_t)(tn * 16 + lane)] = from_f32<ActT>(0.0f);
        }
        return;
    }

    const uint16_t* trellis = reinterpret_cast<const uint16_t*>(trellis_ptrs[e]);
    const int k_half2 = k_half2_arr[e];
    const int cb = cb_arr[e];
    const int K_pad = tk_count * 16;
    const int words_u32 = k_half2 << 2;
    const size_t tile_stride_u16 = (size_t)(k_half2 << 3);

    __shared__ uint32_t s_tile[4][64];
    __shared__ float s_x[4][16];
    __shared__ float s_reduce[4][16];

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const int r0 = (lane & 3) * 2;
    const int r1 = r0 + 1;
    const int r2 = r0 + 8;
    const int r3 = r0 + 9;
    const ActT* x_row = x_h + (size_t)pair * (size_t)K_pad;

    for (int tk = warp; tk < tk_count; tk += 4) {
        const uint32_t* tile_ptr = reinterpret_cast<const uint32_t*>(
            trellis + ((size_t)tk * (size_t)tn_count + (size_t)tn) * tile_stride_u16
        );
        for (int i = lane; i < words_u32; i += 32) {
            s_tile[warp][i] = tile_ptr[i];
        }
        if (lane < 16) {
            s_x[warp][lane] = to_f32(x_row[tk * 16 + lane]);
        }
        __syncwarp();

        const float x0 = s_x[warp][r0];
        const float x1 = s_x[warp][r1];
        const float x2 = s_x[warp][r2];
        const float x3 = s_x[warp][r3];
        const float w0 = exl3_decode_f(exl3_extract_window(s_tile[warp], lane * 8 + 0, k_half2), cb);
        const float w1 = exl3_decode_f(exl3_extract_window(s_tile[warp], lane * 8 + 1, k_half2), cb);
        const float w2 = exl3_decode_f(exl3_extract_window(s_tile[warp], lane * 8 + 2, k_half2), cb);
        const float w3 = exl3_decode_f(exl3_extract_window(s_tile[warp], lane * 8 + 3, k_half2), cb);
        const float w4 = exl3_decode_f(exl3_extract_window(s_tile[warp], lane * 8 + 4, k_half2), cb);
        const float w5 = exl3_decode_f(exl3_extract_window(s_tile[warp], lane * 8 + 5, k_half2), cb);
        const float w6 = exl3_decode_f(exl3_extract_window(s_tile[warp], lane * 8 + 6, k_half2), cb);
        const float w7 = exl3_decode_f(exl3_extract_window(s_tile[warp], lane * 8 + 7, k_half2), cb);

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
        const float sum = s_reduce[0][lane] + s_reduce[1][lane] + s_reduce[2][lane] + s_reduce[3][lane];
        y_h[(size_t)pair * (size_t)N_pad + (size_t)(tn * 16 + lane)] = from_f32<ActT>(sum);
    }
}

template <typename ActT>
__global__ void exl3_moe_had_out_kernel(
    const ActT* __restrict__ y_h,
    ActT* __restrict__ y_out,
    const int64_t* __restrict__ svh_ptrs,
    const int32_t* __restrict__ topk_ids,
    int num_pairs,
    int num_experts,
    int N_pad,
    int out_dim
) {
    const int blk = blockIdx.x;
    const int pair = blockIdx.y;
    if (pair >= num_pairs) return;
    const int e = topk_ids[pair];
    const int lane = threadIdx.x;
    const int base = blk * 128 + lane * 4;
    ActT* out_row = y_out + (size_t)pair * (size_t)out_dim;
    if (e < 0 || e >= num_experts) {
        if (base + 0 < out_dim) out_row[base + 0] = from_f32<ActT>(0.0f);
        if (base + 1 < out_dim) out_row[base + 1] = from_f32<ActT>(0.0f);
        if (base + 2 < out_dim) out_row[base + 2] = from_f32<ActT>(0.0f);
        if (base + 3 < out_dim) out_row[base + 3] = from_f32<ActT>(0.0f);
        return;
    }
    const ActT* in_row = y_h + (size_t)pair * (size_t)N_pad;
    const __half* svh = reinterpret_cast<const __half*>(svh_ptrs[e]);
    float v0 = to_f32(in_row[base + 0]);
    float v1 = to_f32(in_row[base + 1]);
    float v2 = to_f32(in_row[base + 2]);
    float v3 = to_f32(in_row[base + 3]);
    hadamard_128_warp(v0, v1, v2, v3, lane);
    if (base + 0 < out_dim) out_row[base + 0] = from_f32<ActT>(v0 * __half2float(svh[base + 0]));
    if (base + 1 < out_dim) out_row[base + 1] = from_f32<ActT>(v1 * __half2float(svh[base + 1]));
    if (base + 2 < out_dim) out_row[base + 2] = from_f32<ActT>(v2 * __half2float(svh[base + 2]));
    if (base + 3 < out_dim) out_row[base + 3] = from_f32<ActT>(v3 * __half2float(svh[base + 3]));
}

template <typename ActT>
static void launch_exl3_moe_t(
    const void* x, void* x_h, void* y_h, void* y_out,
    const int64_t* trellis_ptrs, const int64_t* suh_ptrs, const int64_t* svh_ptrs,
    const int32_t* k_half2_arr, const int32_t* cb_arr, const int32_t* topk_ids,
    int num_pairs, int top_k, int num_experts,
    int in_dim, int tk_count, int tn_count, int out_dim, int share_input,
    cudaStream_t stream
) {
    const int K_pad = tk_count * 16;
    const int N_pad = tn_count * 16;
    exl3_moe_had_in_kernel<ActT><<<dim3(K_pad / 128, num_pairs, 1), dim3(32, 1, 1), 0, stream>>>(
        reinterpret_cast<const ActT*>(x), reinterpret_cast<ActT*>(x_h),
        suh_ptrs, topk_ids, num_pairs, top_k, num_experts, in_dim, K_pad, share_input
    );
    exl3_moe_gemv_kernel<ActT><<<dim3(tn_count, num_pairs, 1), dim3(32, 4, 1), 0, stream>>>(
        reinterpret_cast<const ActT*>(x_h), trellis_ptrs, k_half2_arr, cb_arr, topk_ids,
        reinterpret_cast<ActT*>(y_h), num_pairs, num_experts, tk_count, tn_count
    );
    exl3_moe_had_out_kernel<ActT><<<dim3(N_pad / 128, num_pairs, 1), dim3(32, 1, 1), 0, stream>>>(
        reinterpret_cast<const ActT*>(y_h), reinterpret_cast<ActT*>(y_out),
        svh_ptrs, topk_ids, num_pairs, num_experts, N_pad, out_dim
    );
}

}  // namespace

extern "C" {

int exl3_had_128_c(
    const void* x,
    void* y,
    const void* pre_scale,
    const void* post_scale,
    const void* bias,
    int M,
    int in_dim,
    int pad_dim,
    int out_dim,
    int is_bf16,
    void* stream_ptr
) {
    if (M <= 0 || pad_dim <= 0 || (pad_dim % 128) != 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    dim3 grid(static_cast<unsigned>(pad_dim / 128), static_cast<unsigned>(M), 1);
    dim3 block(32, 1, 1);
    const __half* pre_p = reinterpret_cast<const __half*>(pre_scale);
    const __half* post_p = reinterpret_cast<const __half*>(post_scale);
    if (is_bf16) {
        exl3_had_128_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x),
            reinterpret_cast<__nv_bfloat16*>(y),
            pre_p, post_p, reinterpret_cast<const __nv_bfloat16*>(bias),
            M, in_dim, out_dim
        );
    } else {
        exl3_had_128_kernel<__half><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __half*>(x),
            reinterpret_cast<__half*>(y),
            pre_p, post_p, reinterpret_cast<const __half*>(bias),
            M, in_dim, out_dim
        );
    }
    return static_cast<int>(cudaGetLastError());
}

int exl3_reconstruct_c(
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
    dim3 grid(static_cast<unsigned>(tn_slice), static_cast<unsigned>(tk_count), 1);
    dim3 block(32, 1, 1);
    const uint16_t* tp = reinterpret_cast<const uint16_t*>(trellis);
    if (is_bf16) {
        exl3_reconstruct_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            tp, reinterpret_cast<__nv_bfloat16*>(out_w),
            tk_count, tn_total, tn_start, tn_slice, k_half2, cb
        );
    } else {
        exl3_reconstruct_kernel<__half><<<grid, block, 0, stream>>>(
            tp, reinterpret_cast<__half*>(out_w),
            tk_count, tn_total, tn_start, tn_slice, k_half2, cb
        );
    }
    return static_cast<int>(cudaGetLastError());
}

int exl3_gemv_c(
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
        launch_exl3_gemv_t<__nv_bfloat16>(x_h, trellis, y_h, M, tk_count, tn_count, k_half2, cb, stream);
    } else {
        launch_exl3_gemv_t<__half>(x_h, trellis, y_h, M, tk_count, tn_count, k_half2, cb, stream);
    }
    return static_cast<int>(cudaGetLastError());
}

int exl3_moe_proj_c(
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

}  // extern "C"

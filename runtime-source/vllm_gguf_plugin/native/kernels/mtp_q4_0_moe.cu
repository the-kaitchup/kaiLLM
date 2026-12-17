// SPDX-License-Identifier: Apache-2.0
// Speculator-only fused 2-kernel Q4_0 MoE decode for Qwen4Exp MTP (blk.40):
//   1. mtp_q4_0_w13_swiglu: single pass over x computing gate & up projections +
//      in-register SiLU(gate)*up -> L2-resident FP32 inter [T*top_k, I]
//   2. mtp_q4_0_w2_reduce:  weighted w2 dot + cross-expert reduction in registers ->
//      direct BF16/FP16 out [T, H] (zero FP32 [R,H] buffer, zero casts, zero atomics,
//      zero silu_and_mul / mul_ / moe_sum launches; collapses 8 kernels -> 2 kernels!).
//
// Targets sm_80, sm_86 (RTX 3090), sm_89, sm_90, sm_100, sm_120 (RTX 5090).

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cmath>

namespace {

__device__ __forceinline__ float load_f16_unaligned(const uint8_t* p) {
  const uint16_t raw = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
  const __half h = *reinterpret_cast<const __half*>(&raw);
  return __half2float(h);
}

__device__ __forceinline__ uint32_t load_u32_unaligned(const uint8_t* p) {
  return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

__device__ __forceinline__ void load_actx4(const __nv_bfloat16* p, float (&x)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(h[0]);
  const float2 f1 = __bfloat1622float2(h[1]);
  x[0] = f0.x; x[1] = f0.y; x[2] = f1.x; x[3] = f1.y;
}

__device__ __forceinline__ void load_actx4(const __half* p, float (&x)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const __half2* h = reinterpret_cast<const __half2*>(&raw);
  const float2 f0 = __half22float2(h[0]);
  const float2 f1 = __half22float2(h[1]);
  x[0] = f0.x; x[1] = f0.y; x[2] = f1.x; x[3] = f1.y;
}

__device__ __forceinline__ __nv_bfloat16 to_act(__nv_bfloat16*, float v) {
  return __float2bfloat16(v);
}

__device__ __forceinline__ __half to_act(__half*, float v) {
  return __float2half(v);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
  for (int mask = 16; mask > 0; mask >>= 1) {
    v += __shfl_xor_sync(0xffffffffu, v, mask);
  }
  return v;
}

template <int WARPS, typename ActT>
__global__ void __launch_bounds__(WARPS * 32)
mtp_q4_0_w13_swiglu_kernel(
    const ActT* __restrict__ x,
    const uint8_t* __restrict__ w13,
    const int* __restrict__ topk_ids,
    float* __restrict__ inter,
    int R,
    int top_k,
    int I,
    int K) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  const int route = blockIdx.y;
  if (r >= I || route >= R) return;

  const int e = __ldg(topk_ids + route);
  if (e < 0) {
    if (lane == 0) inter[size_t(route) * I + r] = 0.0f;
    return;
  }

  constexpr int BB = 18;
  const int n_blk = K >> 5;
  const size_t row_bytes = size_t(n_blk) * BB;
  const uint8_t* wg_row = w13 + (size_t(e) * (2 * I) + r) * row_bytes;
  const uint8_t* wu_row = wg_row + size_t(I) * row_bytes;
  const ActT* xrow = x + size_t(route / top_k) * K;
  const int b_off = lane >> 2;
  const int q4 = lane & 3;

  float acc_g = 0.0f;
  float acc_u = 0.0f;
  for (int b0 = 0; b0 < n_blk; b0 += 8) {
    const int b = b0 + b_off;
    if (b < n_blk) {
      const int k_lo = b * 32 + 4 * q4;
      float xl[4], xh[4];
      load_actx4(xrow + k_lo, xl);
      load_actx4(xrow + k_lo + 16, xh);

      const uint8_t* bg = wg_row + size_t(b) * BB;
      const float dg = load_f16_unaligned(bg);
      const uint32_t qg = load_u32_unaligned(bg + 2 + 4 * q4);

      const uint8_t* bu = wu_row + size_t(b) * BB;
      const float du = load_f16_unaligned(bu);
      const uint32_t qu = load_u32_unaligned(bu + 2 + 4 * q4);

      float dot_g = 0.0f;
      float dot_u = 0.0f;
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint32_t byg = (qg >> (8 * j)) & 0xffu;
        const uint32_t byu = (qu >> (8 * j)) & 0xffu;
        dot_g = fmaf(float(int(byg & 15u) - 8), xl[j], dot_g);
        dot_g = fmaf(float(int(byg >> 4)  - 8), xh[j], dot_g);
        dot_u = fmaf(float(int(byu & 15u) - 8), xl[j], dot_u);
        dot_u = fmaf(float(int(byu >> 4)  - 8), xh[j], dot_u);
      }
      acc_g = fmaf(dot_g, dg, acc_g);
      acc_u = fmaf(dot_u, du, acc_u);
    }
  }
  acc_g = warp_reduce_sum(acc_g);
  acc_u = warp_reduce_sum(acc_u);
  if (lane == 0) {
    const float silu_g = acc_g / (1.0f + expf(-acc_g));
    inter[size_t(route) * I + r] = silu_g * acc_u;
  }
}

template <int WARPS, typename ActT>
__global__ void __launch_bounds__(WARPS * 32)
mtp_q4_0_w2_reduce_kernel(
    const float* __restrict__ inter,
    const uint8_t* __restrict__ w2,
    const int* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    ActT* __restrict__ out,
    int T,
    int top_k,
    int H,
    int K2) {
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  const int r = blockIdx.x * WARPS + warp;
  const int t = blockIdx.y;
  if (r >= H || t >= T) return;

  constexpr int BB = 18;
  const int n_blk = K2 >> 5;
  const size_t row_bytes = size_t(n_blk) * BB;
  const int b_off = lane >> 2;
  const int q4 = lane & 3;

  float total = 0.0f;
  const int base_route = t * top_k;
  for (int s = 0; s < top_k; ++s) {
    const int route = base_route + s;
    const int e = __ldg(topk_ids + route);
    if (e < 0) continue;
    const float wt = __ldg(topk_weights + route);
    const uint8_t* wrow = w2 + (size_t(e) * H + r) * row_bytes;
    const float* irow = inter + size_t(route) * K2;

    for (int b0 = 0; b0 < n_blk; b0 += 8) {
      const int b = b0 + b_off;
      if (b < n_blk) {
        const uint8_t* bp = wrow + size_t(b) * BB;
        const float dw = load_f16_unaligned(bp) * wt;
        const uint32_t qw = load_u32_unaligned(bp + 2 + 4 * q4);
        const int k_lo = b * 32 + 4 * q4;
        const float4 xl = *reinterpret_cast<const float4*>(irow + k_lo);
        const float4 xh = *reinterpret_cast<const float4*>(irow + k_lo + 16);

        const uint32_t by0 = qw & 0xffu;
        const uint32_t by1 = (qw >> 8) & 0xffu;
        const uint32_t by2 = (qw >> 16) & 0xffu;
        const uint32_t by3 = (qw >> 24) & 0xffu;

        float dot = 0.0f;
        dot = fmaf(float(int(by0 & 15u) - 8), xl.x, dot);
        dot = fmaf(float(int(by0 >> 4)  - 8), xh.x, dot);
        dot = fmaf(float(int(by1 & 15u) - 8), xl.y, dot);
        dot = fmaf(float(int(by1 >> 4)  - 8), xh.y, dot);
        dot = fmaf(float(int(by2 & 15u) - 8), xl.z, dot);
        dot = fmaf(float(int(by2 >> 4)  - 8), xh.z, dot);
        dot = fmaf(float(int(by3 & 15u) - 8), xl.w, dot);
        dot = fmaf(float(int(by3 >> 4)  - 8), xh.w, dot);
        total = fmaf(dot, dw, total);
      }
    }
  }
  total = warp_reduce_sum(total);
  if (lane == 0) {
    out[size_t(t) * H + r] = to_act(out, total);
  }
}

}  // namespace

extern "C" int mtp_q4_0_w13_swiglu_bf16(
    const void* x, const void* w13, const void* topk_ids, void* inter,
    int R, int top_k, int I, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid((I + WARPS - 1) / WARPS, R);
  mtp_q4_0_w13_swiglu_kernel<WARPS, __nv_bfloat16><<<grid, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(x),
      reinterpret_cast<const uint8_t*>(w13),
      reinterpret_cast<const int*>(topk_ids),
      reinterpret_cast<float*>(inter),
      R, top_k, I, K);
  return int(cudaGetLastError());
}

extern "C" int mtp_q4_0_w13_swiglu_f16(
    const void* x, const void* w13, const void* topk_ids, void* inter,
    int R, int top_k, int I, int K, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid((I + WARPS - 1) / WARPS, R);
  mtp_q4_0_w13_swiglu_kernel<WARPS, __half><<<grid, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const __half*>(x),
      reinterpret_cast<const uint8_t*>(w13),
      reinterpret_cast<const int*>(topk_ids),
      reinterpret_cast<float*>(inter),
      R, top_k, I, K);
  return int(cudaGetLastError());
}

extern "C" int mtp_q4_0_w2_reduce_bf16(
    const void* inter, const void* w2, const void* topk_ids, const void* topk_weights,
    void* out, int T, int top_k, int H, int K2, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid((H + WARPS - 1) / WARPS, T);
  mtp_q4_0_w2_reduce_kernel<WARPS, __nv_bfloat16><<<grid, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const float*>(inter),
      reinterpret_cast<const uint8_t*>(w2),
      reinterpret_cast<const int*>(topk_ids),
      reinterpret_cast<const float*>(topk_weights),
      reinterpret_cast<__nv_bfloat16*>(out),
      T, top_k, H, K2);
  return int(cudaGetLastError());
}

extern "C" int mtp_q4_0_w2_reduce_f16(
    const void* inter, const void* w2, const void* topk_ids, const void* topk_weights,
    void* out, int T, int top_k, int H, int K2, void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  constexpr int WARPS = 4;
  dim3 grid((H + WARPS - 1) / WARPS, T);
  mtp_q4_0_w2_reduce_kernel<WARPS, __half><<<grid, WARPS * 32, 0, stream>>>(
      reinterpret_cast<const float*>(inter),
      reinterpret_cast<const uint8_t*>(w2),
      reinterpret_cast<const int*>(topk_ids),
      reinterpret_cast<const float*>(topk_weights),
      reinterpret_cast<__half*>(out),
      T, top_k, H, K2);
  return int(cudaGetLastError());
}

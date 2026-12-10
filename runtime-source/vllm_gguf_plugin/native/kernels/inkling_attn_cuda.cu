// SPDX-License-Identifier: Apache-2.0
// Custom CUDA G=3 FlashDecoding, Multi-Query FlashVerify, and Quest Sparse Attention for Inkling 2 Mini:
//   - Zero 13/16 padding waste (exact G=3 query heads per KV head)
//   - Zero bias_table cuBLAS SGEMM & zero P-table global gathers (+sink shifted to sink column)
//   - Exact on-the-fly relative bias (n_rel=16) fused into QK reduction
//   - 128-bit coalesced uint4 BF16 KV loads
//   - Page-in-SMEM Multi-Query FlashVerify (V=2..8): reads each 8KB BF16 KV page ONCE for all 3*V queries!
//   - Native CUDA Quest page scorer + CUDA Quest sparse decode & verify (exact BF16 KV cache only)
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace {

constexpr float LOG2E = 1.4426950408889634074f;

__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_trigger() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

bool use_pdl() {
  static int cached = -1;
  if (cached < 0) {
    const char* env = std::getenv("ITQ_PDL");
    int on = !(env != nullptr && env[0] == '0');
    if (on) {
      int device = 0, major = 0;
      cudaGetDevice(&device);
      cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
      on = major >= 9;
    }
    cached = on;
  }
  return cached == 1;
}

template <typename... KArgs, typename... Args>
int launch_k(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream, Args... args) {
  if (!use_pdl()) {
    kern<<<grid, block, smem, stream>>>(args...);
    return int(cudaGetLastError());
  }
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = grid;
  cfg.blockDim = block;
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  return int(cudaLaunchKernelEx(&cfg, kern, args...));
}

__device__ __forceinline__ void load4_bf16(const __nv_bfloat16* p, float (&v)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
  const float2 f0 = __bfloat1622float2(h[0]);
  const float2 f1 = __bfloat1622float2(h[1]);
  v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
}

__device__ __forceinline__ void load4_f16(const __half* p, float (&v)[4]) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  const __half2* h = reinterpret_cast<const __half2*>(&raw);
  const float2 f0 = __half22float2(h[0]);
  const float2 f1 = __half22float2(h[1]);
  v[0] = f0.x; v[1] = f0.y; v[2] = f1.x; v[3] = f1.y;
}

__device__ __forceinline__ void load4_f32(const float* p, float (&v)[4]) {
  const float4 a = *reinterpret_cast<const float4*>(p);
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
}

template <typename T>
__device__ __forceinline__ void load4_t(const T* p, float (&v)[4]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    load4_bf16(p, v);
  } else if constexpr (std::is_same_v<T, __half>) {
    load4_f16(p, v);
  } else {
    load4_f32(p, v);
  }
}

__device__ __forceinline__ void load8_bf16(const __nv_bfloat16* p, float (&v)[8]) {
  const uint4 raw = *reinterpret_cast<const uint4*>(p);
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ void load8_f16(const __half* p, float (&v)[8]) {
  const uint4 raw = *reinterpret_cast<const uint4*>(p);
  const __half2* h = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __half22float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ void load8_bf16_cs(const __nv_bfloat16* p, float (&v)[8]) {
  uint4 raw;
#if defined(__HIP_PLATFORM_AMD__)   // no streaming-load hint on AMD GPUs: a plain 16-byte load
  raw = *reinterpret_cast<const uint4*>(p);
#else
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
               : "l"(p));
#endif
  const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __bfloat1622float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ void load8_f16_cs(const __half* p, float (&v)[8]) {
  uint4 raw;
#if defined(__HIP_PLATFORM_AMD__)   // no streaming-load hint on AMD GPUs: a plain 16-byte load
  raw = *reinterpret_cast<const uint4*>(p);
#else
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
               : "l"(p));
#endif
  const __half2* h = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float2 f = __half22float2(h[i]);
    v[2 * i] = f.x;
    v[2 * i + 1] = f.y;
  }
}

__device__ __forceinline__ uint4 load_u4_cs(const void* p) {
  uint4 raw;
#if defined(__HIP_PLATFORM_AMD__)   // no streaming-load hint on AMD GPUs: a plain 16-byte load
  raw = *reinterpret_cast<const uint4*>(p);
#else
  asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(raw.x), "=r"(raw.y), "=r"(raw.z), "=r"(raw.w)
               : "l"(p));
#endif
  return raw;
}

__device__ __forceinline__ void load8_f32(const float* p, float (&v)[8]) {
  const float4 a = reinterpret_cast<const float4*>(p)[0];
  const float4 b = reinterpret_cast<const float4*>(p)[1];
  v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
  v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
}

template <typename T>
__device__ __forceinline__ void load8_t(const T* p, float (&v)[8]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    load8_bf16(p, v);
  } else if constexpr (std::is_same_v<T, __half>) {
    load8_f16(p, v);
  } else {
    load8_f32(p, v);
  }
}

template <typename T>
__device__ __forceinline__ void load8_cs_t(const T* p, float (&v)[8]) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    load8_bf16_cs(p, v);
  } else {
    load8_f16_cs(p, v);
  }
}

template <typename T>
__device__ __forceinline__ float scalar_to_f32(T x) {
  if constexpr (std::is_same_v<T, __nv_bfloat16>) {
    return __bfloat162float(x);
  } else if constexpr (std::is_same_v<T, __half>) {
    return __half2float(x);
  } else {
    return x;
  }
}

__device__ __forceinline__ float halfwarp_sum16(float v, unsigned mask) {
  v += __shfl_xor_sync(mask, v, 8);
  v += __shfl_xor_sync(mask, v, 4);
  v += __shfl_xor_sync(mask, v, 2);
  v += __shfl_xor_sync(mask, v, 1);
  return v;
}

__device__ __forceinline__ float warp_sum32(float v) {
  v += __shfl_xor_sync(0xffffffffu, v, 16);
  v += __shfl_xor_sync(0xffffffffu, v, 8);
  v += __shfl_xor_sync(0xffffffffu, v, 4);
  v += __shfl_xor_sync(0xffffffffu, v, 2);
  v += __shfl_xor_sync(0xffffffffu, v, 1);
  return v;
}

// ============================================================================
// 1. Inkling G=3, D=128, n_rel=16 FlashDecoding Kernel (Exact V=1)
//    Grid: (requests, Hkv=8, S), Block: 128 threads = 8 half-warps (16 lanes/token)
// ============================================================================
template <typename QT, typename SinkT, typename CacheT, int S, int PAGE>
__global__ void __launch_bounds__(128)
inkling_flash_decode_g3_kernel(
    const QT* __restrict__ Q,
    const CacheT* __restrict__ CACHE,
    const int* __restrict__ BT,
    const int* __restrict__ SEQ,
    const int* __restrict__ QSL,
    const float* __restrict__ REL,
    const SinkT* __restrict__ SINK,
    const float* __restrict__ BIAS,
    float* __restrict__ ML,
    float* __restrict__ ACC,
    float* __restrict__ OUT,
    int stride_qt, int stride_qh,
    int64_t stride_cb, int64_t stride_ch, int64_t stride_cn,
    int stride_bt, int stride_rel_t, int stride_rel_h,
    int stride_sink_t, int stride_ot, int stride_oh,
    float scale, int window, int E) {
  __shared__ float sm_m[3][8];
  __shared__ float sm_l[3][8];
  __shared__ float sm_acc[8][3][128];  // 12 KB

  const int req = blockIdx.x;
  const int kvh = blockIdx.y;
  const int split = blockIdx.z;
  const int tid = threadIdx.x;        // 0..127
  const int hw = tid >> 4;            // 0..7
  const int sub = tid & 15;           // 0..15

  pdl_wait();

  const int q_start = QSL[req];
  const int q_len = QSL[req + 1] - q_start;
  if (q_len <= 0) {
    if constexpr (S > 1) {
      if (tid < 3) {
        const int head = kvh * 3 + tid;
        const int64_t slot = (int64_t(req) * 24 + head) * S + split;
        ML[2 * slot] = -1.0e30f;
        ML[2 * slot + 1] = 0.0f;
      }
    }
    pdl_trigger();
    return;
  }

  const int seq_len = SEQ[req];
  const int ctx = seq_len - q_len;
  const int k_end = seq_len;
  const int k_begin = (window > 0) ? max(0, ctx - window + 1) : 0;
  const int n = max(k_end - k_begin, 0);

  int s_begin = k_begin;
  int s_end = k_end;
  if constexpr (S > 1) {
    const int chunk = ((n + S - 1) / S + 7) / 8 * 8;
    s_begin = k_begin + split * chunk;
    s_end = min(k_end, s_begin + chunk);
  }

  if (s_begin >= s_end) {
    if constexpr (S > 1) {
      if (tid < 3) {
        const int head = kvh * 3 + tid;
        const int64_t slot = (int64_t(req) * 24 + head) * S + split;
        ML[2 * slot] = -1.0e30f;
        ML[2 * slot + 1] = 0.0f;
      }
    } else {
      for (int g = 0; g < 3; ++g) {
        const int head = kvh * 3 + g;
        OUT[int64_t(q_start) * stride_ot + int64_t(head) * stride_oh + tid] = 0.0f;
      }
    }
    pdl_trigger();
    return;
  }

  const float scale2 = scale * LOG2E;
  float qv[3][8];
  float rel2[3];
  const int d0 = sub * 8;
#pragma unroll
  for (int g = 0; g < 3; ++g) {
    const int head = kvh * 3 + g;
    const QT* qp = Q + int64_t(q_start) * stride_qt + int64_t(head) * stride_qh + d0;
    load8_t(qp, qv[g]);
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[g][i] *= scale2;
    rel2[g] = REL[int64_t(q_start) * stride_rel_t + int64_t(head) * stride_rel_h + sub] * LOG2E;
  }

  float m_i[3] = {-1.0e30f, -1.0e30f, -1.0e30f};
  float l_i[3] = {0.0f, 0.0f, 0.0f};
  float o_i[3][8];
#pragma unroll
  for (int g = 0; g < 3; ++g) {
#pragma unroll
    for (int i = 0; i < 8; ++i) o_i[g][i] = 0.0f;
  }

  const int* bt_row = BT + int64_t(req) * stride_bt;
  const int rel_start = ctx - E + 1;
  const unsigned hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
  const int far_end = (s_begin < rel_start) ? min(s_end, rel_start) : s_begin;

  // Phase 1: d >= E (no bias; streaming loads avoid L2 thrashing on 64k context)
  for (int k0 = s_begin; k0 < far_end; k0 += 8) {
    const int kpos = k0 + hw;
    if (kpos < far_end) {
      const int blk = __ldg(bt_row + (kpos >> 4));
      const int off = kpos & 15;
      const CacheT* kv_p = CACHE + int64_t(blk) * stride_cb + int64_t(kvh) * stride_ch
                         + int64_t(off) * stride_cn;
      float kv[8], vv[8];
      load8_cs_t(kv_p + d0, kv);
      load8_cs_t(kv_p + 128 + d0, vv);
#pragma unroll
      for (int g = 0; g < 3; ++g) {
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(qv[g][i], kv[i], dot);
        const float s = halfwarp_sum16(dot, hw_mask);
        const float m_new = fmaxf(m_i[g], s);
        const float alpha = exp2f(m_i[g] - m_new);
        const float p = exp2f(s - m_new);
        l_i[g] = fmaf(l_i[g], alpha, p);
#pragma unroll
        for (int i = 0; i < 8; ++i) o_i[g][i] = fmaf(o_i[g][i], alpha, p * vv[i]);
        m_i[g] = m_new;
      }
    }
  }

  // Phase 2: d < E (fused on-the-fly rel . bias[d])
  for (int k0 = far_end; k0 < s_end; k0 += 8) {
    const int kpos = k0 + hw;
    if (kpos < s_end) {
      const int blk = __ldg(bt_row + (kpos >> 4));
      const int off = kpos & 15;
      const CacheT* kv_p = CACHE + int64_t(blk) * stride_cb + int64_t(kvh) * stride_ch
                         + int64_t(off) * stride_cn;
      const int d = ctx - kpos;
      const float bv = (d >= 0 && d < E) ? __ldg(BIAS + int64_t(d) * 16 + sub) : 0.0f;
      float kv[8], vv[8];
      load8_t(kv_p + d0, kv);
      load8_t(kv_p + 128 + d0, vv);
#pragma unroll
      for (int g = 0; g < 3; ++g) {
        float dot = rel2[g] * bv;
#pragma unroll
        for (int i = 0; i < 8; ++i) dot = fmaf(qv[g][i], kv[i], dot);
        const float s = halfwarp_sum16(dot, hw_mask);
        const float m_new = fmaxf(m_i[g], s);
        const float alpha = exp2f(m_i[g] - m_new);
        const float p = exp2f(s - m_new);
        l_i[g] = fmaf(l_i[g], alpha, p);
#pragma unroll
        for (int i = 0; i < 8; ++i) o_i[g][i] = fmaf(o_i[g][i], alpha, p * vv[i]);
        m_i[g] = m_new;
      }
    }
  }

#pragma unroll
  for (int g = 0; g < 3; ++g) {
    if (sub == 0) {
      sm_m[g][hw] = m_i[g];
      sm_l[g][hw] = l_i[g];
    }
    float4* dst = reinterpret_cast<float4*>(&sm_acc[hw][g][d0]);
    dst[0] = make_float4(o_i[g][0], o_i[g][1], o_i[g][2], o_i[g][3]);
    dst[1] = make_float4(o_i[g][4], o_i[g][5], o_i[g][6], o_i[g][7]);
  }
  __syncthreads();

#pragma unroll
  for (int g = 0; g < 3; ++g) {
    float M = sm_m[g][0];
#pragma unroll
    for (int h = 1; h < 8; ++h) M = fmaxf(M, sm_m[g][h]);

    float L = 0.0f;
    float num = 0.0f;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      const float lh = sm_l[g][h];
      if (lh > 0.0f) {
        const float w = exp2f(sm_m[g][h] - M);
        L = fmaf(lh, w, L);
        num = fmaf(sm_acc[h][g][tid], w, num);
      }
    }

    const int head = kvh * 3 + g;
    if constexpr (S == 1) {
      const float sk = scalar_to_f32(SINK[int64_t(q_start) * stride_sink_t + head]) * LOG2E;
      const float big = fmaxf(M, sk);
      const float w_o = (L > 0.0f) ? exp2f(M - big) : 0.0f;
      const float w_s = exp2f(sk - big);
      const float den = fmaf(L, w_o, w_s);
      OUT[int64_t(q_start) * stride_ot + int64_t(head) * stride_oh + tid] = (num * w_o) / den;
    } else {
      const int64_t slot = (int64_t(req) * 24 + head) * S + split;
      if (tid == 0) {
        ML[2 * slot] = M;
        ML[2 * slot + 1] = L;
      }
      ACC[slot * 128 + tid] = num;
    }
  }
  pdl_trigger();
}

// ============================================================================
// 2. Quest Sparse G=3 FlashDecoding Kernel (V=1 over selected pages)
//    Grid: (requests, Hkv=8, S), Block: 128 threads = 8 half-warps
// ============================================================================
template <typename QT, typename SinkT, typename CacheT, int S>
__global__ void __launch_bounds__(128)
inkling_flash_quest_decode_g3_kernel(
    const QT* __restrict__ Q,
    const CacheT* __restrict__ CACHE,
    const int* __restrict__ BT,
    const int* __restrict__ SEL_PAGES,
    const int* __restrict__ SEQ,
    const int* __restrict__ QSL,
    const float* __restrict__ REL,
    const SinkT* __restrict__ SINK,
    const float* __restrict__ BIAS,
    float* __restrict__ ML,
    float* __restrict__ ACC,
    float* __restrict__ OUT,
    int stride_qt, int stride_qh,
    int64_t stride_cb, int64_t stride_ch, int64_t stride_cn,
    int stride_bt, int stride_sel_r, int stride_sel_h,
    int stride_rel_t, int stride_rel_h,
    int stride_sink_t, int stride_ot, int stride_oh,
    float scale, int E, int budget) {
  __shared__ float sm_m[3][8];
  __shared__ float sm_l[3][8];
  __shared__ float sm_acc[8][3][128];

  const int req = blockIdx.x;
  const int kvh = blockIdx.y;
  const int split = blockIdx.z;
  const int tid = threadIdx.x;
  const int hw = tid >> 4;
  const int sub = tid & 15;

  pdl_wait();

  const int q_start = QSL[req];
  const int q_len = QSL[req + 1] - q_start;
  if (q_len <= 0) {
    if constexpr (S > 1) {
      if (tid < 3) {
        const int head = kvh * 3 + tid;
        const int64_t slot = (int64_t(req) * 24 + head) * S + split;
        ML[2 * slot] = -1.0e30f;
        ML[2 * slot + 1] = 0.0f;
      }
    }
    pdl_trigger();
    return;
  }

  const int seq_len = SEQ[req];
  const int ctx = seq_len - q_len;
  const int num_pages = (seq_len + 15) >> 4;

  const int p_chunk = (budget + S - 1) / S;
  const int sp_begin = split * p_chunk;
  const int sp_end = min(budget, sp_begin + p_chunk);

  if (sp_begin >= sp_end || num_pages <= 0) {
    if constexpr (S > 1) {
      if (tid < 3) {
        const int head = kvh * 3 + tid;
        const int64_t slot = (int64_t(req) * 24 + head) * S + split;
        ML[2 * slot] = -1.0e30f;
        ML[2 * slot + 1] = 0.0f;
      }
    } else {
      for (int g = 0; g < 3; ++g) {
        const int head = kvh * 3 + g;
        OUT[int64_t(q_start) * stride_ot + int64_t(head) * stride_oh + tid] = 0.0f;
      }
    }
    pdl_trigger();
    return;
  }

  const float scale2 = scale * LOG2E;
  float qv[3][8];
  float rel2[3];
  const int d0 = sub * 8;
#pragma unroll
  for (int g = 0; g < 3; ++g) {
    const int head = kvh * 3 + g;
    const QT* qp = Q + int64_t(q_start) * stride_qt + int64_t(head) * stride_qh + d0;
    load8_t(qp, qv[g]);
#pragma unroll
    for (int i = 0; i < 8; ++i) qv[g][i] *= scale2;
    rel2[g] = REL[int64_t(q_start) * stride_rel_t + int64_t(head) * stride_rel_h + sub] * LOG2E;
  }

  float m_i[3] = {-1.0e30f, -1.0e30f, -1.0e30f};
  float l_i[3] = {0.0f, 0.0f, 0.0f};
  float o_i[3][8];
#pragma unroll
  for (int g = 0; g < 3; ++g) {
#pragma unroll
    for (int i = 0; i < 8; ++i) o_i[g][i] = 0.0f;
  }

  const int* bt_row = BT + int64_t(req) * stride_bt;
  const int* sel_row = SEL_PAGES + int64_t(req) * stride_sel_r + int64_t(kvh) * stride_sel_h;
  const unsigned hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;

  for (int pi = sp_begin; pi < sp_end; ++pi) {
    const int page = __ldg(sel_row + pi);
    if (page < 0 || page >= num_pages) continue;
    const int blk = __ldg(bt_row + page);
    const CacheT* page_base = CACHE + int64_t(blk) * stride_cb + int64_t(kvh) * stride_ch;
    const int p_k0 = page << 4;
    const bool far_page = (p_k0 + 15) <= (ctx - E);
#pragma unroll
    for (int hp = 0; hp < 2; ++hp) {
      const int off = hp * 8 + hw;
      const int kpos = p_k0 + off;
      if (kpos < seq_len) {
        const CacheT* kv_p = page_base + int64_t(off) * stride_cn;
        float kv[8], vv[8];
        if (far_page) {
          load8_cs_t(kv_p + d0, kv);
          load8_cs_t(kv_p + 128 + d0, vv);
#pragma unroll
          for (int g = 0; g < 3; ++g) {
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(qv[g][i], kv[i], dot);
            const float s = halfwarp_sum16(dot, hw_mask);
            const float m_new = fmaxf(m_i[g], s);
            const float alpha = exp2f(m_i[g] - m_new);
            const float p = exp2f(s - m_new);
            l_i[g] = fmaf(l_i[g], alpha, p);
#pragma unroll
            for (int i = 0; i < 8; ++i) o_i[g][i] = fmaf(o_i[g][i], alpha, p * vv[i]);
            m_i[g] = m_new;
          }
        } else {
          const int d = ctx - kpos;
          const float bv = (d >= 0 && d < E) ? __ldg(BIAS + int64_t(d) * 16 + sub) : 0.0f;
          load8_t(kv_p + d0, kv);
          load8_t(kv_p + 128 + d0, vv);
#pragma unroll
          for (int g = 0; g < 3; ++g) {
            float dot = rel2[g] * bv;
#pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(qv[g][i], kv[i], dot);
            const float s = halfwarp_sum16(dot, hw_mask);
            const float m_new = fmaxf(m_i[g], s);
            const float alpha = exp2f(m_i[g] - m_new);
            const float p = exp2f(s - m_new);
            l_i[g] = fmaf(l_i[g], alpha, p);
#pragma unroll
            for (int i = 0; i < 8; ++i) o_i[g][i] = fmaf(o_i[g][i], alpha, p * vv[i]);
            m_i[g] = m_new;
          }
        }
      }
    }
  }

#pragma unroll
  for (int g = 0; g < 3; ++g) {
    if (sub == 0) {
      sm_m[g][hw] = m_i[g];
      sm_l[g][hw] = l_i[g];
    }
    float4* dst = reinterpret_cast<float4*>(&sm_acc[hw][g][d0]);
    dst[0] = make_float4(o_i[g][0], o_i[g][1], o_i[g][2], o_i[g][3]);
    dst[1] = make_float4(o_i[g][4], o_i[g][5], o_i[g][6], o_i[g][7]);
  }
  __syncthreads();

#pragma unroll
  for (int g = 0; g < 3; ++g) {
    float M = sm_m[g][0];
#pragma unroll
    for (int h = 1; h < 8; ++h) M = fmaxf(M, sm_m[g][h]);

    float L = 0.0f;
    float num = 0.0f;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
      const float lh = sm_l[g][h];
      if (lh > 0.0f) {
        const float w = exp2f(sm_m[g][h] - M);
        L = fmaf(lh, w, L);
        num = fmaf(sm_acc[h][g][tid], w, num);
      }
    }

    const int head = kvh * 3 + g;
    if constexpr (S == 1) {
      const float sk = scalar_to_f32(SINK[int64_t(q_start) * stride_sink_t + head]) * LOG2E;
      const float big = fmaxf(M, sk);
      const float w_o = (L > 0.0f) ? exp2f(M - big) : 0.0f;
      const float w_s = exp2f(sk - big);
      const float den = fmaf(L, w_o, w_s);
      OUT[int64_t(q_start) * stride_ot + int64_t(head) * stride_oh + tid] = (num * w_o) / den;
    } else {
      const int64_t slot = (int64_t(req) * 24 + head) * S + split;
      if (tid == 0) {
        ML[2 * slot] = M;
        ML[2 * slot + 1] = L;
      }
      ACC[slot * 128 + tid] = num;
    }
  }
  pdl_trigger();
}

// ============================================================================
// 3. Page-in-SMEM Multi-Query FlashVerify Kernel (Exact OR Quest, V=2..8!)
//    Grid: (requests, Hkv=8, S), Block: MAX_V * 32 threads (1 warp per verify query!)
//    Loads each 16-token BF16 KV page (8 KB) ONCE into SMEM -> 18x-24x DRAM reuse!
// ============================================================================
template <typename QT, typename SinkT, typename CacheT, int S, int MAX_V, bool IS_QUEST>
__global__ void __launch_bounds__(MAX_V * 32)
inkling_flash_verify_g3_kernel(
    const QT* __restrict__ Q,
    const CacheT* __restrict__ CACHE,
    const int* __restrict__ BT,
    const int* __restrict__ SEL_PAGES,
    const int* __restrict__ SEQ,
    const int* __restrict__ QSL,
    const float* __restrict__ REL,
    const SinkT* __restrict__ SINK,
    const float* __restrict__ BIAS,
    float* __restrict__ ML,
    float* __restrict__ ACC,
    float* __restrict__ OUT,
    int stride_qt, int stride_qh,
    int64_t stride_cb, int64_t stride_ch, int64_t stride_cn,
    int stride_bt, int stride_sel_r, int stride_sel_h,
    int stride_rel_t, int stride_rel_h,
    int stride_sink_t, int stride_ot, int stride_oh,
    float scale, int window, int E, int budget) {
  __shared__ CacheT sm_kv[16][256];  // 8 KB

  const int req = blockIdx.x;
  const int kvh = blockIdx.y;
  const int split = blockIdx.z;
  const int tid = threadIdx.x;
  const int w = tid >> 5;         // 0..MAX_V-1 (query slot within verify block)
  const int lane = tid & 31;      // 0..31 (4 dims/lane -> 128 dims)
  const int d0 = lane * 4;

  pdl_wait();

  const int q_start = QSL[req];
  const int q_len = QSL[req + 1] - q_start;
  if (q_len <= 0) {
    if constexpr (S > 1) {
      if (lane < 3) {
        const int head = kvh * 3 + lane;
        const int64_t slot = ((int64_t(req) * MAX_V + w) * 24 + head) * S + split;
        ML[2 * slot] = -1.0e30f;
        ML[2 * slot + 1] = 0.0f;
      }
    }
    pdl_trigger();
    return;
  }

  const int seq_len = SEQ[req];
  const int ctx = seq_len - q_len;
  const int num_pages = (seq_len + 15) >> 4;

  int sp_begin, sp_end;
  if constexpr (IS_QUEST) {
    const int p_chunk = (budget + S - 1) / S;
    sp_begin = split * p_chunk;
    sp_end = min(budget, sp_begin + p_chunk);
  } else {
    const int k_begin_req = (window > 0) ? max(0, ctx - window + 1) : 0;
    const int p_first = k_begin_req >> 4;
    const int p_last = num_pages;
    const int n_pages = max(p_last - p_first, 0);
    const int p_chunk = (n_pages + S - 1) / S;
    sp_begin = p_first + split * p_chunk;
    sp_end = min(p_last, sp_begin + p_chunk);
  }

  if (sp_begin >= sp_end || num_pages <= 0) {
    if constexpr (S > 1) {
      if (lane < 3) {
        const int head = kvh * 3 + lane;
        const int64_t slot = ((int64_t(req) * MAX_V + w) * 24 + head) * S + split;
        ML[2 * slot] = -1.0e30f;
        ML[2 * slot + 1] = 0.0f;
      }
    } else if (w < q_len) {
      for (int g = 0; g < 3; ++g) {
        const int head = kvh * 3 + g;
        float* op = OUT + int64_t(q_start + w) * stride_ot + int64_t(head) * stride_oh + d0;
        *reinterpret_cast<float4*>(op) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      }
    }
    pdl_trigger();
    return;
  }

  // Load Q[3][4] and REL[3] for warp w (if active)
  const float scale2 = scale * LOG2E;
  float qv[3][4];
  float rel2[3] = {0.0f, 0.0f, 0.0f};
  if (w < q_len) {
    const int q_idx = q_start + w;
#pragma unroll
    for (int g = 0; g < 3; ++g) {
      const int head = kvh * 3 + g;
      const QT* qp = Q + int64_t(q_idx) * stride_qt + int64_t(head) * stride_qh + d0;
      load4_t(qp, qv[g]);
#pragma unroll
      for (int i = 0; i < 4; ++i) qv[g][i] *= scale2;
      if (lane < 16) {
        rel2[g] = REL[int64_t(q_idx) * stride_rel_t + int64_t(head) * stride_rel_h + lane] * LOG2E;
      }
    }
  }

  float m_i[3] = {-1.0e30f, -1.0e30f, -1.0e30f};
  float l_i[3] = {0.0f, 0.0f, 0.0f};
  float o_i[3][4];
#pragma unroll
  for (int g = 0; g < 3; ++g) {
#pragma unroll
    for (int i = 0; i < 4; ++i) o_i[g][i] = 0.0f;
  }

  const int* bt_row = BT + int64_t(req) * stride_bt;
  const int* sel_row = IS_QUEST ? (SEL_PAGES + int64_t(req) * stride_sel_r + int64_t(kvh) * stride_sel_h) : nullptr;
  const int qpos = ctx + w;
  const int my_k_begin = (window > 0) ? max(0, qpos - window + 1) : 0;
  constexpr int NTHREADS = MAX_V * 32;

  for (int pi = sp_begin; pi < sp_end; ++pi) {
    const int page = IS_QUEST ? __ldg(sel_row + pi) : pi;
    if constexpr (IS_QUEST) {
      if (page < 0 || page >= num_pages) continue;
    }
    const int blk = __ldg(bt_row + page);
    const int p_k0 = page << 4;
    const int p_k15 = p_k0 + 15;
    const bool all_valid = (p_k15 <= ctx) && (window <= 0 || p_k0 >= (ctx + q_len - window));
    const bool no_bias = (p_k15 <= (ctx - E));

    // Cooperatively load the 16-token 16-bit page (512 uint4 = 8 KB) into SMEM
    const CacheT* page_base = CACHE + int64_t(blk) * stride_cb + int64_t(kvh) * stride_ch;
#pragma unroll
    for (int idx = tid; idx < 512; idx += NTHREADS) {
      const int tok = idx >> 5;   // 0..15
      const int vec = idx & 31;   // 0..31 (8 16-bit elements per uint4)
      const CacheT* src = page_base + int64_t(tok) * stride_cn + vec * 8;
      uint4 val = no_bias ? load_u4_cs(src) : *reinterpret_cast<const uint4*>(src);
      *reinterpret_cast<uint4*>(&sm_kv[tok][vec * 8]) = val;
    }
    __syncthreads();

    if (w < q_len) {
      if (all_valid && no_bias) {
        // Zero-branch interior far-page fast path
#pragma unroll 4
        for (int t = 0; t < 16; ++t) {
          float kv[4], vv[4];
          load4_t(&sm_kv[t][d0], kv);
          load4_t(&sm_kv[t][128 + d0], vv);
#pragma unroll
          for (int g = 0; g < 3; ++g) {
            float dot = qv[g][0] * kv[0];
            dot = fmaf(qv[g][1], kv[1], dot);
            dot = fmaf(qv[g][2], kv[2], dot);
            dot = fmaf(qv[g][3], kv[3], dot);
            const float s = warp_sum32(dot);
            const float m_new = fmaxf(m_i[g], s);
            const float alpha = exp2f(m_i[g] - m_new);
            const float pv = exp2f(s - m_new);
            l_i[g] = fmaf(l_i[g], alpha, pv);
#pragma unroll
            for (int i = 0; i < 4; ++i) o_i[g][i] = fmaf(o_i[g][i], alpha, pv * vv[i]);
            m_i[g] = m_new;
          }
        }
      } else {
        // Boundary / causal / relative-bias page path
        for (int t = 0; t < 16; ++t) {
          const int kpos = p_k0 + t;
          if (kpos < my_k_begin || kpos > qpos) continue;
          const int d = qpos - kpos;
          const float bv = (lane < 16 && d >= 0 && d < E) ? __ldg(BIAS + int64_t(d) * 16 + lane) : 0.0f;
          float kv[4], vv[4];
          load4_t(&sm_kv[t][d0], kv);
          load4_t(&sm_kv[t][128 + d0], vv);
#pragma unroll
          for (int g = 0; g < 3; ++g) {
            float dot = rel2[g] * bv;
            dot = fmaf(qv[g][0], kv[0], dot);
            dot = fmaf(qv[g][1], kv[1], dot);
            dot = fmaf(qv[g][2], kv[2], dot);
            dot = fmaf(qv[g][3], kv[3], dot);
            const float s = warp_sum32(dot);
            const float m_new = fmaxf(m_i[g], s);
            const float alpha = exp2f(m_i[g] - m_new);
            const float pv = exp2f(s - m_new);
            l_i[g] = fmaf(l_i[g], alpha, pv);
#pragma unroll
            for (int i = 0; i < 4; ++i) o_i[g][i] = fmaf(o_i[g][i], alpha, pv * vv[i]);
            m_i[g] = m_new;
          }
        }
      }
    }
    __syncthreads();
  }

  // Write final (S==1) or partial (S>1) result for warp w
  if (w < q_len) {
    const int q_idx = q_start + w;
#pragma unroll
    for (int g = 0; g < 3; ++g) {
      const int head = kvh * 3 + g;
      if constexpr (S == 1) {
        const float sk = scalar_to_f32(SINK[int64_t(q_idx) * stride_sink_t + head]) * LOG2E;
        const float big = fmaxf(m_i[g], sk);
        const float w_o = (l_i[g] > 0.0f) ? exp2f(m_i[g] - big) : 0.0f;
        const float w_s = exp2f(sk - big);
        const float inv_den = 1.0f / fmaf(l_i[g], w_o, w_s);
        const float sc = w_o * inv_den;
        float* op = OUT + int64_t(q_idx) * stride_ot + int64_t(head) * stride_oh + d0;
        *reinterpret_cast<float4*>(op) = make_float4(
            o_i[g][0] * sc, o_i[g][1] * sc, o_i[g][2] * sc, o_i[g][3] * sc);
      } else {
        const int64_t slot = ((int64_t(req) * MAX_V + w) * 24 + head) * S + split;
        if (lane == 0) {
          ML[2 * slot] = m_i[g];
          ML[2 * slot + 1] = l_i[g];
        }
        *reinterpret_cast<float4*>(ACC + slot * 128 + d0) =
            make_float4(o_i[g][0], o_i[g][1], o_i[g][2], o_i[g][3]);
      }
    }
  } else if constexpr (S > 1) {
    if (lane < 3) {
      const int head = kvh * 3 + lane;
      const int64_t slot = ((int64_t(req) * MAX_V + w) * 24 + head) * S + split;
      ML[2 * slot] = -1.0e30f;
      ML[2 * slot + 1] = 0.0f;
    }
  }
  pdl_trigger();
}

// ============================================================================
// 4. Split-KV Reduce Kernels (V=1 decode and V=MAX_V verify)
// ============================================================================
template <typename SinkT, int S>
__global__ void __launch_bounds__(128)
inkling_flash_decode_reduce_kernel(
    const float* __restrict__ ML,
    const float* __restrict__ ACC,
    const int* __restrict__ QSL,
    const SinkT* __restrict__ SINK,
    float* __restrict__ OUT,
    int stride_sink_t, int stride_ot, int stride_oh) {
  __shared__ float sm_m[S];
  __shared__ float sm_l[S];
  __shared__ float sm_w[S];

  const int req = blockIdx.x;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;

  pdl_wait();

  const int q_start = QSL[req];
  const int q_len = QSL[req + 1] - q_start;
  if (q_len <= 0) {
    pdl_trigger();
    return;
  }

  const int64_t base_slot = (int64_t(req) * 24 + head) * S;
  if (tid < S) {
    sm_m[tid] = ML[2 * (base_slot + tid)];
    sm_l[tid] = ML[2 * (base_slot + tid) + 1];
  }
  __syncthreads();

  const float sk = scalar_to_f32(SINK[int64_t(q_start) * stride_sink_t + head]) * LOG2E;

  float big = sk;
#pragma unroll
  for (int s = 0; s < S; ++s) big = fmaxf(big, sm_m[s]);

  if (tid < S) {
    sm_w[tid] = (sm_l[tid] > 0.0f) ? exp2f(sm_m[tid] - big) : 0.0f;
  }
  __syncthreads();

  float den = exp2f(sk - big);
  float num = 0.0f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const float w = sm_w[s];
    if (w > 0.0f) {
      den = fmaf(sm_l[s], w, den);
      num = fmaf(ACC[(base_slot + s) * 128 + tid], w, num);
    }
  }
  OUT[int64_t(q_start) * stride_ot + int64_t(head) * stride_oh + tid] = num / den;
  pdl_trigger();
}

template <typename SinkT, int S, int MAX_V>
__global__ void __launch_bounds__(128)
inkling_flash_verify_reduce_kernel(
    const float* __restrict__ ML,
    const float* __restrict__ ACC,
    const int* __restrict__ QSL,
    const SinkT* __restrict__ SINK,
    float* __restrict__ OUT,
    int stride_sink_t, int stride_ot, int stride_oh) {
  __shared__ float sm_m[S];
  __shared__ float sm_l[S];
  __shared__ float sm_w[S];

  const int rw = blockIdx.x;
  const int req = rw / MAX_V;
  const int w = rw - req * MAX_V;
  const int head = blockIdx.y;
  const int tid = threadIdx.x;

  pdl_wait();

  const int q_start = QSL[req];
  const int q_len = QSL[req + 1] - q_start;
  if (w >= q_len) {
    pdl_trigger();
    return;
  }

  const int q_idx = q_start + w;
  const int64_t base_slot = (int64_t(rw) * 24 + head) * S;
  if (tid < S) {
    sm_m[tid] = ML[2 * (base_slot + tid)];
    sm_l[tid] = ML[2 * (base_slot + tid) + 1];
  }
  __syncthreads();

  const float sk = scalar_to_f32(SINK[int64_t(q_idx) * stride_sink_t + head]) * LOG2E;

  float big = sk;
#pragma unroll
  for (int s = 0; s < S; ++s) big = fmaxf(big, sm_m[s]);

  if (tid < S) {
    sm_w[tid] = (sm_l[tid] > 0.0f) ? exp2f(sm_m[tid] - big) : 0.0f;
  }
  __syncthreads();

  float den = exp2f(sk - big);
  float num = 0.0f;
#pragma unroll
  for (int s = 0; s < S; ++s) {
    const float wt = sm_w[s];
    if (wt > 0.0f) {
      den = fmaf(sm_l[s], wt, den);
      num = fmaf(ACC[(base_slot + s) * 128 + tid], wt, num);
    }
  }
  OUT[int64_t(q_idx) * stride_ot + int64_t(head) * stride_oh + tid] = num / den;
  pdl_trigger();
}

// ============================================================================
// 5. Fast CUDA Quest Page Scorer (Zero 13/16 Head Padding, V=1..8)
//    Grid: (requests, Hkv=8, blocks_p), Block: 128 threads = 8 half-warps (16 lanes/page)
//    Computes exact Quest upper-bound: max_{v,g} sum_d max(q*kmin, q*kmax)
// ============================================================================
template <typename QT, typename CacheT, int MAX_V>
__global__ void __launch_bounds__(128)
inkling_quest_score_g3_kernel(
    const QT* __restrict__ Q,
    const CacheT* __restrict__ KMIN,
    const CacheT* __restrict__ KMAX,
    const int* __restrict__ BT,
    const int* __restrict__ SEQ,
    const int* __restrict__ QSL,
    float* __restrict__ SCORES,
    int stride_qt, int stride_qh,
    int64_t stride_kb, int64_t stride_kh,
    int stride_bt, int stride_sc_r, int stride_sc_h,
    int max_pages, int sink_p, int local_p) {
  __shared__ float sm_q[MAX_V][3][128];  // <= 12 KB for MAX_V=8

  const int req = blockIdx.x;
  const int kvh = blockIdx.y;
  const int tid = threadIdx.x;
  const int hw = tid >> 4;
  const int sub = tid & 15;
  const int d0 = sub * 8;

  pdl_wait();

  const int q_start = QSL[req];
  const int q_len = min(QSL[req + 1] - q_start, MAX_V);
  const int seq_len = SEQ[req];
  const int num_pages = (seq_len + 15) >> 4;

  // Cooperatively load Q[0..q_len-1][3][128] into SMEM
  if (q_len > 0) {
    const int total_vecs = q_len * 3 * 16;  // each vec is 8 floats
    for (int idx = tid; idx < total_vecs; idx += 128) {
      const int v = idx / 48;
      const int rem = idx - v * 48;
      const int g = rem >> 4;
      const int s8 = rem & 15;
      const int head = kvh * 3 + g;
      const QT* qp = Q + int64_t(q_start + v) * stride_qt + int64_t(head) * stride_qh + s8 * 8;
      float tmp[8];
      load8_t(qp, tmp);
      float4* dst = reinterpret_cast<float4*>(&sm_q[v][g][s8 * 8]);
      dst[0] = make_float4(tmp[0], tmp[1], tmp[2], tmp[3]);
      dst[1] = make_float4(tmp[4], tmp[5], tmp[6], tmp[7]);
    }
  }
  __syncthreads();

  const int* bt_row = BT + int64_t(req) * stride_bt;
  float* sc_row = SCORES + int64_t(req) * stride_sc_r + int64_t(kvh) * stride_sc_h;
  const unsigned hw_mask = (hw & 1) ? 0xffff0000u : 0x0000ffffu;
  const int local_start = num_pages - local_p;

  for (int p0 = blockIdx.z * 8; p0 < max_pages; p0 += gridDim.z * 8) {
    const int p = p0 + hw;
    if (p < max_pages) {
      if (p >= num_pages || q_len <= 0) {
        if (sub == 0) sc_row[p] = -1.0e30f;
      } else if (p < sink_p || p >= local_start) {
        if (sub == 0) sc_row[p] = 1.0e30f;
      } else {
        const int blk = __ldg(bt_row + p);
        const int64_t koff = int64_t(blk) * stride_kb + int64_t(kvh) * stride_kh + d0;
        float kmn[8], kmx[8];
        load8_cs_t(KMIN + koff, kmn);
        load8_cs_t(KMAX + koff, kmx);
        float best = -1.0e30f;
        for (int v = 0; v < q_len; ++v) {
#pragma unroll
          for (int g = 0; g < 3; ++g) {
            float q8[8];
            load8_f32(&sm_q[v][g][d0], q8);
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
              dot += fmaxf(q8[i] * kmn[i], q8[i] * kmx[i]);
            }
            const float s = halfwarp_sum16(dot, hw_mask);
            best = fmaxf(best, s);
          }
        }
        if (sub == 0) sc_row[p] = best;
      }
    }
  }
  pdl_trigger();
}

template <typename CacheT>
int run_flash_decode_g3(
    const void* Q, int q_is_16,
    const void* CACHE,
    const void* BT, const void* SEQ, const void* QSL,
    const void* REL, const void* SINK, int sink_is_16, const void* BIAS,
    void* ML, void* ACC, void* OUT,
    int requests, int page_size, int splits,
    int stride_qt, int stride_qh,
    long long stride_cb, long long stride_ch, long long stride_cn,
    int stride_bt, int stride_rel_t, int stride_rel_h,
    int stride_sink_t, int stride_ot, int stride_oh,
    float scale, int window, int E, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (requests < 1 || page_size != 16) return int(cudaErrorInvalidValue);

  auto cp = reinterpret_cast<const CacheT*>(CACHE);
  auto bt = reinterpret_cast<const int*>(BT);
  auto sq = reinterpret_cast<const int*>(SEQ);
  auto ql = reinterpret_cast<const int*>(QSL);
  auto rl = reinterpret_cast<const float*>(REL);
  auto bs = reinterpret_cast<const float*>(BIAS);
  auto ml = reinterpret_cast<float*>(ML);
  auto ac = reinterpret_cast<float*>(ACC);
  auto op = reinterpret_cast<float*>(OUT);

#define LAUNCH_FD(QT, ST, SVAL) do { \
    int err = launch_k(inkling_flash_decode_g3_kernel<QT, ST, CacheT, SVAL, 16>, \
                       dim3(requests, 8, SVAL), dim3(128), 0, stream, \
                       reinterpret_cast<const QT*>(Q), cp, bt, sq, ql, rl, \
                       reinterpret_cast<const ST*>(SINK), bs, ml, ac, op, \
                       stride_qt, stride_qh, stride_cb, stride_ch, stride_cn, \
                       stride_bt, stride_rel_t, stride_rel_h, stride_sink_t, stride_ot, stride_oh, \
                       scale, window, E); \
    if (err || SVAL == 1) return err; \
    return launch_k(inkling_flash_decode_reduce_kernel<ST, SVAL>, \
                    dim3(requests, 24), dim3(128), 0, stream, \
                    ml, ac, ql, reinterpret_cast<const ST*>(SINK), op, \
                    stride_sink_t, stride_ot, stride_oh); \
  } while (0)

#define DISPATCH_S(QT, ST) \
  if (splits == 1) LAUNCH_FD(QT, ST, 1); \
  if (splits == 4) LAUNCH_FD(QT, ST, 4); \
  if (splits == 8) LAUNCH_FD(QT, ST, 8); \
  if (splits == 16) LAUNCH_FD(QT, ST, 16); \
  if (splits == 32) LAUNCH_FD(QT, ST, 32); \
  if (splits == 64) LAUNCH_FD(QT, ST, 64); \
  return int(cudaErrorInvalidValue);

  if (q_is_16) {
    if (sink_is_16) { DISPATCH_S(CacheT, CacheT); }
    else { DISPATCH_S(CacheT, float); }
  } else {
    if (sink_is_16) { DISPATCH_S(float, CacheT); }
    else { DISPATCH_S(float, float); }
  }
#undef DISPATCH_S
#undef LAUNCH_FD
}

template <typename CacheT>
int run_flash_quest_decode_g3(
    const void* Q, int q_is_16,
    const void* CACHE,
    const void* BT, const void* SEL_PAGES, const void* SEQ, const void* QSL,
    const void* REL, const void* SINK, int sink_is_16, const void* BIAS,
    void* ML, void* ACC, void* OUT,
    int requests, int page_size, int splits, int budget,
    int stride_qt, int stride_qh,
    long long stride_cb, long long stride_ch, long long stride_cn,
    int stride_bt, int stride_sel_r, int stride_sel_h,
    int stride_rel_t, int stride_rel_h,
    int stride_sink_t, int stride_ot, int stride_oh,
    float scale, int E, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (requests < 1 || page_size != 16 || budget < 1) return int(cudaErrorInvalidValue);

  auto cp = reinterpret_cast<const CacheT*>(CACHE);
  auto bt = reinterpret_cast<const int*>(BT);
  auto sp = reinterpret_cast<const int*>(SEL_PAGES);
  auto sq = reinterpret_cast<const int*>(SEQ);
  auto ql = reinterpret_cast<const int*>(QSL);
  auto rl = reinterpret_cast<const float*>(REL);
  auto bs = reinterpret_cast<const float*>(BIAS);
  auto ml = reinterpret_cast<float*>(ML);
  auto ac = reinterpret_cast<float*>(ACC);
  auto op = reinterpret_cast<float*>(OUT);

#define LAUNCH_FQD(QT, ST, SVAL) do { \
    int err = launch_k(inkling_flash_quest_decode_g3_kernel<QT, ST, CacheT, SVAL>, \
                       dim3(requests, 8, SVAL), dim3(128), 0, stream, \
                       reinterpret_cast<const QT*>(Q), cp, bt, sp, sq, ql, rl, \
                       reinterpret_cast<const ST*>(SINK), bs, ml, ac, op, \
                       stride_qt, stride_qh, stride_cb, stride_ch, stride_cn, \
                       stride_bt, stride_sel_r, stride_sel_h, stride_rel_t, stride_rel_h, \
                       stride_sink_t, stride_ot, stride_oh, scale, E, budget); \
    if (err || SVAL == 1) return err; \
    return launch_k(inkling_flash_decode_reduce_kernel<ST, SVAL>, \
                    dim3(requests, 24), dim3(128), 0, stream, \
                    ml, ac, ql, reinterpret_cast<const ST*>(SINK), op, \
                    stride_sink_t, stride_ot, stride_oh); \
  } while (0)

#define DISPATCH_SQ(QT, ST) \
  if (splits == 1) LAUNCH_FQD(QT, ST, 1); \
  if (splits == 4) LAUNCH_FQD(QT, ST, 4); \
  if (splits == 8) LAUNCH_FQD(QT, ST, 8); \
  if (splits == 16) LAUNCH_FQD(QT, ST, 16); \
  if (splits == 32) LAUNCH_FQD(QT, ST, 32); \
  return int(cudaErrorInvalidValue);

  if (q_is_16) {
    if (sink_is_16) { DISPATCH_SQ(CacheT, CacheT); }
    else { DISPATCH_SQ(CacheT, float); }
  } else {
    if (sink_is_16) { DISPATCH_SQ(float, CacheT); }
    else { DISPATCH_SQ(float, float); }
  }
#undef DISPATCH_SQ
#undef LAUNCH_FQD
}

template <typename CacheT>
int run_flash_verify_g3(
    const void* Q, int q_is_16,
    const void* CACHE,
    const void* BT, const void* SEL_PAGES, const void* SEQ, const void* QSL,
    const void* REL, const void* SINK, int sink_is_16, const void* BIAS,
    void* ML, void* ACC, void* OUT,
    int requests, int max_v, int page_size, int splits, int is_quest, int budget,
    int stride_qt, int stride_qh,
    long long stride_cb, long long stride_ch, long long stride_cn,
    int stride_bt, int stride_sel_r, int stride_sel_h,
    int stride_rel_t, int stride_rel_h,
    int stride_sink_t, int stride_ot, int stride_oh,
    float scale, int window, int E, void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (requests < 1 || page_size != 16 || max_v < 1 || max_v > 8) return int(cudaErrorInvalidValue);

  auto cp = reinterpret_cast<const CacheT*>(CACHE);
  auto bt = reinterpret_cast<const int*>(BT);
  auto sp = reinterpret_cast<const int*>(SEL_PAGES);
  auto sq = reinterpret_cast<const int*>(SEQ);
  auto ql = reinterpret_cast<const int*>(QSL);
  auto rl = reinterpret_cast<const float*>(REL);
  auto bs = reinterpret_cast<const float*>(BIAS);
  auto ml = reinterpret_cast<float*>(ML);
  auto ac = reinterpret_cast<float*>(ACC);
  auto op = reinterpret_cast<float*>(OUT);

#define LAUNCH_FV(QT, ST, SVAL, MV, IQ) do { \
    int err = launch_k(inkling_flash_verify_g3_kernel<QT, ST, CacheT, SVAL, MV, IQ>, \
                       dim3(requests, 8, SVAL), dim3(MV * 32), 0, stream, \
                       reinterpret_cast<const QT*>(Q), cp, bt, sp, sq, ql, rl, \
                       reinterpret_cast<const ST*>(SINK), bs, ml, ac, op, \
                       stride_qt, stride_qh, stride_cb, stride_ch, stride_cn, \
                       stride_bt, stride_sel_r, stride_sel_h, stride_rel_t, stride_rel_h, \
                       stride_sink_t, stride_ot, stride_oh, scale, window, E, budget); \
    if (err || SVAL == 1) return err; \
    return launch_k(inkling_flash_verify_reduce_kernel<ST, SVAL, MV>, \
                    dim3(requests * MV, 24), dim3(128), 0, stream, \
                    ml, ac, ql, reinterpret_cast<const ST*>(SINK), op, \
                    stride_sink_t, stride_ot, stride_oh); \
  } while (0)

#define DISPATCH_SV(QT, ST, MV, IQ) \
  if (splits == 1) LAUNCH_FV(QT, ST, 1, MV, IQ); \
  if (splits == 4) LAUNCH_FV(QT, ST, 4, MV, IQ); \
  if (splits == 8) LAUNCH_FV(QT, ST, 8, MV, IQ); \
  if (splits == 16) LAUNCH_FV(QT, ST, 16, MV, IQ); \
  if (splits == 32) LAUNCH_FV(QT, ST, 32, MV, IQ); \
  return int(cudaErrorInvalidValue);

#define DISPATCH_MV(QT, ST, IQ) \
  if (max_v <= 4) { DISPATCH_SV(QT, ST, 4, IQ); } \
  else { DISPATCH_SV(QT, ST, 8, IQ); }

  if (is_quest) {
    if (q_is_16) {
      if (sink_is_16) { DISPATCH_MV(CacheT, CacheT, true); }
      else { DISPATCH_MV(CacheT, float, true); }
    } else {
      if (sink_is_16) { DISPATCH_MV(float, CacheT, true); }
      else { DISPATCH_MV(float, float, true); }
    }
  } else {
    if (q_is_16) {
      if (sink_is_16) { DISPATCH_MV(CacheT, CacheT, false); }
      else { DISPATCH_MV(CacheT, float, false); }
    } else {
      if (sink_is_16) { DISPATCH_MV(float, CacheT, false); }
      else { DISPATCH_MV(float, float, false); }
    }
  }
#undef DISPATCH_MV
#undef DISPATCH_SV
#undef LAUNCH_FV
}

template <typename CacheT>
int run_quest_score_g3(
    const void* Q, int q_is_16,
    const void* KMIN, const void* KMAX,
    const void* BT, const void* SEQ, const void* QSL,
    void* SCORES,
    int requests, int max_v, int max_pages, int sink_p, int local_p,
    int stride_qt, int stride_qh,
    long long stride_kb, long long stride_kh,
    int stride_bt, int stride_sc_r, int stride_sc_h,
    void* stream_pointer) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_pointer);
  if (requests < 1 || max_v < 1 || max_v > 8 || max_pages < 1) return int(cudaErrorInvalidValue);
  auto kmn = reinterpret_cast<const CacheT*>(KMIN);
  auto kmx = reinterpret_cast<const CacheT*>(KMAX);
  auto bt = reinterpret_cast<const int*>(BT);
  auto sq = reinterpret_cast<const int*>(SEQ);
  auto ql = reinterpret_cast<const int*>(QSL);
  auto sc = reinterpret_cast<float*>(SCORES);

  const int blocks_p = min(max(1, (max_pages + 7) / 8), 64);
  if (q_is_16) {
    if (max_v <= 1) {
      return launch_k(inkling_quest_score_g3_kernel<CacheT, CacheT, 1>,
                      dim3(requests, 8, blocks_p), dim3(128), 0, stream,
                      reinterpret_cast<const CacheT*>(Q), kmn, kmx, bt, sq, ql, sc,
                      stride_qt, stride_qh, stride_kb, stride_kh, stride_bt, stride_sc_r, stride_sc_h,
                      max_pages, sink_p, local_p);
    }
    if (max_v <= 4) {
      return launch_k(inkling_quest_score_g3_kernel<CacheT, CacheT, 4>,
                      dim3(requests, 8, blocks_p), dim3(128), 0, stream,
                      reinterpret_cast<const CacheT*>(Q), kmn, kmx, bt, sq, ql, sc,
                      stride_qt, stride_qh, stride_kb, stride_kh, stride_bt, stride_sc_r, stride_sc_h,
                      max_pages, sink_p, local_p);
    }
    return launch_k(inkling_quest_score_g3_kernel<CacheT, CacheT, 8>,
                    dim3(requests, 8, blocks_p), dim3(128), 0, stream,
                    reinterpret_cast<const CacheT*>(Q), kmn, kmx, bt, sq, ql, sc,
                    stride_qt, stride_qh, stride_kb, stride_kh, stride_bt, stride_sc_r, stride_sc_h,
                    max_pages, sink_p, local_p);
  } else {
    if (max_v <= 1) {
      return launch_k(inkling_quest_score_g3_kernel<float, CacheT, 1>,
                      dim3(requests, 8, blocks_p), dim3(128), 0, stream,
                      reinterpret_cast<const float*>(Q), kmn, kmx, bt, sq, ql, sc,
                      stride_qt, stride_qh, stride_kb, stride_kh, stride_bt, stride_sc_r, stride_sc_h,
                      max_pages, sink_p, local_p);
    }
    if (max_v <= 4) {
      return launch_k(inkling_quest_score_g3_kernel<float, CacheT, 4>,
                      dim3(requests, 8, blocks_p), dim3(128), 0, stream,
                      reinterpret_cast<const float*>(Q), kmn, kmx, bt, sq, ql, sc,
                      stride_qt, stride_qh, stride_kb, stride_kh, stride_bt, stride_sc_r, stride_sc_h,
                      max_pages, sink_p, local_p);
    }
    return launch_k(inkling_quest_score_g3_kernel<float, CacheT, 8>,
                    dim3(requests, 8, blocks_p), dim3(128), 0, stream,
                    reinterpret_cast<const float*>(Q), kmn, kmx, bt, sq, ql, sc,
                    stride_qt, stride_qh, stride_kb, stride_kh, stride_bt, stride_sc_r, stride_sc_h,
                    max_pages, sink_p, local_p);
  }
}

}  // namespace

extern "C" int inkling_flash_decode_g3(
    const void* Q, int q_is_bf16,
    const void* CACHE,
    const void* BT, const void* SEQ, const void* QSL,
    const void* REL, const void* SINK, int sink_is_bf16, const void* BIAS,
    void* ML, void* ACC, void* OUT,
    int requests, int page_size, int splits,
    int stride_qt, int stride_qh,
    long long stride_cb, long long stride_ch, long long stride_cn,
    int stride_bt, int stride_rel_t, int stride_rel_h,
    int stride_sink_t, int stride_ot, int stride_oh,
    float scale, int window, int E, void* stream_pointer) {
  return run_flash_decode_g3<__nv_bfloat16>(
      Q, q_is_bf16, CACHE, BT, SEQ, QSL, REL, SINK, sink_is_bf16, BIAS,
      ML, ACC, OUT, requests, page_size, splits, stride_qt, stride_qh,
      stride_cb, stride_ch, stride_cn, stride_bt, stride_rel_t, stride_rel_h,
      stride_sink_t, stride_ot, stride_oh, scale, window, E, stream_pointer);
}

extern "C" int inkling_flash_decode_g3_f16(
    const void* Q, int q_is_f16,
    const void* CACHE,
    const void* BT, const void* SEQ, const void* QSL,
    const void* REL, const void* SINK, int sink_is_f16, const void* BIAS,
    void* ML, void* ACC, void* OUT,
    int requests, int page_size, int splits,
    int stride_qt, int stride_qh,
    long long stride_cb, long long stride_ch, long long stride_cn,
    int stride_bt, int stride_rel_t, int stride_rel_h,
    int stride_sink_t, int stride_ot, int stride_oh,
    float scale, int window, int E, void* stream_pointer) {
  return run_flash_decode_g3<__half>(
      Q, q_is_f16, CACHE, BT, SEQ, QSL, REL, SINK, sink_is_f16, BIAS,
      ML, ACC, OUT, requests, page_size, splits, stride_qt, stride_qh,
      stride_cb, stride_ch, stride_cn, stride_bt, stride_rel_t, stride_rel_h,
      stride_sink_t, stride_ot, stride_oh, scale, window, E, stream_pointer);
}

extern "C" int inkling_flash_quest_decode_g3(
    const void* Q, int q_is_bf16,
    const void* CACHE,
    const void* BT, const void* SEL_PAGES, const void* SEQ, const void* QSL,
    const void* REL, const void* SINK, int sink_is_bf16, const void* BIAS,
    void* ML, void* ACC, void* OUT,
    int requests, int page_size, int splits, int budget,
    int stride_qt, int stride_qh,
    long long stride_cb, long long stride_ch, long long stride_cn,
    int stride_bt, int stride_sel_r, int stride_sel_h,
    int stride_rel_t, int stride_rel_h,
    int stride_sink_t, int stride_ot, int stride_oh,
    float scale, int E, void* stream_pointer) {
  return run_flash_quest_decode_g3<__nv_bfloat16>(
      Q, q_is_bf16, CACHE, BT, SEL_PAGES, SEQ, QSL, REL, SINK, sink_is_bf16, BIAS,
      ML, ACC, OUT, requests, page_size, splits, budget, stride_qt, stride_qh,
      stride_cb, stride_ch, stride_cn, stride_bt, stride_sel_r, stride_sel_h,
      stride_rel_t, stride_rel_h, stride_sink_t, stride_ot, stride_oh, scale, E, stream_pointer);
}

extern "C" int inkling_flash_quest_decode_g3_f16(
    const void* Q, int q_is_f16,
    const void* CACHE,
    const void* BT, const void* SEL_PAGES, const void* SEQ, const void* QSL,
    const void* REL, const void* SINK, int sink_is_f16, const void* BIAS,
    void* ML, void* ACC, void* OUT,
    int requests, int page_size, int splits, int budget,
    int stride_qt, int stride_qh,
    long long stride_cb, long long stride_ch, long long stride_cn,
    int stride_bt, int stride_sel_r, int stride_sel_h,
    int stride_rel_t, int stride_rel_h,
    int stride_sink_t, int stride_ot, int stride_oh,
    float scale, int E, void* stream_pointer) {
  return run_flash_quest_decode_g3<__half>(
      Q, q_is_f16, CACHE, BT, SEL_PAGES, SEQ, QSL, REL, SINK, sink_is_f16, BIAS,
      ML, ACC, OUT, requests, page_size, splits, budget, stride_qt, stride_qh,
      stride_cb, stride_ch, stride_cn, stride_bt, stride_sel_r, stride_sel_h,
      stride_rel_t, stride_rel_h, stride_sink_t, stride_ot, stride_oh, scale, E, stream_pointer);
}

extern "C" int inkling_flash_verify_g3(
    const void* Q, int q_is_bf16,
    const void* CACHE,
    const void* BT, const void* SEL_PAGES, const void* SEQ, const void* QSL,
    const void* REL, const void* SINK, int sink_is_bf16, const void* BIAS,
    void* ML, void* ACC, void* OUT,
    int requests, int max_v, int page_size, int splits, int is_quest, int budget,
    int stride_qt, int stride_qh,
    long long stride_cb, long long stride_ch, long long stride_cn,
    int stride_bt, int stride_sel_r, int stride_sel_h,
    int stride_rel_t, int stride_rel_h,
    int stride_sink_t, int stride_ot, int stride_oh,
    float scale, int window, int E, void* stream_pointer) {
  return run_flash_verify_g3<__nv_bfloat16>(
      Q, q_is_bf16, CACHE, BT, SEL_PAGES, SEQ, QSL, REL, SINK, sink_is_bf16, BIAS,
      ML, ACC, OUT, requests, max_v, page_size, splits, is_quest, budget,
      stride_qt, stride_qh, stride_cb, stride_ch, stride_cn,
      stride_bt, stride_sel_r, stride_sel_h, stride_rel_t, stride_rel_h,
      stride_sink_t, stride_ot, stride_oh, scale, window, E, stream_pointer);
}

extern "C" int inkling_flash_verify_g3_f16(
    const void* Q, int q_is_f16,
    const void* CACHE,
    const void* BT, const void* SEL_PAGES, const void* SEQ, const void* QSL,
    const void* REL, const void* SINK, int sink_is_f16, const void* BIAS,
    void* ML, void* ACC, void* OUT,
    int requests, int max_v, int page_size, int splits, int is_quest, int budget,
    int stride_qt, int stride_qh,
    long long stride_cb, long long stride_ch, long long stride_cn,
    int stride_bt, int stride_sel_r, int stride_sel_h,
    int stride_rel_t, int stride_rel_h,
    int stride_sink_t, int stride_ot, int stride_oh,
    float scale, int window, int E, void* stream_pointer) {
  return run_flash_verify_g3<__half>(
      Q, q_is_f16, CACHE, BT, SEL_PAGES, SEQ, QSL, REL, SINK, sink_is_f16, BIAS,
      ML, ACC, OUT, requests, max_v, page_size, splits, is_quest, budget,
      stride_qt, stride_qh, stride_cb, stride_ch, stride_cn,
      stride_bt, stride_sel_r, stride_sel_h, stride_rel_t, stride_rel_h,
      stride_sink_t, stride_ot, stride_oh, scale, window, E, stream_pointer);
}

extern "C" int inkling_quest_score_g3(
    const void* Q, int q_is_bf16,
    const void* KMIN, const void* KMAX,
    const void* BT, const void* SEQ, const void* QSL,
    void* SCORES,
    int requests, int max_v, int max_pages, int sink_p, int local_p,
    int stride_qt, int stride_qh,
    long long stride_kb, long long stride_kh,
    int stride_bt, int stride_sc_r, int stride_sc_h,
    void* stream_pointer) {
  return run_quest_score_g3<__nv_bfloat16>(
      Q, q_is_bf16, KMIN, KMAX, BT, SEQ, QSL, SCORES,
      requests, max_v, max_pages, sink_p, local_p,
      stride_qt, stride_qh, stride_kb, stride_kh,
      stride_bt, stride_sc_r, stride_sc_h, stream_pointer);
}

extern "C" int inkling_quest_score_g3_f16(
    const void* Q, int q_is_f16,
    const void* KMIN, const void* KMAX,
    const void* BT, const void* SEQ, const void* QSL,
    void* SCORES,
    int requests, int max_v, int max_pages, int sink_p, int local_p,
    int stride_qt, int stride_qh,
    long long stride_kb, long long stride_kh,
    int stride_bt, int stride_sc_r, int stride_sc_h,
    void* stream_pointer) {
  return run_quest_score_g3<__half>(
      Q, q_is_f16, KMIN, KMAX, BT, SEQ, QSL, SCORES,
      requests, max_v, max_pages, sink_p, local_p,
      stride_qt, stride_qh, stride_kb, stride_kh,
      stride_bt, stride_sc_r, stride_sc_h, stream_pointer);
}

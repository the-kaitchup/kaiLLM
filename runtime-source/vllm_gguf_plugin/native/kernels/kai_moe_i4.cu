// SPDX-License-Identifier: Apache-2.0
// Ampere (sm_80/sm_86/sm_89) native INT4 Tensor-Core (mma.m16n8k64.s32.s4.s4.s32)
// grouped MoE GEMM & gs=64 symmetric INT4 quantizers for kaiLLM Qwen4-Exp.
//
// Zero persistent weight modification: quantizes ephemeral decoded expert chunks and
// input activations on-the-fly into gs=64 signed 4-bit integers ([-7, +7], 8 nibbles
// per uint32_t, 1 float scale per 64 elements = 1 exact mma.m16n8k64 step).

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ int quant_s4_rn(float v, float inv_sc) {
  int q = __float2int_rn(v * inv_sc);
  return q < -7 ? -7 : (q > 7 ? 7 : q);
}

// ============================================================================
// 1. Symmetric gs=64 INT4 quantizer (8 lanes = 1 group of 64 elements; 0 smem!)
//    dtype_code: 0=fp32, 1=bf16, 2=fp16, 3=int8
// ============================================================================
template <int DTYPE_CODE>
__global__ void __launch_bounds__(256)
kai_quant_i4_gs64_kernel(
    const void* __restrict__ x_raw,
    uint32_t* __restrict__ q_out,   // [rows, K / 8]
    float* __restrict__ sc_out,     // [rows, K / 64]
    int rows,
    int K,
    int stride_xm) {
  const int num_g = K >> 6;  // K / 64
  const int g_linear = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
  const int lane8 = threadIdx.x & 7;  // 0..7 within the 64-elem group
  const int total_g = rows * num_g;
  if (g_linear >= total_g) return;

  const int row = g_linear / num_g;
  const int g = g_linear - row * num_g;
  const size_t base = size_t(row) * stride_xm + size_t(g) * 64 + lane8 * 8;

  float v[8];
  if constexpr (DTYPE_CODE == 0) {
    const float4 a = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x_raw) + base);
    const float4 b = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(x_raw) + base + 4);
    v[0] = a.x; v[1] = a.y; v[2] = a.z; v[3] = a.w;
    v[4] = b.x; v[5] = b.y; v[6] = b.z; v[7] = b.w;
  } else if constexpr (DTYPE_CODE == 1) {
    const uint4 raw = *reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(x_raw) + base);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __bfloat1622float2(p[i]);
      v[2 * i] = f.x;
      v[2 * i + 1] = f.y;
    }
  } else if constexpr (DTYPE_CODE == 2) {
    const uint4 raw = *reinterpret_cast<const uint4*>(reinterpret_cast<const __half*>(x_raw) + base);
    const __half2* p = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = __half22float2(p[i]);
      v[2 * i] = f.x;
      v[2 * i + 1] = f.y;
    }
  } else {
    const uint2 raw = *reinterpret_cast<const uint2*>(reinterpret_cast<const int8_t*>(x_raw) + base);
    const int8_t* p = reinterpret_cast<const int8_t*>(&raw);
#pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = float(p[i]);
  }

  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
  const unsigned group_mask = 0xffu << (threadIdx.x & 24);
  amax = fmaxf(amax, __shfl_xor_sync(group_mask, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(group_mask, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(group_mask, amax, 4));

  const float sc = amax * (1.0f / 7.0f);
  const float inv_sc = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
  uint32_t word = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    word |= (static_cast<uint32_t>(quant_s4_rn(v[i], inv_sc)) & 0xFu) << (4 * i);
  }
  q_out[size_t(row) * (K >> 3) + size_t(g) * 8 + lane8] = word;
  if (lane8 == 0) {
    sc_out[size_t(row) * num_g + g] = sc;
  }
}

// ============================================================================
// 2. Fused SwiGLU + gs=64 INT4 quantizer for GGUF MoE (`h[R, 2*I] -> q[R, I/8], sc[R, I/64]`)
// ============================================================================
__global__ void __launch_bounds__(256)
kai_swiglu_quant_i4_gs64_f32_kernel(
    const float* __restrict__ h,
    uint32_t* __restrict__ q_out,
    float* __restrict__ sc_out,
    int R,
    int inter,
    int stride_h) {
  const int num_g = inter >> 6;
  const int g_linear = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
  const int lane8 = threadIdx.x & 7;
  const int total_g = R * num_g;
  if (g_linear >= total_g) return;

  const int row = g_linear / num_g;
  const int g = g_linear - row * num_g;
  const size_t base_g = size_t(row) * stride_h + size_t(g) * 64 + lane8 * 8;
  const size_t base_u = base_g + inter;

  const float4 g0 = *reinterpret_cast<const float4*>(h + base_g);
  const float4 g1 = *reinterpret_cast<const float4*>(h + base_g + 4);
  const float4 u0 = *reinterpret_cast<const float4*>(h + base_u);
  const float4 u1 = *reinterpret_cast<const float4*>(h + base_u + 4);

  float v[8];
  v[0] = (g0.x / (1.0f + __expf(-g0.x))) * u0.x;
  v[1] = (g0.y / (1.0f + __expf(-g0.y))) * u0.y;
  v[2] = (g0.z / (1.0f + __expf(-g0.z))) * u0.z;
  v[3] = (g0.w / (1.0f + __expf(-g0.w))) * u0.w;
  v[4] = (g1.x / (1.0f + __expf(-g1.x))) * u1.x;
  v[5] = (g1.y / (1.0f + __expf(-g1.y))) * u1.y;
  v[6] = (g1.z / (1.0f + __expf(-g1.z))) * u1.z;
  v[7] = (g1.w / (1.0f + __expf(-g1.w))) * u1.w;

  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(v[i]));
  const unsigned group_mask = 0xffu << (threadIdx.x & 24);
  amax = fmaxf(amax, __shfl_xor_sync(group_mask, amax, 1));
  amax = fmaxf(amax, __shfl_xor_sync(group_mask, amax, 2));
  amax = fmaxf(amax, __shfl_xor_sync(group_mask, amax, 4));

  const float sc = amax * (1.0f / 7.0f);
  const float inv_sc = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
  uint32_t word = 0u;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    word |= (static_cast<uint32_t>(quant_s4_rn(v[i], inv_sc)) & 0xFu) << (4 * i);
  }
  q_out[size_t(row) * (inter >> 3) + size_t(g) * 8 + lane8] = word;
  if (lane8 == 0) {
    sc_out[size_t(row) * num_g + g] = sc;
  }
}

// ============================================================================
// 3. mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 helper (Ampere sm_80/86/89)
// ============================================================================
__device__ __forceinline__ void mma_m16n8k64_s4(
    int& d0, int& d1, int& d2, int& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && (__CUDA_ARCH__ < 900)
  int z = 0;
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
      : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(z));
#else
  // Portable non-Ampere fallback (never invoked on sm_80/86/89; keeps multi-arch builds clean).
  d0 = d1 = d2 = d3 = 0;
  (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// ============================================================================
// 4. Unified grouped INT4 Tensor-Core MoE GEMM (ITQ sorted_ids OR GGUF tile layout)
//    LAYOUT_MODE:
//      0 = ITQ (`sorted_ids` [num_m_blocks * BM], `expert_ids` [num_m_blocks], `wscale[E_chunk]`)
//      1 = GGUF (`perm32`, `tile_row0`, `tile_row_end`, `tile_expert`, optional `topk_weights` atomicAdd)
// ============================================================================
template <int BM, int LAYOUT_MODE, bool ATOMIC_REDUCE>
__global__ void __launch_bounds__(128)
kai_moe_gemm_i4_gs64_kernel(
    const uint32_t* __restrict__ x_q,     // [M_x, K / 8]
    const float* __restrict__ x_sc,       // [M_x, K / 64]
    const uint32_t* __restrict__ w_q,     // [E_chunk, N, K / 8]
    const float* __restrict__ w_sc,       // [E_chunk, N, K / 64]
    const float* __restrict__ e_scale,    // optional [E_chunk] (ITQ wscale) or nullptr
    const float* __restrict__ topk_w,     // optional [R] (for ATOMIC_REDUCE) or nullptr
    float* __restrict__ y_out,            // [R, N] or [T, N] (if ATOMIC_REDUCE)
    const int* __restrict__ idx_a,        // ITQ: sorted_ids | GGUF: perm32
    const int* __restrict__ idx_b,        // ITQ: expert_ids | GGUF: tile_expert
    const int* __restrict__ tile_r0,      // GGUF: tile_row0 (unused in ITQ)
    const int* __restrict__ tile_r1,      // GGUF: tile_row_end (unused in ITQ)
    int R,
    int top_k,
    int N,
    int K,
    int num_m_blocks,
    int e_start,
    int e_count,
    int x_is_sorted,
    int scatter_y,
    float scalar_scale) {
  constexpr int BN = 64;
  constexpr int WARPS_M = (BM == 16) ? 1 : 2;
  constexpr int WARPS_N = (BM == 16) ? 4 : 2;
  constexpr int M_TILES = BM / (WARPS_M * 16);  // 1 for BM=16/32, 2 for BM=64
  constexpr int N_TILES = BN / (WARPS_N * 8);   // 2 for BM=16, 4 for BM=32/64

  const int pid = blockIdx.x;
  const int num_n_blocks = (N + BN - 1) / BN;
  const int pid_m = pid / num_n_blocks;
  const int pid_n = pid - pid_m * num_n_blocks;
  if (pid_m >= num_m_blocks) return;

  const int expert = __ldg(idx_b + pid_m) - e_start;
  if (expert < 0 || expert >= e_count) return;

  const int tid = threadIdx.x;  // 0..127
  const int warp = tid >> 5;    // 0..3
  const int lane = tid & 31;    // 0..31
  const int gid = lane >> 2;    // 0..7
  const int tid_g = lane & 3;   // 0..3

  const int wm = (WARPS_M == 1) ? 0 : (warp >> 1);
  const int wn = (WARPS_M == 1) ? warp : (warp & 1);
  const int n_base = pid_n * BN;

  // Shared memory (padded stride 9 to avoid 32-bank conflicts; <= 5 KB total!)
  __shared__ uint32_t sm_A[BM][9];
  __shared__ uint32_t sm_B[BN][9];
  __shared__ float sm_xs[BM];
  __shared__ float sm_ws[BN];
  __shared__ int sm_xrow[BM];
  __shared__ int sm_outrow[BM];
  __shared__ int sm_slot[BM];

  // Resolve token indices once per CTA
  if (tid < BM) {
    int out_row = -1;
    int x_row = -1;
    int slot = -1;
    if constexpr (LAYOUT_MODE == 0) {
      const int s = __ldg(idx_a + pid_m * BM + tid);
      if (s >= 0 && s < R) {
        out_row = s;
        slot = s;
        x_row = (top_k > 1) ? (s / top_k) : s;
      }
    } else {
      const int r0 = __ldg(tile_r0 + pid_m);
      const int r1 = __ldg(tile_r1 + pid_m);
      const int r = r0 + tid;
      if (r < r1 && r < R) {
        const int s = __ldg(idx_a + r);
        if (s >= 0 && s < R) {
          slot = s;
          out_row = scatter_y ? s : r;
          if (x_is_sorted) {
            x_row = r;
          } else {
            x_row = (top_k > 1) ? (s / top_k) : s;
          }
        }
      }
    }
    sm_xrow[tid] = x_row;
    sm_outrow[tid] = out_row;
    sm_slot[tid] = slot;
  }
  __syncthreads();

  float acc[M_TILES][N_TILES][4];
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
#pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
      acc[mi][ni][0] = 0.0f;
      acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f;
      acc[mi][ni][3] = 0.0f;
    }
  }

  const int k_words = K >> 3;   // K / 8
  const int k_groups = K >> 6;  // K / 64
  const size_t w_e_off = size_t(expert) * N * k_words;
  const size_t ws_e_off = size_t(expert) * N * k_groups;

  for (int kg = 0; kg < k_groups; ++kg) {
    // 1. Cooperative 128-bit load of sm_A[BM][0..7]
    const int a_row = tid >> 1;
    const int a_half = tid & 1;  // 0 -> words 0..3, 1 -> words 4..7
    if (a_row < BM) {
      const int xr = sm_xrow[a_row];
      uint4 vals = make_uint4(0u, 0u, 0u, 0u);
      if (xr >= 0) {
        vals = *reinterpret_cast<const uint4*>(
            x_q + size_t(xr) * k_words + size_t(kg) * 8 + a_half * 4);
      }
      sm_A[a_row][a_half * 4 + 0] = vals.x;
      sm_A[a_row][a_half * 4 + 1] = vals.y;
      sm_A[a_row][a_half * 4 + 2] = vals.z;
      sm_A[a_row][a_half * 4 + 3] = vals.w;
    }

    // 2. Cooperative 128-bit load of sm_B[BN][0..7] (BN=64 -> 128 threads = exact 1 uint4/thread!)
    const int b_row = tid >> 1;
    const int b_half = tid & 1;
    const int n_idx = n_base + b_row;
    uint4 wvals = make_uint4(0u, 0u, 0u, 0u);
    if (n_idx < N) {
      wvals = *reinterpret_cast<const uint4*>(
          w_q + w_e_off + size_t(n_idx) * k_words + size_t(kg) * 8 + b_half * 4);
    }
    sm_B[b_row][b_half * 4 + 0] = wvals.x;
    sm_B[b_row][b_half * 4 + 1] = wvals.y;
    sm_B[b_row][b_half * 4 + 2] = wvals.z;
    sm_B[b_row][b_half * 4 + 3] = wvals.w;

    // 3. Load gs=64 FP32 scales
    if (tid < BM) {
      const int xr = sm_xrow[tid];
      sm_xs[tid] = (xr >= 0) ? __ldg(x_sc + size_t(xr) * k_groups + kg) : 0.0f;
    }
    if (tid >= 64 && tid < 128) {
      const int bi = tid - 64;
      const int ni_g = n_base + bi;
      sm_ws[bi] = (ni_g < N) ? __ldg(w_sc + ws_e_off + size_t(ni_g) * k_groups + kg) : 0.0f;
    }
    __syncthreads();

    // 4. Warp-level mma.sync.aligned.m16n8k64.s4.s4 + immediate gs=64 FP32 scale accumulation
    uint32_t b_frag[N_TILES][2];
    float wb_sc[N_TILES][2];
#pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
      const int bn_col = wn * (N_TILES * 8) + ni * 8;
      b_frag[ni][0] = sm_B[bn_col + gid][tid_g];
      b_frag[ni][1] = sm_B[bn_col + gid][tid_g + 4];
      wb_sc[ni][0] = sm_ws[bn_col + tid_g * 2 + 0];
      wb_sc[ni][1] = sm_ws[bn_col + tid_g * 2 + 1];
    }

#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      const int bm_row0 = wm * (M_TILES * 16) + mi * 16 + gid;
      const int bm_row8 = bm_row0 + 8;
      const uint32_t a0 = sm_A[bm_row0][tid_g];
      const uint32_t a1 = sm_A[bm_row8][tid_g];
      const uint32_t a2 = sm_A[bm_row0][tid_g + 4];
      const uint32_t a3 = sm_A[bm_row8][tid_g + 4];
      const float xa0 = sm_xs[bm_row0];
      const float xa1 = sm_xs[bm_row8];
#pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni) {
        int d0, d1, d2, d3;
        mma_m16n8k64_s4(d0, d1, d2, d3, a0, a1, a2, a3, b_frag[ni][0], b_frag[ni][1]);
        acc[mi][ni][0] += float(d0) * (xa0 * wb_sc[ni][0]);
        acc[mi][ni][1] += float(d1) * (xa0 * wb_sc[ni][1]);
        acc[mi][ni][2] += float(d2) * (xa1 * wb_sc[ni][0]);
        acc[mi][ni][3] += float(d3) * (xa1 * wb_sc[ni][1]);
      }
    }
    __syncthreads();
  }

  const float final_sc = (e_scale != nullptr ? __ldg(e_scale + expert) : 1.0f) * scalar_scale;

  // 5. Epilogue store (or weighted FP32 atomicAdd for GGUF Stage-3 w2)
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    const int bm_row0 = wm * (M_TILES * 16) + mi * 16 + gid;
    const int bm_row8 = bm_row0 + 8;
    const int out0 = sm_outrow[bm_row0];
    const int out8 = sm_outrow[bm_row8];
    const int sl0 = sm_slot[bm_row0];
    const int sl8 = sm_slot[bm_row8];
    const float w0 = (ATOMIC_REDUCE && sl0 >= 0) ? __ldg(topk_w + sl0) : 1.0f;
    const float w8 = (ATOMIC_REDUCE && sl8 >= 0) ? __ldg(topk_w + sl8) : 1.0f;
    const int dst0 = ATOMIC_REDUCE ? ((sl0 >= 0) ? (sl0 / top_k) : -1) : out0;
    const int dst8 = ATOMIC_REDUCE ? ((sl8 >= 0) ? (sl8 / top_k) : -1) : out8;

#pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
      const int c0 = n_base + wn * (N_TILES * 8) + ni * 8 + tid_g * 2;
      const int c1 = c0 + 1;
      if (dst0 >= 0) {
        const float s0 = final_sc * w0;
        if (c0 < N) {
          if constexpr (ATOMIC_REDUCE) atomicAdd(y_out + size_t(dst0) * N + c0, acc[mi][ni][0] * s0);
          else y_out[size_t(dst0) * N + c0] = acc[mi][ni][0] * s0;
        }
        if (c1 < N) {
          if constexpr (ATOMIC_REDUCE) atomicAdd(y_out + size_t(dst0) * N + c1, acc[mi][ni][1] * s0);
          else y_out[size_t(dst0) * N + c1] = acc[mi][ni][1] * s0;
        }
      }
      if (dst8 >= 0) {
        const float s8 = final_sc * w8;
        if (c0 < N) {
          if constexpr (ATOMIC_REDUCE) atomicAdd(y_out + size_t(dst8) * N + c0, acc[mi][ni][2] * s8);
          else y_out[size_t(dst8) * N + c0] = acc[mi][ni][2] * s8;
        }
        if (c1 < N) {
          if constexpr (ATOMIC_REDUCE) atomicAdd(y_out + size_t(dst8) * N + c1, acc[mi][ni][3] * s8);
          else y_out[size_t(dst8) * N + c1] = acc[mi][ni][3] * s8;
        }
      }
    }
  }
}

// ============================================================================
// 5. Fused ITQ Down-Stage: INT4 TC GEMM (BN=256) + in-register FWHT256 + sv + pos + atomicAdd
//    Zero y_dn [R, 2048] staging (eliminates 40 GB/step HBM traffic + post_combine launch!)
// ============================================================================
__device__ __forceinline__ void fwht256_regs8_i4(float (&v)[8]) {
#pragma unroll
  for (int h = 1; h < 8; h <<= 1)
#pragma unroll
    for (int r = 0; r < 8; ++r)
      if ((r & h) == 0) {
        const float a = v[r], c = v[r + h];
        v[r] = a + c;
        v[r + h] = a - c;
      }
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int mk = 1; mk < 32; mk <<= 1) {
    const bool upper = (lane & mk) != 0;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const float o = __shfl_xor_sync(0xffffffffu, v[r], mk);
      v[r] = upper ? o - v[r] : v[r] + o;
    }
  }
}

template <int BM, bool EXPERT_DIV2>
__global__ void __launch_bounds__(256)
kai_moe_gemm_i4_gs64_fwht256_combine_kernel(
    const uint32_t* __restrict__ x_q,     // [R, K / 8]
    const float* __restrict__ x_sc,       // [R, K / 64]
    const uint32_t* __restrict__ w_q,     // [E_chunk, N, K / 8]
    const float* __restrict__ w_sc,       // [E_chunk, N, K / 64]
    const float* __restrict__ e_scale,    // [E_chunk]
    const int8_t* __restrict__ sv,        // [N]
    const float* __restrict__ pos,        // optional [E_chunk, N] or nullptr
    const float* __restrict__ topk_w,     // [R]
    float* __restrict__ y_out,            // [T, N] FP32 (pre-zeroed)
    const int* __restrict__ sorted_ids,   // [num_m_blocks * BM]
    const int* __restrict__ expert_ids,   // [num_m_blocks] (or [num_m_blocks / 2] if EXPERT_DIV2)
    int R,
    int top_k,
    int N,
    int K,
    int num_m_blocks,
    int e_start,
    int e_count) {
  constexpr int BN = 256;
  constexpr int WARPS_M = (BM == 16) ? 1 : 2;
  constexpr int WARPS_N = (BM == 16) ? 8 : 4;
  constexpr int M_TILES = BM / (WARPS_M * 16);   // 1 for BM=16/32
  constexpr int N_TILES = BN / (WARPS_N * 8);    // 4 for BM=16, 8 for BM=32
  constexpr int OUT_ROWS = WARPS_M * 16;         // 16 for BM=16, 32 for BM=32
  constexpr int ROWS_PER_WARP = OUT_ROWS / 8;    // 2 for BM=16, 4 for BM=32

  const int pid = blockIdx.x;
  const int num_n_blocks = N >> 8;               // N / 256 (caller guarantees N % 256 == 0)
  const int pid_m = pid / num_n_blocks;
  const int pid_n = pid - pid_m * num_n_blocks;
  if (pid_m >= num_m_blocks) return;

  const int e_idx = EXPERT_DIV2 ? (pid_m >> 1) : pid_m;
  const int expert = __ldg(expert_ids + e_idx) - e_start;
  if (expert < 0 || expert >= e_count) return;

  const int tid = threadIdx.x;  // 0..255
  const int warp = tid >> 5;    // 0..7
  const int lane = tid & 31;    // 0..31
  const int gid = lane >> 2;    // 0..7
  const int tid_g = lane & 3;   // 0..3

  const int wm = (WARPS_M == 1) ? 0 : (warp >> 2);  // 0 or 0..1
  const int wn = (WARPS_M == 1) ? warp : (warp & 3); // 0..7 or 0..3
  const int n_base = pid_n * BN;

  __shared__ union {
    struct {
      uint32_t A[BM][9];
      uint32_t B[BN][9];
      float xs[BM];
      float ws[BN];
    } k_stage;
    float out_stage[OUT_ROWS][BN];
  } sm;
  __shared__ int sm_slot[BM];

  if (tid < BM) {
    const int s = __ldg(sorted_ids + pid_m * BM + tid);
    sm_slot[tid] = (s >= 0 && s < R) ? s : -1;
  }
  // Skip K-loop & weight loads completely on empty padded BM=32 half-blocks!
  if (!__syncthreads_or(tid < BM && sm_slot[tid] >= 0)) return;

  float acc[M_TILES][N_TILES][4];
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
#pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
      acc[mi][ni][0] = 0.0f;
      acc[mi][ni][1] = 0.0f;
      acc[mi][ni][2] = 0.0f;
      acc[mi][ni][3] = 0.0f;
    }
  }

  const int k_words = K >> 3;
  const int k_groups = K >> 6;
  const size_t w_e_off = size_t(expert) * N * k_words;
  const size_t ws_e_off = size_t(expert) * N * k_groups;

  for (int kg = 0; kg < k_groups; ++kg) {
    // 1. Load sm.k_stage.A[BM][0..7]
    const int a_row = tid >> 1;
    const int a_half = tid & 1;
    if (a_row < BM) {
      const int sl = sm_slot[a_row];
      uint4 vals = make_uint4(0u, 0u, 0u, 0u);
      if (sl >= 0) {
        vals = *reinterpret_cast<const uint4*>(
            x_q + size_t(sl) * k_words + size_t(kg) * 8 + a_half * 4);
      }
      sm.k_stage.A[a_row][a_half * 4 + 0] = vals.x;
      sm.k_stage.A[a_row][a_half * 4 + 1] = vals.y;
      sm.k_stage.A[a_row][a_half * 4 + 2] = vals.z;
      sm.k_stage.A[a_row][a_half * 4 + 3] = vals.w;
    }

    // 2. Load sm.k_stage.B[256][0..7] (256 threads x 2 uint4 = exact 100% coalesced load!)
#pragma unroll
    for (int bi = 0; bi < 2; ++bi) {
      const int b_row = bi * 128 + (tid >> 1);
      const int b_half = tid & 1;
      const uint4 wvals = *reinterpret_cast<const uint4*>(
          w_q + w_e_off + size_t(n_base + b_row) * k_words + size_t(kg) * 8 + b_half * 4);
      sm.k_stage.B[b_row][b_half * 4 + 0] = wvals.x;
      sm.k_stage.B[b_row][b_half * 4 + 1] = wvals.y;
      sm.k_stage.B[b_row][b_half * 4 + 2] = wvals.z;
      sm.k_stage.B[b_row][b_half * 4 + 3] = wvals.w;
    }

    // 3. Load gs=64 FP32 scales
    if (tid < BM) {
      const int sl = sm_slot[tid];
      sm.k_stage.xs[tid] = (sl >= 0) ? __ldg(x_sc + size_t(sl) * k_groups + kg) : 0.0f;
    }
    sm.k_stage.ws[tid] = __ldg(w_sc + ws_e_off + size_t(n_base + tid) * k_groups + kg);
    __syncthreads();

    // 4. Register-lean MMA loop (mi*OUT_ROWS + wm*16 groups contiguous OUT_ROWS blocks!)
#pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
      const int bm_row0 = mi * OUT_ROWS + wm * 16 + gid;
      const int bm_row8 = bm_row0 + 8;
      const uint32_t a0 = sm.k_stage.A[bm_row0][tid_g];
      const uint32_t a1 = sm.k_stage.A[bm_row8][tid_g];
      const uint32_t a2 = sm.k_stage.A[bm_row0][tid_g + 4];
      const uint32_t a3 = sm.k_stage.A[bm_row8][tid_g + 4];
      const float xa0 = sm.k_stage.xs[bm_row0];
      const float xa1 = sm.k_stage.xs[bm_row8];
#pragma unroll
      for (int ni = 0; ni < N_TILES; ++ni) {
        const int bn_col = wn * (N_TILES * 8) + ni * 8;
        const uint32_t b0 = sm.k_stage.B[bn_col + gid][tid_g];
        const uint32_t b1 = sm.k_stage.B[bn_col + gid][tid_g + 4];
        const float wb0 = sm.k_stage.ws[bn_col + tid_g * 2 + 0];
        const float wb1 = sm.k_stage.ws[bn_col + tid_g * 2 + 1];
        int d0, d1, d2, d3;
        mma_m16n8k64_s4(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        acc[mi][ni][0] += float(d0) * (xa0 * wb0);
        acc[mi][ni][1] += float(d1) * (xa0 * wb1);
        acc[mi][ni][2] += float(d2) * (xa1 * wb0);
        acc[mi][ni][3] += float(d3) * (xa1 * wb1);
      }
    }
    __syncthreads();
  }

  // 5. Hoist per-lane sv & pos (loaded ONCE per CTA across all BM rows!)
  const float wsc_norm = __ldg(e_scale + expert) * 0.0625f;
  const uint2 sv8 = *reinterpret_cast<const uint2*>(sv + n_base + lane * 8);
  float sv_f[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    sv_f[i] = float(int8_t(((i < 4 ? sv8.x : sv8.y) >> (8 * (i & 3))) & 0xFFu));
  }
  float pos8[8];
  if (pos != nullptr) {
    const float4 p0 = *reinterpret_cast<const float4*>(pos + size_t(expert) * N + n_base + lane * 8);
    const float4 p1 = *reinterpret_cast<const float4*>(pos + size_t(expert) * N + n_base + lane * 8 + 4);
    pos8[0] = p0.x; pos8[1] = p0.y; pos8[2] = p0.z; pos8[3] = p0.w;
    pos8[4] = p1.x; pos8[5] = p1.y; pos8[6] = p1.z; pos8[7] = p1.w;
  }

  // 6. Epilogue in OUT_ROWS chunks (<= 32 KB smem): scatter -> FWHT256 -> sv -> bf16 -> pos -> tw -> atomicAdd
#pragma unroll
  for (int mi = 0; mi < M_TILES; ++mi) {
    const int r0_loc = wm * 16 + gid;
    const int r8_loc = r0_loc + 8;
#pragma unroll
    for (int ni = 0; ni < N_TILES; ++ni) {
      const int c0 = wn * (N_TILES * 8) + ni * 8 + tid_g * 2;
      sm.out_stage[r0_loc][c0 + 0] = acc[mi][ni][0] * wsc_norm;
      sm.out_stage[r0_loc][c0 + 1] = acc[mi][ni][1] * wsc_norm;
      sm.out_stage[r8_loc][c0 + 0] = acc[mi][ni][2] * wsc_norm;
      sm.out_stage[r8_loc][c0 + 1] = acc[mi][ni][3] * wsc_norm;
    }
    __syncthreads();

#pragma unroll
    for (int rj = 0; rj < ROWS_PER_WARP; ++rj) {
      const int r_loc = warp * ROWS_PER_WARP + rj;
      const int slot = sm_slot[mi * OUT_ROWS + r_loc];
      if (slot < 0) continue;  // warp-uniform!
      const float4 a4 = *reinterpret_cast<const float4*>(&sm.out_stage[r_loc][lane * 8]);
      const float4 b4 = *reinterpret_cast<const float4*>(&sm.out_stage[r_loc][lane * 8 + 4]);
      float v[8] = {a4.x, a4.y, a4.z, a4.w, b4.x, b4.y, b4.z, b4.w};
      fwht256_regs8_i4(v);
      const float tw = __ldg(topk_w + slot);
      const int tok = slot / top_k;
      float* dst = y_out + size_t(tok) * N + n_base + lane * 8;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        float val = __bfloat162float(__float2bfloat16_rn(v[i] * sv_f[i]));
        if (pos != nullptr) val *= pos8[i];
        atomicAdd(dst + i, val * tw);
      }
    }
    if constexpr (M_TILES > 1) {
      if (mi + 1 < M_TILES) __syncthreads();
    }
  }
}

}  // namespace

extern "C" int kai_quant_i4_gs64(
    const void* x,
    int dtype_code,
    void* q_out,
    void* sc_out,
    int rows,
    int K,
    int stride_xm,
    void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (rows <= 0 || K <= 0 || (K & 63) != 0) return int(cudaErrorInvalidValue);
  const int num_g = K >> 6;
  const int total_threads = rows * num_g * 8;
  const int blocks = (total_threads + 255) / 256;
  auto qp = reinterpret_cast<uint32_t*>(q_out);
  auto sp = reinterpret_cast<float*>(sc_out);
  if (dtype_code == 0)
    kai_quant_i4_gs64_kernel<0><<<blocks, 256, 0, stream>>>(x, qp, sp, rows, K, stride_xm);
  else if (dtype_code == 1)
    kai_quant_i4_gs64_kernel<1><<<blocks, 256, 0, stream>>>(x, qp, sp, rows, K, stride_xm);
  else if (dtype_code == 2)
    kai_quant_i4_gs64_kernel<2><<<blocks, 256, 0, stream>>>(x, qp, sp, rows, K, stride_xm);
  else if (dtype_code == 3)
    kai_quant_i4_gs64_kernel<3><<<blocks, 256, 0, stream>>>(x, qp, sp, rows, K, stride_xm);
  else
    return int(cudaErrorInvalidValue);
  return int(cudaGetLastError());
}

extern "C" int kai_swiglu_quant_i4_gs64_f32(
    const void* h,
    void* q_out,
    void* sc_out,
    int R,
    int inter,
    int stride_h,
    void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (R <= 0 || inter <= 0 || (inter & 63) != 0) return int(cudaErrorInvalidValue);
  const int num_g = inter >> 6;
  const int total_threads = R * num_g * 8;
  const int blocks = (total_threads + 255) / 256;
  kai_swiglu_quant_i4_gs64_f32_kernel<<<blocks, 256, 0, stream>>>(
      reinterpret_cast<const float*>(h),
      reinterpret_cast<uint32_t*>(q_out),
      reinterpret_cast<float*>(sc_out),
      R, inter, stride_h);
  return int(cudaGetLastError());
}

extern "C" int kai_moe_gemm_i4_gs64(
    const void* x_q,
    const void* x_sc,
    const void* w_q,
    const void* w_sc,
    const void* e_scale,
    const void* topk_w,
    void* y_out,
    const void* idx_a,
    const void* idx_b,
    const void* tile_r0,
    const void* tile_r1,
    int R,
    int top_k,
    int N,
    int K,
    int num_m_blocks,
    int bm,
    int layout_mode,
    int atomic_reduce,
    int e_start,
    int e_count,
    int x_is_sorted,
    int scatter_y,
    float scalar_scale,
    void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (num_m_blocks <= 0 || N <= 0 || K <= 0 || (K & 63) != 0) return int(cudaErrorInvalidValue);
  const int num_n_blocks = (N + 63) / 64;
  const int grid = num_m_blocks * num_n_blocks;
  auto xqp = reinterpret_cast<const uint32_t*>(x_q);
  auto xsp = reinterpret_cast<const float*>(x_sc);
  auto wqp = reinterpret_cast<const uint32_t*>(w_q);
  auto wsp = reinterpret_cast<const float*>(w_sc);
  auto esp = reinterpret_cast<const float*>(e_scale);
  auto twp = reinterpret_cast<const float*>(topk_w);
  auto yp = reinterpret_cast<float*>(y_out);
  auto ia = reinterpret_cast<const int*>(idx_a);
  auto ib = reinterpret_cast<const int*>(idx_b);
  auto tr0 = reinterpret_cast<const int*>(tile_r0);
  auto tr1 = reinterpret_cast<const int*>(tile_r1);

#define LAUNCH_I4(BVAL, LMODE, ARED)                                                    \
  kai_moe_gemm_i4_gs64_kernel<BVAL, LMODE, ARED><<<grid, 128, 0, stream>>>(             \
      xqp, xsp, wqp, wsp, esp, twp, yp, ia, ib, tr0, tr1,                               \
      R, top_k, N, K, num_m_blocks, e_start, e_count, x_is_sorted, scatter_y, scalar_scale)

  if (layout_mode == 0) {
    if (bm == 16) LAUNCH_I4(16, 0, false);
    else if (bm == 32) LAUNCH_I4(32, 0, false);
    else if (bm == 64) LAUNCH_I4(64, 0, false);
    else return int(cudaErrorInvalidValue);
  } else if (layout_mode == 1) {
    if (atomic_reduce) {
      if (bm == 16) LAUNCH_I4(16, 1, true);
      else if (bm == 32) LAUNCH_I4(32, 1, true);
      else if (bm == 64) LAUNCH_I4(64, 1, true);
      else return int(cudaErrorInvalidValue);
    } else {
      if (bm == 16) LAUNCH_I4(16, 1, false);
      else if (bm == 32) LAUNCH_I4(32, 1, false);
      else if (bm == 64) LAUNCH_I4(64, 1, false);
      else return int(cudaErrorInvalidValue);
    }
  } else {
    return int(cudaErrorInvalidValue);
  }
#undef LAUNCH_I4
  return int(cudaGetLastError());
}

extern "C" int kai_moe_gemm_i4_gs64_fwht256_combine(
    const void* x_q,
    const void* x_sc,
    const void* w_q,
    const void* w_sc,
    const void* e_scale,
    const void* sv,
    const void* pos,
    const void* topk_w,
    void* y_out,
    const void* sorted_ids,
    const void* expert_ids,
    int R,
    int top_k,
    int N,
    int K,
    int num_m_blocks,
    int bm,
    int e_start,
    int e_count,
    void* stream_ptr) {
  auto stream = reinterpret_cast<cudaStream_t>(stream_ptr);
  if (num_m_blocks <= 0 || N <= 0 || (N & 255) != 0 || K <= 0 || (K & 63) != 0 || top_k < 1) {
    return int(cudaErrorInvalidValue);
  }
  const int grid = num_m_blocks * (N >> 8);
  auto xqp = reinterpret_cast<const uint32_t*>(x_q);
  auto xsp = reinterpret_cast<const float*>(x_sc);
  auto wqp = reinterpret_cast<const uint32_t*>(w_q);
  auto wsp = reinterpret_cast<const float*>(w_sc);
  auto esp = reinterpret_cast<const float*>(e_scale);
  auto svp = reinterpret_cast<const int8_t*>(sv);
  auto posp = reinterpret_cast<const float*>(pos);
  auto twp = reinterpret_cast<const float*>(topk_w);
  auto yp = reinterpret_cast<float*>(y_out);
  auto sids = reinterpret_cast<const int*>(sorted_ids);
  auto eids = reinterpret_cast<const int*>(expert_ids);
  if (bm == 16) {
    kai_moe_gemm_i4_gs64_fwht256_combine_kernel<16, false><<<grid, 256, 0, stream>>>(
        xqp, xsp, wqp, wsp, esp, svp, posp, twp, yp, sids, eids, R, top_k, N, K, num_m_blocks, e_start, e_count);
  } else if (bm == 32) {
    kai_moe_gemm_i4_gs64_fwht256_combine_kernel<32, false><<<grid, 256, 0, stream>>>(
        xqp, xsp, wqp, wsp, esp, svp, posp, twp, yp, sids, eids, R, top_k, N, K, num_m_blocks, e_start, e_count);
  } else if (bm == 64) {
    // Split each BM=64 block into two BM=32 CTAs (80 regs, 0 spills, 3 CTAs/SM = 768 threads/SM!).
    const int sub_blocks = num_m_blocks * 2;
    const int grid64 = sub_blocks * (N >> 8);
    kai_moe_gemm_i4_gs64_fwht256_combine_kernel<32, true><<<grid64, 256, 0, stream>>>(
        xqp, xsp, wqp, wsp, esp, svp, posp, twp, yp, sids, eids, R, top_k, N, K, sub_blocks, e_start, e_count);
  } else {
    return int(cudaErrorInvalidValue);
  }
  return int(cudaGetLastError());
}
